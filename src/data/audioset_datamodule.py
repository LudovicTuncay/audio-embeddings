import multiprocessing as mp
import os
import warnings
from functools import partial
from typing import Any, Dict, List, Optional, Union

import h5py
import lightning as L
import numpy as np
import pandas as pd
import torch
import torchaudio
from lightning.pytorch.utilities.rank_zero import rank_zero_info
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info

from src.data.audio_utils import collate_audio_batch
from src.data.audio_utils import DatasetResamplerCropper


class BlockShuffleSampler(Sampler[int]):
    """
    Shuffle contiguous index blocks to improve HDF5 locality while preserving epoch coverage.
    """

    def __init__(
        self,
        data_source: Dataset,
        block_size: int = 1024,
        shuffle_within_block: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        self.data_source = data_source
        self.block_size = int(block_size)
        self.shuffle_within_block = bool(shuffle_within_block)
        self.generator = generator

    def __iter__(self):
        length = len(self.data_source)
        if length <= 0:
            return iter(())

        num_blocks = (length + self.block_size - 1) // self.block_size
        block_order = torch.randperm(num_blocks, generator=self.generator).tolist()

        indices: list[int] = []
        for block_idx in block_order:
            start = block_idx * self.block_size
            end = min(start + self.block_size, length)
            block_indices = list(range(start, end))
            if self.shuffle_within_block and len(block_indices) > 1:
                order = torch.randperm(
                    len(block_indices), generator=self.generator
                ).tolist()
                block_indices = [block_indices[i] for i in order]
            indices.extend(block_indices)
        return iter(indices)

    def __len__(self) -> int:
        return len(self.data_source)


class AudioSetDataset(Dataset):
    """
    Dataset for AudioSet data stored in HDF5 format.

    Args:
        h5_path (str): Path to the HDF5 file containing waveforms and targets.
        exclude_csv_path (Optional[str]): Path to a CSV file containing indices to exclude.
        transform (Optional[callable]): Optional transform to apply to the waveform.
        max_length (Optional[int]): Maximum length of the waveform in samples.
        target_sample_rate (int): Target sample rate for the waveform. Defaults to 32000.
    """

    def __init__(
        self,
        h5_path: str,
        exclude_csv_path: Optional[str] = None,
        transform: Optional[Any] = None,
        max_length: Optional[int] = None,
        target_sample_rate: int = 32000,
        crop_mode: str = "random",
        energy_hop_sec: float = 1.0,
        return_keys: Optional[List[str]] = None,
        worker_torch_num_threads: Optional[int] = None,
        defer_resample: bool = False,
    ):
        self.h5_file: Optional[h5py.File] = None
        self.h5_path = h5_path
        # Return int16 PCM at the source rate (cropped); the datamodule converts
        # and resamples the batch on the GPU after transfer.
        self.defer_resample = defer_resample
        if defer_resample and (crop_mode != "random" or transform is not None):
            raise ValueError(
                "defer_resample supports crop_mode='random' without a transform"
            )
        self.transform = transform
        self.max_length = max_length
        self.target_sample_rate = target_sample_rate
        self.return_keys = (
            {"waveform", "target", "audio_name", "index"}
            if return_keys is None
            else set(return_keys)
        )
        self.worker_torch_num_threads = worker_torch_num_threads
        self._worker_threads_configured = False

        unknown_return_keys = self.return_keys - {
            "waveform",
            "target",
            "audio_name",
            "index",
        }
        if unknown_return_keys:
            raise ValueError(
                "Unsupported AudioSet return_keys: "
                f"{sorted(unknown_return_keys)}. Supported keys are "
                "['waveform', 'target', 'audio_name', 'index']."
            )
        if "waveform" not in self.return_keys:
            raise ValueError("AudioSet return_keys must include 'waveform'")
        if worker_torch_num_threads is not None and worker_torch_num_threads <= 0:
            raise ValueError(
                "worker_torch_num_threads must be > 0 when set, got "
                f"{worker_torch_num_threads}"
            )

        # Open HDF5 to get length and metadata
        with h5py.File(h5_path, "r") as f:
            self.total_length = f["waveform"].shape[0]
            self.has_waveform_scale = "waveform_scale" in f
            if self.has_waveform_scale:
                if f["waveform_scale"].shape != (self.total_length,):
                    raise ValueError(
                        "waveform_scale must contain one value per audio clip"
                    )
                if f["waveform"].dtype != np.dtype("int16"):
                    raise ValueError("Scaled AudioSet waveforms must use int16 PCM")
            if "sample_rate" in f.attrs:
                self.source_sample_rate = int(f.attrs["sample_rate"])
            else:
                warnings.warn(
                    f"'sample_rate' attribute not found in {h5_path}. Assuming 32000.",
                    stacklevel=2,
                )
                self.source_sample_rate = 32000
            if self.source_sample_rate <= 0:
                raise ValueError("AudioSet sample_rate must be positive")

        self.valid_indices = np.arange(self.total_length, dtype=np.int64)

        # Instantiate resampler
        self.resampler = DatasetResamplerCropper(
            target_sr=target_sample_rate,
            max_length=max_length,
            crop_mode=crop_mode,
            energy_hop_sec=energy_hop_sec,
        )

        if exclude_csv_path and os.path.exists(exclude_csv_path):
            df = pd.read_csv(exclude_csv_path)
            if "Index" in df.columns:
                exclude_indices = set(df["Index"].values)
                keep_mask = np.fromiter(
                    (i not in exclude_indices for i in self.valid_indices),
                    dtype=bool,
                    count=len(self.valid_indices),
                )
                self.valid_indices = self.valid_indices[keep_mask]
            else:
                print(
                    f"Warning: 'Index' column not found in {exclude_csv_path}. No files excluded."
                )

        self.h5_file: Optional[h5py.File] = None

    def _open_h5(self) -> None:
        """Opens the HDF5 file if not already open."""
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r")

    def _configure_worker_threads(self) -> None:
        if self._worker_threads_configured:
            return
        if self.worker_torch_num_threads is None:
            self._worker_threads_configured = True
            return
        if get_worker_info() is not None:
            torch.set_num_threads(self.worker_torch_num_threads)
        self._worker_threads_configured = True

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        self._configure_worker_threads()
        self._open_h5()

        real_idx = int(self.valid_indices[idx])

        # Load waveform
        waveform_int16 = self.h5_file["waveform"][real_idx]
        scale = self._waveform_scale(real_idx)
        if self.defer_resample:
            waveform = torch.from_numpy(waveform_int16)
            if self.max_length is not None:
                crop_length = self.resampler._target_length_in_source_samples(
                    self.source_sample_rate
                )
                if waveform.shape[-1] > crop_length:
                    waveform = self.resampler.crop_random(waveform, crop_length)
            sample = self._sample(waveform.unsqueeze(0), real_idx)
            if self.has_waveform_scale:
                # Required transport metadata, even with return_keys=["waveform"].
                sample["waveform_scale"] = torch.tensor(scale, dtype=torch.float32)
            return sample
        # Convert to float32 and normalize (16-bit PCM)
        waveform = waveform_int16.astype(np.float32) / 32768.0
        waveform *= scale
        waveform = torch.from_numpy(waveform)  # [T]

        # Resample and crop
        waveform = self.resampler(waveform, source_sr=self.source_sample_rate)

        # Add channel dimension: [1, T]
        waveform = waveform.unsqueeze(0)

        if self.transform:
            waveform = self.transform(waveform)

        return self._sample(waveform, real_idx)

    def _waveform_scale(self, real_idx: int) -> float:
        """Restore peaks preserved by the optional scaled-int16 storage format."""
        if not self.has_waveform_scale:
            return 1.0
        self._open_h5()
        scale = float(self.h5_file["waveform_scale"][real_idx])
        if not np.isfinite(scale) or scale < 1.0:
            raise ValueError(
                f"Invalid waveform_scale={scale} at AudioSet row {real_idx}"
            )
        return scale

    def _sample(
        self, waveform: torch.Tensor, real_idx: int
    ) -> Dict[str, Union[torch.Tensor, str, int]]:
        sample: Dict[str, Union[torch.Tensor, str, int]] = {"waveform": waveform}
        if "target" in self.return_keys:
            target = self.h5_file["target"][real_idx]
            sample["target"] = torch.from_numpy(target).float()
        if "audio_name" in self.return_keys:
            sample["audio_name"] = self.h5_file["audio_name"][real_idx]
        if "index" in self.return_keys:
            sample["index"] = real_idx

        return sample

    def __del__(self):
        if self.h5_file is not None:
            self.h5_file.close()


class AudioSetDataModule(L.LightningDataModule):
    """
    LightningDataModule for AudioSet.

    Args:
        data_dir (str): Root directory for data.
        batch_size (int): Batch size for dataloaders.
        num_workers (int): Number of training DataLoader workers.
        eval_num_workers (Optional[int]): Validation/test workers. None reuses
            num_workers; the AudioSet config defaults to one evaluation worker.
        pin_memory (bool): Whether to pin memory in dataloaders.
        train_h5 (str): Filename of training HDF5 file.
        train_csv (str): Filename of training exclusion CSV.
        val_h5 (str): Filename of validation HDF5 file.
        val_csv (str): Filename of validation exclusion CSV.
        max_audio_length_sec (Optional[float]): Maximum audio length in seconds.
        hop_length (Optional[int]): Hop length for spectrogram (samples).
        hop_length_ms (Optional[float]): Hop length in milliseconds.
        patch_size (tuple[int, int]): Patch size (freq, time).
        target_sample_rate (int): Target sample rate.
        gpu_resample (bool): Workers return cropped int16 PCM at the source rate;
            conversion and resampling run on the device after transfer. Same
            operations as the CPU path, in FP32; only padded short clips differ
            (the filter tail past the clip end is kept instead of zeros).
        copy_stream (bool): Copy batches to the GPU on a side CUDA stream so the
            transfer overlaps the previous step's kernels.
        multiprocessing_context (Optional[str]): Start method for DataLoader workers
            (e.g. "forkserver"). The default fork copies the trainer's memory into
            every worker; after a cold torch.compile max-autotune that is ~16 GB,
            which the workers gradually duplicate until the host runs out of RAM.
        forkserver_preload (bool): Import selected CPU loader dependencies
            once in the clean forkserver before workers are created. Only applies
            with multiprocessing_context="forkserver" and at least one worker.
            Configure before any forkserver workers start in this process.
    """

    def __init__(
        self,
        data_dir: str = "data/AudioSet",
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
        train_h5: str = "balanced_train_soxrhq.h5",
        train_csv: str = "silent_files_balanced_train_soxrhq.csv",
        val_h5: str = "eval_soxrhq.h5",
        val_csv: str = "silent_files_eval_soxrhq.csv",
        max_audio_length_sec: Optional[float] = 10.0,
        target_sample_rate: int = 16000,
        collate_mode: str = "pad",
        crop_mode: str = "random",
        energy_hop_sec: float = 1.0,
        return_keys: Optional[List[str]] = None,
        worker_torch_num_threads: Optional[int] = None,
        shuffle_mode: str = "random",
        shuffle_block_size: int = 1024,
        shuffle_within_block: bool = True,
        prefetch_factor: Optional[int] = None,
        persistent_workers: Optional[bool] = False,
        train_drop_last: bool = False,
        gpu_resample: bool = False,
        copy_stream: bool = False,
        multiprocessing_context: Optional[str] = None,
        forkserver_preload: bool = False,
        eval_num_workers: Optional[int] = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.gpu_resample = gpu_resample
        self.copy_stream = copy_stream
        self.multiprocessing_context = multiprocessing_context
        self.eval_num_workers = (
            num_workers if eval_num_workers is None else eval_num_workers
        )
        if self.eval_num_workers < 0:
            raise ValueError("eval_num_workers must be >= 0 or None")
        if (
            forkserver_preload
            and multiprocessing_context == "forkserver"
            and max(num_workers, self.eval_num_workers) > 0
        ):
            # Import definitions only: no model, CUDA initialization or open HDF5
            # files. Replace the default __main__ preload to avoid running the
            # training entrypoint's top-level imports inside the server.
            mp.set_forkserver_preload(["src.forkserver_preload"])
            rank_zero_info(
                "Configured AudioSet dependency preloading for the clean forkserver "
                "(takes effect when the server starts)."
            )
        self._copy_streams: Dict[torch.device, torch.cuda.Stream] = {}
        self._gpu_resamplers: Dict[
            tuple[int, torch.device], torchaudio.transforms.Resample
        ] = {}

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.max_audio_length_sec = max_audio_length_sec
        self.target_sample_rate = target_sample_rate
        self.crop_mode = crop_mode
        self.energy_hop_sec = energy_hop_sec
        self.return_keys = return_keys
        self.worker_torch_num_threads = worker_torch_num_threads
        self.shuffle_mode = shuffle_mode
        self.shuffle_block_size = shuffle_block_size
        self.shuffle_within_block = shuffle_within_block
        self.prefetch_factor = prefetch_factor
        requested_persistent_workers = (
            self.num_workers > 0 if persistent_workers is None else persistent_workers
        )
        self.persistent_workers = self.num_workers > 0 and requested_persistent_workers
        self.eval_persistent_workers = self.eval_num_workers > 0 and (
            persistent_workers is None or persistent_workers
        )
        self.train_drop_last = train_drop_last

        if shuffle_mode not in {"random", "block"}:
            raise ValueError(
                f"Unsupported shuffle_mode='{shuffle_mode}'. Expected 'random' or 'block'."
            )
        if shuffle_block_size <= 0:
            raise ValueError(
                f"shuffle_block_size must be > 0, got {shuffle_block_size}"
            )
        if prefetch_factor is not None and prefetch_factor <= 0:
            raise ValueError(
                f"prefetch_factor must be > 0 when set, got {prefetch_factor}"
            )

        if max_audio_length_sec is not None:
            self.max_audio_length = int(max_audio_length_sec * target_sample_rate)
        else:
            self.max_audio_length = None
        self.collate_mode = collate_mode

        self.train_h5_path = os.path.join(data_dir, train_h5)
        self.train_csv_path = os.path.join(data_dir, train_csv)
        self.val_h5_path = os.path.join(data_dir, val_h5)
        self.val_csv_path = os.path.join(data_dir, val_csv)

        self.train_dataset: Optional[AudioSetDataset] = None
        self.val_dataset: Optional[AudioSetDataset] = None
        self.test_dataset: Optional[AudioSetDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if stage == "fit" or stage is None:
            self.train_dataset = AudioSetDataset(
                self.train_h5_path,
                self.train_csv_path,
                max_length=self.max_audio_length,
                target_sample_rate=self.target_sample_rate,
                crop_mode=self.crop_mode,
                energy_hop_sec=self.energy_hop_sec,
                return_keys=self.return_keys,
                worker_torch_num_threads=self.worker_torch_num_threads,
                defer_resample=self.gpu_resample,
            )
            self.val_dataset = AudioSetDataset(
                self.val_h5_path,
                self.val_csv_path,
                max_length=self.max_audio_length,
                target_sample_rate=self.target_sample_rate,
                crop_mode=self.crop_mode,
                energy_hop_sec=self.energy_hop_sec,
                return_keys=self.return_keys,
                worker_torch_num_threads=self.worker_torch_num_threads,
                defer_resample=self.gpu_resample,
            )

        if stage == "test":
            self.test_dataset = AudioSetDataset(
                self.val_h5_path,
                self.val_csv_path,
                max_length=self.max_audio_length,
                target_sample_rate=self.target_sample_rate,
                crop_mode=self.crop_mode,
                energy_hop_sec=self.energy_hop_sec,
                return_keys=self.return_keys,
                worker_torch_num_threads=self.worker_torch_num_threads,
                defer_resample=self.gpu_resample,
            )

    def train_dataloader(self) -> DataLoader:
        sampler = None
        shuffle = True
        if self.shuffle_mode == "block":
            sampler = BlockShuffleSampler(
                self.train_dataset,
                block_size=self.shuffle_block_size,
                shuffle_within_block=self.shuffle_within_block,
            )
            shuffle = False

        kwargs = self._dataloader_kwargs(self.num_workers)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            drop_last=self.train_drop_last,
            collate_fn=partial(self.collate_fn, mode=self.collate_mode),
            **kwargs,
        )

    def val_dataloader(self) -> DataLoader:
        kwargs = self._dataloader_kwargs(self.eval_num_workers)
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.eval_num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.eval_persistent_workers,
            collate_fn=partial(self.collate_fn, mode=self.collate_mode),
            **kwargs,
        )

    def test_dataloader(self) -> DataLoader:
        kwargs = self._dataloader_kwargs(self.eval_num_workers)
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.eval_num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.eval_persistent_workers,
            collate_fn=partial(self.collate_fn, mode=self.collate_mode),
            **kwargs,
        )

    def _active_dataset(self) -> Optional[AudioSetDataset]:
        trainer = self.trainer
        if trainer is not None and trainer.training:
            return self.train_dataset
        if trainer is not None and trainer.testing:
            return self.test_dataset
        return self.val_dataset

    def transfer_batch_to_device(
        self, batch: Any, device: torch.device, dataloader_idx: int
    ) -> Any:
        """With copy_stream, copy on a side CUDA stream so it overlaps compute."""
        if not self.copy_stream or device.type != "cuda":
            return super().transfer_batch_to_device(batch, device, dataloader_idx)
        if device not in self._copy_streams:
            self._copy_streams[device] = torch.cuda.Stream(device)
        stream = self._copy_streams[device]
        compute = torch.cuda.current_stream(device)
        # Pinned host batches need no ordering against queued compute kernels.
        with torch.cuda.stream(stream):
            batch = super().transfer_batch_to_device(batch, device, dataloader_idx)
        compute.wait_stream(stream)
        for value in batch.values() if isinstance(batch, dict) else ():
            if isinstance(value, torch.Tensor) and value.is_cuda:
                # Memory allocated on the copy stream is now used by compute.
                value.record_stream(compute)
        return batch

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """With gpu_resample, turn int16 source-rate PCM into float target-rate audio.

        Same steps as the CPU path (int16 / 32768, torchaudio Resample with default
        settings, truncate to max length), run on the device in full FP32.
        """
        if not self.gpu_resample or not isinstance(batch, dict):
            return batch
        waveform = batch.get("waveform")
        if not isinstance(waveform, torch.Tensor) or waveform.dtype != torch.int16:
            return batch
        dataset = self._active_dataset()
        source_sr = (
            dataset.source_sample_rate
            if dataset is not None
            else self.target_sample_rate
        )
        batch["waveform"] = self.resample_pcm(
            waveform, source_sr, batch.pop("waveform_scale", None)
        )
        return batch

    def resample_pcm(
        self,
        waveform: torch.Tensor,
        source_sr: int,
        waveform_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        waveform = waveform.float() / 32768.0
        if waveform_scale is not None:
            if waveform_scale.shape != (waveform.shape[0],):
                raise ValueError("waveform_scale must have shape [batch_size]")
            waveform = waveform * waveform_scale.to(
                device=waveform.device, dtype=waveform.dtype
            ).reshape(-1, *([1] * (waveform.ndim - 1)))
        if source_sr != self.target_sample_rate:
            key = (source_sr, waveform.device)
            if key not in self._gpu_resamplers:
                self._gpu_resamplers[key] = torchaudio.transforms.Resample(
                    source_sr, self.target_sample_rate
                ).to(waveform.device)
            # cuDNN would otherwise run the resampling convolution in TF32.
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                waveform = self._gpu_resamplers[key](waveform)
        if (
            self.max_audio_length is not None
            and waveform.shape[-1] > self.max_audio_length
        ):
            waveform = waveform[..., : self.max_audio_length]
        return waveform

    def _dataloader_kwargs(self, num_workers: int) -> Dict[str, Any]:
        if num_workers <= 0:
            return {}
        kwargs: Dict[str, Any] = {}
        if self.prefetch_factor is not None:
            kwargs["prefetch_factor"] = self.prefetch_factor
        if self.multiprocessing_context is not None:
            kwargs["multiprocessing_context"] = self.multiprocessing_context
        return kwargs

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]], mode: str = "pad") -> Dict[str, Any]:
        return collate_audio_batch(
            batch=batch,
            waveform_key="waveform",
            mode=mode,
            # You can optionally filter keys:
            # include_keys=["waveform", "audio_name, "target"]
        )
