import os
from functools import partial
from typing import Any, Dict, List, Optional, Union

import h5py
import lightning as L
import numpy as np
import pandas as pd
import torch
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
    ):
        self.h5_path = h5_path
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
            if "sample_rate" in f.attrs:
                self.source_sample_rate = int(f.attrs["sample_rate"])
            else:
                print(
                    f"Warning: 'sample_rate' attribute not found in {h5_path}. Assuming 32000."
                )
                self.source_sample_rate = 32000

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
        # Convert to float32 and normalize (16-bit PCM)
        waveform = waveform_int16.astype(np.float32) / 32768.0
        waveform = torch.from_numpy(waveform)  # [T]

        # Resample and crop
        waveform = self.resampler(waveform, source_sr=self.source_sample_rate)

        # Add channel dimension: [1, T]
        waveform = waveform.unsqueeze(0)

        if self.transform:
            waveform = self.transform(waveform)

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
        num_workers (int): Number of workers for dataloaders.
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
    ):
        super().__init__()
        self.save_hyperparameters()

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

        kwargs = self._dataloader_kwargs()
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
        kwargs = self._dataloader_kwargs()
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            collate_fn=partial(self.collate_fn, mode=self.collate_mode),
            **kwargs,
        )

    def test_dataloader(self) -> DataLoader:
        kwargs = self._dataloader_kwargs()
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            collate_fn=partial(self.collate_fn, mode=self.collate_mode),
            **kwargs,
        )

    def _dataloader_kwargs(self) -> Dict[str, Any]:
        if self.num_workers <= 0 or self.prefetch_factor is None:
            return {}
        return {"prefetch_factor": self.prefetch_factor}

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]], mode: str = "pad") -> Dict[str, Any]:
        return collate_audio_batch(
            batch=batch,
            waveform_key="waveform",
            mode=mode,
            # You can optionally filter keys:
            # include_keys=["waveform", "audio_name, "target"]
        )
