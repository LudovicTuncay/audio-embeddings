"""Measure the AudioSet training loader on its own: per-sample costs and batch throughput.

Read-only: the HDF5 file is opened read-only (h5py or a read-only numpy memmap of the
contiguous waveform dataset). Variants only change how samples are read/processed in
this process, never the data on disk.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audio_utils import collate_audio_batch  # noqa: E402
from src.data.audio_utils import DatasetResamplerCropper  # noqa: E402
from src.data.audioset_datamodule import AudioSetDataset  # noqa: E402


class MemmapAudioSet(AudioSetDataset):
    """Read waveforms through a read-only memmap of the contiguous HDF5 dataset."""

    def __init__(self, *args, resample: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        with h5py.File(self.h5_path, "r") as f:
            dset = f["waveform"]
            if dset.chunks is not None or dset.compression is not None:
                raise ValueError("memmap needs a contiguous, uncompressed dataset")
            self._offset = dset.id.get_offset()
            self._shape = dset.shape
        self._waveforms = None
        self._resample = resample

    def __getitem__(self, idx: int):
        self._configure_worker_threads()
        if self._waveforms is None:
            self._waveforms = np.memmap(
                self.h5_path,
                dtype=np.int16,
                mode="r",
                offset=self._offset,
                shape=self._shape,
            )
        real_idx = int(self.valid_indices[idx])
        pcm = np.array(self._waveforms[real_idx])
        if not self._resample:
            sample = {"waveform": torch.from_numpy(pcm).unsqueeze(0)}
            if self.has_waveform_scale:
                sample["waveform_scale"] = torch.tensor(self._waveform_scale(real_idx))
            return sample
        waveform = torch.from_numpy(pcm.astype(np.float32) / 32768.0)
        waveform *= self._waveform_scale(real_idx)
        return {
            "waveform": self.resampler(
                waveform, source_sr=self.source_sample_rate
            ).unsqueeze(0)
        }


def per_sample_costs(h5_path: str, n: int) -> dict[str, float]:
    rng = np.random.default_rng(0)
    f = h5py.File(h5_path, "r")
    dset = f["waveform"]
    idx = rng.integers(0, dset.shape[0], size=n)
    offset = dset.id.get_offset()
    mm = (
        np.memmap(h5_path, dtype=np.int16, mode="r", offset=offset, shape=dset.shape)
        if offset is not None
        else None
    )
    resampler = DatasetResamplerCropper(target_sr=16000, max_length=160000)
    torch.set_num_threads(1)
    out = {}
    start = time.perf_counter()
    rows = [dset[int(i)] for i in idx]
    out["h5py_read_ms"] = (time.perf_counter() - start) / n * 1e3
    idx2 = rng.integers(0, dset.shape[0], size=n)
    start = time.perf_counter()
    rows2 = [np.array(mm[int(i)]) for i in idx2] if mm is not None else []
    if mm is not None:
        out["memmap_read_ms"] = (time.perf_counter() - start) / n * 1e3
    start = time.perf_counter()
    floats = [torch.from_numpy(r.astype(np.float32) / 32768.0) for r in rows]
    out["to_float_ms"] = (time.perf_counter() - start) / n * 1e3
    start = time.perf_counter()
    for w in floats:
        resampler(w, source_sr=int(f.attrs.get("sample_rate", 32000)))
    out["resample_ms"] = (time.perf_counter() - start) / n * 1e3
    del rows2
    return out


def loader_throughput(
    dataset,
    batch: int,
    workers: int,
    pin: bool,
    batches: int,
    warmup: int,
    prefetch: int | None,
) -> dict:
    kwargs = {"prefetch_factor": prefetch} if prefetch else {}
    loader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin,
        persistent_workers=False,
        drop_last=True,
        collate_fn=partial(collate_audio_batch, waveform_key="waveform", mode="pad"),
        **kwargs,
    )
    it = iter(loader)
    for _ in range(warmup):
        next(it)
    start = time.perf_counter()
    for _ in range(batches):
        b = next(it)
        if torch.cuda.is_available():
            b["waveform"].to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del it, loader
    return {
        "samples_per_second": batch * batches / elapsed,
        "batches_per_second": batches / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "AudioSet"))
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    )
    parser.add_argument("--batches", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    h5 = os.path.join(args.data_dir, "full_unbal_bal_train_wav.h5")
    csv = os.path.join(args.data_dir, "..", "silent_files_full_unbal_bal_train_wav.csv")
    common = dict(
        h5_path=h5, exclude_csv_path=csv, max_length=160000, target_sample_rate=16000
    )
    report = {
        "workers": args.workers,
        "batch": args.batch,
        "per_sample_single_thread": per_sample_costs(h5, 200),
    }
    print(json.dumps(report), flush=True)
    variants = {
        "production": (AudioSetDataset(**common), True, None),
        "waveform_only": (
            AudioSetDataset(**common, return_keys=["waveform"]),
            True,
            None,
        ),
        "waveform_only_no_pin": (
            AudioSetDataset(**common, return_keys=["waveform"]),
            False,
            None,
        ),
    }
    with h5py.File(h5, "r") as source:
        report["memmap_supported"] = source["waveform"].id.get_offset() is not None
    if report["memmap_supported"]:
        variants.update(
            {
                "memmap": (
                    MemmapAudioSet(**common, return_keys=["waveform"]),
                    True,
                    None,
                ),
                "memmap_int16_no_resample": (
                    MemmapAudioSet(**common, return_keys=["waveform"], resample=False),
                    True,
                    None,
                ),
                "memmap_int16_no_resample_prefetch4": (
                    MemmapAudioSet(**common, return_keys=["waveform"], resample=False),
                    True,
                    4,
                ),
            }
        )
    report["variants"] = {}
    for name, (dataset, pin, prefetch) in variants.items():
        report["variants"][name] = loader_throughput(
            dataset, args.batch, args.workers, pin, args.batches, args.warmup, prefetch
        )
        print(name, json.dumps(report["variants"][name]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
