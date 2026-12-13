"""Verified, resumable AudioSet conversion without clipping resampling peaks."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import time
from typing import Any

import h5py
import numpy as np
import torch
import torchaudio

log = logging.getLogger(__name__)
_FORMAT = "scaled_int16_v1"
_RESERVED = {"waveform", "waveform_scale", "conversion_sha256"}
_worker_file: h5py.File | None = None
_worker_resampler: torchaudio.transforms.Resample | None = None
_worker_device = torch.device("cpu")


def encode_scaled_pcm(waveforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [clips, samples] to int16, preserving overshoot with per-clip scales."""
    if waveforms.ndim != 2 or not np.isfinite(waveforms).all():
        raise ValueError("Expected finite waveforms with shape [clips, samples]")
    peaks = np.max(np.abs(waveforms), axis=1)
    scales = np.maximum(1.0, peaks * (32768.0 / 32767.0)).astype(np.float32)
    # Round upward to ensure float32 scale rounding cannot overflow positive PCM.
    scales = np.where(scales > 1, np.nextafter(scales, np.float32(np.inf)), scales)
    quantized = np.rint(waveforms * 32768.0 / scales[:, None])
    if np.any(quantized < -32768) or np.any(quantized > 32767):
        raise ValueError("Scaled quantization would overflow int16")
    return quantized.astype(np.int16), scales


def _fingerprint(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def _digest(pcm: np.ndarray, scales: np.ndarray) -> str:
    digest = hashlib.sha256(pcm.tobytes())
    digest.update(scales.tobytes())
    return digest.hexdigest()


def _init_worker(source: str, source_rate: int, target_rate: int, device: str) -> None:
    global _worker_file, _worker_resampler, _worker_device
    torch.set_num_threads(1)
    _worker_file = h5py.File(source, "r")
    _worker_device = torch.device(device)
    _worker_resampler = torchaudio.transforms.Resample(source_rate, target_rate).to(
        _worker_device
    )


def _convert_block(bounds: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, str]:
    start, stop = bounds
    waveform = _worker_file["waveform"][start:stop].astype(np.float32) / 32768.0
    if "waveform_scale" in _worker_file:
        waveform *= _worker_file["waveform_scale"][start:stop][:, None]
    with torch.inference_mode():
        if _worker_device.type == "cuda":
            # Match the training loader's full-FP32 filter, without TF32 rounding.
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                resampled = (
                    _worker_resampler(torch.from_numpy(waveform).to(_worker_device))
                    .cpu()
                    .numpy()
                )
        else:
            # Small CPU convolutions avoid the large batched workspace.
            resampled = np.stack(
                [_worker_resampler(torch.from_numpy(row)).numpy() for row in waveform]
            )
    pcm, scales = encode_scaled_pcm(resampled)
    return pcm, scales, _digest(pcm, scales)


def _sync(file: h5py.File) -> None:
    file.flush()
    os.fsync(file.id.get_vfd_handle())


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_conversion(source: Path, converted: Path) -> dict[str, Any]:
    """Read every output byte, compare metadata, and independently resample 128 rows."""
    started = time.monotonic()
    torch.set_num_threads(1)
    with h5py.File(source, "r") as src, h5py.File(converted, "r") as dst:
        rows, length = dst["waveform"].shape
        batch_rows = int(dst.attrs["conversion_batch_rows"])
        source_rate = int(src.attrs.get("sample_rate", 32000))
        target_rate = int(dst.attrs["sample_rate"])
        if int(dst.attrs["conversion_completed_rows"]) != rows:
            raise ValueError("Conversion is incomplete")
        if dst["waveform"].dtype != np.dtype("int16"):
            raise ValueError("Converted waveform must be int16")
        if length != math.ceil(src["waveform"].shape[1] * target_rate / source_rate):
            raise ValueError("Converted duration does not match source duration")
        if dst["waveform_scale"].shape != (rows,):
            raise ValueError("Invalid waveform_scale shape")
        scaled_rows, maximum_scale = 0, 1.0
        last_log = time.monotonic()
        for block, start in enumerate(range(0, rows, batch_rows)):
            stop = min(rows, start + batch_rows)
            pcm, scales = dst["waveform"][start:stop], dst["waveform_scale"][start:stop]
            if not np.isfinite(scales).all() or np.any(scales < 1):
                raise ValueError(f"Invalid scales at row {start}")
            expected = dst["conversion_sha256"][block].decode()
            if _digest(pcm, scales) != expected:
                raise ValueError(f"Output checksum mismatch at row {start}")
            scaled_rows += int(np.count_nonzero(scales > 1))
            maximum_scale = max(maximum_scale, float(scales.max()))
            if time.monotonic() - last_log >= 30:
                log.info("Verifying %s: %.1f%%", source.name, 100 * stop / rows)
                last_log = time.monotonic()
        # Check every label/name and any additional row-aligned source metadata.
        for key in src:
            if key in _RESERVED:
                continue
            if not isinstance(src[key], h5py.Dataset):
                raise ValueError(f"Unsupported metadata group: {key}")
            expected_shape = (
                (rows, *src[key].shape[1:])
                if src[key].ndim and src[key].shape[0] == len(src["waveform"])
                else src[key].shape
            )
            if dst[key].shape != expected_shape or dst[key].dtype != src[key].dtype:
                raise ValueError(f"Metadata shape/dtype mismatch: {key}")
            if not src[key].ndim:
                np.testing.assert_array_equal(src[key][()], dst[key][()])
            else:
                for start in range(0, expected_shape[0], 16384):
                    np.testing.assert_array_equal(
                        src[key][start : min(expected_shape[0], start + 16384)],
                        dst[key][start : min(expected_shape[0], start + 16384)],
                    )
        resampler = torchaudio.transforms.Resample(source_rate, target_rate)
        indices = np.unique(
            np.r_[
                0,
                rows - 1,
                np.random.default_rng(42).choice(rows, min(128, rows), replace=False),
            ]
        )
        max_error = 0.0
        for idx in indices:
            original = src["waveform"][idx].astype(np.float32) / 32768.0
            if "waveform_scale" in src:
                original *= src["waveform_scale"][idx]
            expected = resampler(torch.from_numpy(original)).numpy()
            scale = float(dst["waveform_scale"][idx])
            actual = dst["waveform"][idx].astype(np.float32) / 32768.0 * scale
            error = float(np.max(np.abs(expected - actual)))
            if error > scale / 65536.0 + 1e-6:
                raise ValueError(
                    f"Audio verification failed at row {idx}: error={error}"
                )
            max_error = max(max_error, error)
    return {
        "verified_rows": rows,
        "recomputed_rows": len(indices),
        "scaled_rows": scaled_rows,
        "maximum_scale": maximum_scale,
        "sampled_max_error": max_error,
        "verification_seconds": time.monotonic() - started,
    }


def convert_audioset(
    source: Path,
    output: Path | None = None,
    *,
    target_rate: int = 16000,
    workers: int = 6,
    batch_rows: int = 32,
    replace: bool = False,
    limit_rows: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Create and verify a sibling temporary file before any atomic replacement."""
    source = source.resolve(strict=True)
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if workers < 1 or batch_rows < 1 or target_rate < 1:
        raise ValueError("workers, batch_rows and target_rate must be positive")
    if replace and (output is not None or limit_rows is not None):
        raise ValueError("--replace cannot be combined with output or limit_rows")
    if limit_rows is not None and limit_rows < 1:
        raise ValueError("limit_rows must be positive")
    destination = (
        source
        if replace
        else (output or source.with_name(f"{source.stem}.{target_rate}hz.h5")).resolve()
    )
    if not replace and destination == source:
        raise ValueError("Use --replace explicitly to replace the source")
    if not replace and destination.exists():
        raise FileExistsError(destination)
    fingerprint = _fingerprint(source)
    with h5py.File(source, "r") as src:
        source_rate = int(src.attrs.get("sample_rate", 32000))
        if source_rate == target_rate and replace:
            log.info("Already at %s Hz; leaving %s unchanged", target_rate, source)
            return {"source": str(source), "status": "already_target_rate"}
        if (
            source_rate < 1
            or src["waveform"].ndim != 2
            or src["waveform"].dtype != np.dtype("int16")
        ):
            raise ValueError(
                "Source must have positive sample_rate and 2D int16 waveform"
            )
        rows = min(limit_rows or len(src["waveform"]), len(src["waveform"]))
        if rows == 0:
            raise ValueError("Source contains no audio clips")
        length = math.ceil(src["waveform"].shape[1] * target_rate / source_rate)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + f".{target_rate}hz.partial")
    state = {
        "source": str(source),
        "fingerprint": fingerprint,
        "rows": rows,
        "target_rate": target_rate,
        "batch_rows": batch_rows,
        "format": _FORMAT,
    }
    started = time.monotonic()
    if not partial.exists():
        required = rows * length * 2 + rows * 1024 + 64 * 1024**2
        if shutil.disk_usage(destination.parent).free < required:
            raise OSError(
                f"Need approximately {required / 2**30:.1f} GiB free for the verified replacement"
            )
        with h5py.File(source, "r") as src, h5py.File(partial, "x") as dst:
            for key, value in src.attrs.items():
                dst.attrs[key] = value
            for key in src:
                if key in _RESERVED:
                    continue
                if not isinstance(src[key], h5py.Dataset):
                    raise ValueError(f"Unsupported metadata group: {key}")
                if (
                    rows != len(src["waveform"])
                    and src[key].ndim
                    and src[key].shape[0] == len(src["waveform"])
                ):
                    dataset = dst.create_dataset(key, data=src[key][:rows])
                    for attr, value in src[key].attrs.items():
                        dataset.attrs[attr] = value
                else:
                    src.copy(key, dst)
            dst.create_dataset(
                "waveform",
                shape=(rows, length),
                dtype="int16",
                chunks=(1, length),
                fill_time="never",
            )
            for attr, value in src["waveform"].attrs.items():
                dst["waveform"].attrs[attr] = value
            dst.create_dataset("waveform_scale", shape=(rows,), dtype="float32")
            dst.create_dataset(
                "conversion_sha256", shape=(math.ceil(rows / batch_rows),), dtype="S64"
            )
            dst.attrs.update(
                sample_rate=target_rate,
                audio_storage_format=_FORMAT,
                conversion_source_sample_rate=source_rate,
                conversion_state=json.dumps(state, sort_keys=True),
                conversion_completed_rows=0,
                conversion_batch_rows=batch_rows,
                conversion_verified=False,
            )
            _sync(dst)
    with h5py.File(partial, "r+") as dst:
        if json.loads(dst.attrs["conversion_state"]) != state:
            raise ValueError(
                "Partial file does not match source/settings; refusing to resume"
            )
        completed = int(dst.attrs["conversion_completed_rows"])
        if (
            completed < 0
            or completed > rows
            or (completed != rows and completed % batch_rows)
        ):
            raise ValueError("Invalid conversion checkpoint")
        # Bound outstanding IPC results so memory never grows with dataset size.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(source), source_rate, target_rate, device),
        ) as pool:
            pending: dict[int, Any] = {}
            next_start = completed
            last_sync = last_log = time.monotonic()
            while completed < rows:
                while len(pending) < workers * 2 and next_start < rows:
                    stop = min(rows, next_start + batch_rows)
                    pending[next_start] = pool.submit(
                        _convert_block, (next_start, stop)
                    )
                    next_start = stop
                pcm, scales, digest = pending.pop(completed).result()
                stop = completed + len(pcm)
                dst["waveform"][completed:stop] = pcm
                dst["waveform_scale"][completed:stop] = scales
                dst["conversion_sha256"][completed // batch_rows] = digest.encode()
                completed = stop
                if time.monotonic() - last_sync >= 15 or completed == rows:
                    # Flush audio before marking the corresponding checkpoint durable.
                    _sync(dst)
                    dst.attrs["conversion_completed_rows"] = completed
                    _sync(dst)
                    last_sync = time.monotonic()
                if time.monotonic() - last_log >= 30 or completed == rows:
                    log.info(
                        "Converting %s: %s/%s (%.1f%%)",
                        source.name,
                        completed,
                        rows,
                        100 * completed / rows,
                    )
                    last_log = time.monotonic()
    verification = verify_conversion(source, partial)
    if _fingerprint(source) != fingerprint:
        raise RuntimeError("Source changed during conversion; refusing replacement")
    with h5py.File(partial, "r+") as dst:
        dst.attrs["conversion_verified"] = True
        _sync(dst)
    shutil.copymode(source, partial)
    report = {
        **state,
        **verification,
        "source_bytes": fingerprint["size"],
        "output_bytes": partial.stat().st_size,
        "elapsed_seconds": time.monotonic() - started,
        "destination": str(destination),
        "status": "verified",
        "conversion_device": device,
    }
    manifest = destination.with_name(destination.name + ".resampling.json")
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    # No deletion before verification: replacement is atomic and reclaims the old inode.
    if not replace and destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    _sync_directory(destination.parent)
    log.info(
        "Verified and installed %s (%.2f GiB)",
        destination,
        report["output_bytes"] / 2**30,
    )
    return report
