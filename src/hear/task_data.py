from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class SplitArrays:
    embeddings: Any
    targets: Any
    filenames: list[str]
    timestamps_ms: Any | None

    def __post_init__(self) -> None:
        count = self.embeddings.shape[0]
        if self.targets.shape[0] != count or len(self.filenames) != count:
            raise ValueError(
                "Embeddings, targets, and filenames must have equal length"
            )
        if self.timestamps_ms is not None and self.timestamps_ms.shape[0] != count:
            raise ValueError("Timestamp metadata must match the embedding count")


class ConcatenatedArray:
    """Index several memory maps as one array without duplicating embeddings."""

    def __init__(self, arrays: Sequence[Any]) -> None:
        if not arrays:
            raise ValueError("Cannot concatenate an empty array sequence")
        trailing_shape = arrays[0].shape[1:]
        if any(array.shape[1:] != trailing_shape for array in arrays):
            raise ValueError("Concatenated arrays must have matching trailing shapes")
        self.arrays = tuple(arrays)
        self.offsets = np.cumsum([0, *(array.shape[0] for array in arrays)])
        self.shape = (int(self.offsets[-1]), *trailing_shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        values = np.concatenate(self.arrays, axis=0)
        return values.astype(dtype, copy=False) if dtype is not None else values

    def __getitem__(self, index):
        if isinstance(index, slice):
            index = np.arange(*index.indices(len(self)))
        if not np.isscalar(index):
            indices = np.asarray(index, dtype=np.int64)
            indices = np.where(indices < 0, indices + len(self), indices)
            if np.any((indices < 0) | (indices >= len(self))):
                raise IndexError("Concatenated array index out of bounds")
            output = np.empty(
                (*indices.shape, *self.shape[1:]), dtype=self.arrays[0].dtype
            )
            sources = np.searchsorted(self.offsets, indices, side="right") - 1
            for source in np.unique(sources):
                selected = sources == source
                output[selected] = self.arrays[source][
                    indices[selected] - self.offsets[source]
                ]
            return output
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        array_index = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return self.arrays[array_index][index - self.offsets[array_index]]


def data_splits_from_folds(folds: Sequence[str]) -> list[dict[str, list[str]]]:
    sorted_folds = tuple(sorted(folds))
    if len(sorted_folds) < 3:
        raise ValueError("HEAR k-fold evaluation requires at least three folds")
    if len(set(sorted_folds)) != len(sorted_folds):
        raise ValueError("HEAR fold names must be unique")
    result: list[dict[str, list[str]]] = []
    for index, test_fold in enumerate(sorted_folds):
        valid_fold = sorted_folds[(index + 1) % len(sorted_folds)]
        result.append(
            {
                "train": [
                    fold for fold in sorted_folds if fold not in (test_fold, valid_fold)
                ],
                "valid": [valid_fold],
                "test": [test_fold],
            }
        )
    return result


def data_splits_from_metadata(
    metadata: Mapping[str, Any],
) -> list[dict[str, list[str]]]:
    split_mode = metadata.get("split_mode")
    if split_mode == "trainvaltest":
        return [{"train": ["train"], "valid": ["valid"], "test": ["test"]}]
    if split_mode in {"new_split_kfold", "presplit_kfold"}:
        folds = metadata.get("splits")
        if not isinstance(folds, list) or not all(
            isinstance(fold, str) for fold in folds
        ):
            raise ValueError("HEAR fold metadata must contain a list of split names")
        return data_splits_from_folds(folds)
    raise ValueError(f"Unknown HEAR split_mode {split_mode!r}")


def combine_splits(
    splits: Mapping[str, SplitArrays],
    names: Sequence[str],
) -> SplitArrays:
    if not names:
        raise ValueError("At least one split name is required")
    selected = [splits[name] for name in names]
    if len(selected) == 1:
        return selected[0]
    timestamp_values = [split.timestamps_ms for split in selected]
    if all(value is None for value in timestamp_values):
        timestamps = None
    elif all(value is not None for value in timestamp_values):
        timestamps = ConcatenatedArray(timestamp_values)  # type: ignore[arg-type]
    else:
        raise ValueError("Cannot combine scene and timestamp split arrays")
    return SplitArrays(
        embeddings=ConcatenatedArray([split.embeddings for split in selected]),
        targets=ConcatenatedArray([split.targets for split in selected]),
        filenames=[filename for split in selected for filename in split.filenames],
        timestamps_ms=timestamps,
    )
