from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

HEAR_RECORD_ID = 6_332_517
HEAR_VERSION = "2021.3"
HEAR_EXPECTED_SAMPLE_RATE = 48_000
HEAR_RECORD_API_URL = f"https://zenodo.org/api/records/{HEAR_RECORD_ID}"
HEAR_RECORD_URL = f"https://zenodo.org/records/{HEAR_RECORD_ID}"
HEAR_LICENSE = (
    "LICENSE.txt",
    3_914,
    "9efb267e994f5ae7a7187221af197415",
)


@dataclass(frozen=True)
class ArchiveSpec:
    filename: str
    size: int
    md5: str
    component: str | None = None

    @property
    def content_url(self) -> str:
        return f"{HEAR_RECORD_API_URL}/files/{self.filename}/content"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    display_name: str
    domain: str
    primary_metric: str
    archives: tuple[ArchiveSpec, ...]
    embedding_type: str = "scene"
    prediction_type: str = "multiclass"
    split_mode: str = "trainvaltest"
    folds: int = 1
    metrics: tuple[str, ...] = ()
    components: tuple[str, ...] = ()

    @property
    def archive_size_bytes(self) -> int:
        return sum(archive.size for archive in self.archives)


def _archive(
    filename: str,
    size: int,
    md5: str,
    component: str | None = None,
) -> ArchiveSpec:
    return ArchiveSpec(
        filename=filename,
        size=size,
        md5=md5,
        component=component,
    )


_TASKS = (
    TaskSpec(
        "dcase2016_task2",
        "DCASE 2016 Task 2",
        "Environment",
        "event_onset_200ms_fms",
        (
            _archive(
                "hear2021-dcase2016_task2-hear2021-full-48000.tar.gz",
                518_004_149,
                "a6d4026b6526372a0e5b0c83743110bb",
            ),
        ),
    ),
    TaskSpec(
        "nsynth_pitch_5h",
        "NSynth Pitch 5h",
        "Music",
        "pitch_acc",
        (
            _archive(
                "hear2021-nsynth_pitch-v2.2.3-5h-48000.tar.gz",
                1_234_656_621,
                "ad3f7de0c52b5b42cd6edf26db74e738",
            ),
        ),
    ),
    TaskSpec(
        "nsynth_pitch_50h",
        "NSynth Pitch 50h",
        "Music",
        "pitch_acc",
        (
            _archive(
                "hear2021-nsynth_pitch-v2.2.3-50h-48000.tar.gz",
                12_061_654_046,
                "5946b7d547772f2ee542e34d357b7b66",
            ),
        ),
    ),
    TaskSpec(
        "speech_commands_5h",
        "Speech Commands 5h",
        "Speech",
        "top1_acc",
        (
            _archive(
                "hear2021-speech_commands-v0.0.2-5h-48000.tar.gz",
                1_430_299_345,
                "af44c67aa66a88a1841e2180486c235f",
            ),
        ),
    ),
    TaskSpec(
        "speech_commands_full",
        "Speech Commands Full",
        "Speech",
        "top1_acc",
        (
            _archive(
                "hear2021-speech_commands-v0.0.2-full-48000.tar.gz",
                6_281_937_805,
                "2a0225bef9bdc342300b19e5f69f657e",
            ),
        ),
    ),
    TaskSpec(
        "beehive_states",
        "Beehive States",
        "Environment",
        "aucroc",
        (
            _archive(
                "hear2021-beehive_states_fold0-v2-full-48000.tar.gz",
                20_806_900_496,
                "f9e045f9b2ddf5643edc1143304c80aa",
                "beehive_states_fold0",
            ),
            _archive(
                "hear2021-beehive_states_fold1-v2-full-48000.tar.gz",
                20_806_854_397,
                "8bced7ce8336bf23fd61c61f04aee109",
                "beehive_states_fold1",
            ),
        ),
    ),
    TaskSpec(
        "beijing_opera",
        "Beijing Opera Percussion",
        "Music",
        "top1_acc",
        (
            _archive(
                "hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz",
                36_433_633,
                "33421c23e26151fe93ef6b312f87c8ec",
            ),
        ),
    ),
    TaskSpec(
        "crema_d",
        "CREMA-D",
        "Speech",
        "top1_acc",
        (
            _archive(
                "hear2021-tfds_crema_d-1.0.0-full-48000.tar.gz",
                1_513_054_261,
                "8a80e180e44f01a5a43c962de92c1e12",
            ),
        ),
    ),
    TaskSpec(
        "esc50",
        "ESC-50",
        "Environment",
        "top1_acc",
        (
            _archive(
                "hear2021-esc50-v2.0.0-full-48000.tar.gz",
                713_949_522,
                "6e9b3b01d309af7e660b9a8661f41ab6",
            ),
        ),
    ),
    TaskSpec(
        "fsd50k",
        "FSD50K",
        "Environment",
        "mAP",
        (
            _archive(
                "hear2021-fsd50k-v1.0-full-48000.tar.gz",
                27_060_045_363,
                "fc41f8cd7f874b240936ad4876431b8f",
            ),
        ),
    ),
    TaskSpec(
        "gunshot_triangulation",
        "Gunshot Triangulation",
        "Environment",
        "top1_acc",
        (
            _archive(
                "hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz",
                8_065_368,
                "44da3ab63bd0eb24fcbb93fe70495c12",
            ),
        ),
    ),
    TaskSpec(
        "gtzan_genre",
        "GTZAN Genre",
        "Music",
        "top1_acc",
        (
            _archive(
                "hear2021-tfds_gtzan-1.0.0-full-48000.tar.gz",
                2_646_223_091,
                "9a5efe50d59a6d0dd6c71a38ccb4fea5",
            ),
        ),
    ),
    TaskSpec(
        "gtzan_music_speech",
        "GTZAN Music/Speech",
        "Music",
        "top1_acc",
        (
            _archive(
                "hear2021-tfds_gtzan_music_speech-1.0.0-full-48000.tar.gz",
                317_647_090,
                "afe46656bbedfcbb2591e7b8cc079cf9",
            ),
        ),
    ),
    TaskSpec(
        "libricount",
        "LibriCount",
        "Speech",
        "top1_acc",
        (
            _archive(
                "hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz",
                2_453_671_038,
                "d1fc5d4bba6036aacfb489b471ccb23f",
            ),
        ),
    ),
    TaskSpec(
        "maestro_5h",
        "MAESTRO 5h",
        "Music",
        "event_onset_50ms_fms",
        (
            _archive(
                "hear2021-maestro-v3.0.0-5h-48000.tar.gz",
                1_708_797_075,
                "e2245138705d64afe36ba3488e2f63dd",
            ),
        ),
    ),
    TaskSpec(
        "mridangam_stroke",
        "Mridangam Stroke",
        "Music",
        "top1_acc",
        (
            _archive(
                "hear2021-mridangam_stroke-v1.5-full-48000.tar.gz",
                179_106_975,
                "133a78bd4909c507e4c6400eabdb2545",
            ),
        ),
    ),
    TaskSpec(
        "mridangam_tonic",
        "Mridangam Tonic",
        "Music",
        "top1_acc",
        (
            _archive(
                "hear2021-mridangam_tonic-v1.5-full-48000.tar.gz",
                179_090_929,
                "c0076fab256a7822054f36891eabc25b",
            ),
        ),
    ),
    TaskSpec(
        "vocal_imitation",
        "Vocal Imitations",
        "Speech",
        "mAP",
        (
            _archive(
                "hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz",
                2_410_984_799,
                "7c78be4dc2e2375a63e05a3faa9bf0d5",
            ),
        ),
    ),
    TaskSpec(
        "vox_lingua_top10",
        "VoxLingua107 Top10",
        "Speech",
        "top1_acc",
        (
            _archive(
                "hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz",
                856_802_450,
                "7fdbe75cbae48f30374c9186a3b841cf",
            ),
        ),
    ),
)

_PROTOCOLS = {
    "dcase2016_task2": {
        "embedding_type": "event",
        "prediction_type": "multilabel",
        "split_mode": "trainvaltest",
        "folds": 1,
        "metrics": ("event_onset_200ms_fms", "segment_1s_er"),
    },
    "nsynth_pitch_5h": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "trainvaltest",
        "folds": 1,
        "metrics": ("pitch_acc", "chroma_acc"),
    },
    "nsynth_pitch_50h": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "trainvaltest",
        "folds": 1,
        "metrics": ("pitch_acc", "chroma_acc"),
    },
    "speech_commands_5h": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "trainvaltest",
        "folds": 1,
        "metrics": ("top1_acc",),
    },
    "speech_commands_full": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "trainvaltest",
        "folds": 1,
        "metrics": ("top1_acc",),
    },
    "beehive_states": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "component_trainvaltest",
        "folds": 2,
        "metrics": ("aucroc", "mAP", "d_prime", "top1_acc"),
        "components": ("beehive_states_fold0", "beehive_states_fold1"),
    },
    "beijing_opera": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 5,
        "metrics": ("top1_acc", "d_prime", "aucroc", "mAP"),
    },
    "crema_d": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 5,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "esc50": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "presplit_kfold",
        "folds": 5,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "fsd50k": {
        "embedding_type": "scene",
        "prediction_type": "multilabel",
        "split_mode": "trainvaltest",
        "folds": 1,
        "metrics": ("mAP", "d_prime", "aucroc", "top1_acc"),
    },
    "gunshot_triangulation": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 7,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "gtzan_genre": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 10,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "gtzan_music_speech": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 10,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "libricount": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 5,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "maestro_5h": {
        "embedding_type": "event",
        "prediction_type": "multilabel",
        "split_mode": "new_split_kfold",
        "folds": 5,
        "metrics": (
            "event_onset_50ms_fms",
            "event_onset_offset_50ms_20perc_fms",
        ),
    },
    "mridangam_stroke": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 5,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "mridangam_tonic": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 5,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
    "vocal_imitation": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 3,
        "metrics": ("mAP", "d_prime", "aucroc", "top1_acc"),
    },
    "vox_lingua_top10": {
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "split_mode": "new_split_kfold",
        "folds": 5,
        "metrics": ("top1_acc", "mAP", "d_prime", "aucroc"),
    },
}

_TASKS = tuple(replace(task, **_PROTOCOLS[task.task_id]) for task in _TASKS)
for _task_spec in _TASKS:
    if not _task_spec.metrics or _task_spec.metrics[0] != _task_spec.primary_metric:
        raise RuntimeError(
            f"Invalid HEAR primary metric registry for {_task_spec.task_id}"
        )

TASKS = {task.task_id: task for task in _TASKS}
ARCHIVE_ALLOWLIST = {
    archive.filename: archive for task in _TASKS for archive in task.archives
}


def task_ids() -> tuple[str, ...]:
    return tuple(TASKS)


def get_task(task_id: str) -> TaskSpec:
    try:
        return TASKS[task_id]
    except KeyError as error:
        choices = ", ".join(task_ids())
        raise ValueError(
            f"Unknown HEAR task {task_id!r}. Expected one of: {choices}"
        ) from error


def validate_task_metadata(
    task: TaskSpec,
    metadata: Mapping[str, Any],
    *,
    component: bool = False,
) -> None:
    expected_split_mode = "trainvaltest" if component else task.split_mode
    expected = {
        "embedding_type": task.embedding_type,
        "prediction_type": task.prediction_type,
        "split_mode": expected_split_mode,
    }
    for field, expected_value in expected.items():
        if metadata.get(field) != expected_value:
            raise ValueError(
                f"Pinned HEAR metadata mismatch for {task.task_id}: "
                f"{field}={metadata.get(field)!r}, expected {expected_value!r}"
            )
    evaluation = tuple(metadata.get("evaluation", ()))
    if not evaluation or evaluation[0] != task.primary_metric:
        raise ValueError(f"Primary metric mismatch for pinned task {task.task_id}")
    if set(evaluation) != set(task.metrics):
        raise ValueError(f"Metric registry mismatch for pinned task {task.task_id}")
    if not component and task.folds > 1:
        splits = metadata.get("splits", ())
        if len(splits) != task.folds:
            raise ValueError(
                f"Fold-count mismatch for {task.task_id}: {len(splits)} != {task.folds}"
            )


def default_hear_root(data_dir: Path) -> Path:
    return Path(data_dir) / "HEAR" / HEAR_VERSION
