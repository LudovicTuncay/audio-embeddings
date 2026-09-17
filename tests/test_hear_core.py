from pathlib import Path

import pytest
import torch

from src.hear.audio import HearAudioPreprocessor
from src.hear.download import validate_record_metadata
from src.hear.download import _content_range_start
from src.hear.metrics import aggregate_primary_scores
from src.hear.metrics import normalize_metric
from src.hear.results import build_result_identity
from src.hear.registry import (
    HEAR_EXPECTED_SAMPLE_RATE,
    HEAR_RECORD_ID,
    HEAR_VERSION,
    default_hear_root,
    get_task,
    task_ids,
)


def test_hear_registry_is_pinned_to_zenodo_2021_3(tmp_path: Path) -> None:
    root = default_hear_root(tmp_path)

    assert HEAR_RECORD_ID == 6332517
    assert HEAR_VERSION == "2021.3"
    assert HEAR_EXPECTED_SAMPLE_RATE == 48_000
    assert root == tmp_path / "HEAR" / "2021.3"
    assert len(task_ids()) == 19
    assert get_task("gunshot_triangulation").archives[0].md5 == (
        "44da3ab63bd0eb24fcbb93fe70495c12"
    )
    assert get_task("maestro_5h").embedding_type == "event"
    assert get_task("gtzan_genre").folds == 10
    assert get_task("fsd50k").metrics[0] == "mAP"
    assert get_task("gunshot_triangulation").archive_size_bytes == 8_065_368
    assert get_task("beehive_states").components == (
        "beehive_states_fold0",
        "beehive_states_fold1",
    )


def test_hear_audio_is_downmixed_and_resampled_before_model_input() -> None:
    stereo = torch.stack(
        [torch.ones(48_000), torch.zeros(48_000)],
        dim=0,
    )
    preprocessor = HearAudioPreprocessor(target_sample_rate=16_000)

    prepared = preprocessor(stereo, source_sample_rate=48_000)

    assert prepared.waveform.shape == (1, 16_000)
    assert prepared.source_sample_rate == 48_000
    assert prepared.model_sample_rate == 16_000
    assert prepared.resampled is True
    assert prepared.channel_policy == "mono_mean"
    assert torch.allclose(prepared.waveform.mean(), torch.tensor(0.5), atol=1e-3)

    with pytest.raises(ValueError, match="expected 48000 Hz"):
        preprocessor(stereo, source_sample_rate=44_100)


@pytest.mark.parametrize("source_length", [48_001, 48_002])
def test_resampling_uses_deterministic_duration_rounding(source_length: int) -> None:
    prepared = HearAudioPreprocessor(16_000)(
        torch.zeros(1, source_length), source_sample_rate=48_000
    )
    assert prepared.waveform.shape[-1] == round(source_length / 3)


def test_same_rate_path_is_exact_and_channels_can_be_preserved() -> None:
    waveform = torch.randn(2, 101)
    prepared = HearAudioPreprocessor(
        48_000,
        channel_policy="preserve",
    )(waveform, source_sample_rate=48_000)
    assert prepared.resampled is False
    assert prepared.waveform.data_ptr() == waveform.data_ptr()
    assert torch.equal(prepared.waveform, waveform)


def test_zenodo_metadata_validation_fails_closed() -> None:
    archive = get_task("gunshot_triangulation").archives[0]
    valid_record = {
        "id": 6_332_517,
        "metadata": {"version": "2021.3"},
        "files": [
            {
                "key": archive.filename,
                "size": archive.size,
                "checksum": f"md5:{archive.md5}",
                "links": {"self": archive.content_url},
            }
        ],
    }

    validated = validate_record_metadata(
        valid_record,
        required_archives=(archive,),
    )
    assert validated[archive.filename] == archive.content_url

    wrong_record = {**valid_record, "id": 5_885_750}
    with pytest.raises(ValueError, match="record id"):
        validate_record_metadata(wrong_record, required_archives=(archive,))

    wrong_version = {**valid_record, "metadata": {"version": "2021.2"}}
    with pytest.raises(ValueError, match="version"):
        validate_record_metadata(wrong_version, required_archives=(archive,))

    unexpected_file = {
        **valid_record,
        "files": [
            *valid_record["files"],
            {
                "key": "untrusted-task.tar.gz",
                "size": 1,
                "checksum": "md5:00000000000000000000000000000000",
                "links": {
                    "self": (
                        "https://zenodo.org/api/records/6332517/files/"
                        "untrusted-task.tar.gz/content"
                    )
                },
            },
        ],
    }
    with pytest.raises(ValueError, match="non-allowlisted"):
        validate_record_metadata(unexpected_file, required_archives=(archive,))


def test_resume_range_requires_the_exact_partial_offset() -> None:
    assert _content_range_start("bytes 8388608-36433632/36433633") == 8388608
    assert _content_range_start("bytes 0-36433632/36433633") == 0
    assert _content_range_start(None) is None


def test_metric_normalization_and_macro_aggregates() -> None:
    assert normalize_metric("top1_acc", 0.8) == pytest.approx(0.8)
    assert normalize_metric("segment_1s_er", 1.18) == 0.0
    assert normalize_metric("d_prime", 1.62) == pytest.approx(0.8740, abs=1e-4)
    with pytest.raises(ValueError, match="Unknown HEAR metric"):
        normalize_metric("mystery", 0.5)

    aggregates = aggregate_primary_scores(
        {
            "speech_commands_5h": (0.8, 0.8),
            "crema_d": (0.6, 0.6),
            "esc50": (0.5, 0.5),
            "beijing_opera": (0.9, 0.9),
        }
    )
    assert aggregates["Speech"].normalized == pytest.approx(0.7)
    assert aggregates["Global"].normalized == pytest.approx(0.7)
    assert aggregates["Mean of means"].normalized == pytest.approx(0.7)
    assert aggregates["Speech"].coverage == "2/6"


def test_result_identity_starts_with_training_wandb_name() -> None:
    identity = build_result_identity(
        experiment_name="BEST-RQ-2.1 AudioSet / mask 80%",
        checkpoint_step=200_000,
        checkpoint_sha256="a1b2c3d4ff00",
        extraction_preset="overlap50_two_phase",
    )

    assert identity == (
        "best-rq-2.1-audioset-mask-80__step-200000-a1b2c3d4__overlap50_two_phase"
    )
