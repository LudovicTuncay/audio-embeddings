# ruff: noqa: E402
from pathlib import Path

import pytest
import torch

pytest.importorskip("sklearn", reason="install the hear dependency group")

from src.hear.audio import HearAudioPreprocessor
from src.hear.dummy import DummyEmbeddingModel
from src.hear.probe import ProbeConfig
from src.hear.probe import evaluate_task
from src.hear.registry import TASKS
from src.hear.registry import validate_task_metadata
from src.hear.task_embeddings import extract_task_embeddings


@pytest.mark.data
@pytest.mark.parametrize("task_id", ["gunshot_triangulation", "beijing_opera"])
def test_pinned_low_volume_task_with_dummy_encoder(
    tmp_path: Path, task_id: str
) -> None:
    task_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "HEAR"
        / "2021.3"
        / "tasks"
        / task_id
    )
    if not task_path.is_dir():
        pytest.skip(f"Download {task_id} from record 6332517 first")
    model = DummyEmbeddingModel(sample_rate=16_000, embedding_dim=8)
    extracted = extract_task_embeddings(
        task_path=task_path,
        cache_dir=tmp_path / "embeddings",
        model=model,
        preprocessor=HearAudioPreprocessor(16_000),
        extraction_preset="native_one_phase",
        artifact_fingerprint="dummy-smoke",
    )
    validate_task_metadata(TASKS[task_id], extracted.metadata)
    config = ProbeConfig(
        hidden_layers=1,
        hidden_dim=8,
        dropout=0.1,
        lr=0.01,
        patience=1,
        max_epochs=2,
        check_val_every_n_epoch=1,
        batch_size=32,
        initialization="xavier_uniform",
    )
    result = evaluate_task(
        metadata=extracted.metadata,
        label_to_idx=extracted.label_to_idx,
        splits=extracted.splits,
        device=torch.device("cpu"),
        probe_configs=[config],
        target_events_by_split=extracted.target_events_by_split,
    )
    assert "aggregated_scores" in result
    assert "test_top1_acc_mean" in result["aggregated_scores"]
