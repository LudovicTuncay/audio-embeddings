"""Exercise the public dynamic-code API, real encoder numerics and fine-tuning."""

import json
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save, save_file
from transformers import AutoFeatureExtractor, AutoModel

from src.hear.adapters import build_encoder_adapter
from src.huggingface.configuration_audio import AudioEmbeddingConfig
from src.huggingface.export import config_from_training
from src.huggingface.export import export_huggingface_checkpoint
from src.huggingface.export import export_huggingface_model
from src.huggingface.feature_extraction_audio import AudioEmbeddingFeatureExtractor
from src.huggingface.mock import create_mock_model
from src.huggingface.wandb import export_wandb_huggingface_model


@pytest.fixture(scope="module", autouse=True)
def isolated_dynamic_cache(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            "transformers.dynamic_module_utils.HF_MODULES_CACHE",
            str(tmp_path_factory.mktemp("hf_modules")),
        )
        yield


@pytest.fixture(autouse=True)
def small_thread_pool():
    # Tiny models run much faster without a large CPU thread pool.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "variant",
    [
        "best-rq",
        "best-rq-2",
        "best-rq-2.1",
        "best-rq-2.2",
        "best-rq-2.3",
        "audio-jepa",
        "rqa-jepa",
        "best-rq-3",
    ],
)
@pytest.mark.parametrize("preset", [None, "overlap50_one_phase", "overlap50_two_phase"])
def test_public_export_matches_native_and_hear(variant, tmp_path, preset):
    config, native = create_mock_model(variant)
    output = export_huggingface_model(
        training_config=config,
        state_dict=native.state_dict(),
        output_dir=tmp_path / variant,
        **({"extraction_preset": preset} if preset is not None else {}),
        mock=True,
    )
    processor = AutoFeatureExtractor.from_pretrained(output, trust_remote_code=True)
    model, info = AutoModel.from_pretrained(
        output, trust_remote_code=True, output_loading_info=True
    )
    expected_preset = preset or "native_one_phase"
    assert model.config.extraction_preset == expected_preset
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert model.config.encoder_kwargs["embed_dim"] == model.config.hidden_size == 32
    assert all(p.requires_grad for p in model.parameters())
    assert not any(
        "predictor" in name or "quantizer" in name for name in model.state_dict()
    )
    audio = torch.randn(128 if variant == "best-rq-3" else 256)
    inputs = processor(audio, sampling_rate=16000)
    with torch.inference_mode():
        actual = model(**inputs)
        native_tokens = native(audio[None, None])
    frequency = (
        1
        if variant == "best-rq-3"
        else (
            config.model.net.patch_embed.img_size[0]
            // config.model.net.patch_embed.patch_size[0]
        )
    )
    expected = native_tokens.reshape(frequency, -1, 32).mean(dim=0)
    if expected_preset != "overlap50_two_phase":
        torch.testing.assert_close(actual.last_hidden_state[0], expected)
        torch.testing.assert_close(actual.pooler_output[0], expected.mean(dim=0))

    # Long, unequal clips exercise context windows and removal of padded audio
    # before STFT/normalization, rather than masking after contamination.
    adapter = build_encoder_adapter(
        OmegaConf.to_container(config, resolve=True), native.state_dict()
    )
    clips = [torch.randn(512), torch.randn(703)]
    with torch.inference_mode():
        batch = model(**processor(clips, sampling_rate=16000))
        for index, clip in enumerate(clips):
            reference = adapter.extract(clip, preset_name=expected_preset)
            length = reference.timestamp_embeddings.shape[0]
            torch.testing.assert_close(
                batch.last_hidden_state[index, :length], reference.timestamp_embeddings
            )
            torch.testing.assert_close(
                batch.pooler_output[index], reference.scene_embedding
            )
            assert batch.attention_mask[index].sum() == length
            assert torch.all(batch.timestamps_ms[index, length:] == -1)
    manifest = json.loads((output / "export_manifest.json").read_text())
    assert manifest["mock"] is True
    assert manifest["validation"]["max_absolute_error"] < 1e-5
    assert (output / "CODE_LICENSE").is_file()


def test_finetuning_after_inference_and_portable_resave(tmp_path):
    config, native = create_mock_model("best-rq-2.2")
    output = export_huggingface_model(
        training_config=config,
        state_dict=native.state_dict(),
        output_dir=tmp_path / "original",
    )
    processor = AutoFeatureExtractor.from_pretrained(output, trust_remote_code=True)
    model = AutoModel.from_pretrained(output, trust_remote_code=True)
    inputs = processor([torch.randn(512), torch.randn(707)], sampling_rate=16000)
    with torch.inference_mode():
        model(**inputs)
    model.train()
    head = torch.nn.Linear(32, 3)
    optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=0.001)
    parameter = model.adapter.encoder.blocks[0].attn.qkv.weight
    before = parameter.detach().clone()
    for _ in range(2):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            head(model(**inputs).pooler_output), torch.tensor([0, 2])
        )
        loss.backward()
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
        optimizer.step()
    assert not torch.equal(before, parameter)
    saved = tmp_path / "fine-tuned"
    model.save_pretrained(saved)
    processor.save_pretrained(saved)
    model.eval()
    with torch.inference_mode():
        expected = model(**inputs).pooler_output
    torch.save(
        {"inputs": dict(inputs), "expected": expected}, tmp_path / "comparison.pt"
    )
    # No repository on sys.path, no source export, no previous HF cache.
    script = """
import sys
import torch
from transformers import AutoFeatureExtractor, AutoModel
path, comparison = sys.argv[1:]
processor = AutoFeatureExtractor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True)
data = torch.load(comparison, weights_only=True)
with torch.inference_mode():
    actual = model(**data["inputs"]).pooler_output
torch.testing.assert_close(actual, data["expected"])
assert not any(name == "src" or name.startswith("src.") for name in sys.modules)
assert "lightning" not in sys.modules
"""
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "clean-cache"),
        "HF_HUB_OFFLINE": "1",
    }
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(saved),
            str(tmp_path / "comparison.pt"),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("suffix", [".safetensors", ".ckpt"])
def test_checkpoint_conversion_strict_loading_and_config_sanitization(tmp_path, suffix):
    config, native = create_mock_model("best-rq-2.1")
    config.logger = {
        "token": "never-export-this",
        "directory": "/private/training/path",
        "unused": "${oc.env:UNSET_HF_EXPORT_TEST_VARIABLE}",
    }
    checkpoint = tmp_path / f"weights{suffix}"
    state = {
        key.replace("encoder.", "encoder._orig_mod.", 1): value.detach().clone()
        for key, value in native.state_dict().items()
    }
    if suffix == ".safetensors":
        save_file(state, checkpoint)
    else:
        torch.save({"state_dict": state, "global_step": 42}, checkpoint)
    output = export_huggingface_checkpoint(
        checkpoint_path=checkpoint,
        training_config=config,
        output_dir=tmp_path / "release",
    )
    for file in output.glob("*.json"):
        text = file.read_text()
        assert "never-export-this" not in text
        assert "/private/training/path" not in text
    with pytest.raises(FileExistsError):
        export_huggingface_checkpoint(
            checkpoint_path=checkpoint, training_config=config, output_dir=output
        )
    broken = dict(native.state_dict())
    del broken["encoder.norm.weight"]
    with pytest.raises(ValueError, match="missing inference weights"):
        export_huggingface_model(
            training_config=config, state_dict=broken, output_dir=tmp_path / "broken"
        )
    assert not (tmp_path / "broken").exists()


def test_feature_extractor_validates_and_pads_audio():
    processor = AudioEmbeddingFeatureExtractor(sampling_rate=16000)
    batch = processor([[1.0, 2.0], [3.0]], sampling_rate=16000)
    assert batch.input_values.tolist() == [[1, 2], [3, 0]]
    assert batch.attention_mask.tolist() == [[1, 1], [1, 0]]
    for bad in ([], torch.empty(0), [float("nan")], torch.zeros(1, 2, 3)):
        with pytest.raises(ValueError):
            processor(bad, sampling_rate=16000)
    with pytest.raises(ValueError, match="Resample"):
        processor([1.0], sampling_rate=8000)
    with pytest.raises(ValueError, match="sampling_rate"):
        processor([1.0])
    truncated = processor(
        [1.0, 2.0, 3.0], sampling_rate=16000, truncation=True, max_length=2
    )
    assert truncated.input_values.shape == (1, 2)


def test_config_rejects_executable_conv_specs_and_sample_rate_mismatch():
    with pytest.raises(ValueError, match="JSON list"):
        AudioEmbeddingConfig(
            feature_encoder_kwargs={"conv_layers_spec": "[(32, 4, 2)]"}
        )
    config, _ = create_mock_model("best-rq-2")
    config.data.target_sample_rate = 8000
    with pytest.raises(ValueError, match="sampling-rate mismatch"):
        config_from_training(config)


def test_legacy_waveform_config_is_exported_as_data():
    config, _ = create_mock_model("best-rq-3")
    config.model.net.feature_encoder.conv_layers_spec = (
        "[(16, 8, 4)] + [(32, 4, 2)] * 1"
    )
    exported = config_from_training(config)
    assert exported.feature_encoder_kwargs["conv_layers_spec"] == [
        [16, 8, 4],
        [32, 4, 2],
    ]
    config.model.net.feature_encoder.conv_layers_spec = "__import__('os').getcwd()"
    with pytest.raises(ValueError, match="only integer lists"):
        config_from_training(config)


def test_model_rejects_invalid_audio_masks(tmp_path):
    config, native = create_mock_model("best-rq-2.1")
    output = export_huggingface_model(
        training_config=config,
        state_dict=native.state_dict(),
        output_dir=tmp_path / "model",
    )
    model = AutoModel.from_pretrained(output, trust_remote_code=True)
    audio = torch.randn(2, 512)
    with pytest.raises(ValueError, match="same shape"):
        model(audio, attention_mask=torch.ones(2, 32))
    with pytest.raises(ValueError, match="zeros and ones"):
        model(audio, attention_mask=torch.full_like(audio, 2))
    mask = torch.ones_like(audio)
    mask[:, 0] = 0
    with pytest.raises(ValueError, match="right-padded"):
        model(audio, attention_mask=mask)
    with pytest.raises(ValueError, match="at least"):
        model(audio[:, :16])
    with pytest.raises(ValueError, match="finite"):
        model(torch.full_like(audio, float("nan")))


def _fake_wandb_run(*, step=200000, checkpoint_name="checkpoints/last.safetensors"):
    config, native = create_mock_model("best-rq-2.2")
    config.trainer = {"max_steps": 200000}
    config.logger = {"secret": "not-for-public-config"}
    state = {key: value.detach().clone() for key, value in native.state_dict().items()}
    if checkpoint_name.endswith(".ckpt"):
        buffer = io.BytesIO()
        torch.save({"state_dict": state, "global_step": step}, buffer)
        weights = buffer.getvalue()
    else:
        weights = save(
            state, metadata={} if step is None else {"global_step": str(step)}
        )
    contents = {
        ".hydra/config.yaml": OmegaConf.to_yaml(config).encode(),
        checkpoint_name: weights,
        "media/example.wav": b"do not download",
    }
    calls = {"run": [], "download": []}

    class File:
        def __init__(self, name):
            self.name = name
            self.size = len(contents[name])

        def download(self, *, root, **kwargs):
            calls["download"].append(self.name)
            path = Path(root) / self.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents[self.name])
            return path.open("rb")

    class Run:
        name = "BEST-RQ-2.2-base-200k"

        def files(self, *, names):
            return [File(name) for name in names if name in contents]

    class Api:
        def run(self, path):
            calls["run"].append(path)
            return Run()

    return Api(), calls


@pytest.mark.parametrize(
    "checkpoint_name",
    [
        "checkpoints/last.safetensors",
        "checkpoints/last.ckpt",
        "checkpoints/best.safetensors",
    ],
)
def test_wandb_run_exports_without_optional_overrides(tmp_path, checkpoint_name):
    api, calls = _fake_wandb_run(checkpoint_name=checkpoint_name)
    output = tmp_path / "BEST-RQ-2.2-base"
    events = []
    requested_checkpoint = (
        "checkpoints/last.safetensors"
        if checkpoint_name.endswith(".ckpt")
        else checkpoint_name
    )
    export_wandb_huggingface_model(
        "tuncay-ludovic/audio embeddings/sdmhgemo",
        output_dir=output,
        api=api,
        expected_step=200000,
        checkpoint_name=requested_checkpoint,
        progress_callback=events.append,
    )
    assert calls["run"] == ["tuncay-ludovic/audio embeddings/sdmhgemo"]
    assert calls["download"] == [".hydra/config.yaml", checkpoint_name]
    assert events[-1].stage == "complete"
    manifest = json.loads((output / "export_manifest.json").read_text())
    assert manifest["source"]["wandb_run"] == {
        "path": "tuncay-ludovic/audio embeddings/sdmhgemo",
        "name": "BEST-RQ-2.2-base-200k",
        "checkpoint_name": checkpoint_name,
    }
    assert manifest["source"]["global_step"] == 200000
    assert manifest["source"]["configured_max_steps"] == 200000
    assert manifest["source"]["training_config_sha256"]
    assert not manifest["mock"]
    assert not list(tmp_path.glob(".wandb-hf-run-*"))
    assert "not-for-public-config" not in (output / "config.json").read_text()
    with pytest.raises(FileExistsError):
        export_wandb_huggingface_model("team/project/run", output_dir=output, api=api)
    assert len(calls["run"]) == 1


@pytest.mark.parametrize("step", [199999, None])
@pytest.mark.parametrize(
    "checkpoint_name",
    ["checkpoints/last.safetensors", "checkpoints/step=200000.safetensors"],
)
def test_wandb_expected_step_uses_checkpoint_not_training_budget(
    tmp_path, step, checkpoint_name
):
    api, _ = _fake_wandb_run(step=step, checkpoint_name=checkpoint_name)
    with pytest.raises(ValueError, match="Expected checkpoint global_step=200000"):
        export_wandb_huggingface_model(
            "team/project/run",
            output_dir=tmp_path / "export",
            api=api,
            expected_step=200000,
            checkpoint_name=checkpoint_name,
        )
    assert not (tmp_path / "export").exists()
    assert not list(tmp_path.glob(".wandb-hf-run-*"))


def test_wandb_cli_routes_run_and_rejects_conflicting_inputs(tmp_path, monkeypatch):
    import scripts.export_huggingface as cli

    captured = {}

    def fake_export(run_reference, **kwargs):
        captured.update(run_reference=run_reference, **kwargs)
        return kwargs["output_dir"]

    monkeypatch.setattr(cli, "export_wandb_huggingface_model", fake_export)
    output = tmp_path / "export"
    args = [
        "--wandb-run",
        "tuncay-ludovic/audio embeddings/sdmhgemo",
        "--output-dir",
        str(output),
    ]
    assert (
        cli.main(
            [*args, "--expected-step", "200000", "--model-name", "BEST-RQ-2.2-base"]
        )
        == output
    )
    assert captured["run_reference"] == "tuncay-ludovic/audio embeddings/sdmhgemo"
    assert captured["expected_step"] == 200000
    assert captured["model_name"] == "BEST-RQ-2.2-base"
    assert callable(captured["progress_callback"])
    for invalid in (
        [*args, "--config", "config.yaml"],
        [*args, "--mock", "best-rq-2.2"],
        [*args, "--expected-step", "-1"],
    ):
        with pytest.raises(SystemExit):
            cli.main(invalid)
