"""Build self-contained Hugging Face artifacts from existing training weights."""

from __future__ import annotations

import ast
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from transformers import AutoFeatureExtractor, AutoModel

from src.hear.adapters import _load_inference_weights
from src.hear.adapters import WAVEFORM_TARGETS
from src.hear.artifacts import _checkpoint_state, sha256_file
from src.huggingface.configuration_audio import AudioEmbeddingConfig
from src.huggingface.feature_extraction_audio import AudioEmbeddingFeatureExtractor
from src.huggingface.modeling_audio import AudioEmbeddingModel

log = logging.getLogger(__name__)

# Explicit deployment allowlist. Keep the research implementation as the single
# source of truth; flatten only its inference dependencies into relative imports.
RUNTIME_MODULES = {
    "src.huggingface.configuration_audio": "configuration_audio",
    "src.huggingface.feature_extraction_audio": "feature_extraction_audio",
    "src.huggingface.modeling_audio": "modeling_audio",
    "src.hear.adapters": "adapters",
    "src.hear.extraction": "extraction",
    **{
        f"src.models.components.{name}": name
        for name in (
            "patch_embed",
            "spectrogram",
            "vit",
            "rope",
            "transformer",
            "normalization",
            "waveform_feature_encoder",
        )
    },
}


def _conv_layers(value: Any) -> list[list[int]]:
    """Expand trusted legacy list expressions without evaluating Python code."""

    def evaluate(node: ast.AST) -> Any:
        if isinstance(node, (ast.List, ast.Tuple)):
            return [evaluate(item) for item in node.elts]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if (
                isinstance(node.op, ast.Add)
                and isinstance(left, list)
                and isinstance(right, list)
            ):
                return left + right
            if (
                isinstance(node.op, ast.Mult)
                and isinstance(left, list)
                and type(right) is int
                and 0 < right <= 100
            ):
                return left * right
        raise ValueError(
            "conv_layers_spec supports only integer lists, concatenation and repetition"
        )

    layers = (
        evaluate(ast.parse(value, mode="eval").body)
        if isinstance(value, str)
        else value
    )
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("conv_layers_spec must contain convolution layers")
    result = []
    for layer in layers:
        if (
            not isinstance(layer, (list, tuple))
            or len(layer) != 3
            or any(type(x) is not int or x <= 0 for x in layer)
        ):
            raise ValueError(
                "Each convolution layer must contain three positive integers"
            )
        result.append(list(layer))
    return result


def config_from_training(
    training_config: Mapping[str, Any],
    *,
    extraction_preset: str = "native_one_phase",
) -> AudioEmbeddingConfig:
    """Select architecture data only; never publish training paths or credentials."""
    if OmegaConf.is_config(training_config):
        # Resolve selected subtrees only: unrelated logger/data environment
        # interpolation must not be required to export an existing model.
        model = training_config.model
    else:
        model = training_config["model"]

    def plain(value: Any) -> Any:
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        return json.loads(json.dumps(value))

    target = str(model["_target_"])
    net = model["net"]
    encoder = plain(net["encoder"])
    rate = int(training_config["data"]["target_sample_rate"])
    kwargs: dict[str, Any] = {}
    if target in WAVEFORM_TARGETS:
        frontend = plain(net["feature_encoder"])
        frontend["conv_layers_spec"] = _conv_layers(
            frontend.get(
                "conv_layers_spec", "[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)]"
            )
        )
        if int(net["sampling"]["sample_rate"]) != rate:
            raise ValueError("Model/data sampling-rate mismatch")
        kwargs["feature_encoder_kwargs"] = frontend
    else:
        kwargs["spectrogram_kwargs"] = plain(net["spectrogram"])
        kwargs["patch_embed_kwargs"] = plain(net["patch_embed"])
        if int(kwargs["spectrogram_kwargs"]["sample_rate"]) != rate:
            raise ValueError("Model/data sampling-rate mismatch")
    return AudioEmbeddingConfig(
        model_target=target,
        encoder_kwargs=encoder,
        sampling_rate=rate,
        spectrogram_adjustment_mode=str(
            model.get("spectrogram_adjustment_mode", "pad")
        ),
        extraction_preset=extraction_preset,
        **kwargs,
    )


def _bundle_runtime(output_dir: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    license_text = (root / "LICENSE").read_text()
    (output_dir / "CODE_LICENSE").write_text(license_text)
    license_header = (
        "\n".join(f"# {line}" for line in license_text.splitlines()) + "\n\n"
    )
    for module, name in RUNTIME_MODULES.items():
        source = (root / (module.replace(".", "/") + ".py")).read_text()
        for original, replacement in RUNTIME_MODULES.items():
            source = re.sub(
                rf"(?m)^from {re.escape(original)} import ",
                f"from .{replacement} import ",
                source,
            )
        if name in {"configuration_audio", "modeling_audio"}:
            # Transformers' local-directory loader copies direct dependencies
            # before hashing transitive ones. Declare the complete runtime here
            # so the same bundle works from a local folder and from the Hub.
            dependencies = "\n".join(
                f"from .{dependency} import __name__ as _bundled_{dependency}  # noqa: F401"
                for dependency in RUNTIME_MODULES.values()
                if dependency
                not in {
                    "configuration_audio",
                    "modeling_audio",
                    "feature_extraction_audio",
                }
            )
            source += "\n" + dependencies + "\n"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("src.")
            ):
                raise ValueError(
                    f"Unbundled runtime dependency in {module}: {node.module}"
                )
            if isinstance(node, ast.Import) and any(
                item.name.startswith("src") for item in node.names
            ):
                raise ValueError(f"Unbundled runtime import in {module}")
        # Preserve the code's license even when save_pretrained later copies only
        # Python files from Transformers' dynamic-module cache.
        (output_dir / f"{name}.py").write_text(license_header + source)


def _model_card(model_name: str, *, mock: bool) -> str:
    status = (
        "**Randomly initialized smoke-test model. Not trained; embeddings are not useful.**"
        if mock
        else "Encoder export for audio embeddings and downstream fine-tuning."
    )
    return f"""---
library_name: transformers
tags:
  - audio
  - feature-extraction
  - custom_code
---
# {model_name}

{status}

Install `torch>=2.9.1`, a matching `torchaudio`, `timm>=0.9`, `einops>=0.7`,
and `transformers>=4.57,<6`. No audio-embeddings package is required.

```python
import torch
from transformers import AutoFeatureExtractor, AutoModel

model_name = "path/to/export-or-hub-repo"
processor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True).eval()
audio = torch.zeros(processor.sampling_rate)  # Replace with real mono audio.
inputs = processor(audio, sampling_rate=processor.sampling_rate, return_tensors="pt")
with torch.inference_mode():
    outputs = model(**inputs)
clip_embeddings = outputs.pooler_output
frame_embeddings = outputs.last_hidden_state
output_dim = model.config.encoder_kwargs["embed_dim"]
```

Resample to `processor.sampling_rate` and downmix stereo before preprocessing.
The extractor performs padding only; spectrogram/convolution features are computed
inside the model. Pass the returned sample attention mask for variable durations.
Outputs include a frame attention mask and timestamps in milliseconds (-1 for padding).
`pooler_output` uses the saved HEAR extraction preset, including phase-balanced pooling.
Frame features average frequency patches; they are not the raw frequency-time ViT grid.

For fine-tuning call `model.train()`, attach a task head and optimize its parameters
alongside the model. Save with `model.save_pretrained(path)` and
`processor.save_pretrained(path)`. This encoder export excludes pretraining predictors,
quantizers, teachers and optimizer state. Continue self-supervised research training
with the original Lightning code and checkpoints.

`revision` is optional; pin both loaders to the same full commit hash for reproducibility.
Custom Python code is included in this repository and requires `trust_remote_code=True`.
The weights use safetensors. See `export_manifest.json` for source and validation details.
The bundled implementation retains its MIT code license (see `CODE_LICENSE`).
Before a real public release, supply the license, training data, evaluation results
and limitations appropriate to that checkpoint.
"""


def export_huggingface_model(
    *,
    training_config: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor],
    output_dir: Path,
    model_name: str = "Audio embeddings",
    extraction_preset: str = "native_one_phase",
    mock: bool = False,
    source: dict[str, Any] | None = None,
) -> Path:
    """Export and validate atomically, refusing to overwrite existing artifacts."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    config = config_from_training(training_config, extraction_preset=extraction_preset)
    model = AudioEmbeddingModel(config).eval()
    normalized = {}
    for key, value in state_dict.items():
        clean_key = key.replace("_orig_mod.", "")
        if clean_key in normalized:
            raise ValueError(
                f"Duplicate checkpoint key after compile normalization: {clean_key}"
            )
        normalized[clean_key] = value
    _load_inference_weights(model.adapter, normalized)
    if getattr(model.adapter, "whitening", None):
        config.has_whitening = True
    processor = AudioEmbeddingFeatureExtractor(sampling_rate=config.sampling_rate)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="hf_export_", dir=output_dir.parent))
    try:
        model.save_pretrained(temporary)
        processor.save_pretrained(temporary)
        _bundle_runtime(temporary)
        (temporary / "README.md").write_text(_model_card(model_name, mock=mock))
        (temporary / "requirements.txt").write_text(
            "torch>=2.9.1\ntorchaudio>=2.9.1\ntimm>=0.9\neinops>=0.7\ntransformers>=4.57,<6\n"
        )
        # Validate the actual public API, including code/config auto mappings.
        loaded_processor = AutoFeatureExtractor.from_pretrained(
            temporary, trust_remote_code=True
        )
        loaded = AutoModel.from_pretrained(temporary, trust_remote_code=True).eval()
        samples = max(
            config.sampling_rate // 10, config.spectrogram_kwargs.get("n_fft", 0) + 1
        )
        generator = torch.Generator().manual_seed(17)
        waveforms = [
            torch.randn(samples, generator=generator),
            torch.randn(samples + 37, generator=generator),
        ]
        inputs = loaded_processor(waveforms, sampling_rate=config.sampling_rate)
        with torch.inference_mode():
            expected = model(**inputs)
            actual = loaded(**inputs)
        max_error = 0.0
        for key in (
            "last_hidden_state",
            "pooler_output",
            "timestamps_ms",
            "attention_mask",
        ):
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)
            if actual[key].is_floating_point():
                if not torch.isfinite(actual[key]).all():
                    raise ValueError(f"Non-finite exported output: {key}")
                max_error = max(
                    max_error, (actual[key] - expected[key]).abs().max().item()
                )
        manifest = {
            "schema_version": 1,
            "model_name": model_name,
            "mock": mock,
            "model_target": config.model_target,
            "source": source or {},
            "runtime_versions": {
                package: version(package)
                for package in ("torch", "torchaudio", "transformers", "timm", "einops")
            },
            "validation": {"max_absolute_error": max_error, "batch_size": 2},
            "files": {
                p.name: sha256_file(p)
                for p in sorted(temporary.iterdir())
                if p.is_file()
            },
        }
        (temporary / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        temporary.rename(output_dir)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    log.info("Validated Hugging Face export: %s", output_dir)
    return output_dir


def export_huggingface_checkpoint(
    *,
    checkpoint_path: Path,
    training_config: Mapping[str, Any],
    output_dir: Path,
    model_name: str = "Audio embeddings",
    extraction_preset: str = "native_one_phase",
    expected_step: int | None = None,
    source: dict[str, Any] | None = None,
) -> Path:
    """Read safetensors or a trusted, locally produced Lightning checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    state, step, _ = _checkpoint_state(checkpoint_path, infer_step_from_filename=False)
    if expected_step is not None and step != expected_step:
        raise ValueError(
            f"Expected checkpoint global_step={expected_step}, found {step!r}. "
            "The training step must be verified from the checkpoint, not the run name "
            "or trainer.max_steps. Select the correct checkpoint or omit --expected-step "
            "to export without this check."
        )
    return export_huggingface_model(
        training_config=training_config,
        state_dict=state,
        output_dir=output_dir,
        model_name=model_name,
        extraction_preset=extraction_preset,
        source={
            **(source or {}),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "global_step": step,
        },
    )
