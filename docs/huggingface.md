# Hugging Face models

Export this repository's audio encoders as standalone Transformers models. Users
need Transformers and the listed runtime dependencies, but do not install this
repository. Both local folders and Hub model IDs use the same API.

## Published models

The six [BEST-RQ-2.3 checkpoints](../README.md#hugging-face-loading-and-fine-tuning)
use the same Transformers API as the earlier MIT releases below. Their embedding
dimensions range from 192 to 1,024. Keep `native_one_phase` for the supplied
frame and clip whitening transforms. Other extraction presets bypass whitening.

The earlier encoders below produce 768-dimensional embeddings.

| Model repository | Source | Training-step evidence |
| --- | --- | --- |
| [ltuncay/BEST-RQ-2.2-base-2M](https://huggingface.co/ltuncay/BEST-RQ-2.2-base-2M) | W&B `sq96rg53` | Checkpoint metadata: 2,000,000 |
| [ltuncay/BEST-RQ-2.2-base](https://huggingface.co/ltuncay/BEST-RQ-2.2-base) | W&B `sdmhgemo` | Checkpoint metadata: 200,000 |
| [ltuncay/BEST-RQ-2.1-base](https://huggingface.co/ltuncay/BEST-RQ-2.1-base) | W&B `67d94qaa` | Finished run summary: 200,000; older checkpoint lacks step metadata |
| [ltuncay/BEST-RQ-2](https://huggingface.co/ltuncay/BEST-RQ-2) | Existing AECC 2026 submission | Configured budget: 200,000; older checkpoint lacks step metadata |
| [ltuncay/BEST-RQ-ViT](https://huggingface.co/ltuncay/BEST-RQ-ViT) | W&B `81ptcoku`, converted from `last.ckpt` | Checkpoint metadata: 200,000 |
| [ltuncay/Audio-JEPA-base](https://huggingface.co/ltuncay/Audio-JEPA-base) | W&B `jp6l70l6`, converted from `last.ckpt` | Checkpoint metadata: 200,000 |

Audio-JEPA-base uses 16 kHz audio and 200,000 training steps. It is a newer variant,
not an exact reproduction of the ICME model, which used 32 kHz audio and 100,000
steps. The original remains at [ltuncay/Audio-JEPA](https://huggingface.co/ltuncay/Audio-JEPA).
The newer checkpoint performs better; the README's Audio-JEPA
scores refer to this run. Its saved `audio_jepa/baseline` experiment matches the
current `configs/experiment/audio_jepa/audioset/default.yaml` recipe, so no duplicate
recipe is needed.

Initial Transformers release revisions, for reproducible loading:

```text
ltuncay/BEST-RQ-2.2-base 5937b1149eb1d7bcab9269995b162f877f52e89a
ltuncay/BEST-RQ-2.1-base 49670c750e03e6de0e6185a54af834fb0fdb09aa
ltuncay/BEST-RQ-2        86dc2b623078ccea2c6237922507aa83d8bbdffd
ltuncay/BEST-RQ-ViT      798d327e3159a312f3b6fce41d2889108a4134ba
ltuncay/Audio-JEPA-base  be96b3c451a465131c90752e4dc1180363b5f5cb
```

The original BEST-RQ-2 submission is preserved at revision `aecc-2026-submission`
(`a03eeb5c4433f4bf7a7e6e8b4724af862789959c`). Its legacy files remain on `main`.
The converted encoder uses the same pretrained weights; the new public API returns
frame and clip embeddings using the shared extraction policy. The AECC wrapper
returned spectrogram patch tokens with sequential chunking. Use the archived
revision when reproducing that evaluation setup.

The [BEST-RQ-2 family collection](https://huggingface.co/collections/ltuncay/best-rq-2-family-6aad761396dfe31da48ff91a)
groups model repositories. Each repository retains its own weights, configuration,
loading instructions, and revisions.

## Try a local model now

These commands create tiny, randomly initialized instances of the real model
classes. They test the integration; their embeddings have no trained meaning.
No GPU, training dataset, account, network upload, or Slurm job is needed.

```bash
uv run scripts/export_huggingface.py --mock best-rq-2 --output-dir artifacts/huggingface/mock-best-rq-2
uv run scripts/export_huggingface.py --mock best-rq-2.1 --output-dir artifacts/huggingface/mock-best-rq-2.1
uv run scripts/export_huggingface.py --mock best-rq-2.2 --output-dir artifacts/huggingface/mock-best-rq-2.2
```

The exporter refuses to overwrite an existing directory. Choose a new output
directory when regenerating an artifact. Other mock variants are `best-rq`,
`best-rq-2.3`, `best-rq-3`, `audio-jepa`, and `rqa-jepa`. Their tiny dimensions
are defined in `configs/huggingface/mock.yaml`; they do not reproduce the full
training recipes or benchmark scores.

```python
import torch
from transformers import AutoFeatureExtractor, AutoModel

model_name = "artifacts/huggingface/mock-best-rq-2.2"
processor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True).eval()
output_dim = model.config.encoder_kwargs["embed_dim"]
# model.config.hidden_size is the same value.

# Replace these with real mono waveforms, sampled at processor.sampling_rate.
audio = [torch.randn(16000), torch.randn(24000)]
inputs = processor(audio, sampling_rate=processor.sampling_rate, return_tensors="pt")
with torch.inference_mode():
    outputs = model(**inputs)

clip_embeddings = outputs.pooler_output        # [batch, embedding_dim]
frame_embeddings = outputs.last_hidden_state  # [batch, frames, embedding_dim]
valid_frames = outputs.attention_mask          # [batch, frames], 1 = valid
timestamps_ms = outputs.timestamps_ms          # [batch, frames], -1 = padding
```

Run Python examples through `uv run python` inside this repository. Outside this
repository, install the exported `requirements.txt`. The export includes all custom
Python modules needed by the model, but third-party dependencies are not installed
automatically by `from_pretrained()`.

For CUDA inference, move both the model and the inputs:

```python
model = model.to("cuda")
inputs = inputs.to("cuda")
with torch.inference_mode():
    outputs = model(**inputs)
```

## Audio and embedding semantics

The feature extractor accepts one mono waveform, a rectangular `[batch, samples]`
array/tensor, or a list of unequal-length mono waveforms. A two-dimensional input
is a batch, not stereo audio. Downmix channels and resample explicitly before calling
it. Supplying the actual sample rate is required; a mismatch raises an error.
It does not normalize, resample, or compute mel features. The model runs its original
spectrogram or convolutional frontend internally.

Padding is on the right. Always pass the returned sample `attention_mask` when
batching unequal lengths. The model removes padding before feature computation,
then processes each clip separately, so padding cannot change its normalization
or context windows. This favors correctness over maximum batched throughput.

Exports default to `native_one_phase` extraction: no context-window overlap
and a single encoding phase. Long clips use consecutive, non-overlapping context
windows; spectrogram frequency patches are averaged into time embeddings. Clip
embeddings average the valid frames before any whitening. Frame embeddings are not the raw
frequency-time transformer token grid.

Choose another policy when exporting, for example
`--extraction-preset overlap50_one_phase` (50% overlap) or
`--extraction-preset overlap50_two_phase` (opt-in second phase). The policy is stored
in `config.json`, so existing exports retain their saved policy. To disable the
overlap and second phase for an existing loaded model, set
`model.config.extraction_preset = "native_one_phase"`; save the model again to
persist the change. Published exports need their `config.json` updated as well.
Spectrogram models require more than half an FFT window of audio for reflection
padding. The model gives the minimum sample count when rejecting shorter clips.

## Fine-tune the encoder

The exported model has trainable parameters and no inference-mode decorator.
Attach the downstream head and loss appropriate to your task. This example runs
one supervised update using the `model`, `inputs` and `output_dim` above:

```python
model.train()
head = torch.nn.Linear(output_dim, 10).to(model.device)
optimizer = torch.optim.AdamW(
    [*model.parameters(), *head.parameters()], lr=1e-5
)
labels = torch.tensor([0, 3], device=model.device)

optimizer.zero_grad()
logits = head(model(**inputs).pooler_output)
loss = torch.nn.functional.cross_entropy(logits, labels)
loss.backward()
optimizer.step()

model.save_pretrained("artifacts/huggingface/fine-tuned-encoder")
processor.save_pretrained("artifacts/huggingface/fine-tuned-encoder")
```

Save the task head separately, or incorporate it into your downstream task model;
`model.save_pretrained()` above saves only the encoder. Lightning can wrap this
model in a task-specific LightningModule. Transformers `Trainer` requires a task
wrapper returning a loss or a custom loss function; the bare encoder produces
embeddings, not a pretraining loss. Use sufficiently long clips when training an
hMLP stem: its batch-normalization layers need more than one value per channel.

**Self-supervised pretraining remains in the existing Hydra/Lightning workflow.**
The HF artifact intentionally excludes the predictor, quantizer, teacher, optimizer,
and scheduler. It supports downstream encoder fine-tuning, not restoration of the
complete original pretraining run. Keep the existing `.ckpt` files for that. Neither
checkpoint callbacks nor research training behavior are changed by this integration.

## Export a real checkpoint later

Use the matching training run's `.hydra/config.yaml`, which contains the architecture
and sample rate. The exporter resolves the selected model/frontend settings only,
so unrelated logging or data-loader settings do not become runtime dependencies.

```bash
uv run scripts/export_huggingface.py \
  --checkpoint /path/to/checkpoints/last.safetensors \
  --config /path/to/run/.hydra/config.yaml \
  --model-name BEST-RQ-2.2 \
  --output-dir artifacts/huggingface/BEST-RQ-2.2
```

An existing `.safetensors` or trusted Lightning `.ckpt` can be used without
retraining. Lightning `.ckpt` loading uses pickle, so only use checkpoints from
trusted sources. The exported model always uses safetensors. Fitted codebook files
are not needed to export an encoder: their weights are not part of inference.
Do not substitute a current experiment preset for the original resolved config
unless you have verified that it matches the checkpoint.

The exporter strictly checks all inference weights (including persistent buffers),
normalizes compiled-module key prefixes, records the checkpoint SHA-256, and tests
the public Auto APIs against the pre-export model on a variable-length batch.
Failures leave no completed artifact. Training paths, optimizer settings and logger
credentials are excluded from the exported configuration.

## Export directly from a W&B run

Log in once with `uv run wandb login`, then supply the run reference. Quote it
when the project name contains spaces:

```bash
uv run scripts/export_huggingface.py \
  --wandb-run "tuncay-ludovic/audio embeddings/sdmhgemo" \
  --expected-step 200000 \
  --model-name BEST-RQ-2.2-base \
  --output-dir artifacts/huggingface/BEST-RQ-2.2-base
```

This downloads the run's saved `.hydra/config.yaml` and
`checkpoints/last.safetensors`, then creates the complete local Transformers
bundle, including `config.json`. If the default safetensors file is unavailable,
it converts the run's trusted `checkpoints/last.ckpt`. Hydra overrides are optional.
Temporary downloads are removed after export, including on failure.

`--expected-step` is optional. When supplied, it must match the **saved checkpoint's
global step**; a configured training budget of 200,000 steps is insufficient.
Missing step metadata also fails this check. Choose a different saved safetensors
file with `--wandb-checkpoint checkpoints/best.safetensors` when needed.

The manifest records the W&B run, selected checkpoint filename, configuration and
checkpoint hashes, configured training budget, and actual saved step. Unrelated
run files and logging credentials are excluded. This command does not upload to
Hugging Face or resume training.

## Release layout

Each output folder includes `model.safetensors`, `config.json`,
`preprocessor_config.json`, the custom Python implementation and dependencies,
`requirements.txt`, `README.md`, and a validation/provenance manifest.
Code is generated from the existing components with deployment-relative imports;
there is one maintained implementation in this repository, not a separately edited
copy for every model. Files are bundled locally so pinning one Hub revision pins
the complete model implementation as well as its weights.

The recommended future Hub layout is one model repository per named variant:
`your-name/BEST-RQ-2`, `your-name/BEST-RQ-2.1`, and `your-name/BEST-RQ-2.2`.
Use revisions within each repository for updates. Before uploading a trained
release, complete its model card with the applicable license, data, results and
limitations. The exporter only writes locally and never uploads anything.

Once a bundle is uploaded, change `model_name` from the local path to the Hub ID.
`revision` is optional and defaults to `main`. Use the same full commit hash in
both `from_pretrained()` calls when you need reproducibility. Custom model code
still requires `trust_remote_code=True`.

## Validation

```bash
uv run --group dev pytest tests/test_huggingface.py -q
```

Tests cover the actual dynamic Auto APIs, native and HEAR equivalence across model
families, variable-length inputs, two gradient updates after inference, safetensors
and Lightning checkpoint conversion, strict loading failures, and re-saving/loading
in a fresh offline process that cannot import this repository. W&B tests use a fake
API with actual tiny checkpoints to cover file selection, missing optional overrides,
checkpoint fallback, provenance, step verification, and temporary-file cleanup.
