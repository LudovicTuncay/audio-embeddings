# DeiT initialization for BEST-RQ-2.2

Experiment: `best_rq_2_2/initialization/deit_200k`.

This opt-in recipe inherits BEST-RQ-2.2 hMLP with AudioSet, 80% masking,
BF16 mixed precision, batch size 256 per GPU, and 200,000 optimizer steps.
The existing fitted audio codebook, predictor, optimizer, and learning-rate
schedule are retained. Existing experiment files are not modified.

## What is initialized

The encoder uses the 12-block, 768-dimensional, 12-head DeiT-B architecture:
GELU MLPs with ratio 4, biased projections, LayerNorm with epsilon 1e-6,
and no Q/K normalization. All encoder block weights and the final LayerNorm
are loaded strictly from the local distilled DeiT checkpoint.

Learned image positions replace temporal RoPE in this experiment's encoder.
The two CLS/distillation positions are removed; the remaining 24x24 grid is
resampled with antialiased bicubic interpolation to the 1x128 audio patch grid.
No CLS or distillation tokens are added to the audio sequence.

The audio hMLP stem still uses 128x4 patches and is randomly initialized.
The predictor, encoder-to-predictor projection, mask token, and output head
retain their normal initialization. The BEST-RQ objective is unchanged. This
is encoder transfer into the existing audio architecture, not AST reproduction.

The shared ViT implementation accepts optional `norm_eps`; omitting it retains
the previous normalization defaults, parameter names, and checkpoint layout.

## Local checkpoint and launch

The expected file is the download from the preceding command:

```text
artifacts/pretrained/deit_base_distilled_patch16_384/model.safetensors
```

It comes from [timm/deit_base_distilled_patch16_384.fb_in1k](https://huggingface.co/timm/deit_base_distilled_patch16_384.fb_in1k).
Set `DEIT_CHECKPOINT` to override its location. The existing
`BEST_RQ2_KMEANS_ARTIFACT` setting still controls the audio codebook path.
The initialization callback reads only local safetensors and never downloads
anything or instantiates an image model during training.

From the project root, submit one H100 on Jean Zay:

```bash
uv run slurm_scripts/submit.py best_rq_2_2/initialization/deit_200k \
  --gpus 1 --time 20:00:00
```

Equivalent direct training command, for an allocated compute environment:

```bash
uv run src/train.py experiment=best_rq_2_2/initialization/deit_200k
```

Do not pass the image safetensors file as `ckpt_path`: that field is for full
Lightning training checkpoints. Image initialization occurs once at fit start,
before sanity validation/training. Resuming with `ckpt_path` skips it and does
not require the original image checkpoint. Inference and HEAR reconstruction
use the trained encoder state and its saved architecture configuration.

For a matched random-initialization control, append
`callbacks.deit_initialization=null` to either command. This retains the new
encoder architecture while disabling weight transfer. Comparing only against
the original modern encoder would mix initialization and architecture effects.

## Validation status

Only static inspection was performed, respecting the user's no-execution request.
Tests were added for timm block equivalence, positional adaptation, strict loading,
unchanged non-encoder weights, configuration isolation, and CPU training/resume
without the image checkpoint. These tests have not been executed. The actual
351 MB checkpoint and an H100 training run have not been validated here.
