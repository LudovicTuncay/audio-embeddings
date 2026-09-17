# H100 training performance

The `best_rq_2_2/default` experiment and its descendants, plus
`xares/best_rq_2_2_hmlp`, enable fused AdamW, persistent AudioSet workers,
waveform-only loading, and selective compilation of the encoder and predictor.
These settings target the existing H100 environment and require no new packages.
The separate attention-residual experiment branches retain their previous defaults.

## Compilation

`model.compile=true` enables compilation during fit setup. In these recipes,
`model.compile_modules=[encoder,predictor]` keeps the spectrogram, hMLP stem,
and output projections eager. Override the list to change the scope, or set
`model.compile=false` for an eager comparison. At the Python API level,
`compile_modules=None` retains the historical selection of all supported children.

Compilation uses `nn.Module.compile()` in place, preserving parameter identity
and state-dict names. Checkpoints produced by this implementation can therefore
be loaded into an eager model. This does not migrate older checkpoints containing
`_orig_mod` keys from the previous wrapping implementation.

The Slurm template defaults `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to
persistent directories under `$SCRATCH`, respecting existing environment overrides.
Compiler dependencies must already be installed before the offline allocation.
Cache reuse depends on compatible software and hardware; scratch purges can remove
the caches, and a cold run still needs warmup time.

The 80% masking recipes keep the visible token count fixed. A variable mask ratio,
different waveform lengths, validation mode, or a final smaller batch can require
additional compiled variants. The patch preserves the existing padding and final
batch behavior. The AudioSet datamodule already supports `train_drop_last`; enabling
it is optional and discards the final incomplete training batch each epoch.

The BEST-RQ-2 training and validation paths obtain sorted visible and masked indices
directly from the mask generator. This preserves mask sampling and token order
while avoiding the two CUDA `nonzero` synchronization points in these paths.
Compatibility entry points accepting boolean masks still support `nonzero`.

## Checkpoints and data

Full recovery checkpoints keep their existing schedule. Safetensors conversion and
hashing run at fit end instead of every epoch, followed by offline W&B registration.
To restore epoch-end exports, set both
`callbacks.safetensors.export_on_train_epoch_end=true` and
`callbacks.wandb_offline_checkpoint.save_on_train_epoch_end=true`.
An abruptly terminated allocation may leave only the recovery checkpoint; a normal
resumed fit can export it at finalization.

Persistent workers retain their HDF5 handles and resampler caches between epochs.
Their random streams also persist, so training is not guaranteed to reproduce the
previous worker-restart recipe bit for bit. Waveform-only loading is appropriate
for the self-supervised training path; downstream tasks requiring labels should
continue to request them explicitly.

## Validation status

This patch was inspected statically only: the user requested no code execution.
Regression tests were added for mask/index equivalence, compilation scope,
checkpoint compatibility, and deferred export. They have not been run, nor has
training or H100 throughput been measured. Before using a long allocation, validate
training and checkpoint resume, then compare warmed-up samples per GPU-hour with
compilation on and off at the same batch size, precision, and masking settings.
