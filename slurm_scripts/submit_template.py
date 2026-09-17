TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={account}
#SBATCH --constraint=h100
#SBATCH --qos={qos}
#SBATCH --time={time}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={gpus}
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --output=logs/slurm/%x-%j.log
#SBATCH --error=logs/slurm/%x-%j.log

set -euxo pipefail

export MPLBACKEND=Agg

if ! command -v module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh || true
fi

module load arch/h100
module load {ffmpeg_module}

FFMPEG_BIN=$(command -v ffmpeg || true)
if [ -n "$FFMPEG_BIN" ]; then
    FFMPEG_ROOT=$(dirname "$(dirname "$FFMPEG_BIN")")
    export LD_LIBRARY_PATH="${{FFMPEG_ROOT}}/lib:${{LD_LIBRARY_PATH}}"
fi

if [ -n "${{EBROOTFFMPEG:-}}" ]; then
    export LD_LIBRARY_PATH="${{EBROOTFFMPEG}}/lib:${{LD_LIBRARY_PATH}}"
fi

cd {workdir}

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export WANDB_MODE=offline
export WANDB_ERROR_REPORTING=false
export WANDB__SERVICE_WAIT=120
export TMPDIR=$SCRATCH
export TEMP=$SCRATCH
export TMP=$SCRATCH
export PROJECT_ROOT={workdir}

# Reuse local compiler artifacts across offline allocations; respect overrides.
export TORCHINDUCTOR_CACHE_DIR="${{TORCHINDUCTOR_CACHE_DIR:-$SCRATCH/torchinductor-cache}}"
export TRITON_CACHE_DIR="${{TRITON_CACHE_DIR:-$SCRATCH/triton-cache}}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

# Ensure log directory exists
mkdir -p logs/slurm

source .venv/bin/activate

RESUME_CHECKPOINT_PATH={resume_checkpoint_path}
TRAINER_MAX_TIME="{max_time}"
if [ -n "$RESUME_CHECKPOINT_PATH" ]; then
    TRAINER_MAX_TIME=$(
        .venv/bin/python -m slurm_scripts.submit_timing \\
            --checkpoint "$RESUME_CHECKPOINT_PATH" \\
            --additional-time "$TRAINER_MAX_TIME"
    )
fi

# Configuration Info
# Experiment: {experiment}
# GPUs: {gpus}
# Strategy: {strategy}
# WandB Name: {wandb_name}
# New Trainer Time Allowance: {max_time}
# FFmpeg module: {ffmpeg_module}

echo "Starting job {job_name} on $(hostname)"
echo "Experiment: {experiment}"
echo "Trainer max time: $TRAINER_MAX_TIME"
echo "FFmpeg binary: $(command -v ffmpeg || echo 'not found')"
ffmpeg -version | head -n 1

srun .venv/bin/python -u -O src/train.py \\
    experiment={experiment} \\
    ++trainer.devices={gpus} \\
    ++trainer.strategy={strategy} \\
    ++trainer.max_time="$TRAINER_MAX_TIME" \\
    ++logger.wandb.name="{wandb_name}" \\
    {extra_args}
"""


def render_script(**kwargs: str) -> str:
    return TEMPLATE.format(**kwargs)
