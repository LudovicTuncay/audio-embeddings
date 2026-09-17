#!/bin/bash
#SBATCH --job-name=yt180m-wds
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=compil_h100
#SBATCH --cpus-per-task=48
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm/%x-%j.log
#SBATCH --error=logs/slurm/%x-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

part_index="${1:?Usage: sbatch slurm_scripts/yt180m_webdataset.slurm <part-index 0-3>}"
if [[ ! "$part_index" =~ ^[0-3]$ ]]; then
    echo "Part index must be one of: 0, 1, 2, 3" >&2
    exit 2
fi

module purge
module load arch/h100
module load ffmpeg/8.1

dataset_root="${YT180M_DATASET_ROOT:-/path/to/datasets/YT-Temporal-180M}"
output_root="${YT180M_OUTPUT:-$SCRATCH/YT-Temporal-180M-webdataset/production-16k-pcm-v1}"

echo "Job: $SLURM_JOB_ID"
echo "Part: $part_index/3"
echo "Host: $(hostname)"
echo "Dataset: $dataset_root"
echo "Output: $output_root"

srun .venv/bin/python -u scripts/create_yt180m_webdataset.py \
    --dataset-root "$dataset_root" \
    --output-root "$output_root" \
    --num-parts 4 \
    --part-index "$part_index"
