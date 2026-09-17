#!/bin/bash
#SBATCH --job-name=yt1b-wds
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=compil_h100
#SBATCH --cpus-per-task=48
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm/%x-%j.log
#SBATCH --error=logs/slurm/%x-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"

usage="Usage: sbatch slurm_scripts/yt1b_webdataset.slurm <batch-start> <batch-stop-exclusive> <planned-batches>"
batch_start="${1:?$usage}"
batch_stop="${2:?$usage}"
planned_batches="${3:?$usage}"

for value in "$batch_start" "$batch_stop" "$planned_batches"; do
    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        echo "$usage" >&2
        exit 2
    fi
done
if (( batch_start >= batch_stop || batch_stop > planned_batches )); then
    echo "Require 0 <= batch-start < batch-stop <= planned-batches." >&2
    exit 2
fi

module purge
module load arch/h100
module load ffmpeg/8.1

dataset_root="${YT1B_DATASET_ROOT:-/path/to/datasets/YT-Temporal-1B}"
output_root="${YT1B_OUTPUT:-$SCRATCH/YT-Temporal-1B-webdataset/production-16k-pcm-v2}"

echo "Job: $SLURM_JOB_ID"
echo "Batch range: [$batch_start, $batch_stop)"
echo "Planned batches: $planned_batches"
echo "Host: $(hostname)"
echo "Dataset: $dataset_root"
echo "Output: $output_root"

srun .venv/bin/python -u scripts/create_yt1b_webdataset.py \
    --dataset-root "$dataset_root" \
    --output-root "$output_root" \
    --batch-start "$batch_start" \
    --batch-stop "$batch_stop" \
    --planned-batches "$planned_batches"
