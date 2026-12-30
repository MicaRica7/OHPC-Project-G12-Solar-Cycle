#!/bin/bash
#SBATCH --job-name=solar-calibration
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-15
#SBATCH --time=00:05:00
#SBATCH --mem=1G
#SBATCH --output=slurm-%A_%a.out

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"

source /cfs/earth/scratch/shared/adls-ohpc/etc/adls.sh
export MAMBA_ROOT_PREFIX="/cfs/earth/scratch/$USER/.conda"
eval "$(micromamba shell hook --shell bash)"
micromamba activate solar_sa

OUTPUT_DIR="${1:-results/reproduction}"

python -m src.pipeline task2 \
    --output "$OUTPUT_DIR" \
    --workers 1 \
    --calibration-iterations 5000 \
    --index "$SLURM_ARRAY_TASK_ID"
