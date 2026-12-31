#!/bin/bash
#SBATCH --job-name=solar-scaling
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --output=slurm-%j.out

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"

source /cfs/earth/scratch/shared/adls-ohpc/etc/adls.sh
export MAMBA_ROOT_PREFIX="/cfs/earth/scratch/$USER/.conda"
eval "$(micromamba shell hook --shell bash)"
micromamba activate solar_sa

OUTPUT_DIR="${1:-results/reproduction}"

srun --ntasks=1 \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --cpu-bind=cores \
    python -m src.pipeline scaling \
        --output "$OUTPUT_DIR" \
        --calibration-iterations 5000 \
        --counts 1 2 4 8 16 32 \
        --repeats 3
