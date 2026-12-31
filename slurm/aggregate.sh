#!/bin/bash
#SBATCH --job-name=solar-aggregate
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --mem=2G
#SBATCH --output=slurm-%j.out

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"

source /cfs/earth/scratch/shared/adls-ohpc/etc/adls.sh
export MAMBA_ROOT_PREFIX="/cfs/earth/scratch/$USER/.conda"
eval "$(micromamba shell hook --shell bash)"
micromamba activate solar_sa

PHASE="${1:-}"
OUTPUT_DIR="${2:-results/reproduction}"

case "$PHASE" in
    task1)
        python -m src.pipeline tune \
            --output "$OUTPUT_DIR" \
            --grid-iterations 2500
        ;;
    task2)
        python -m src.pipeline calibrate \
            --output "$OUTPUT_DIR" \
            --calibration-iterations 5000

        python -m src.pipeline regress \
            --output "$OUTPUT_DIR"

        python -m src.pipeline benchmark \
            --output "$OUTPUT_DIR" \
            --benchmark-iterations 120
        ;;
    *)
        echo "Usage: sbatch slurm/aggregate.sh {task1|task2} [output_dir]"
        exit 1
        ;;
esac
