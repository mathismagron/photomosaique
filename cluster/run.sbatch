#!/bin/bash
#SBATCH --job-name=mosaic-run
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
#
# One run of scripts/run.py on a GPU node; every argument is passed through.
# The cache is read from $SCRATCH and the run folder is written to $SCRATCH.
#   sbatch --account=<compte> cluster/run.sbatch --config configs/b.yaml --name diff_K32
set -euo pipefail
REPO="${MOSAIC_REPO:-$HOME/photomosaique}"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
export TORCH_HOME="${TORCH_HOME:-$HOME/weights/torch}"   # LPIPS backbones, downloaded by setup_env.sh
module load StdEnv/2023 "${MOSAIC_PY_MODULE:-python/3.11}"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
cd "$REPO"
python scripts/run.py "$@" --set "data.cache_dir=$SCRATCH/photomosaique/cache" \
    "runs_dir=$SCRATCH/photomosaique/runs"
