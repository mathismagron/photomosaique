#!/bin/bash
#SBATCH --job-name=mosaic-check
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
#
# Checks on a compute node, after setup_env.sh: the test suite, then the GPU path
# (LPIPS forward/backward, exact search, a few soft-render steps) and the cache.
# submit_all.sh submits it first; the other jobs only start if it succeeds.
#   sbatch --account=<compte> cluster/check_env.sbatch
set -euo pipefail
REPO="${MOSAIC_REPO:-$HOME/photomosaique}"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
export TORCH_HOME="${TORCH_HOME:-$HOME/weights/torch}"
module load StdEnv/2023 "${MOSAIC_PY_MODULE:-python/3.11}"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

cd "$REPO"
python -m pytest -q -p no:cacheprovider
python scripts/check_env.py --cache-dir "$SCRATCH/photomosaique/cache"
