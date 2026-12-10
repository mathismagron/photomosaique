#!/bin/bash
#SBATCH --job-name=mosaic-cache
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
#
# Build the tile cache on $SCRATCH (CPU only). The raw dataset must already be in
# $SCRATCH/photomosaique/raw (download it on a login node: compute nodes are offline).
#   sbatch --account=<compte> cluster/build_cache.sbatch --library stl10
#   sbatch --account=<compte> cluster/build_cache.sbatch --library folder --raw <dir> --name places_sub
set -euo pipefail
REPO="${MOSAIC_REPO:-$HOME/photomosaique}"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
module load StdEnv/2023 "${MOSAIC_PY_MODULE:-python/3.11}"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
cd "$REPO"
python scripts/build_cache.py --raw "$SCRATCH/photomosaique/raw" \
    --cache-dir "$SCRATCH/photomosaique/cache" "$@"
