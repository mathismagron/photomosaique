#!/bin/bash
#SBATCH --job-name=mosaic-baselines
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
#
# J1: B0 and B1 on every target of data/targets/. For each target, the quick test
# (--small, 15x20) runs first; the full run (60x80) only if the quick test succeeded.
# Ends with the markdown results table (also saved next to the runs).
#   sbatch --account=<compte> cluster/baselines.sbatch
#   sbatch --account=<compte> cluster/baselines.sbatch data/targets/astronaut.png   # one target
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
RUNS="$SCRATCH/photomosaique/runs"
COMMON=(--set "data.cache_dir=$SCRATCH/photomosaique/cache" "runs_dir=$RUNS")
TARGETS=("$@")
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=(data/targets/*.png data/targets/*.jpg)

for target in "${TARGETS[@]}"; do
    [ -f "$target" ] || continue
    stem="$(basename "${target%.*}")"
    for method in b0 b1; do
        echo "=== $method / $stem: quick test"
        python scripts/run.py --config "configs/$method.yaml" --small --target "$target" \
            --name "${method}_${stem}_small" "${COMMON[@]}"
        echo "=== $method / $stem: full run"
        python scripts/run.py --config "configs/$method.yaml" --target "$target" \
            --name "${method}_${stem}" "${COMMON[@]}"
    done
done

TODAY="$(date +%F)"
python scripts/summarize.py "$RUNS"/"$TODAY"_b[01]_* | tee "$RUNS/summary_baselines_${SLURM_JOB_ID:-local}.md"
