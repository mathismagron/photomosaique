#!/bin/bash
#SBATCH --job-name=mosaic-methods
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
#
# All methods (B0, B1, A, B, B2 by default) on every target of data/targets/: quick test
# (15x20) first, then the full run (60x80), then figures per target and the results table.
#   sbatch --account=<compte> cluster/methods.sbatch
#   sbatch --account=<compte> --export=ALL,METHODS="b b2" cluster/methods.sbatch data/targets/astronaut.png
set -euo pipefail
REPO="${MOSAIC_REPO:-$HOME/photomosaique}"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
module load StdEnv/2023 "${MOSAIC_PY_MODULE:-python/3.11}"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

cd "$REPO"
RUNS="$SCRATCH/photomosaique/runs"
COMMON=(--set "data.cache_dir=$SCRATCH/photomosaique/cache" "runs_dir=$RUNS")
METHODS=(${METHODS:-b0 b1 a b b2})
TARGETS=("$@")
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=(data/targets/*.png data/targets/*.jpg)

for target in "${TARGETS[@]}"; do
    [ -f "$target" ] || continue
    stem="$(basename "${target%.*}")"
    full_runs=()
    for method in "${METHODS[@]}"; do
        echo "=== $method / $stem: quick test"
        python scripts/run.py --config "configs/$method.yaml" --small --target "$target" \
            --name "${method}_${stem}_small" "${COMMON[@]}"
        echo "=== $method / $stem: full run"
        out="$(python scripts/run.py --config "configs/$method.yaml" --target "$target" \
            --name "${method}_${stem}" "${COMMON[@]}" | tee /dev/stderr | sed -n 's/^run: //p')"
        full_runs+=("$out")
    done
    python scripts/make_figures.py "${full_runs[@]}"
done

TODAY="$(date +%F)"
python scripts/summarize.py "$RUNS"/"$TODAY"_* | tee "$RUNS/summary_methods_${SLURM_JOB_ID:-local}.md"
