#!/bin/bash
#SBATCH --job-name=mosaic-methods
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x-%A_%a.out
#
# All methods (B0, B1, A, B, B2 by default) on target images: quick test (15x20) first,
# then the full run (60x80), then the figures of each target.
#
# Normally submitted by cluster/submit_all.sh as a job ARRAY: task i handles the i-th
# target of data/targets/ (sorted), so the targets run in parallel on separate GPUs.
# Without an array, every target given (default: all) runs one after the other.
#   sbatch --account=<compte> cluster/methods.sbatch data/targets/astronaut.png
#
# Environment (all optional):
#   MOSAIC_RUNS  run folder of this campaign   (default: $SCRATCH/photomosaique/runs)
#   METHODS      methods to run                (default: "b0 b1 a b b2")
#   EXTRA        config overrides for every run, e.g. "diff.iters=1000 diff.lambda_lab=0.5"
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
RUNS="${MOSAIC_RUNS:-$SCRATCH/photomosaique/runs}"
mkdir -p "$RUNS"
read -r -a EXTRA_ARR <<< "${EXTRA:-}"
COMMON=(--set "data.cache_dir=$SCRATCH/photomosaique/cache" "runs_dir=$RUNS" "${EXTRA_ARR[@]}")
read -r -a METHODS_ARR <<< "${METHODS:-b0 b1 a b b2}"

TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
    mapfile -t TARGETS < <(ls data/targets/*.png data/targets/*.jpg data/targets/*.jpeg 2>/dev/null | sort)
fi
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    TARGETS=("${TARGETS[$SLURM_ARRAY_TASK_ID]}")
fi

failed=0
for target in "${TARGETS[@]}"; do
    [ -f "$target" ] || { echo "missing target $target"; failed=1; continue; }
    stem="$(basename "${target%.*}")"
    full_runs=()
    for method in "${METHODS_ARR[@]}"; do
        echo "=== $(date +%T) $method / $stem: quick test"
        if ! python scripts/run.py --config "configs/$method.yaml" --small --target "$target" \
                --name "${method}_${stem}_small" "${COMMON[@]}"; then
            echo "!!! $method / $stem: quick test failed, full run skipped"; failed=1; continue
        fi
        echo "=== $(date +%T) $method / $stem: full run"
        if out="$(python scripts/run.py --config "configs/$method.yaml" --target "$target" \
                --name "${method}_${stem}" "${COMMON[@]}" | tee /dev/stderr)"; then
            full_runs+=("$(sed -n 's/^run: //p' <<< "$out")")
        else
            echo "!!! $method / $stem: full run failed"; failed=1
        fi
    done
    if [ ${#full_runs[@]} -gt 0 ]; then
        python scripts/make_figures.py "${full_runs[@]}" --out "$RUNS/figures_${stem}" || failed=1
    fi
done

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    python scripts/summarize.py "$RUNS"/20* | tee "$RUNS/summary.md"
fi
exit "$failed"
