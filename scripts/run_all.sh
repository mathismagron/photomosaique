#!/bin/bash
# Every method on every target (or the targets given), on the local machine:
# quick test (--small, 15x20) first, the full run (60x80) only if it succeeded,
# then the results table and the figures of each target.
#   bash scripts/run_all.sh                              # all of data/targets/
#   bash scripts/run_all.sh data/targets/astronaut.png   # one target
#   METHODS="b1 b" SMALL_ONLY=1 bash scripts/run_all.sh  # subset, quick tests only
# Extra config overrides for every run: EXTRA="data.cache_dir=/big/disk/cache runs_dir=/big/disk/runs"
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=(uv run python)
METHODS=(${METHODS:-b0 b1 a b b2})
SMALL_ONLY="${SMALL_ONLY:-0}"
read -r -a EXTRA_ARR <<< "${EXTRA:-}"
SET=()
[ ${#EXTRA_ARR[@]} -gt 0 ] && SET=(--set "${EXTRA_ARR[@]}")
RUNS_DIR="$("${PY[@]}" -c "import sys; sys.path.insert(0, '.'); from mosaic.config import load_config; print(load_config('configs/base.yaml', sys.argv[1:]).runs_dir)" "${EXTRA_ARR[@]}")"
TARGETS=("$@")
[ ${#TARGETS[@]} -gt 0 ] || TARGETS=(data/targets/*.png data/targets/*.jpg)
TODAY="$(date +%F)"

for target in "${TARGETS[@]}"; do
    [ -f "$target" ] || continue
    stem="$(basename "${target%.*}")"
    full_runs=()
    for method in "${METHODS[@]}"; do
        echo "=== $method / $stem: quick test"
        "${PY[@]}" scripts/run.py --config "configs/$method.yaml" --small --target "$target" \
            --name "${method}_${stem}_small" "${SET[@]}"
        [ "$SMALL_ONLY" = 1 ] && continue
        echo "=== $method / $stem: full run"
        out="$("${PY[@]}" scripts/run.py --config "configs/$method.yaml" --target "$target" \
            --name "${method}_${stem}" "${SET[@]}" | tee /dev/stderr | sed -n 's/^run: //p')"
        full_runs+=("$out")
    done
    if [ ${#full_runs[@]} -gt 0 ]; then
        "${PY[@]}" scripts/make_figures.py "${full_runs[@]}"
    fi
done

suffix=""; [ "$SMALL_ONLY" = 1 ] && suffix="_small"
"${PY[@]}" scripts/summarize.py "$RUNS_DIR"/"$TODAY"_* | tee "$RUNS_DIR/summary_${TODAY}${suffix}.md"
