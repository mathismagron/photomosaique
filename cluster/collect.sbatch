#!/bin/bash
#SBATCH --job-name=mosaic-collect
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=%x-%j.out
#
# Last step of cluster/submit_all.sh (runs after the methods array, even if some tasks
# failed): results table + two archives next to the campaign folder, to bring back to the PC.
#   <campaign>_light.tar.gz : summary, figures, crops, metrics/config/selection json, logs
#   <campaign>_full.tar.gz  : everything, full-resolution mosaics included
# Usage by hand:  MOSAIC_RUNS=<campaign folder> sbatch --account=<compte> cluster/collect.sbatch
set -euo pipefail
REPO="${MOSAIC_REPO:-$HOME/photomosaique}"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
export TORCH_HOME="${TORCH_HOME:-$HOME/weights/torch}"   # LPIPS backbones, downloaded by setup_env.sh
module load StdEnv/2023 "${MOSAIC_PY_MODULE:-python/3.11}"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
RUNS="${MOSAIC_RUNS:?set MOSAIC_RUNS to the campaign folder}"
cd "$REPO"

shopt -s nullglob
small_runs=("$RUNS"/20*_small)
full_runs=()
for d in "$RUNS"/20*; do [[ "$d" == *_small ]] || full_runs+=("$d"); done
[ ${#small_runs[@]} -gt 0 ] && python scripts/summarize.py "${small_runs[@]}" | tee "$RUNS/summary_small.md"
echo
[ ${#full_runs[@]} -gt 0 ] && python scripts/summarize.py "${full_runs[@]}" | tee "$RUNS/summary.md"

name="$(basename "$RUNS")"
parent="$(cd "$(dirname "$RUNS")" && pwd)"
cd "$parent"
tar -czf "$parent/${name}_light.tar.gz" \
    --exclude='*/mosaic.png' --exclude='*/target_eval.png' --exclude='*.npy' "$name"
tar -czf "$parent/${name}_full.tar.gz" "$name"
du -h "$parent/${name}"_*.tar.gz

host="${MOSAIC_LOGIN_HOST:-vulcan.alliancecan.ca}"
echo
echo "Done. Failed tasks, if any, are listed in $RUNS/logs/*.out (lines starting with !!!)."
grep -h '^!!!' "$RUNS"/logs/*.out 2>/dev/null || echo "No failure reported."
echo
echo "From your PC:"
echo "  rsync -avP ${USER:-$(whoami)}@$host:$parent/${name}_light.tar.gz ."
echo "  rsync -avP ${USER:-$(whoami)}@$host:$parent/${name}_full.tar.gz ."
