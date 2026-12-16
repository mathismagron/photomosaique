#!/bin/bash
# Whole campaign in one command, from a LOGIN node of the cluster:
#     bash cluster/submit_all.sh --account=<compte>
#
# 0. submits the environment check (tests + GPU, ~5 min); nothing else starts if it fails;
# 1. if the STL-10 cache is missing: downloads the raw archive here (login nodes have
#    internet, compute nodes do not), then submits the cache job (CPU, ~10 min);
# 2. submits the methods as a job array: one GPU task per target of data/targets/;
# 3. submits the collect job (table + archives), which starts when the array ends.
# Only the downloads and the submissions run on the login node; all computing runs in jobs.
# Everything of this campaign goes to $SCRATCH/photomosaique/runs/<campaign>/.
#
# Options: any sbatch option (e.g. --account=..., --mail-user=you@x --mail-type=END)
# Environment: METHODS="b1 b"   EXTRA="diff.iters=1000"   CAMPAIGN=<name>   DRY_RUN=1
#              SKIP_CHECK=1 (skip step 0 once the environment is known to work)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
ROOT="$SCRATCH/photomosaique"
SBATCH_OPTS=("$@")
CAMPAIGN="${CAMPAIGN:-$(date +%Y-%m-%d_%H%M)}"
RUNS="$ROOT/runs/$CAMPAIGN"
STL_MD5=91f7769df0f17e558f3565bffb0c7dfb

submit() {  # prints the job id
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "DRY: sbatch $*" >&2
        echo "$RANDOM"
    else
        sbatch --parsable "$@" | cut -d';' -f1
    fi
}

if ! printf '%s\n' "${SBATCH_OPTS[@]}" | grep -qE -- '^(--account|-A)'; then
    echo "error: give your allocation, e.g. bash cluster/submit_all.sh --account=def-xxx" >&2
    exit 1
fi
[ -x "$ENV_DIR/bin/python" ] || { echo "error: no env in $ENV_DIR: run bash cluster/setup_env.sh first" >&2; exit 1; }

mapfile -t TARGETS < <(cd "$REPO" && ls data/targets/*.png data/targets/*.jpg data/targets/*.jpeg 2>/dev/null | sort)
[ ${#TARGETS[@]} -gt 0 ] || { echo "error: no image in $REPO/data/targets" >&2; exit 1; }
mkdir -p "$RUNS/logs" "$ROOT/raw" "$ROOT/cache"
cd "$REPO"
git rev-parse HEAD > "$RUNS/git_commit.txt" 2>/dev/null || true

EXPORTS="ALL,MOSAIC_RUNS=$RUNS,MOSAIC_REPO=$REPO,MOSAIC_ENV=$ENV_DIR"

# ---------------------------------------------------------------- 0. environment check
AFTER=()
if [ "${SKIP_CHECK:-0}" != 1 ]; then
    check_id="$(submit "${SBATCH_OPTS[@]}" --export="$EXPORTS" --output="$RUNS/logs/%x-%j.out" \
        "$REPO/cluster/check_env.sbatch")"
    echo "check job:   $check_id"
    AFTER+=("$check_id")
fi

# ---------------------------------------------------------------- 1. data and cache
if [ -f "$ROOT/cache/stl10/manifest.json" ]; then
    echo "cache found: $ROOT/cache/stl10"
else
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "DRY: would download STL-10 into $ROOT/raw if missing"
    elif [ ! -f "$ROOT/raw/stl10_binary/unlabeled_X.bin" ]; then
        echo "downloading STL-10 (2.6 GB) into $ROOT/raw ..."
        (cd "$ROOT/raw"
         wget -q --show-progress -c https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz
         echo "$STL_MD5  stl10_binary.tar.gz" | md5sum -c -
         tar -xzf stl10_binary.tar.gz && rm stl10_binary.tar.gz)
    fi
    if [ -d "$ROOT/cache/stl10" ] && [ "${DRY_RUN:-0}" != 1 ]; then
        echo "error: $ROOT/cache/stl10 exists without manifest.json (interrupted build?): remove it" >&2
        exit 1
    fi
    CACHE_DEP=()
    [ ${#AFTER[@]} -gt 0 ] && CACHE_DEP=(--kill-on-invalid-dep=yes --dependency="afterok:${AFTER[0]}")
    cache_id="$(submit "${SBATCH_OPTS[@]}" "${CACHE_DEP[@]}" --export="$EXPORTS" \
        --output="$RUNS/logs/%x-%j.out" "$REPO/cluster/build_cache.sbatch" --library stl10)"
    echo "cache job:   $cache_id"
    AFTER+=("$cache_id")
fi

# ---------------------------------------------------------------- 2. methods (array)
DEP=()
if [ ${#AFTER[@]} -gt 0 ]; then
    DEP=(--dependency="afterok:$(IFS=:; echo "${AFTER[*]}")")
fi
array_id="$(submit "${SBATCH_OPTS[@]}" "${DEP[@]}" --kill-on-invalid-dep=yes --array="0-$((${#TARGETS[@]} - 1))" \
    --export="$EXPORTS" --output="$RUNS/logs/%x-%A_%a.out" "$REPO/cluster/methods.sbatch")"
echo "methods job: $array_id  (${#TARGETS[@]} tasks: ${TARGETS[*]##*/})"

# ---------------------------------------------------------------- 3. collect
collect_id="$(submit "${SBATCH_OPTS[@]}" --kill-on-invalid-dep=yes --dependency="afterany:$array_id" \
    --export="$EXPORTS" --output="$RUNS/logs/%x-%j.out" "$REPO/cluster/collect.sbatch")"
echo "collect job: $collect_id"

cat <<EOF

Campaign: $RUNS
Follow:   squeue -u \$USER
          tail -f $RUNS/logs/mosaic-methods-${array_id}_0.out
At the end, $RUNS/logs/mosaic-collect-${collect_id}.out ends with the rsync commands, i.e.:
  rsync -avP ${USER:-$(whoami)}@${MOSAIC_LOGIN_HOST:-vulcan.alliancecan.ca}:${RUNS}_light.tar.gz .
EOF
