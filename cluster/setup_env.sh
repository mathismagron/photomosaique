#!/bin/bash
# Create the photomosaic environment on an Alliance cluster (Vulcan, ...).
# Run once, on a LOGIN node: it only does what needs the internet, which compute
# nodes do not have (packages, LPIPS backbone weights). The checks run afterwards in
# a compute job: cluster/check_env.sbatch (submitted first by submit_all.sh).
#     bash cluster/setup_env.sh
# Alliance rules: module Python, `virtualenv --no-download`, wheels from the Alliance
# wheelhouse (`pip --no-index`); PyPI only for pure-Python packages it lacks.
# Overrides:  MOSAIC_ENV=<dir>   MOSAIC_PY_MODULE=python/3.11   TORCH_HOME=<dir>
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
PY_MODULE="${MOSAIC_PY_MODULE:-python/3.11}"
export TORCH_HOME="${TORCH_HOME:-$HOME/weights/torch}"   # same default in every job

module purge
module load StdEnv/2023 "$PY_MODULE"
echo "python: $(python --version 2>&1)  ($(command -v python))"
[ -x "$ENV_DIR/bin/python" ] || virtualenv --no-download "$ENV_DIR"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip

echo "== 1. wheelhouse packages (one resolver call)"
grep -vE '^\s*(#|$)' "$REPO/cluster/requirements.txt" > "$ENV_DIR/requirements.cluster.txt"
pip install --no-index -r "$ENV_DIR/requirements.cluster.txt"

echo "== 2. kornia, lpips (wheelhouse, else PyPI)"
for pkg in kornia lpips; do
    if pip install --no-index "$pkg"; then
        echo "   $pkg: wheelhouse"
    else
        echo "   $pkg: not in the wheelhouse, installing from PyPI"
        pip install "$pkg"
    fi
done

echo "== 3. faiss-cpu (optional: only if the wheelhouse has it; never built from source)"
if pip install --no-index faiss-cpu 2>/dev/null; then
    echo "   faiss-cpu: wheelhouse"
else
    echo "   faiss-cpu: not available -> exact PyTorch search is used (same results)"
fi

pip install --no-index --no-build-isolation --no-deps -e "$REPO" \
    || echo "WARNING: editable install failed; scripts still run (they add the repo to sys.path)"
pip freeze > "$ENV_DIR/freeze.txt"

echo "== 4. LPIPS backbones -> $TORCH_HOME (compute nodes are offline)"
python - <<'PY'
import warnings
warnings.simplefilter("ignore")
import torch, torchvision, kornia, lpips
for net in ("alex", "vgg"):
    lpips.LPIPS(net=net, verbose=False)
print("ok  torch", torch.__version__, "(CUDA", torch.version.cuda, ") torchvision", torchvision.__version__,
      " kornia", kornia.__version__)
PY
ls "$TORCH_HOME/hub/checkpoints"

echo
echo "Env ready. Next, from the login node (checks run on a GPU node, ~5 min):"
echo "  bash $REPO/cluster/submit_all.sh --account=<compte>"
echo "or the checks alone:"
echo "  sbatch --account=<compte> $REPO/cluster/check_env.sbatch"
