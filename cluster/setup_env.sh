#!/bin/bash
# Create the photomosaic environment on an Alliance cluster (Vulcan, ...).
# Run once, on a LOGIN node (compute nodes have no internet):
#     bash cluster/setup_env.sh
# Alliance rules: module Python, `virtualenv --no-download`, wheels from the Alliance
# wheelhouse (`pip --no-index`); PyPI only as a fallback, package by package.
# Overrides:  MOSAIC_ENV=<dir>   MOSAIC_PY_MODULE=python/3.11
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${MOSAIC_ENV:-$HOME/envs/photomosaique}"
PY_MODULE="${MOSAIC_PY_MODULE:-python/3.11}"

module purge
module load StdEnv/2023 "$PY_MODULE"
[ -x "$ENV_DIR/bin/python" ] || virtualenv --no-download "$ENV_DIR"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip

grep -vE '^\s*(#|$)' "$REPO/cluster/requirements.txt" | while read -r pkg; do
    pip install --no-index "$pkg" 2>/dev/null \
        || { echo "  $pkg: not in the wheelhouse, installing from PyPI"; pip install "$pkg"; }
done
pip install --no-index --no-build-isolation --no-deps -e "$REPO" \
    || echo "WARNING: editable install failed; scripts still run (they add the repo to sys.path)"
pip freeze > "$ENV_DIR/freeze.txt"

# LPIPS backbones are downloaded now: compute nodes cannot reach the internet.
python - <<'PY'
import torch, faiss, kornia, lpips
for net in ("alex", "vgg"):
    lpips.LPIPS(net=net, verbose=False)
print("ok  torch", torch.__version__, "cuda", torch.version.cuda, " faiss", faiss.__version__,
      " kornia", kornia.__version__)
PY
cd "$REPO" && python -m pytest -q

echo
echo "Env ready. Activate with:"
echo "  module load StdEnv/2023 $PY_MODULE && source $ENV_DIR/bin/activate"
