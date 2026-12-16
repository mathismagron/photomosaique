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

echo "== 4. LPIPS weights -> $TORCH_HOME (compute nodes are offline)"
# 4a. linear layers: shipped inside the PyPI package, but missing from the wheelhouse
#     build. Then they are downloaded from the official repository, sha256-verified.
LPIPS_PKG="$(python -c 'import lpips, os; print(os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1"))')"
LPIPS_DIR="$TORCH_HOME/lpips/v0.1"
declare -A LPIPS_SHA=(
    [alex]=df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0
    [vgg]=a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868
)
for net in alex vgg; do
    if [ -f "$LPIPS_PKG/$net.pth" ]; then
        echo "   $net.pth: in the lpips package"
        continue
    fi
    mkdir -p "$LPIPS_DIR"
    f="$LPIPS_DIR/$net.pth"
    if [ ! -f "$f" ] || [ "$(sha256sum "$f" | cut -d' ' -f1)" != "${LPIPS_SHA[$net]}" ]; then
        curl -sS -L --fail --retry 3 -o "$f.part" \
            "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/$net.pth"
        mv "$f.part" "$f"
    fi
    got="$(sha256sum "$f" | cut -d' ' -f1)"
    if [ "$got" != "${LPIPS_SHA[$net]}" ]; then echo "FAIL sha256 of $f: $got"; exit 1; fi
    echo "   $net.pth: downloaded to $LPIPS_DIR (sha256 ok)"
done

# 4b. AlexNet / VGG16 backbones (torchvision, ImageNet), loaded the way the jobs load them
cd "$REPO"
python - <<'PY'
import warnings
warnings.simplefilter("ignore")
import torch, torchvision, kornia
from mosaic.perceptual import LPIPSJudge
for net in ("alex", "vgg"):
    LPIPSJudge(net, "cpu")
    print("   LPIPS-" + net, "ok")
print("ok  torch", torch.__version__, "(CUDA", torch.version.cuda, ") torchvision", torchvision.__version__,
      " kornia", kornia.__version__)
PY
ls "$TORCH_HOME/hub/checkpoints"

echo
echo "Env ready. Next, from the login node (checks run on a GPU node, ~5 min):"
echo "  bash $REPO/cluster/submit_all.sh --account=<compte>"
echo "or the checks alone:"
echo "  sbatch --account=<compte> $REPO/cluster/check_env.sbatch"
