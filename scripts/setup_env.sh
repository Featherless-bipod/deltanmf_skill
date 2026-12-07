#!/usr/bin/env bash
# Create the skill's environment and install requirements.txt into it. The venv reuses packages already installed
# in $PYTHON (base Python, conda env, cluster module), so pip only downloads what is missing or incompatible; anything
# it installs goes into the venv, never into $PYTHON itself.
# Usage: bash scripts/setup_env.sh [env_dir]        (default: .venv in the skill folder)
#        PYTHON=python3.11 bash scripts/setup_env.sh  (pick the interpreter; torch may lack wheels for the newest Python)
#        PYTHON=$(conda run -n myenv which python) bash scripts/setup_env.sh   (reuse a conda env's packages)
#        ISOLATED=1 bash scripts/setup_env.sh         (fresh venv that ignores installed packages: downloads everything)
set -euo pipefail
cd "$(dirname "$0")/.."
ENV="${1:-.venv}"
SHARE=--system-site-packages
[ "${ISOLATED:-0}" = 1 ] && SHARE=
[ -x "$ENV/bin/python" ] || "${PYTHON:-python3}" -m venv $SHARE "$ENV"
"$ENV/bin/python" -m pip install -q --upgrade pip
"$ENV/bin/python" -m pip install -r requirements.txt
"$ENV/bin/python" -m pip check   # fails loudly on version conflicts (e.g. a package built for another numpy major)
"$ENV/bin/python" -c "import numpy, torch, scanpy, gseapy, anndata; print('env ok: numpy', numpy.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
echo "activate with: source $ENV/bin/activate"
