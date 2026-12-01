#!/usr/bin/env bash
# Create an isolated environment for this skill and install requirements.txt into it, so the
# skill's numpy/torch/scanpy versions never clash with packages already on the machine.
# Usage: bash scripts/setup_env.sh [env_dir]        (default: .venv in the skill folder)
#        PYTHON=python3.11 bash scripts/setup_env.sh  (pick the interpreter; torch may lack wheels for the newest Python)
set -euo pipefail
cd "$(dirname "$0")/.."
ENV="${1:-.venv}"
[ -x "$ENV/bin/python" ] || "${PYTHON:-python3}" -m venv "$ENV"
"$ENV/bin/python" -m pip install -q --upgrade pip
"$ENV/bin/python" -m pip install -r requirements.txt
"$ENV/bin/python" -m pip check   # fails loudly on version conflicts (e.g. a package built for another numpy major)
"$ENV/bin/python" -c "import numpy, torch, scanpy, gseapy, anndata; print('env ok: numpy', numpy.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
echo "activate with: source $ENV/bin/activate"
