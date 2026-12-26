#!/bin/bash
# Run the whole test suite of the v3 pipeline with an interpreter that has PyTorch, so no test is skipped.
# Purpose : the project venv has no torch (its `python3 -m pytest` skips the LTS and registered-driver tests that need it);
#           ~/pytorch_env has torch but not scipy, pytest and pyyaml, which are taken from the project venv through PYTHONPATH.
# Input   : optional pytest arguments (default: the tests folder).   Output: pytest report; exit code 1 if a test fails or is skipped.
# Override: TORCH_PY=/path/to/python  VENV_SITE=/path/to/site-packages  (other machines).
set -euo pipefail
cd "$(dirname "$0")"
TORCH_PY="${TORCH_PY:-$HOME/pytorch_env/bin/python}"
VENV_SITE="${VENV_SITE:-$HOME/LearnedRadar/.venv/lib/python3.12/site-packages}"
export PYTHONPATH="$VENV_SITE:/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
"$TORCH_PY" -c "import torch" 2>/dev/null || { echo "no torch in $TORCH_PY"; exit 1; }
out=$("$TORCH_PY" -m pytest -q "${@:-tests}" 2>&1) || { echo "$out" | tail -20; exit 1; }
echo "$out" | tail -3
echo "$out" | grep -qE "[0-9]+ skipped" && { echo "SKIPPED TESTS PRESENT"; exit 1; }
exit 0
