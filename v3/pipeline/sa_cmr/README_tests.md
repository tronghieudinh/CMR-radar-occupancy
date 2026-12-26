# Running the tests of the v3 pipeline

`./run_tests.sh` runs every test with an interpreter that has PyTorch (`~/pytorch_env`, with scipy, pytest and pyyaml taken from the
project venv through `PYTHONPATH`) and fails if any test is skipped. Do not report results of `python3 -m pytest` alone: the project venv
has no torch, so the tests of the LTS baseline and of the registered RADIal driver are skipped there (they pass here).
Last full run (2026-12-24): 91 passed, 0 skipped, 2 min 39 s on the writing machine (aarch64).
