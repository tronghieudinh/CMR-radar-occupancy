# Reproducibility

| Level | What | Needs | Time |
|---|---|---|---|
| 1 | Rebuild the numbers and tables of the paper from the result files, check the freeze manifest | Python, numpy, PyYAML, scipy | seconds |
| 2 | Run the known-answer tests of the code that makes the numbers | Python, PyTorch for part of them | minutes |
| 3 | Rerun the registered evaluation from logits (after freezing your own copy, see `v3/pipeline/sa_cmr/README_registered.md`) | the logits of the networks (your own), 20 CPU cores | about 3.5 hours |
| 4 | Retrain the networks and export the logits | RADIal and Boreas data, one GPU | days |

**Registered run.** Executed once from the frozen commit on a 20-core CPU machine (start and end in `v3/results/registered/REGISTERED_RUN.txt`, logs of every step in `v3/results/registered/logs/`). Steps: invariance, RADIal ablation and baselines, RADIal units and corridor planning, full range and alternative splits, Boreas leave-one-drive-out, Boreas weather streams, Boreas corridor planning.

**What can differ on another machine.** The thresholds and the realized rates come from sorting and counting and are deterministic given the logits. The logits themselves depend on the device: exports of the same network on CPU and on GPU differ by float32 rounding. The learned baseline LTS uses a seeded network trained for six epochs and can differ in the last digits across PyTorch versions.

**Analyses after the registered run** (`v3/results/addenda/`, code `addendum_*.py` and `registered_radial_nearzone.py`) are dated and marked as post hoc in the paper; each was run from code committed before the run, and the result files carry the date of the run.
