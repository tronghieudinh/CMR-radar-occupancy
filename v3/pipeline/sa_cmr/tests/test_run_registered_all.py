"""Tests of the guards and the command plan of run_registered_all.sh in a temporary frozen repository."""
import os
import shutil
import subprocess

import make_freeze_manifest as M

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "run_registered_all.sh")


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout.strip()


def frozen_repo(tmp_path, tag="v3-freeze-test"):
    r = tmp_path / "repo"
    for rel, text in {"v3/plan/DESIGN_TN1_TN6.md": "d", "v3/plan/config_prereg.yaml": "c", "v3/plan/sa_cmr_core.py": "k",
                      "v3/pipeline/sa_cmr/sa_cmr_pipeline.py": "p", "v3/pipeline/sa_cmr/driver.py": "x"}.items():
        p = r / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    shutil.copy(SCRIPT, r / "v3/pipeline/sa_cmr/run_registered_all.sh")
    git(r, "init", "-q"); git(r, "config", "user.email", "a@b"); git(r, "config", "user.name", "t")
    with open(r / "v3/plan/FREEZE_MANIFEST.sha256", "w") as fh:
        fh.write("\n".join(M.manifest_lines(str(r))) + "\n")
    git(r, "add", "-A"); git(r, "commit", "-q", "-m", "freeze"); git(r, "tag", tag)
    return r


def run(r, **env):
    e = dict(os.environ, FREEZE_TAG="v3-freeze-test", REG_DRY="1", ROOT=str(r / "root"), DATA=str(r / "data"), STATE=str(r / "state"),
             OUT=str(r / "out"), PY="python3", JOBS="4")
    e.update(env)
    return subprocess.run(["bash", str(r / "v3/pipeline/sa_cmr/run_registered_all.sh")], env=e, capture_output=True, text=True)


def test_dry_run_plans_every_step_in_order(tmp_path):
    r = frozen_repo(tmp_path)
    p = run(r)
    assert p.returncode == 0, p.stdout + p.stderr
    steps = [ln.split("]")[0].split("[")[1] for ln in p.stdout.splitlines() if ln.startswith("DRY[")]
    assert steps == ["tn1", "radial", "radial_tn3_tn5", "radial_full", "radial_splits", "boreas_tn3", "boreas_tn4", "boreas_tn5"]
    plan = p.stdout
    assert plan.count("--freeze_tag v3-freeze-test") == 7 and "--tn1" in plan and plan.count("seed2030") >= 3


def test_guards_refuse_a_missing_tag_a_dirty_tree_and_a_changed_file(tmp_path):
    r = frozen_repo(tmp_path)
    assert run(r, FREEZE_TAG="no-such-tag").returncode == 2
    (r / "v3/pipeline/sa_cmr/driver.py").write_text("changed")
    p = run(r)
    assert p.returncode == 2 and "not clean" in p.stdout
    git(r, "add", "-A"); git(r, "commit", "-q", "-m", "after the freeze")          # HEAD moves past the tag
    assert run(r).returncode == 2


def test_manifest_mismatch_is_refused_even_when_git_is_clean(tmp_path):
    r = frozen_repo(tmp_path)
    (r / "v3/plan/FREEZE_MANIFEST.sha256").write_text("0" * 64 + "  v3/plan/config_prereg.yaml\n")
    git(r, "add", "-A"); git(r, "commit", "-q", "-m", "bad manifest"); git(r, "tag", "-f", "v3-freeze-test")
    p = run(r)
    assert p.returncode == 2 and "manifest" in p.stdout
