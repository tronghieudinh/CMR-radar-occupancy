"""Known-answer tests for make_freeze_manifest."""
import hashlib

import make_freeze_manifest as M


def make_repo(tmp_path):
    for rel, text in {"v3/plan/DESIGN_TN1_TN6.md": "d", "v3/plan/config_prereg.yaml": "c", "v3/plan/sa_cmr_core.py": "k",
                      "v3/pipeline/sa_cmr/sa_cmr_pipeline.py": "p", "v3/pipeline/sa_cmr/driver.py": "x", "v3/pipeline/sa_cmr/run.sh": "s",
                      "v3/pipeline/sa_cmr/tests/test_x.py": "t", "v3/paper/make_numbers.py": "n", "v3/paper/gen_a_spec.py": "g",
                      "v3/paper/main.tex": "tex"}.items():
        p = tmp_path / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    return str(tmp_path)


def test_manifest_lists_registered_files_and_drivers_but_not_tests_or_text(tmp_path):
    repo = make_repo(tmp_path)
    names = M.files(repo)
    assert "v3/pipeline/sa_cmr/driver.py" in names and "v3/pipeline/sa_cmr/run.sh" in names and "v3/paper/gen_a_spec.py" in names
    assert not any("tests/" in n or n.endswith("main.tex") for n in names)
    assert names == sorted(names) and len(names) == 8


def test_hashes_are_sha256_of_the_contents_and_sha256sum_format(tmp_path):
    repo = make_repo(tmp_path)
    lines = M.manifest_lines(repo)
    want = hashlib.sha256(b"d").hexdigest()
    assert f"{want}  v3/plan/DESIGN_TN1_TN6.md" in lines
    assert all(len(ln.split("  ")[0]) == 64 for ln in lines)
    (tmp_path / "v3/plan/config_prereg.yaml").write_text("changed")
    assert M.manifest_lines(repo) != lines                                   # any change shows
