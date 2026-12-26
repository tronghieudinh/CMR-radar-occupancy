"""Known-answer tests for make_numbers."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import make_numbers as M  # noqa: E402

CSV = """run,tier,alpha,variant,pm,pfa
a,record,0.08,V1,0.04,0.50
b,record,0.08,V1,0.06,0.70
a,record,0.10,V1,0.09,0.20
a,sub15,0.08,V1,0.05,0.30
a,record,0.08,V4,0.01,0.90
"""


def spec(**kw):
    e = dict(name="x", csv="r/*.csv", where={"variant": "V1", "tier": "record", "alpha": 0.08}, column="pfa", agg="mean")
    e.update(kw)
    return [e]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "r_20260101.csv").write_text("run,tier,alpha,variant,pm,pfa\nz,record,0.08,V1,9,9\n")
    (tmp_path / "r" / "r_20260102.csv").write_text(CSV)       # the last file in sorted order is used
    return str(tmp_path)


def test_mean_min_max_count_and_divide(root):
    lines, used, miss = M.build(spec(), root, "registered")
    assert lines == ["\\expandafter\\def\\csname n@x\\endcsname{0.6}"] and not miss and used[0].endswith("r_20260102.csv")
    for agg, want in (("min", "0.5"), ("max", "0.7"), ("count", "2")):
        assert M.build(spec(agg=agg), root, "registered")[0][0].endswith("{" + want + "}")
    l, _, _ = M.build(spec(column="pm", divide_by="alpha"), root, "registered")
    assert l[0].endswith("{0.625}")                           # mean of 0.04/0.08 and 0.06/0.08 = (0.5 + 0.75) / 2


def test_format_and_filters(root):
    l, _, _ = M.build(spec(fmt="{:.2f}", where={"variant": "V4"}), root, "registered")
    assert l[0].endswith("{0.90}")
    _, _, miss = M.build(spec(where={"variant": "none"}), root, "registered")
    assert miss and miss[0][0] == "x"


def test_missing_file_is_reported_not_silent(root):
    _, _, miss = M.build(spec(csv="nowhere/*.csv"), root, "registered")
    assert miss and "no file" in miss[0][1]


def test_pilot_entries_need_the_pilot_stage(root):
    s = spec(stage="pilot")
    assert M.build(s, root, "registered")[0] == []
    assert len(M.build(s, root, "pilot")[0]) == 1


def test_bootstrap_interval_brackets_the_mean(root):
    lo = float(M.build(spec(agg="boot_lo"), root, "registered")[0][0].split("{")[-1].rstrip("}"))
    hi = float(M.build(spec(agg="boot_hi"), root, "registered")[0][0].split("{")[-1].rstrip("}"))
    assert 0.5 <= lo <= 0.6 <= hi <= 0.7


def test_bad_and_duplicate_names_are_errors(root):
    with pytest.raises(ValueError):
        M.build(spec(name="a b"), root, "registered")
    with pytest.raises(ValueError):
        M.build(spec() + spec(), root, "registered")


def test_median_differs_from_mean(root):
    """Four rows with pfa 0.50, 0.70, 0.20, 0.30: median 0.4 (mean would be 0.425)."""
    l, _, _ = M.build(spec(agg="median", where={"variant": "V1"}, fmt="{:.3f}"), root, "registered")
    assert l[0].endswith("{0.400}")


def test_pilot_sources_are_marked_validation_only():
    assert M.source_comment("/r/results/pilots_20261224/x_val.csv", "/r").endswith("(validation sweep only, not a test result)")
    assert M.source_comment("/r/results/registered/x.csv", "/r") == "%   results/registered/x.csv"


def test_negative_value_gets_a_true_minus_sign(root):
    """A negative result is written as a math minus that stays with its digits (same as text_numbers.py)."""
    l, _, _ = M.build(spec(column="pm", fmt="{:.2f}", where={"variant": "V4"}), root, "registered")
    assert l[0].endswith("{0.01}")                              # positive stays plain
    csv = root + "/r/r_20260103.csv"
    with open(csv, "w") as f:                                   # overwrite-ok: new file in a temporary test directory
        f.write("run,tier,alpha,variant,pm,pfa\na,record,0.08,V1,-0.04,0.5\n")
    l, _, _ = M.build(spec(column="pm", fmt="{:.2f}"), root, "registered")
    assert l[0].endswith("{\\mbox{$-$0.04}}")
