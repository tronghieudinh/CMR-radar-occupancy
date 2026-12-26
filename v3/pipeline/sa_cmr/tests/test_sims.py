"""Known-answer tests for the TN3/TN4 simulations."""
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sim_tn3_mixing as S3  # noqa: E402


def test_beta_closed_form():
    for lam in (0.5, 0.8, 0.95):
        for g in (0, 1, 5, 20):
            assert abs(S3.beta_two_state(lam, g) - abs(2 * lam - 1) ** g / 2) < 1e-12
    assert S3.beta_two_state(0.5, 3) < 1e-12  # iid: independent


def test_iid_cell_respects_crc_and_bound_is_zero():
    r = S3.run_cell((0.5, 5, 0.08, 400, 1))
    assert r["beta_g"] == 0 and r["bound"] == 0
    assert r["excess"] <= 3 * r["se"]          # exchangeable units: E[L] <= alpha


def test_persistent_cell_bound_not_informative_and_holds():
    r = S3.run_cell((0.99, 0, 0.08, 300, 1))
    assert r["informative_4beta_lt_alpha"] == 0 and r["check_excess_le_bound_plus_3se"] == 1


def test_record_units_are_valid_even_with_recording_effects():
    r = S3.run_cell((0.9, 0, 0.08, 600, 1, 1.0, "record"))
    assert r["n_units"] == 18 and r["unit"] == "record"
    assert r["excess"] <= 3 * r["se"]     # exchangeable recordings: Theorem 1 applies without any beta term
