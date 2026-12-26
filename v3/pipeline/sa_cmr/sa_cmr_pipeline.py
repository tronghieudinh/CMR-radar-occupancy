"""Glue between stored logits and the calibration core: vehicle points to grid cells, unit assembly, candidate grids, online loop.

Purpose : run the SA-CMR rules of sa_cmr_core on stored network outputs (formerly "pseudocode_tichhop_chay tren Logits .py").
Input   : logits and labels per frame, vehicle points, the registered defaults of v3/plan/config_prereg.yaml.
Output  : calibrated thresholds and the online threshold sequences; no files are written by importing it.
Note    : registered file of design v3.
"""
# sa_cmr_pipeline.py
# Glue that runs on logits, ALIGNED with sa_cmr_core.py (located in v3/plan):
#   - every core computation (weights, loss curve, CRC, sub-block, unclipped ACI, Mode 2 trigger)
#     calls sa_cmr_core directly; this file is only the glue (vehicle point -> grid cell, unit assembly,
#     candidate grid, online loop).
#   - default parameters come from config_prereg.yaml (radial): k_edge 2, mu 0.5, beta 0.5, c_min 2,
#     L_sub 20, gap 15 (main tier 2; g=10 is the sensitivity), M_max None, drop_short, unit_level record (main tier), G 1600,
#     rho_safe 2.2, eta 0.02, k_hold 40.
#   - ACI does NOT clip q (Theorem 3); the class UnclippedDelayedCounterfactualACI keeps the delay queue.
# Input logits format: val_logits.npy float32 [N,H,W] (row 0 = nearest), val_labels.npy
# uint8 [N,H,W], frame_ids_val.txt. Score s = logit (invariant to strictly increasing maps).
import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plan"))
from sa_cmr_core import (  # noqa: E402
    SensorHealthGate,
    UnclippedDelayedCounterfactualACI,
    UnsupervisedShiftTrigger,
    build_gapped_subblocks,
    compute_beta_safe_weights,
    crc_select_threshold,
    calibrate_dual_label_joint,
    extract_vehicle_max_scores,
    frame_safe_loss_curve,
)

# ---------------------------------------------------------------------
# Glue: geometry, vehicle points, unit groups, candidate grid
# ---------------------------------------------------------------------

def make_range_grid(r_centers: np.ndarray, width: int) -> np.ndarray:
    """range_m (H, W) from the range centers per row (H,), row 0 = nearest (matches the core)."""
    return np.repeat(np.asarray(r_centers, dtype=np.float64)[:, None], width, axis=1)


def radial_points_to_rc(veh_points_ra, shape: Tuple[int, int], dr: float = 0.402,
                        dphi: float = 0.4, r_max: float = 50.0) -> np.ndarray:
    """RADIal vehicle point (R m, A deg) -> (row, col) with s=-1: r=floor(R/dr), c=floor(112-A/dphi)."""
    H, W = shape
    out = []
    for R, A in (veh_points_ra if veh_points_ra is not None else []):
        if R > r_max:
            continue
        r, c = int(np.floor(R / dr)), int(np.floor(112.0 - A / dphi))
        if 0 <= r < H and 0 <= c < W:
            out.append((r, c))
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def recording_slices(rec_ids: Sequence) -> List[Tuple[int, int]]:
    """(start, end) of each recording in the frame array sorted by recording and then time."""
    rec_ids = list(rec_ids)
    slices, seen, start = [], set(), 0
    for i in range(1, len(rec_ids) + 1):
        if i == len(rec_ids) or rec_ids[i] != rec_ids[start]:
            if rec_ids[start] in seen:
                raise ValueError("frames of one recording are not contiguous: sort by (recording, time)")
            seen.add(rec_ids[start])
            slices.append((start, i))
            start = i
    return slices


def make_units(rec_ids: Sequence, L_sub: int, gap: int, M_max: Optional[int],
               unit_level: str = "record", drop_short: bool = True) -> List[Tuple[int, int]]:
    """Calibration units, returns (start, end) by global frame index.
    unit_level="record": one unit per recording (main tier, exchangeable between recordings with a guarantee).
    unit_level="subblock": sub-block with buffer (secondary tier, practical); drop_short drops blocks < L_sub frames
    (equal-length assumption of Theorem 2). gap=0, M_max=None for adjacent blocks (Boreas)."""
    sl = recording_slices(rec_ids)
    if unit_level == "record":
        return list(sl)
    blocks = build_gapped_subblocks([e - s for s, e in sl], L_sub, gap, M_max)
    out = [(sl[r][0] + a, sl[r][0] + b) for r, a, b in blocks]
    return [(a, b) for a, b in out if b - a == L_sub] if drop_short else out


def build_candidate_grid(scores_list, w_list, G: int) -> np.ndarray:
    """Candidate grid Gamma: -inf and G quantiles of the scores at the cells with weight > 0 (pooled over all frames).
    It is a symmetric function of the labeled frames, so it meets the data-dependent Gamma assumption of the Lean proofs."""
    pooled = [s[w > 0] for s, w in zip(scores_list, w_list)]
    pooled = np.concatenate(pooled) if pooled else np.empty(0)
    if pooled.size == 0:
        return np.array([-np.inf])
    q = np.unique(np.quantile(pooled, np.linspace(0.0, 1.0, G)))
    return np.concatenate(([-np.inf], q))


def _joint(safe_units, Gs, alpha_safe, veh_units, Gv, alpha_veh):
    """Calls the core: safe branch on all units, vehicle branch only on units with vehicles."""
    if veh_units is None:
        g = crc_select_threshold(safe_units, Gs, alpha_safe)
        return dict(gamma_safe=g, gamma_veh=np.inf, gamma_joint=g)
    return calibrate_dual_label_joint(
        safe_units, Gs, alpha_safe,
        veh_units, np.ones(veh_units.shape[0], dtype=bool), Gv, alpha_veh)


# ---------------------------------------------------------------------
# Offline calibration on validation
# ---------------------------------------------------------------------

def calibrate_dual_label_safety_cmr(
    scores_val, labels_val, rec_ids, r_centers,
    alpha_safe, veh_pts_val=None, alpha_veh=None,
    r_max=50.0, r0=25.0, k_edge=2, mu=0.5, beta=0.5, c_min=2, veh_window=5,
    L_sub=20, gap=15, M_max=None, G=1600, rho_safe=2.2, veh_unit="unit",
    unit_level="record", drop_short=True,
    delta_trig=0.05, k_hold=40, dr=0.402, dphi=0.4,
) -> Dict:
    """scores_val: [N,H,W] logits; labels_val: [N,H,W] occupancy labels; veh_pts_val: list of (R, A) per frame.
    veh_unit: "unit" (same unit as the safe branch) or "record" (whole recording)."""
    N, H, W = scores_val.shape
    range_m = make_range_grid(r_centers, W)
    wcfg = dict(r_max=r_max, r0=r0, k_edge=k_edge, mu=mu, beta=beta, c_min=c_min)

    # 1. Safe branch: effective weights -> frame loss curve -> mean per unit
    w_eff = [compute_beta_safe_weights(y, range_m, **wcfg)[0] for y in labels_val]
    Gs = build_candidate_grid(scores_val, w_eff, G)                  # Gs[0] = -inf
    frame_loss = np.stack([frame_safe_loss_curve(s, w, Gs) for s, w in zip(scores_val, w_eff)])
    units = make_units(rec_ids, L_sub, gap, M_max, unit_level, drop_short)
    safe_units = np.stack([frame_loss[a:b].mean(axis=0) for a, b in units])

    # 2. Vehicle branch (only with vehicle point labels): units without a vehicle are dropped (conditioning |V| >= 1)
    veh_units = Gv = None
    if veh_pts_val is not None and alpha_veh is not None:
        v_frame = [extract_vehicle_max_scores(s, radial_points_to_rc(vp, (H, W), dr, dphi, r_max), veh_window)
                   for s, vp in zip(scores_val, veh_pts_val)]
        spans = units if veh_unit == "unit" else recording_slices(rec_ids)
        v_units = [np.concatenate(v_frame[a:b]) if b > a else np.empty(0) for a, b in spans]
        v_units = [u for u in v_units if u.size > 0]
        allv = np.concatenate(v_units) if v_units else np.empty(0)
        Gv = np.concatenate(([-np.inf], np.unique(allv)))
        veh_units = (np.stack([np.searchsorted(np.sort(u), Gv, side="left") / u.size for u in v_units])
                     if v_units else np.zeros((0, Gv.size)))

    nom = _joint(safe_units, Gs, alpha_safe, veh_units, Gv, alpha_veh)
    fb = _joint(safe_units, Gs, alpha_safe / rho_safe, veh_units, Gv,
                None if alpha_veh is None else alpha_veh / rho_safe)

    # 3. Mode 2: unlabeled shift trigger, per-frame features (as in the core)
    feats = np.stack([UnsupervisedShiftTrigger.extract_features(1.0 / (1.0 + np.exp(-s)), s)
                      for s in scores_val])
    trigger = UnsupervisedShiftTrigger.fit(feats, delta_trig=delta_trig, k_hold=k_hold)

    return dict(gamma_nom=nom["gamma_joint"], gamma_fb=fb["gamma_joint"],
                gamma_safe=nom["gamma_safe"], gamma_veh=nom["gamma_veh"],
                Gamma_safe=Gs, Gamma_veh=Gv, trigger=trigger, range_m=range_m, wcfg=wcfg,
                veh_window=veh_window, veh_map=dict(dr=dr, dphi=dphi, r_max=r_max),
                n_units=len(units), n_veh_units=0 if veh_units is None else veh_units.shape[0])


# ---------------------------------------------------------------------
# Online loop: Mode 1 (unclipped ACI, delayed labels) + Mode 2 (fallback)
# ---------------------------------------------------------------------

@dataclass
class Frame:
    scores: np.ndarray                      # [H,W] logits
    gt_occ: np.ndarray                      # [H,W] occupancy label (used only after the Delta delay in real deployment)
    veh_ra: Optional[Sequence] = None       # vehicle points (R, A) of the frame


def run_online_dual_label(stream: Iterator[Frame], state: Dict, alpha_safe: float,
                          alpha_veh: Optional[float] = None, eta_safe: float = 0.02,
                          eta_veh: float = 0.02, delay: int = 10,
                          gate: Optional[SensorHealthGate] = None):
    """Generates (obstacle mask, output threshold, binding branch) for each frame.
    gate: SensorHealthGate.fit(...) learned ONLY on train. The label of frame t only enters the delay queue
    and updates q only after `delay` frames; the threshold issued at t is always computed before the update."""
    use_veh = alpha_veh is not None and state["Gamma_veh"] is not None and np.isfinite(state["gamma_veh"])
    aci = UnclippedDelayedCounterfactualACI(
        gammas_safe=state["Gamma_safe"], alpha_safe=alpha_safe, eta_safe=eta_safe,
        gamma_safe_init=state["gamma_safe"], delay=delay,
        gammas_veh=state["Gamma_veh"] if use_veh else None,
        alpha_veh=alpha_veh if use_veh else None, eta_veh=eta_veh,
        gamma_veh_init=state["gamma_veh"] if use_veh else np.inf)
    trig, range_m, vm = state["trigger"], state["range_m"], state["veh_map"]
    trig.hold_counter = 0

    for fr in stream:
        s = fr.scores
        # Mode 2: unlabeled features of the current frame, hysteresis k_hold
        feat = UnsupervisedShiftTrigger.extract_features(1.0 / (1.0 + np.exp(-s)), s)
        active, _ = trig.update(feat)

        w_eff, valid_safe = compute_beta_safe_weights(fr.gt_occ, range_m, **state["wcfg"])
        health_ok = True if gate is None else gate.is_healthy(fr.gt_occ, range_m)
        v_scores = extract_vehicle_max_scores(
            s, radial_points_to_rc(fr.veh_ra, s.shape, vm["dr"], vm["dphi"], vm["r_max"]),
            state["veh_window"]) if use_veh else None

        th = aci.step(s, w_eff, valid_safe, health_ok, v_scores,
                      mode2_fallback_gamma=state["gamma_fb"] if active else None)
        g_out = th["gamma_out"]
        yield (s >= g_out), g_out, ("veh" if th["gamma_veh"] < th["gamma_safe"] else "safe")
