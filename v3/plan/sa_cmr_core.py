"""Calibration core of the safety-aware conformal miss-rate control (SA-CMR): losses, thresholds, online control, planning loss.

Purpose : every numerical rule of the paper in one module: the beta-safe loss weights and per-frame loss curves, conformal risk
          control thresholds (finite candidate grid), gapped sub-blocks, the unclipped delayed counterfactual online queue, the
          Mode 2 unlabeled trigger and sensor-health gate, and the corridor reachability losses on a Cartesian grid.
Input   : score maps and binary label grids per frame, loss curves over a fixed grid of candidate thresholds, unit lists.
Output  : weights, loss curves, threshold values or grid indices, boolean masks, and reachability indicators; no files are written.
Note    : registered file of design v3 (see v3/plan/FREEZE_MANIFEST.sha256 after the freeze); comments below are in Vietnamese.
"""
# sa_cmr_core.py
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.ndimage import distance_transform_edt, label as cc_label


# =====================================================================
# 1. LEMMA 1: BETA-FRONT-EDGE WEIGHTS & SAFE LOSS FUNCTION
# =====================================================================

def compute_beta_safe_weights(
    gt_occ: np.ndarray,
    range_m: np.ndarray,
    r_max: float = 50.0,
    r0: float = 25.0,
    k_edge: int = 2,
    mu: float = 0.5,
    beta: float = 0.5,
    c_min: int = 2,
    range_axis: int = 0,
) -> Tuple[np.ndarray, bool]:
    """
    Computes the combined weight matrix W_eff(H, W) of one frame such that:
        L_i^safe(gamma; beta) = sum_{u} W_eff[u] * 1{s[u] < gamma}
    Returns (W_eff, is_valid) with sum(W_eff) == 1.0 when is_valid=True, and 0.0 otherwise.
    Note: range_axis=0 assumes axis 0 increases with range (flip the axis if needed).
    """
    occ = (gt_occ > 0) & (range_m <= r_max)
    w_range = np.exp(-range_m / r0) * (range_m <= r_max)

    # Weights of the whole region L_reg
    w_reg = w_range * occ
    denom_reg = float(w_reg.sum())
    if denom_reg <= 0.0:
        return np.zeros_like(range_m, dtype=np.float64), False
    w_reg_norm = w_reg / denom_reg

    # Extract the mask of the first K_e front cells along each azimuth ray
    occ_r = np.moveaxis(occ, range_axis, 0)  # (R, A)
    cum_occ = np.cumsum(occ_r.astype(np.int32), axis=0)
    front_r = occ_r & (cum_occ <= k_edge)
    front_mask = np.moveaxis(front_r, 0, range_axis)

    # 8-neighbor clusters and normalization by the power beta
    structure_8 = np.ones((3, 3), dtype=np.int32)
    comp_map, n_comp = cc_label(front_mask, structure=structure_8)
    w_edge = np.zeros_like(range_m, dtype=np.float64)
    if n_comp > 0:
        sizes = np.bincount(comp_map.ravel())  # sizes[0] is the background
        valid_ids = np.where(sizes[1:] >= c_min)[0] + 1
        if valid_ids.size > 0:
            size_lut = np.zeros(n_comp + 1, dtype=np.float64)
            size_lut[valid_ids] = sizes[valid_ids].astype(np.float64) ** (-beta)
            w_edge = w_range * size_lut[comp_map]

    denom_edge = float(w_edge.sum())
    if denom_edge > 0.0:
        w_eff = (1.0 - mu) * w_reg_norm + mu * (w_edge / denom_edge)
    else:
        # Fall back to L_reg when no front cluster reaches c_min -> L(+inf) = 1 is kept
        w_eff = w_reg_norm

    return w_eff, True


def frame_safe_loss_curve(
    scores: np.ndarray,
    w_eff: np.ndarray,
    gammas: np.ndarray,
) -> np.ndarray:
    """Fast computation of the curve L_i^safe(gamma) on the whole increasing grid gammas with searchsorted."""
    nz = w_eff > 0.0
    if not np.any(nz):
        return np.zeros(len(gammas), dtype=np.float64)
    s_nz = scores[nz]
    w_nz = w_eff[nz]
    order = np.argsort(s_nz, kind="mergesort")
    s_sorted = s_nz[order]
    w_cum = np.cumsum(w_nz[order])
    # Number of elements with s < gamma -> searchsorted(side='left')
    idx = np.searchsorted(s_sorted, gammas, side="left")
    out = np.zeros(len(gammas), dtype=np.float64)
    pos = idx > 0
    out[pos] = w_cum[idx[pos] - 1]
    return out


def extract_vehicle_max_scores(
    scores: np.ndarray,
    veh_rc: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    """Computes the score s_tilde_{ip} = max_{u in W(p)} s_{iu} for every vehicle in one frame."""
    if veh_rc is None or len(veh_rc) == 0:
        return np.empty(0, dtype=np.float64)
    H, W = scores.shape
    half = window // 2
    vals = np.empty(len(veh_rc), dtype=np.float64)
    for k, (r, c) in enumerate(veh_rc):
        r0, r1 = max(0, int(r) - half), min(H, int(r) + half + 1)
        c0, c1 = max(0, int(c) - half), min(W, int(c) + half + 1)
        vals[k] = float(np.max(scores[r0:r1, c0:c1]))
    return vals


# =====================================================================
# 2. THEOREMS 1 & 2: STANDARD CRC, DUAL-LABEL JOINT & GAPPED SUB-BLOCKS
# =====================================================================

def crc_select_threshold(
    unit_losses: np.ndarray,
    gammas: np.ndarray,
    alpha: float,
) -> float:
    """
    Finite-sample CRC rule on n units.
    unit_losses: shape (n, K) evaluated at gammas (sorted increasingly).
    Returns the largest threshold with (sum(L) + 1) / (n + 1) <= alpha, or -inf if there is none.
    """
    n = unit_losses.shape[0]
    if n == 0 or alpha < 1.0 / (n + 1.0):
        return -np.inf
    upper = (unit_losses.sum(axis=0) + 1.0) / (n + 1.0)
    feasible = np.where(upper <= alpha + 1e-12)[0]
    if feasible.size == 0:
        return -np.inf
    return float(gammas[feasible[-1]])


def calibrate_dual_label_joint(
    safe_unit_losses: np.ndarray,
    gammas_safe: np.ndarray,
    alpha_safe: float,
    veh_unit_losses: np.ndarray,
    veh_unit_has_car: np.ndarray,
    gammas_veh: np.ndarray,
    alpha_veh: float,
) -> Dict[str, float]:
    """
    Theorem 1: dual-label calibration without a Bonferroni factor.
    The safe branch uses all n units; the vehicle branch filters on the condition E_j = 1.
    """
    g_safe = crc_select_threshold(safe_unit_losses, gammas_safe, alpha_safe)
    idx_veh = np.where(veh_unit_has_car)[0]
    g_veh = crc_select_threshold(veh_unit_losses[idx_veh], gammas_veh, alpha_veh)
    g_joint = min(g_safe, g_veh)
    return {
        "gamma_safe": g_safe,
        "gamma_veh": g_veh,
        "gamma_joint": g_joint,
        "n_safe_units": int(safe_unit_losses.shape[0]),
        "n_veh_units": int(idx_veh.size),
        "veh_binding": float(g_veh < g_safe),
    }


def build_gapped_subblocks(
    recording_lengths: Sequence[int],
    subblock_len: int,
    gap_frames: int,
    max_per_rec: Optional[int] = None,
) -> List[Tuple[int, int, int]]:
    """
    Theorem 2: builds the list of sub-blocks (rec_idx, start_frame, end_frame)
    with at least gap_frames frames discarded between two consecutive sub-blocks (lag >= gap_frames + 1).
    """
    blocks: List[Tuple[int, int, int]] = []
    stride = subblock_len + gap_frames
    for r_idx, T in enumerate(recording_lengths):
        starts = list(range(0, max(0, T - subblock_len + 1), stride))
        if not starts:
            # Recording shorter than one sub-block: skipped (a shorter block would break the equal-length
            # assumption of Theorem 2). The caller reports which recordings produced no unit.
            continue
        if max_per_rec is not None and len(starts) > max_per_rec:
            # Spread the blocks evenly over the recording to maximize the real buffer
            pick = np.linspace(0, len(starts) - 1, max_per_rec, dtype=int)
            starts = [starts[i] for i in pick]
        for s in starts:
            blocks.append((r_idx, s, s + subblock_len))
    return blocks


# =====================================================================
# 3. THEOREM 3: UNCLIPPED DELAYED COUNTERFACTUAL ACI + HEALTH GATE + MODE 2
# =====================================================================

def _gamma_from_q(q: float, gammas_finite: np.ndarray) -> float:
    """Saturating threshold map of the unclipped virtual queue q_t (Theorem 3)."""
    if q <= 0.0:
        return -np.inf
    if q >= 1.0:
        return np.inf
    idx = min(int(np.floor(q * len(gammas_finite))), len(gammas_finite) - 1)   # q in (0,1): every grid point is reachable
    return float(gammas_finite[idx])


def _warm_start_q(gamma_init: float, gammas_finite: np.ndarray) -> float:
    """q whose threshold map returns the grid point at gamma_init (cell centre, so the lowest and highest finite points are kept)."""
    if len(gammas_finite) == 0:
        raise ValueError("empty candidate grid")
    if not np.isfinite(gamma_init):
        return 0.0 if gamma_init < 0 else 1.0
    pos = min(int(np.searchsorted(gammas_finite, gamma_init, side="left")), len(gammas_finite) - 1)
    return float((pos + 0.5) / len(gammas_finite))


@dataclass
class SensorHealthGate:
    """Lidar health gate, learned only on the training set (keeps snow from breaking ACI)."""
    low_ratio: float
    high_ratio: float
    near_range_m: float = 15.0

    @classmethod
    def fit(cls, train_near_occ_ratios: np.ndarray, q_low: float = 0.005, q_high: float = 0.995, near_range_m: float = 15.0):
        return cls(
            low_ratio=float(np.quantile(train_near_occ_ratios, q_low)),
            high_ratio=float(np.quantile(train_near_occ_ratios, q_high)),
            near_range_m=near_range_m,
        )

    def is_healthy(self, gt_occ: np.ndarray, range_m: np.ndarray) -> bool:
        near = range_m <= self.near_range_m
        if not np.any(near):
            return False
        ratio = float(np.mean(gt_occ[near] > 0))
        return (self.low_ratio <= ratio <= self.high_ratio)


class UnclippedDelayedCounterfactualACI:
    """
    Theorem 3: two-branch unclipped counterfactual tracker q_t with label delay Delta.
    Gives a long-run risk of O(1/T) for the safe and vehicle branches at once under arbitrary shift.
    """
    def __init__(
        self,
        gammas_safe: np.ndarray,
        alpha_safe: float,
        eta_safe: float,
        gamma_safe_init: float,
        delay: int = 0,
        gammas_veh: Optional[np.ndarray] = None,
        alpha_veh: Optional[float] = None,
        eta_veh: float = 0.02,
        gamma_veh_init: float = np.inf,
    ):
        self.gammas_safe = np.sort(gammas_safe[np.isfinite(gammas_safe)])
        self.alpha_safe = float(alpha_safe)
        self.eta_safe = float(eta_safe)
        self.q_safe = _warm_start_q(gamma_safe_init, self.gammas_safe)

        self.use_veh = gammas_veh is not None and alpha_veh is not None
        if self.use_veh:
            self.gammas_veh = np.sort(gammas_veh[np.isfinite(gammas_veh)])
            self.alpha_veh = float(alpha_veh)
            self.eta_veh = float(eta_veh)
            self.q_veh = _warm_start_q(gamma_veh_init, self.gammas_veh)
        else:
            self.q_veh = 1.0

        self.delay = int(delay)
        self.buffer: deque = deque()

    def current_thresholds(self, mode2_fallback_gamma: Optional[float] = None) -> Dict[str, float]:
        g_safe = _gamma_from_q(self.q_safe, self.gammas_safe)
        g_veh = _gamma_from_q(self.q_veh, self.gammas_veh) if self.use_veh else np.inf
        g_out = min(g_safe, g_veh)
        if mode2_fallback_gamma is not None:
            g_out = min(g_out, float(mode2_fallback_gamma))
        return {"gamma_safe": g_safe, "gamma_veh": g_veh, "gamma_out": g_out}

    def step(
        self,
        scores: np.ndarray,
        w_eff: np.ndarray,
        valid_safe: bool,
        health_ok: bool,
        veh_max_scores: Optional[np.ndarray] = None,
        mode2_fallback_gamma: Optional[float] = None,
    ) -> Dict[str, float]:
        th = self.current_thresholds(mode2_fallback_gamma=mode2_fallback_gamma)
        g_safe, g_veh = th["gamma_safe"], th["gamma_veh"]

        # Counterfactual loss (evaluated at the internal threshold of each branch itself!)
        if valid_safe and health_ok:
            if np.isposinf(g_safe):
                l_safe_cf = 1.0
            elif np.isneginf(g_safe):
                l_safe_cf = 0.0
            else:
                l_safe_cf = float(np.sum(w_eff[scores < g_safe]))
        else:
            l_safe_cf = np.nan

        valid_veh = self.use_veh and health_ok and (veh_max_scores is not None) and (len(veh_max_scores) > 0)
        if valid_veh:
            if np.isposinf(g_veh):
                l_veh_cf = 1.0
            elif np.isneginf(g_veh):
                l_veh_cf = 0.0
            else:
                l_veh_cf = float(np.mean(veh_max_scores < g_veh))
        else:
            l_veh_cf = np.nan

        self.buffer.append((valid_safe and health_ok, l_safe_cf, valid_veh, l_veh_cf))

        # Update only when the Delta-delayed feedback has arrived (DO NOT CLIP q_t!)
        if len(self.buffer) > self.delay:
            ok_s, ls, ok_v, lv = self.buffer.popleft()
            if ok_s:
                self.q_safe += self.eta_safe * (self.alpha_safe - ls)
            if ok_v:
                self.q_veh += self.eta_veh * (self.alpha_veh - lv)

        th["q_safe"] = self.q_safe
        th["q_veh"] = self.q_veh
        return th


class UnsupervisedShiftTrigger:
    """Mode 2: unlabeled multi-feature shift trigger + hysteresis."""
    def __init__(self, mean_vec: np.ndarray, inv_cov: np.ndarray, tau_d: float, k_hold: int = 40):
        self.mean_vec = mean_vec
        self.inv_cov = inv_cov
        self.tau_d = float(tau_d)
        self.k_hold = int(k_hold)
        self.hold_counter = 0

    @staticmethod
    def extract_features(probs: np.ndarray, logits: np.ndarray, bg_power: Optional[float] = None) -> np.ndarray:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        ent = float(np.mean(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))))
        q10, q50, q90 = np.quantile(logits, [0.10, 0.50, 0.90])
        feats = [ent, float(q10), float(q50), float(q90)]
        if bg_power is not None:
            feats.append(float(bg_power))
        return np.array(feats, dtype=np.float64)

    @staticmethod
    def _mahalanobis(feats, mu, inv_cov):
        diff = feats - mu
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))

    @classmethod
    def fit(cls, val_feature_matrix: np.ndarray, delta_trig: float = 0.05, k_hold: int = 40, cross_fit: bool = False, folds: int = 10):
        """cross_fit=True: tau_D is the conformal quantile of distances of each frame to a model (mean, covariance) fitted on
        the OTHER `folds` - 1 contiguous folds, which removes most of the downward bias of the in-sample distances (tested
        in tests/test_sa_cmr_core.py); the stored (mean, covariance) use all frames. Two folds are too coarse: the
        half-sample models overestimate the distance and make the trigger conservative."""
        F = val_feature_matrix
        mu = F.mean(axis=0)
        reg = 1e-5 * np.eye(F.shape[1])
        inv_cov = np.linalg.inv(np.cov(F, rowvar=False) + reg)
        if cross_fit and len(F) >= 2 * folds:
            edges = np.linspace(0, len(F), folds + 1).astype(int)
            parts = []
            for a, b in zip(edges[:-1], edges[1:]):
                rest = np.concatenate([F[:a], F[b:]])
                parts.append(cls._mahalanobis(F[a:b], rest.mean(axis=0), np.linalg.inv(np.cov(rest, rowvar=False) + reg)))
            d_val = np.concatenate(parts)
        else:
            d_val = cls._mahalanobis(F, mu, inv_cov)
        n = len(d_val)
        level = min(1.0, np.ceil((n + 1) * (1.0 - delta_trig)) / n)
        tau_d = float(np.quantile(d_val, level, method="higher"))
        return cls(mu, inv_cov, tau_d, k_hold=k_hold)

    def update(self, feat_t: np.ndarray) -> Tuple[bool, float]:
        diff = feat_t - self.mean_vec
        d_t = float(np.sqrt(diff @ self.inv_cov @ diff))
        if d_t > self.tau_d:
            self.hold_counter = self.k_hold
        elif self.hold_counter > 0:
            self.hold_counter -= 1
        return (self.hold_counter > 0), d_t


# =====================================================================
# 4. THEOREM 4: CORRIDOR-RESTRICTED & GOAL-CONSISTENT REACHABILITY
# =====================================================================

_NEIGHBORS_ASTAR = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
# Directed forward-biased lattice graph (axis 0 = forward): one row ahead, lateral offset up to 2 cells (up to 63 deg per
# 0.5 m step, a graph for the reachability loss, not a kinematic model). "lattice1" restricts the offset to 1 cell (45 deg).
_NEIGHBORS_LATTICE_FWD = [(1, dy) for dy in (-2, -1, 0, 1, 2)]
_NEIGHBORS_LATTICE_FWD_1 = [(1, dy) for dy in (-1, 0, 1)]


def _bfs_reachable(
    free_mask: np.ndarray,
    seed_mask: np.ndarray,
    neighbors: Sequence[Tuple[int, int]],
    no_corner_cutting: bool = False,
) -> np.ndarray:
    H, W = free_mask.shape
    visited = np.zeros((H, W), dtype=bool)
    seeds = np.argwhere(seed_mask & free_mask)
    q = deque()
    for r, c in seeds:
        visited[r, c] = True
        q.append((int(r), int(c)))
    while q:
        r, c = q.popleft()
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and free_mask[nr, nc] and not visited[nr, nc]:
                if no_corner_cutting and dr != 0 and dc != 0 and not (free_mask[r + dr, c] and free_mask[r, c + dc]):
                    continue                      # a diagonal step needs both orthogonal cells free
                visited[nr, nc] = True
                q.append((nr, nc))
    return visited


def corridor_reachability_loss(
    scores_cart: np.ndarray,
    gt_occ_cart: np.ndarray,
    corridor_K: np.ndarray,
    start_S: np.ndarray,
    goal_G: Optional[np.ndarray],
    gamma: float,
    res_m: float = 0.5,
    d_min_m: float = 0.0,
    planner_type: str = "astar",
    no_corner_cutting: bool = False,
) -> Tuple[int, int]:
    """
    Theorem 4: returns (H_K, H_KG) computed on the EXACT Cartesian grid and the adjacency graph N of the planner.
    corridor_K, start_S, goal_G must be independent of scores_cart and gt_occ_cart.
    """
    if np.isneginf(gamma) or not np.any(gt_occ_cart > 0):
        return 0, 0                               # everything masked, or no obstacle at all: no missed obstacle can be reached

    # Dilate the obstacles by the clearance d_min
    if d_min_m > 0.0:
        dist = distance_transform_edt(~(gt_occ_cart > 0)) * res_m
        obs_dilated = (dist <= d_min_m) & corridor_K
    else:
        obs_dilated = (gt_occ_cart > 0) & corridor_K

    free_K = corridor_K & (scores_cart < gamma)
    if planner_type == "astar":
        fwd_nb = _NEIGHBORS_ASTAR
        rev_nb = _NEIGHBORS_ASTAR
    elif planner_type in ("lattice", "lattice1"):
        nb = _NEIGHBORS_LATTICE_FWD if planner_type == "lattice" else _NEIGHBORS_LATTICE_FWD_1
        fwd_nb = nb
        rev_nb = [(-dr, -dc) for dr, dc in nb]
    else:
        raise ValueError(f"Unknown planner_type: {planner_type}")

    reach_from_S = _bfs_reachable(free_K, start_S, fwd_nb, no_corner_cutting)
    hit_A = reach_from_S & obs_dilated
    h_K = int(np.any(hit_A))

    if goal_G is None or h_K == 0:
        return h_K, 0

    reach_to_G = _bfs_reachable(free_K, goal_G, rev_nb, no_corner_cutting)
    h_KG = int(np.any(hit_A & reach_to_G))
    return h_K, h_KG


# =====================================================================
# 5. STATISTICAL TESTS: TWO-LEVEL CLUSTER BOOTSTRAP & PAIRED PERMUTATION
# =====================================================================

def paired_unit_permutation_test(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_perm: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Two-sided paired permutation test over units (recording/block/drive) + effect size d_z."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    obs = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    dz = obs / sd if sd > 1e-12 else 0.0
    n = len(diff)
    if n <= 12:     # exact: all 2^n sign patterns (e.g. the ten leave-one-drive-out drives of Boreas, p_min = 2/1024)
        signs = np.array([[1.0 if (m >> i) & 1 else -1.0 for i in range(n)] for m in range(2 ** n)])
        p_val = float(np.mean(np.abs((signs * diff).mean(axis=1)) >= abs(obs) - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        perm_means = (signs * diff).mean(axis=1)
        p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1.0) / (n_perm + 1.0))
    return {"mean_diff": obs, "d_z": dz, "p_value": p_val}


def two_level_cluster_bootstrap_ci(
    unit_by_seed_matrix: np.ndarray,
    alpha_ci: float = 0.05,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Tuple[float, float, float]:
    """
    Two-level bootstrap on the matrix (n_seeds, n_units): resamples both seeds and units.
    Returns (mean, ci_low, ci_high).
    """
    M = np.asarray(unit_by_seed_matrix, dtype=np.float64)
    S, U = M.shape
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, S, size=S)
        u_idx = rng.integers(0, U, size=U)
        boot_means[b] = M[np.ix_(s_idx, u_idx)].mean()
    lo = float(np.quantile(boot_means, alpha_ci / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha_ci / 2.0))
    return float(M.mean()), lo, hi