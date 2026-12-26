"""Export one RADIal test frame with every mask and the corridor path, for the qualitative figure (addendum B19).

Purpose : give the figure script one frame, chosen by a rule fixed before any frame was looked at, together with the masks of
          the thresholds that the registered run chose on the validation recordings, so that the figure shows exactly the
          decisions behind the reported numbers. Nothing is calibrated here: the threshold indices come from the rows of the
          registered run (`registered_thresholds`), and the frame is read from the stored test logits.
Input   : a run folder (test_logits.npy, test_labels.npy, frame_ids_test.txt), the RADIal labels csv (vehicle points), and the
          registered threshold indices of that run: V4 joint threshold (fine grid, alpha 0.08, alpha_veh 0.10), the OS-CFAR logit
          threshold (fine grid), and the corridor threshold of the goal-consistent loss (coarse grid, alpha_c 0.10, A*).
Output  : two text files, `<prefix>.csv` (one row per Cartesian cell inside the field of view: ix, iy, score, and a bit code
          1 occupied, 2 corridor K, 4 start S, 8 goal G, 16 mask logit 0, 32 mask joint, 64 mask OS-CFAR, 128 mask corridor)
          and `<prefix>.json` (frame id, thresholds, A* path as (ix, iy) cells, and the numbers that describe the frame); the cell
          (ix, iy) lies at forward (ix + 0.5) * 0.5 m and lateral -25 + (iy + 0.5) * 0.5 m. A time stamp is added to the prefix
          if the files exist.
Rule    : among the test frames of the recordings that contain a vehicle (within 50 m), sort by (number of occupied Cartesian
          cells inside K, frame id) and take position (m - 1) // 2 of the m candidates (the median, rounded down).
Run     : python export_figure_frame.py --run RUN --labels_csv L --k_joint 710 --k_os 702 --k_corridor 13 --out frame_prefix
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sa_cmr"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "plan"))
import baseline_os_cfar as OS  # noqa: E402
import corridor_tn5 as P4  # noqa: E402
import g4_planning as G4  # noqa: E402
import tn1_tn2_radial_val as T  # noqa: E402

X0, D_STOP, HALF_W = 9.0, 25.0, 3.0           # the registered scene: corridor from 9 m, stopping distance 25 m, half-width 3 m


def select_frame(counts, ids, with_vehicle):
    """Index (into the given arrays) of the frame at the median of the occupied-cell counts among `with_vehicle` frames.
    Candidates are sorted by (count, id); the element at position (m - 1) // 2 is returned; ties in the count go by id."""
    cand = [i for i in range(len(ids)) if with_vehicle[i]]
    if not cand:
        raise ValueError("no candidate frame")
    cand.sort(key=lambda i: (counts[i], ids[i]))
    return cand[(len(cand) - 1) // 2]


def partial_cover_share(mask, occ):
    """Share of occupied cells that the mask leaves undeclared, among the occupied cells of the 8-connected occupied
    components that contain at least one declared cell (0 if no component is touched)."""
    from scipy.ndimage import label
    lab, n = label(occ, structure=np.ones((3, 3), int))
    touched = np.zeros(n + 1, bool)
    touched[np.unique(lab[mask & occ])] = True
    touched[0] = False
    cells = touched[lab]
    return float((cells & ~mask).sum() / cells.sum()) if cells.any() else 0.0


def thresholds_from_indices(k_joint, k_os, k_corridor):
    """Logit thresholds of the stored indices: fine grid for the joint and OS-CFAR rules, coarse grid for the corridor rule."""
    return float(T.GRID[k_joint]), float(T.GRID[k_os]), float(G4.CGRID[k_corridor])


def registered_thresholds(results_dir, run_suffix):
    """Indices k of the registered run for the run folder ending in `run_suffix` (rows files of the registered results):
    V4 joint (alpha 0.08, alpha_veh 0.10, recordings), os_cfar_logit (alpha 0.08, recordings), corridor_KG (alpha_c 0.10, A*)."""
    import csv
    import glob

    def last(pattern):
        return sorted(glob.glob(os.path.join(results_dir, pattern)))[-1]

    def pick(path, **want):
        hits = [r for r in csv.DictReader(open(path)) if r["run"].endswith(run_suffix) and all(r[k] == v for k, v in want.items())]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} rows for {want} in {path}")
        return int(hits[0]["k"])
    return (pick(last("tn2_rows_*.csv"), tier="record", alpha="0.08", variant="V4", alpha_veh="0.1", split="0"),
            pick(last("os_cfar_rows_*.csv"), tier="record", alpha="0.08", variant="os_cfar_logit", split="0"),
            pick(last("g4_x0_9_D25_W3_rows_*.csv"), tier="record", alpha_c="0.1", method="corridor_KG", planner="astar", split="0"))


def write_text_frame(prefix, score, codes, inside, path_arr, thresholds, meta):
    """Write the frame as `<prefix>.csv` and `<prefix>.json` (see the module docstring); returns the prefix actually used."""
    import json
    if os.path.exists(prefix + ".csv") or os.path.exists(prefix + ".json"):
        prefix = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    with open(prefix + ".csv", "x") as fh:
        fh.write("ix,iy,score,code\n")
        for ix, iy in zip(*np.nonzero(inside)):
            fh.write(f"{ix},{iy},{score[ix, iy]:.3f},{int(codes[ix, iy])}\n")
    with open(prefix + ".json", "x") as fh:
        json.dump(dict(meta, thresholds=[float(t) for t in thresholds], path=np.asarray(path_arr).tolist()), fh, indent=1)
    return prefix


def export(run, labels_csv, k_joint, k_os, k_corridor, out):
    lg = np.load(f"{run}/test_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/test_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_test.txt") if l.strip()]
    veh_recs = {T.rec_key(f) for f in T.read_vehicles(labels_csv)}
    geo = G4.make_geometry()
    K, S, G, _ = G4.masks(geo, D_STOP, HALF_W, X0)
    counts = np.array([int((G4.project(np.asarray(lb[i], np.float64), geo, 0.0) > 0)[K].sum()) for i in range(len(ids))])
    with_veh = [T.rec_key(f) in veh_recs for f in ids]
    i = select_frame(counts, ids, with_veh)
    s = np.asarray(lg[i], np.float64)
    y = np.asarray(lb[i])
    g_joint, g_os, g_cor = thresholds_from_indices(k_joint, k_os, k_corridor)
    sc, oc = G4.project(s, geo, -np.inf), G4.project(y.astype(np.float64), geo, 0.0) > 0
    sos = G4.project(OS.os_cfar_scores(s), geo, -np.inf)
    masks = {"logit0": sc >= 0.0, "joint": sc >= g_joint, "os_cfar": sos >= g_os, "corridor": sc >= g_cor}
    path = P4.plan_path(sc, K, S, G, g_cor, "astar")
    path_arr = np.array(path if path else [], int).reshape(-1, 2)
    roi = geo["inside"] & (np.hypot(geo["X"], geo["Y"]) <= 50.0)
    meta = dict(frame_id=ids[i], index=i, n_candidates=int(sum(with_veh)), n_occ_in_K=int(counts[i]),
                collides=bool(path is not None and P4.collides(path, oc)), found=bool(path is not None),
                pfa_logit0=float((masks["logit0"] & ~oc & roi).sum() / (~oc & roi).sum()),
                pfa_joint=float((masks["joint"] & ~oc & roi).sum() / (~oc & roi).sum()),
                pfa_os_cfar=float((masks["os_cfar"] & ~oc & roi).sum() / (~oc & roi).sum()),
                partial_cover_logit0=partial_cover_share(masks["logit0"] & roi, oc & roi),
                partial_cover_joint=partial_cover_share(masks["joint"] & roi, oc & roi),
                partial_cover_os_cfar=partial_cover_share(masks["os_cfar"] & roi, oc & roi),
                n_declared_K_logit0=int((masks["logit0"] & K).sum()), n_declared_K_joint=int((masks["joint"] & K).sum()))
    codes = (oc * 1 + K * 2 + S * 4 + G * 8 + masks["logit0"] * 16 + masks["joint"] * 32 + masks["os_cfar"] * 64 + masks["corridor"] * 128)
    out = write_text_frame(out, sc, codes, geo["inside"], path_arr, [0.0, g_joint, g_os, g_cor], meta)
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True); ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--k_joint", type=int, required=True); ap.add_argument("--k_os", type=int, required=True)
    ap.add_argument("--k_corridor", type=int, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, meta = export(a.run, a.labels_csv, a.k_joint, a.k_os, a.k_corridor, a.out)
    print("written", out)
    for k, v in meta.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
