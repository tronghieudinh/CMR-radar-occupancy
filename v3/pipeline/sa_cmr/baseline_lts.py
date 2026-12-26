"""Temperature-type baselines (G1, TN1): range-conditioned temperature scaling and local temperature scaling (LTS).

Purpose : answer the reviewer request to compare with LTS (Ding et al., ICCV 2021) and temperature scaling. A global
          temperature does not change the mask for any score threshold (z / T is a monotone map of z, TN1), so the baselines
          are the ones whose temperature varies over the grid; each is followed by the same CRC rule, units and alpha as
          SA-CMR, on the score z / T(x).
Methods : "temp_range_crc": one temperature per range band (near <= 15 m, mid 15-50 m, fitted by the negative log-likelihood
          on the calibration frames); "lts_crc": a small convolutional network predicts a per-cell temperature from the
          logit map (channels: z, local mean of z, local mean of |z|, range), trained by the negative log-likelihood on
          the calibration frames of the split (frozen logits, as in LTS).
Input   : run directories as in tn1_tn2_radial_val, labels csv, alphas per tier.
Output  : rows (group G1) with the same metric fields as the other baselines, one set per split.
Run     : python baseline_lts.py --runs RUN [RUN ...] --labels_csv L --out DIR --splits 10 --jobs 4
Splits  : same permutation sequence as cv_rows / baseline_rows / os_cfar_rows for the same seed (first --splits of them).
Cost    : each split needs a full pass over the validation frames per method, so the default is 10 splits, not 200.
Needs   : torch (CPU is enough); the tests are skipped when it is missing.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import tn1_tn2_radial_val as T
import baselines_g1_g2 as B

NEAR_BAND_M = T.NEAR_M
ROI_M = T.ROI_M


# ----------------------------------------------------------------------------- range-conditioned temperature
def nll_at(temp, z, y):
    """Mean binary negative log-likelihood of sigmoid(z / temp) for the labels y."""
    a = z / temp
    return float(np.mean(np.logaddexp(0.0, a) - y * a))


def fit_range_temperature(z, y, range_m, bands=((0.0, NEAR_BAND_M), (NEAR_BAND_M, ROI_M)), grid=None):
    """Temperature per range band by a grid search over log T on the cells in the band; returns a list of (lo, hi, T)."""
    grid = np.exp(np.linspace(np.log(0.2), np.log(8.0), 61)) if grid is None else grid
    out = []
    for lo, hi in bands:
        m = (range_m > lo) & (range_m <= hi)
        zz, yy = z[m], y[m].astype(np.float64)
        out.append((lo, hi, float(grid[int(np.argmin([nll_at(t, zz, yy) for t in grid]))])))
    return out


def apply_range_temperature(s, temps, range_m):
    """Divide each row of the logit map by the temperature of its band (rows outside every band use the last band)."""
    t = np.full(s.shape[0], temps[-1][2])
    for lo, hi, tt in temps:
        t[(range_m > lo) & (range_m <= hi)] = tt
    return s / t[:, None]


# ----------------------------------------------------------------------------- local temperature scaling
def _torch():
    import torch
    return torch


def make_lts_net(channels=8):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Conv2d(4, channels, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(channels, 1, 1))
            nn.init.zeros_(self.body[-1].weight)
            nn.init.constant_(self.body[-1].bias, 0.55)          # softplus(0.55) ~ 1.0 -> starts at T = 1

        def features(self, z):
            F = torch.nn.functional
            zs = z.clamp(-20, 20)
            rows = torch.linspace(0, 1, z.shape[-2], device=z.device).view(1, 1, -1, 1).expand_as(z)
            return torch.cat([zs / 10, F.avg_pool2d(zs, 5, 1, 2) / 10, F.avg_pool2d(zs.abs(), 5, 1, 2) / 10, rows], dim=1)

        def temperature(self, z):
            return 0.05 + torch.nn.functional.softplus(self.body(self.features(z)))

    return Net()


def fit_lts(frames_z, frames_y, mask_rows, epochs=6, batch=8, lr=5e-3, seed=0, threads=2):
    """Train the network by the NLL over the ROI cells of the calibration frames; returns the network."""
    torch = _torch()
    torch.set_num_threads(threads)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = make_lts_net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    z_all = torch.as_tensor(np.asarray(frames_z, np.float32))[:, None]
    y_all = torch.as_tensor(np.asarray(frames_y, np.float32))[:, None]
    m = torch.as_tensor(mask_rows.astype(np.float32)).view(1, 1, -1, 1)
    n = z_all.shape[0]
    for _ in range(epochs):
        order = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            z, y = z_all[idx], y_all[idx]
            a = z / net.temperature(z)
            loss = (((torch.nn.functional.softplus(a) - y * a)) * m).sum() / (m.sum() * z.shape[0] * z.shape[-1])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def lts_scores(net, s):
    torch = _torch()
    with torch.no_grad():
        z = torch.as_tensor(np.asarray(s, np.float32))[None, None]
        return (z / net.temperature(z))[0, 0].numpy().astype(np.float64)


# ----------------------------------------------------------------------------- driver
def split_indices(P, sp_count, seed, n_cal=12):
    """Calibration / evaluation recording indices of the first `sp_count` splits (same sequence as the other drivers)."""
    rng = np.random.default_rng(seed)
    R = len(P["slices"])
    out = []
    for _ in range(sp_count):
        perm = rng.permutation(R)
        out.append((sorted(perm[:n_cal]), sorted(perm[n_cal:])))
    return out


def crc_rows_units(P, run, sp, sl_cal, sl_ev, alphas, name):
    """CRC on the V1 curves of `P`: calibrate on the recordings `sl_cal`, evaluate on the units `sl_ev` (pairs or lists of pairs)."""
    fe = np.concatenate([T.unit_frames(u) for u in sl_ev])
    v1 = P["cur"]["V1"]
    rows = []
    for tier in ("record", "sub15"):
        units = T.make_units(sl_cal, tier)
        u1 = np.stack([v1[T.unit_frames(u)].mean(0) for u in units])
        for al in alphas[tier]:
            k, ok = B.crc_k(u1, al)
            rows.append(dict(run=run, split=sp, alpha_veh="", n_veh_units="", group="G1", variant=name, tier=tier,
                             alpha=al, n_units=len(units), feasible=int(ok), k=k, **T.eval_metrics(P, fe, sl_ev, k, "V1")))
    return rows


def crc_rows(P, run, sp, cal, ev, alphas, name):
    return crc_rows_units(P, run, sp, [P["slices"][r] for r in cal], [P["slices"][r] for r in ev], alphas, name)


def temp_range_fn(z_cal, y_cal):
    """Score map z / T(range band) with the band temperatures fitted on the calibration frames (ROI cells only)."""
    rng_flat = np.broadcast_to(T.RANGE_M[None, :, None], z_cal.shape)
    m = rng_flat <= ROI_M
    temps = fit_range_temperature(z_cal[m].astype(np.float64), y_cal[m], np.asarray(rng_flat[m]))
    return lambda s: apply_range_temperature(s, temps, T.RANGE_M)


def lts_fn(z_cal, y_cal, epochs=6, seed=0):
    """Score map z / T(x) with the local temperature network trained on the calibration frames."""
    net = fit_lts(z_cal, y_cal, T.RANGE_M <= ROI_M, epochs=epochs, seed=seed)
    return lambda s: lts_scores(net, s)


def work(args):
    run, labels_csv, n_splits, alphas, seed, methods, epochs = args
    t0 = time.time()
    veh = T.read_vehicles(labels_csv)
    lg = np.load(f"{run}/val_logits.npy", mmap_mode="r")
    lb = np.load(f"{run}/val_labels.npy", mmap_mode="r")
    ids = [l.strip() for l in open(f"{run}/frame_ids_val.txt") if l.strip()]
    slices = T.rec_slices(ids)
    splits = split_indices(dict(slices=slices), n_splits, seed)
    rows = []
    for sp, (cal, ev) in enumerate(splits):
        fc = np.concatenate([np.arange(*slices[r]) for r in cal])
        z_cal = np.asarray(lg[fc], np.float32)
        y_cal = np.asarray(lb[fc])
        for method in methods:
            fn = temp_range_fn(z_cal, y_cal) if method == "temp_range_crc" else lts_fn(z_cal, y_cal, epochs=epochs, seed=sp)
            P = T.prep_run(run, veh, score_fn=fn)
            rows += crc_rows(P, run, sp, cal, ev, alphas, method)
        print(f"{run} split {sp}: {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--alphas_record", nargs="+", type=float, default=[0.08, 0.10])
    ap.add_argument("--alphas_sub", nargs="+", type=float, default=[0.04, 0.08])
    ap.add_argument("--methods", nargs="+", default=["temp_range_crc", "lts_crc"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    alphas = {"record": a.alphas_record, "sub15": a.alphas_sub}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(work, [(r, a.labels_csv, a.splits, alphas, a.seed, a.methods, a.epochs) for r in a.runs]))
    rows = [r for rr in res for r in rr]
    T.write_csv(f"{a.out}/lts_rows_{ts}.csv", rows)
    summ, _ = T.summarise(rows)
    for s_ in summ:
        s_["group"] = "G1"
    T.write_csv(f"{a.out}/lts_summary_{ts}.csv", summ)
    print(f"{len(rows)} rows written to {a.out}")


if __name__ == "__main__":
    main()
