"""Per-frame latency of the components that the method adds to a radar occupancy network (addendum B21).

Purpose : time, in milliseconds per frame, the mask and joint threshold, the unlabeled shift trigger, the label-side weights and
          the queue step of the online update, and the corridor projection and path search, and (as reference) the forward pass
          of a U-Net with the size used in the paper. No threshold is calibrated here: the thresholds are the stored values of the
          registered run (V4 joint threshold, corridor threshold of the goal-consistent loss at alpha_c = 0.10), so only the cost
          of running the rules is measured, not their results.
Input   : --run RADIal run folder (val_logits.npy, test_logits.npy, test_labels.npy), --out file prefix; options --frames,
          --warmup, --network (needs torch; times the U-Net on the GPU if present and on one CPU thread).
Output  : `<prefix>_frames.csv` (frame position, component, ms) and `<prefix>_summary.csv` (component, n, median, p95, p99 in ms),
          `<prefix>_env.json` (machine, load, library versions). Existing files are never overwritten: a time stamp is added.
Run     : nice python measure_latency.py --run RUN --out results_prefix --frames 200 --warmup 20 --network
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sa_cmr"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "plan"))
import corridor_tn5 as P4  # noqa: E402
import g4_planning as G4  # noqa: E402
import sa_cmr_core as C  # noqa: E402
import tn1_tn2_radial_val as T  # noqa: E402

X0, D_STOP, HALF_W = 9.0, 25.0, 3.0               # the registered scene
G_JOINT = -2.264                                   # registered V4 joint threshold (logit), as in export_figure_frame.py
K_CORRIDOR = 13                                    # registered coarse index of the goal-consistent corridor threshold
ALPHA, ETA, DELAY, ALPHA_VEH = 0.08, 0.02, 40, 0.10
COMPONENTS = ("mask", "trigger", "label_weights", "queue_step", "projection", "astar", "lattice")


def time_call(fn, n, warmup):
    """Run `fn(i)` for i in range(warmup + n) and return the wall times in ms of the last n calls (perf_counter)."""
    out = []
    for i in range(warmup + n):
        t0 = time.perf_counter()
        fn(i)
        dt = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            out.append(dt)
    return np.array(out)


def summarize(times):
    """dict component -> (n, median, p95, p99) of an array of ms; the percentiles use linear interpolation."""
    return {k: (len(v), float(np.median(v)), float(np.percentile(v, 95)), float(np.percentile(v, 99))) for k, v in times.items()}


def with_totals(times):
    """Add per-frame sums: `added_core` = mask + trigger + label weights + queue step; `added_all` = added_core + projection + A*.
    The percentiles of a sum are those of the per-frame sums, not sums of percentiles."""
    out = dict(times)
    out["added_core"] = sum(times[k] for k in ("mask", "trigger", "label_weights", "queue_step"))
    out["added_all"] = out["added_core"] + times["projection"] + times["astar"]
    return out


def vehicle_scores(scores, occ, n=3):
    """Max score in a 5 x 5 window around the first n occupied cells in row-major order (stand-in vehicle windows for the timing)."""
    out = []
    for r, c in np.argwhere(occ)[:n]:
        out.append(scores[max(0, r - 2):r + 3, max(0, c - 2):c + 3].max())
    return np.array(out, float)


def build_rules(val_logits, k_corridor=K_CORRIDOR):
    """Objects shared by the timed frames: trigger fitted on validation features (timing only), health gate, online tracker, scene."""
    feats = np.array([C.UnsupervisedShiftTrigger.extract_features(1 / (1 + np.exp(-v)), v) for v in val_logits])
    trigger = C.UnsupervisedShiftTrigger.fit(feats, cross_fit=False)
    gate = C.SensorHealthGate(low_ratio=0.0, high_ratio=1.0)
    tracker = C.UnclippedDelayedCounterfactualACI(T.GRID, ALPHA, ETA, G_JOINT, delay=DELAY, gammas_veh=T.GRID, alpha_veh=ALPHA_VEH,
                                                  eta_veh=ETA, gamma_veh_init=G_JOINT)
    geo = G4.make_geometry()
    K, S, G, _ = G4.masks(geo, D_STOP, HALF_W, X0)
    return dict(trigger=trigger, gate=gate, tracker=tracker, geo=geo, K=K, S=S, G=G, g_cor=float(G4.CGRID[k_corridor]))


def measure_components(logits, labels, rules, frames, warmup, g_fallback=-5.0):
    """Times (ms, array per component) over `frames` timed frames after `warmup` untimed ones; frame i uses logits[i % len].
    The inputs of a stage that follows another (weights for the queue step, projected scores for the path search) are prepared
    outside the timing, so every component is timed alone."""
    n_all = len(logits)
    sc = [np.asarray(logits[j], np.float64) for j in range(n_all)]
    lab = [np.asarray(labels[j]) for j in range(n_all)]
    weights = [C.compute_beta_safe_weights(y, T.ROW_RANGE) for y in lab]
    proj = [G4.project(s, rules["geo"], -np.inf) for s in sc]
    veh = [vehicle_scores(s, y > 0) for s, y in zip(sc, lab)]
    g = rules["tracker"].current_thresholds()

    def f_mask(i):
        s = sc[i % n_all]
        return s >= min(g["gamma_safe"], g["gamma_veh"], g_fallback)

    def f_trigger(i):
        s = sc[i % n_all]
        return rules["trigger"].update(C.UnsupervisedShiftTrigger.extract_features(1 / (1 + np.exp(-s)), s))

    def f_weights(i):
        y = lab[i % n_all]
        rules["gate"].is_healthy(y, T.ROW_RANGE)
        return C.compute_beta_safe_weights(y, T.ROW_RANGE)

    def f_queue(i):
        j = i % n_all
        return rules["tracker"].step(sc[j], weights[j][0], weights[j][1], True, veh[j])

    def f_proj(i):
        return G4.project(sc[i % n_all], rules["geo"], -np.inf)

    def f_planner(name):
        return lambda i: P4.plan_path(proj[i % n_all], rules["K"], rules["S"], rules["G"], rules["g_cor"], name)

    return {"mask": time_call(f_mask, frames, warmup), "trigger": time_call(f_trigger, frames, warmup),
            "label_weights": time_call(f_weights, frames, warmup), "queue_step": time_call(f_queue, frames, warmup),
            "projection": time_call(f_proj, frames, warmup), "astar": time_call(f_planner("astar"), frames, warmup),
            "lattice": time_call(f_planner("lattice"), frames, warmup)}


def build_unet(cin=3, base=24):
    """The range-azimuth U-Net of the paper (same layers as missctl.model.train): 1 085 737 parameters at cin 3, base 24."""
    import torch.nn as nn
    import torch.nn.functional as F
    import torch

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self, cin, b):
            super().__init__()
            self.e1, self.e2, self.e3, self.e4 = block(cin, b), block(b, 2 * b), block(2 * b, 4 * b), block(4 * b, 8 * b)
            self.u3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), block(8 * b, 4 * b)
            self.u2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), block(4 * b, 2 * b)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), block(2 * b, b)
            self.head = nn.Conv2d(b, 1, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(F.max_pool2d(e1, 2))
            e3 = self.e3(F.max_pool2d(e2, 2))
            e4 = self.e4(F.max_pool2d(e3, 2))
            x = self.d3(torch.cat([self.u3(e4), e3], 1))
            x = self.d2(torch.cat([self.u2(x), e2], 1))
            x = self.d1(torch.cat([self.u1(x), e1], 1))
            return self.head(x)[:, 0]
    return UNet(cin, base)


def measure_network(frames, warmup):
    """Forward-pass times (ms) of the U-Net with random weights on a 1 x 3 x 256 x 224 input: CPU with one thread, and GPU if present."""
    import torch
    net = build_unet().eval()
    x = torch.randn(1, 3, T.ROWS, T.COLS)
    out = {}
    torch.set_num_threads(1)
    with torch.no_grad():
        out["unet_cpu_1thread"] = time_call(lambda i: net(x), frames, warmup)
        if torch.cuda.is_available():
            net, xg = net.cuda(), x.cuda()

            def run(i):
                net(xg)
                torch.cuda.synchronize()
            out["unet_gpu"] = time_call(run, frames, warmup)
    return out


def environment():
    import subprocess
    info = dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__, cpu_count=os.cpu_count(),
                load=os.getloadavg(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        info["cpu_model"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except (OSError, IndexError):
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            info["gpu_busy"] = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
                                              capture_output=True, text=True).stdout.strip()
    except ImportError:
        pass
    return info


def write_outputs(prefix, times):
    """Write frames, summary and (by the caller) environment files; a time stamp is added to the prefix if a file exists."""
    if any(os.path.exists(f"{prefix}_{k}") for k in ("frames.csv", "summary.csv", "env.json")):
        prefix = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    with open(f"{prefix}_frames.csv", "x") as fh:
        fh.write("position,component,ms\n")
        for k, v in times.items():
            for i, x in enumerate(v):
                fh.write(f"{i},{k},{x:.4f}\n")
    with open(f"{prefix}_summary.csv", "x") as fh:
        fh.write("component,n,median_ms,p95_ms,p99_ms\n")
        for k, (n, m, p95, p99) in summarize(times).items():
            fh.write(f"{k},{n},{m:.4f},{p95:.4f},{p99:.4f}\n")
    return prefix


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=200); ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--network", action="store_true")
    a = ap.parse_args()
    val = np.load(f"{a.run}/val_logits.npy", mmap_mode="r")[:300]
    lg = np.load(f"{a.run}/test_logits.npy", mmap_mode="r")[:a.frames + a.warmup]
    lb = np.load(f"{a.run}/test_labels.npy", mmap_mode="r")[:a.frames + a.warmup]
    rules = build_rules(np.asarray(val, np.float64))
    times = measure_components(lg, lb, rules, a.frames, a.warmup)
    times = with_totals(times)
    if a.network:
        times.update(measure_network(a.frames, a.warmup))
    prefix = write_outputs(a.out, times)
    with open(f"{prefix}_env.json", "x") as fh:
        json.dump(dict(environment(), frames=a.frames, warmup=a.warmup, run=a.run), fh, indent=1)
    for k, (n, m, p95, p99) in summarize(times).items():
        print(f"{k:18s} n={n:4d} median {m:8.3f}  p95 {p95:8.3f}  p99 {p99:8.3f} ms")
    print("written", prefix)


if __name__ == "__main__":
    main()
