"""Boreas dataset: download (open AWS bucket, no account), conversion to radar grids with lidar free-space labels,
sequence-level splits, a tiny fake dataset for tests, and a preview picture.

Per sequence the converter needs radar/<t>.png (polar Navtech scan), lidar/<t>.bin (float32 x 6),
calib/T_radar_lidar.txt and applanix/radar_poses.csv. Output layout (one folder):
    inputs.npy [N,3,H,W] float16, labels.npy [N,H,W] uint8, observed.npy, speed.npy, frame_ids.txt,
    split.json (train/val/test frame indices), meta.json
Splits: 'stratified' (every drive gives blocks to train/val/test; main split of the paper),
'by_sequence' (whole drives; test = new days), 'random_blocks' (preliminary split of the paper).
"""
import bisect
import csv
import glob
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

from .grid import Grid, lidar_labels

BUCKET = "boreas"


def client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def keys(s3, prefix):
    out, tok = [], None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=prefix)
        if tok:
            kw["ContinuationToken"] = tok
        r = s3.list_objects_v2(**kw)
        out += [(o["Key"], o["Size"]) for o in r.get("Contents", [])]
        if not r.get("IsTruncated"):
            return out
        tok = r["NextContinuationToken"]


def get(s3, key, root):
    dst = os.path.join(root, key)
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    s3.download_file(BUCKET, key, dst + ".part")
    os.replace(dst + ".part", dst)
    return 1


def stamp(key):
    return int(os.path.splitext(os.path.basename(key))[0])


def fetch_all(s3, keys_, root, workers=1):
    """Download the given keys into root, skipping files that already exist.

    Inputs: S3 client, list of keys, target folder, number of parallel workers (S3 requests have a latency
    of about a second, so many workers raise the throughput; boto3 clients are thread-safe).
    Output: number of files that were downloaded (existing files are not counted).
    """
    from concurrent.futures import ThreadPoolExecutor
    if workers <= 1:
        return sum(get(s3, k, root) for k in keys_)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(lambda k: get(s3, k, root), keys_)):
            done += r
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(keys_)}", flush=True)
    return done


def download(a):
    """a: root, sequences, stride, max_scans, dry_run, list."""
    s3 = client()
    if a.list:
        r = s3.list_objects_v2(Bucket=BUCKET, Delimiter="/")
        for p in r.get("CommonPrefixes", []):
            print(p["Prefix"].rstrip("/"))
        return
    for seq in a.sequences:
        radar = sorted((k for k in keys(s3, f"{seq}/radar/") if k[0].endswith(".png") and k[0].count("/") == 2),
                       key=lambda k: stamp(k[0]))       # polar scans only, not radar/cart/ or radar/mask/
        lidar = sorted((k for k in keys(s3, f"{seq}/lidar/") if k[0].endswith(".bin")), key=lambda k: stamp(k[0]))
        if not radar or not lidar:
            print(f"{seq}: no radar or lidar found, skipped")
            continue
        radar = radar[:: a.stride][: a.max_scans]
        lt = [stamp(k) for k, _ in lidar]
        pick = {}
        for k, _ in radar:
            t = stamp(k)
            j = bisect.bisect_left(lt, t)
            j = min((x for x in (j - 1, j) if 0 <= x < len(lt)), key=lambda x: abs(lt[x] - t))
            pick[lidar[j][0]] = lidar[j][1]
        extra = keys(s3, f"{seq}/calib/") + [k for k in keys(s3, f"{seq}/applanix/") if k[0].endswith(".csv")]
        todo = radar + list(pick.items()) + extra
        gb = sum(sz for _, sz in todo) / 1e9
        print(f"{seq}: {len(radar)} radar + {len(pick)} lidar scans + {len(extra)} calib/pose files = {gb:.1f} GB")
        if a.dry_run:
            continue
        n = fetch_all(s3, [k for k, _ in todo], a.root, getattr(a, "workers", 1))
        print(f"  done ({n} new files) -> {os.path.join(a.root, seq)}")


ENCODER = 5600          # Navtech azimuth encoder size
RES_OLD, RES_NEW = 0.0596, 0.04381   # Navtech range bin (m) before / after the radar upgrade
UPGRADE_DATE = (2021, 9, 21)         # drives recorded on or after this date use RES_NEW


def range_resolution(sequence):
    """Navtech range bin (m) of a Boreas drive, from the date in its name 'boreas-YYYY-MM-DD-HH-MM'.

    Drives recorded before the radar upgrade of 2021-09-21 have 0.0596 m bins, later ones 0.04381 m.
    Input: sequence name (a path is accepted; only its last component is read). Output: metres per bin.
    """
    m = re.search(r"boreas-(\d{4})-(\d{2})-(\d{2})", os.path.basename(str(sequence).rstrip("/")))
    if not m:
        raise ValueError(f"cannot read the recording date from sequence name {sequence!r}; give --range_res")
    return RES_NEW if tuple(int(g) for g in m.groups()) >= UPGRADE_DATE else RES_OLD
META_COLS = 11          # 8 bytes timestamp, 2 bytes azimuth, 1 byte valid flag


def load_radar(path):
    from PIL import Image
    raw = np.asarray(Image.open(path))
    if raw.ndim == 3:
        raw = raw[..., 0]
    az = raw[:, 8:10].copy().view(np.uint16).reshape(-1).astype(np.float64) / ENCODER * 2 * np.pi
    power = raw[:, META_COLS:].astype(np.float32) / 255.0
    return az, power


def radar_channels(az, power, g, res, heading, flip):
    """Polar scan -> 3 x H x W grid (mean, max, mean minus the median along range). Each grid column takes
    the nearest radar azimuth, so columns finer than the radar's angular step are still filled."""
    # Navtech azimuth runs from the radar x axis towards its y axis (point = r cos a, r sin a), the same
    # frame the lidar is moved into. The grid azimuth is atan2(-y, x), so it is minus the radar azimuth.
    a = np.angle(np.exp(1j * (az - heading)))                   # relative to forward, (-pi, pi]
    th = a if flip else -a
    th_c = ((np.arange(g.W) + 0.5) / g.W * 2.0 - 1.0) * g.tmax  # column centres
    d = np.abs(np.angle(np.exp(1j * (th_c[:, None] - th[None, :]))))
    nearest = d.argmin(1)
    rr = (np.arange(power.shape[1]) + 0.5) * res
    row = np.floor(rr / g.r_max * g.H).astype(int)
    sel = row < g.H
    row = row[sel]
    cnt = np.bincount(row, minlength=g.H).astype(np.float32)[:, None]
    P = power[nearest][:, sel]                                  # W x range samples
    med = np.median(P, axis=1, keepdims=True)
    x = np.zeros((3, g.H, g.W), np.float32)
    for c in range(g.W):
        x[0, :, c] = np.bincount(row, P[c], minlength=g.H)
        x[2, :, c] = np.bincount(row, P[c] - med[c], minlength=g.H)
        np.maximum.at(x[1, :, c], row, P[c])
    x[0] /= np.maximum(cnt, 1)
    x[2] /= np.maximum(cnt, 1)
    return x


def load_speed(seq_dir):
    p = os.path.join(seq_dir, "applanix", "radar_poses.csv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = int(float(r.get("GPSTime") or r.get("time") or next(iter(r.values()))))
                out[t] = float(np.hypot(float(r["vel_east"]), float(r["vel_north"])))
            except (KeyError, ValueError, StopIteration):
                continue
    return out


def prepare(a):
    """a: see main.py prepare-boreas."""
    seqs = a.sequences or sorted(d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d, "radar")))
    items = []
    for s in seqs:
        sd = os.path.join(a.root, s)
        radars = sorted(glob.glob(os.path.join(sd, "radar", "*.png")))[:: a.stride]
        lidars = sorted(glob.glob(os.path.join(sd, "lidar", "*.bin")))
        if not radars or not lidars:
            print(f"  {s}: radar or lidar missing, skipped")
            continue
        lt = np.array([int(os.path.splitext(os.path.basename(p))[0]) for p in lidars])
        T = np.loadtxt(os.path.join(sd, "calib", "T_radar_lidar.txt"))
        spd = load_speed(sd)
        st = np.array(sorted(spd)) if spd else None
        res = a.range_res if a.range_res else range_resolution(s)
        kept = 0
        for p in radars:
            t = int(os.path.splitext(os.path.basename(p))[0])
            j = int(np.argmin(np.abs(lt - t)))
            if abs(lt[j] - t) * 1e-6 > a.max_dt:
                continue
            v = spd[int(st[np.argmin(np.abs(st - t))])] if st is not None else 0.0
            items.append(dict(seq=s, t=t, radar=p, lidar=lidars[j], T=T, speed=v, k=kept, res=res))
            kept += 1
        print(f"  {s}: {kept} radar scans with a lidar scan within {a.max_dt}s")
    if a.max_frames:
        items = items[: a.max_frames]
    if not items:
        sys.exit("No usable frames. Check --root (sub-folders must contain radar/, lidar/, calib/).")

    os.makedirs(a.out, exist_ok=True)
    g = Grid(a.H, a.W, a.r_max, a.theta_max)
    N = len(items)
    X = np.lib.format.open_memmap(os.path.join(a.out, "inputs.npy"), "w+", np.float16, (N, 3, a.H, a.W))
    Y = np.lib.format.open_memmap(os.path.join(a.out, "labels.npy"), "w+", np.uint8, (N, a.H, a.W))
    O = np.lib.format.open_memmap(os.path.join(a.out, "observed.npy"), "w+", bool, (N, a.H, a.W))
    h = np.radians(a.heading_deg)
    c, s_ = np.cos(-h), np.sin(-h)
    for i, it in enumerate(items):
        az, power = load_radar(it["radar"])
        X[i] = radar_channels(az, power, g, it["res"], h, a.flip).astype(np.float16)
        pl = np.fromfile(it["lidar"], np.float32).reshape(-1, 6)[:, :3].astype(np.float64)
        pl = (np.c_[pl, np.ones(len(pl))] @ it["T"].T)[:, :3]
        # rotate so that 'forward' is +x and 'left' is +y, as lidar_labels expects (lateral = -y)
        fwd = c * pl[:, 0] - s_ * pl[:, 1]
        left = s_ * pl[:, 0] + c * pl[:, 1]
        # the Boreas radar frame is z-down (T_radar_lidar flips z); lidar_labels expects height up
        pl = np.c_[fwd, -left if a.flip else left, -pl[:, 2]]
        pl = pl[np.hypot(pl[:, 0], pl[:, 1]) > a.ego_radius]     # the car body is ~2.2 m ahead of the radar
        Y[i], O[i] = lidar_labels(pl, g, a)
        if (i + 1) % 200 == 0 or i + 1 == N:
            print(f"  {i + 1}/{N}", flush=True)
    X.flush(), Y.flush(), O.flush()

    np.save(os.path.join(a.out, "speed.npy"), np.array([it["speed"] for it in items], np.float32))
    blocks = [f"{it['seq']}-{it['k'] // a.chunk:03d}" for it in items]
    with open(os.path.join(a.out, "frame_ids.txt"), "w") as fh:
        fh.writelines(f"{b}_{it['t']}\n" for b, it in zip(blocks, items))
    ub = sorted(set(blocks))
    assign = assign_split(blocks, seqs, a)
    split = {k: [i for i, b in enumerate(blocks) if assign[b] == k] for k in ("train", "val", "test")}
    with open(os.path.join(a.out, "split.json"), "w") as fh:
        json.dump({"sequences": assign, "frames": split}, fh)
    meta = dict(dataset="Boreas", split_mode=a.split_mode, chunk=a.chunk, H=a.H, W=a.W, r_max=a.r_max, theta_max_deg=a.theta_max,
                range_res=sorted({it["res"] for it in items}), range_res_by_sequence={q: next(it["res"] for it in items if it["seq"] == q) for q in sorted({it["seq"] for it in items})},
                heading_deg=a.heading_deg, flip=a.flip, channels=["mean_power", "max_power", "power_minus_median"],
                n_frames=N, n_blocks=len(ub), sequences=seqs,
                label="1 = not observed free by lidar (RADIal free-space convention)",
                occupied_fraction=float(np.mean(np.asarray(Y[: min(N, 500)]))))
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"blocks: {len(ub)} | frames train/val/test: {len(split['train'])}/{len(split['val'])}/{len(split['test'])}"
          f" | occupied fraction {meta['occupied_fraction']:.3f}\nwritten to {os.path.abspath(a.out)}")


def assign_split(blocks, seqs, a):
    ub = sorted(set(blocks))
    rng = np.random.default_rng(a.seed)
    fr = np.array([float(x) for x in a.split.split(",")])

    def cut(units):
        order = [units[i] for i in rng.permutation(len(units))]
        cuts = np.round(np.cumsum(fr) / fr.sum() * len(order)).astype(int)
        return {u: ("train" if k < cuts[0] else "val" if k < cuts[1] else "test") for k, u in enumerate(order)}

    if a.split_mode == "random_blocks":
        return cut(ub)
    if a.split_mode == "stratified":
        assign = {}
        for s_ in seqs:
            assign.update(cut([b for b in ub if b.startswith(s_ + "-")]))
        return assign
    if len(seqs) < 5:
        sys.exit("--split_mode by_sequence needs at least 5 sequences")
    by_seq = cut(list(seqs))
    return {b: by_seq[b.rsplit("-", 1)[0]] for b in ub}


def resplit(a):
    with open(os.path.join(a.out, "frame_ids.txt")) as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    blocks = [i.rsplit("_", 1)[0] for i in ids]
    seqs = sorted({b.rsplit("-", 1)[0] for b in blocks})
    assign = assign_split(blocks, seqs, a)
    split = {k: [i for i, b in enumerate(blocks) if assign[b] == k] for k in ("train", "val", "test")}
    with open(os.path.join(a.out, "split.json"), "w") as fh:
        json.dump({"sequences": assign, "frames": split}, fh)
    mp = os.path.join(a.out, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    meta.update(split_mode=a.split_mode, split_seed=a.seed)
    with open(mp, "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"resplit ({a.split_mode}): blocks {len(set(blocks))} | frames train/val/test: "
          f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])}")


def scene(rng, n_obj):
    objs = [(rng.uniform(5, 45), rng.uniform(-20, 20), rng.uniform(0.5, 2.5), rng.uniform(0.5, 4)) for _ in range(n_obj)]
    # lidar: ground on a grid of rays + obstacle surfaces
    ang = np.radians(np.linspace(-60, 60, 360))
    rng_r = np.linspace(1.5, 55, 160)
    A, R = np.meshgrid(ang, rng_r)
    gx, gy = (R * np.cos(A)).ravel(), (R * np.sin(A)).ravel()
    keep = np.ones(gx.shape, bool)
    pts = []
    for (ox, oy, w, l) in objs:
        inside = (gx > ox) & (np.abs(np.arctan2(gy, gx) - np.arctan2(oy, ox)) < np.arctan2(w / 2, ox))
        keep &= ~inside                                   # shadow behind the object
        yy, zz = np.meshgrid(np.linspace(oy - w / 2, oy + w / 2, 8), np.linspace(-1.2, 0.3, 6))
        pts.append(np.c_[np.full(yy.size, ox), yy.ravel(), zz.ravel()])
    ground = np.c_[gx[keep], gy[keep], np.full(keep.sum(), -1.6) + rng.normal(0, 0.03, keep.sum())]
    lidar = np.vstack([ground] + pts)
    lidar = np.c_[lidar, rng.uniform(0, 1, len(lidar))].astype(np.float32)
    # radar: a few noisy detections per object plus clutter
    rad = []
    for (ox, oy, w, l) in objs:
        k = rng.integers(2, 8)
        rad.append(np.c_[ox + rng.normal(0, 0.3, k), oy + rng.normal(0, 0.3, k), rng.normal(-0.5, 0.3, k)])
    k = rng.integers(10, 40)
    rad.append(np.c_[rng.uniform(2, 50, k), rng.uniform(-30, 30, k), rng.normal(-0.5, 0.5, k)])
    rad = np.vstack(rad)
    n = len(rad)
    radar = np.c_[rad, rng.normal(5, 5, n), rng.normal(0, 2, n), rng.normal(0, 1, n), np.zeros(n)].astype(np.float32)
    return lidar, radar


RES, NBINS, NAZ = 0.0596, 1000, 400


def radar_png(path, lidar, rng):
    from PIL import Image
    raw = np.zeros((NAZ, 11 + NBINS), np.uint8)
    enc = (np.arange(NAZ) * 5600 // NAZ).astype(np.uint16)
    raw[:, 8:10] = enc.view(np.uint8).reshape(-1, 2)
    raw[:, 10] = 255
    power = rng.uniform(0, 40, (NAZ, NBINS))
    obst = lidar[lidar[:, 2] > -1.2]                       # obstacle points -> strong returns
    a = np.mod(np.arctan2(obst[:, 1], obst[:, 0]), 2 * np.pi)
    i = (a / (2 * np.pi) * NAZ).astype(int) % NAZ
    r = (np.hypot(obst[:, 0], obst[:, 1]) / RES).astype(int)
    ok = r < NBINS
    power[i[ok], r[ok]] = 230
    raw[:, 11:] = power.astype(np.uint8)
    Image.fromarray(raw).save(path)


def make_fake(out, frames=120, sequences=2):
    """Tiny fake dataset in the Boreas layout (tests only; numbers are meaningless)."""
    a = SimpleNamespace(out=out, frames=frames, sequences=sequences)
    rng = np.random.default_rng(0)
    per = a.frames // a.sequences
    for s in range(a.sequences):
        sd = os.path.join(a.out, f"boreas-2021-01-{s + 1:02d}-12-00")
        for sub in ("radar", "lidar", "calib", "applanix"):
            os.makedirs(os.path.join(sd, sub), exist_ok=True)
        np.savetxt(os.path.join(sd, "calib", "T_radar_lidar.txt"), np.diag([1.0, 1.0, -1.0, 1.0]))   # radar frame is z-down
        rows = ["GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up"]
        t0 = 1_600_000_000_000_000 + s * 10 ** 10
        for k in range(per):
            t = t0 + k * 250_000
            lidar, _ = scene(rng, rng.integers(2, 7))
            pts = np.c_[lidar[:, :3], lidar[:, 3], np.zeros(len(lidar)), np.zeros(len(lidar))].astype(np.float32)
            pts.tofile(os.path.join(sd, "lidar", f"{t + 20_000}.bin"))
            radar_png(os.path.join(sd, "radar", f"{t}.png"), lidar, rng)
            rows.append(f"{t},0,0,0,{rng.uniform(0, 10):.2f},{rng.uniform(0, 10):.2f},0")
        with open(os.path.join(sd, "applanix", "radar_poses.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")
    print(f"fake Boreas with {per * a.sequences} frames in {a.out}")


def preview(data, frames, out):
    """Picture of radar channel 0 and labels of a few frames, to check orientation and alignment."""
    a = SimpleNamespace(data=data, frames=frames, out=out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = np.load(os.path.join(a.data, "inputs.npy"), mmap_mode="r")
    Y = np.load(os.path.join(a.data, "labels.npy"), mmap_mode="r")
    fr = [f for f in a.frames if f < len(Y)]
    fig, ax = plt.subplots(len(fr), 2, figsize=(9, 2.6 * len(fr)), squeeze=False)
    for k, f in enumerate(fr):
        ax[k, 0].imshow(np.asarray(X[f, 0], np.float32), origin="lower", aspect="auto", cmap="magma")
        ax[k, 0].set_title(f"frame {f}: radar input, channel 0", fontsize=9)
        ax[k, 1].imshow(Y[f], origin="lower", aspect="auto", cmap="gray_r", vmin=0, vmax=1)
        ax[k, 1].set_title("label (black = occupied / not seen free)", fontsize=9)
        for j in range(2):
            ax[k, j].set_xlabel("azimuth bin (left -> right)", fontsize=8)
            ax[k, j].set_ylabel("range bin", fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(f"saved {a.out}; occupied fraction of these frames: {np.mean([Y[f].mean() for f in fr]):.3f}")
