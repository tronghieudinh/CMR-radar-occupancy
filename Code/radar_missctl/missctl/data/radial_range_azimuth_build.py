"""Build the range-azimuth input of every RADIal frame once and store it on disk (input of the second network family).

Purpose: computing the three channels of missctl.data.radial_range_azimuth takes a fraction of a second per frame on a GPU; the maps are
then 344 KB per frame as float16, so the whole data set (8 252 frames) is 2.8 GB and can be held in memory for training.
Steps: (1) every frame is read from the float16 cache of the normalised spectra (the cache agrees with the original spectra to 4.6e-4 in
this map, design radial_network_b.md), de-normalised, turned into the three channels and written unstandardised to ra_raw.npy
(float32 [N, 3, H, W]); (2) per-channel mean and standard deviation are computed over the training frames of the chosen split only;
(3) ra_input.npy (float16 [N, 3, H, W]) receives (raw - mean) / std; meta.json records everything needed to reproduce it.
Inputs: --data (radial_valeo folder: sample_ids.npy, split_<name>.json), --cache (float16 cache folder), --calibration
        (CalibrationTable.npy of the user's checkout of the data publisher), --out (new folder; refused if it exists), --split,
        --reverse_azimuth (set from missctl.model.check_azimuth_direction), --device, --limit (first frames only, for tests).
Outputs in --out: ra_raw.npy, ra_input.npy, meta.json (frame order = sample_ids.npy order; statistics; direction; hashes of the code and
        of the calibration file; seconds spent).
Run:  python -m missctl.data.radial_range_azimuth_build --data D --cache C --calibration T --out NEW_DIR [--split balanced] [--device cuda]
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import time

import numpy as np

from missctl.data import radial_range_azimuth as ra

FLOAT16_LIMIT = 6e4


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bounded_prefetch(function, items, depth=4):
    """Yield function(item) in order, with at most `depth` results computed ahead (a plain pool.map would load every frame into memory)."""
    items = list(items)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        window = collections.deque(pool.submit(function, item) for item in items[:depth])
        for next_index in range(depth, len(items) + depth):
            yield window.popleft().result()
            if next_index < len(items):
                window.append(pool.submit(function, items[next_index]))


def channel_statistics(raw, rows):
    """Per-channel (mean, std) over all cells of the frames `rows` of raw [N, 3, H, W], accumulated in float64 frame by frame."""
    total = np.zeros(raw.shape[1])
    squares = np.zeros(raw.shape[1])
    cells = 0
    for i in rows:
        x = np.asarray(raw[i], np.float64)
        total += x.sum(axis=(1, 2))
        squares += (x ** 2).sum(axis=(1, 2))
        cells += x.shape[1] * x.shape[2]
    mean = total / cells
    return mean, np.sqrt(np.maximum(squares / cells - mean ** 2, 0.0))


def build(data, cache, calibration, out, mean16, std16, split="balanced", reverse_azimuth=False, device="cuda", limit=None):
    """Write ra_raw.npy, ra_input.npy and meta.json into the new folder `out`; returns the meta dictionary."""
    start = time.time()
    matrix, window, _ = ra.load_calibration(calibration)
    maps = ra.make_torch_maps(matrix, window, device) if device != "cpu" else None
    ids = np.load(os.path.join(data, "sample_ids.npy"))
    if limit:
        ids = ids[:limit]
    with open(os.path.join(data, f"split_{split}.json"), encoding="utf-8") as f:
        train = np.array(json.load(f)["frames"]["train"], int)
    train = train[train < len(ids)]
    os.makedirs(out)                                     # refuses an existing folder: results are never overwritten

    def load(i):
        x = np.load(os.path.join(cache, f"fft_{int(ids[i]):06d}.npy"), allow_pickle=False)
        return ra.spectrum_from_normalised(x, mean16, std16)

    raw = None
    for i, spectrum in enumerate(bounded_prefetch(load, range(len(ids)))):
        channels = ra.frame_to_channels(spectrum, matrix, window, reverse_azimuth=reverse_azimuth, maps=maps)
        if raw is None:
            raw = np.lib.format.open_memmap(os.path.join(out, "ra_raw.npy"), "w+", np.float32, (len(ids),) + channels.shape)
        raw[i] = channels
    raw.flush()
    mean, std = channel_statistics(raw, train)
    final = np.lib.format.open_memmap(os.path.join(out, "ra_input.npy"), "w+", np.float16, raw.shape)
    worst = 0.0
    for i in range(len(ids)):
        x = ra.standardise(raw[i], mean, std)
        worst = max(worst, float(np.abs(x).max()))
        if not np.isfinite(x).all() or worst > FLOAT16_LIMIT:
            raise ValueError(f"frame {i}: standardised values do not fit float16")
        final[i] = x
    final.flush()
    meta = {"frames": int(len(ids)), "shape": list(raw.shape[1:]), "dtype": "float16", "split_for_statistics": split,
            "train_frames_for_statistics": int(len(train)), "channel_mean": mean.tolist(), "channel_std": std.tolist(),
            "channels": ["mean over Doppler (dB)", "max over Doppler (dB)", "mean (dB) minus median over range"],
            "reverse_azimuth": bool(reverse_azimuth), "max_abs_standardised": worst, "source": "float16 cache of the normalised spectra",
            "code_sha256": file_sha256(ra.__file__), "calibration_sha256": file_sha256(calibration), "seconds": round(time.time() - start, 1)}
    with open(os.path.join(out, "meta.json"), "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    from missctl.model import train_fftradnet as tf

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in ("--data", "--cache", "--calibration", "--out"):
        p.add_argument(flag, required=True)
    p.add_argument("--split", default="balanced"), p.add_argument("--device", default="cuda")
    p.add_argument("--reverse_azimuth", action="store_true"), p.add_argument("--limit", type=int)
    a = p.parse_args()
    meta = build(a.data, a.cache, a.calibration, a.out, tf.INPUT_MEAN, tf.INPUT_STD, a.split, a.reverse_azimuth, a.device, a.limit)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("channel_mean", "channel_std")}, indent=1))
    print("mean", meta["channel_mean"], "std", meta["channel_std"])


if __name__ == "__main__":
    main()
