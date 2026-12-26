"""Float16 cache of the normalised RADIal range-Doppler spectra, for fast training from an SSD.

Purpose: one raw frame is a complex64 array of 16.8 MB; five networks times many epochs read the training frames over
and over. The cache stores each frame already standardised (missctl.model.train_fftradnet.normalise_fft) in float16,
8.4 MB per frame (69 GB for the 8 252 frames). Normalised values stay below about 130 in magnitude (float16 holds up to
65 504) and the rounding error is at most 4.9e-4 relative, smaller than the 3.9e-3 of the bfloat16 used in mixed precision.
Inputs:
    --root  extracted RADIal archive (radar_FFT/fft_<sample_id:06d>.npy)
    --data  folder of missctl.data.radial_valeo (sample_ids.npy lists the frames)
    --out   cache folder, receives fft_<sample_id:06d>.npy float16 [32, 512, 256]; may exist (resumes, finished files
            are kept) and gets meta.json once all frames are written
Run:  python -m missctl.data.radial_fft_cache --root R --data D --out O [--workers 4]
"""
import argparse
import json
import multiprocessing
import os

import numpy as np

from missctl.model.train_fftradnet import INPUT_MEAN, INPUT_STD, normalise_fft


def cache_name(sample_id):
    return f"fft_{int(sample_id):06d}.npy"


def _convert(args):
    root, out, sid = args
    target = os.path.join(out, cache_name(sid))
    if os.path.exists(target):
        return 0
    x = normalise_fft(np.load(os.path.join(root, "radar_FFT", cache_name(sid)), allow_pickle=False))
    if not np.isfinite(x).all() or np.abs(x).max() > 6e4:
        raise ValueError(f"frame {sid}: normalised values do not fit float16")
    tmp = target + ".part"
    with open(tmp, "wb") as f:                                   # overwrite-ok: a half-written .part file is redone
        np.save(f, x.astype(np.float16))
    os.replace(tmp, target)                                      # overwrite-ok: atomic rename of the finished .part file
    return 1


def build(root, data, out, workers=4):
    """Convert every frame listed in <data>/sample_ids.npy; returns the number of frames written in this call."""
    ids = np.load(os.path.join(data, "sample_ids.npy"))
    os.makedirs(out, exist_ok=True)
    jobs = [(root, out, int(s)) for s in ids]
    with multiprocessing.Pool(workers) as pool:
        written = sum(pool.imap_unordered(_convert, jobs, chunksize=4))
    left = [n for n in os.listdir(out) if n.endswith(".part")]
    have = sum(1 for s in ids if os.path.exists(os.path.join(out, cache_name(s))))
    if left or have != len(ids):
        raise RuntimeError(f"cache incomplete: {have}/{len(ids)} frames, {len(left)} partial files")
    meta = dict(frames=int(len(ids)), dtype="float16", shape=[32, 512, 256],
                input_mean=INPUT_MEAN.tolist(), input_std=INPUT_STD.tolist())
    path = os.path.join(out, "meta.json")
    if not os.path.exists(path):
        with open(path, "x", encoding="utf-8") as f:
            json.dump(meta, f)
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True), p.add_argument("--data", required=True), p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    print("frames written", build(a.root, a.data, a.out, a.workers))


if __name__ == "__main__":
    main()
