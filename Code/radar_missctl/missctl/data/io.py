"""Data access, configuration and small file helpers.

Input layout (one folder per trained network, called a *run*):

    <data.root>/<run>/{val,test}_logits.npy   float32 [N, H, W]  network logits (row 0 = nearest range bin)
    <data.root>/<run>/{val,test}_labels.npy   uint8   [N, H, W]  1 = occupied (H1), 0 = free (H0)
    <data.root>/<run>/{val,test}_valid.npy    bool    [N, H, W]  optional mask of usable cells
    <data.root>/<run>/{val,test}_speed.npy    float32 [N]        optional ego speed (planning cost)
    <data.root>/<run>/frame_ids_{val,test}.txt                  optional, one id per line
    <data.root>/<run>/<external path>/{val,test}_prob.npy        optional external score maps (e.g. RAC)
"""
import copy
import csv
import io as _io
import json
import os
import re
import warnings

import numpy as np
import yaml


# --------------------------------------------------------------------------- configuration
def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_path"] = os.path.abspath(path)
    return cfg


def override(cfg, pairs):
    """Apply command-line overrides 'a.b.c=value' (value parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for kv in pairs or []:
        key, val = kv.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


def run_seed(run):
    """Integer used to seed random numbers of a run ('seed2026' -> 2026)."""
    digits = re.sub(r"\D", "", str(run))
    return int(digits) if digits else abs(hash(run)) % (2 ** 31)


# --------------------------------------------------------------------------- frames
class Split:
    """Frames of one split: logits z, labels y, valid mask, frame ids, speeds."""

    def __init__(self, z, y, valid, frame_ids, speed):
        self.z, self.y, self.valid, self.frame_ids, self.speed = z, y, valid, frame_ids, speed

    @property
    def n(self):
        return self.z.shape[0]


_CACHE = {}


def load_split(cfg, run, split):
    key = (cfg["data"]["root"], run, split, cfg["data"].get("max_frames"))
    if key in _CACHE:
        return _CACHE[key]
    d = os.path.join(cfg["data"]["root"], run)
    m = cfg["data"].get("max_frames")
    sl = slice(0, m) if m else slice(None)

    def arr(name, dtype):
        p = os.path.join(d, f"{split}_{name}.npy")
        if not os.path.exists(p):
            return None
        a = np.load(p, mmap_mode="r")[sl]
        return _orient(np.asarray(a, dtype), cfg)

    z, y = arr("logits", np.float32), arr("labels", np.uint8)
    if z is None or y is None:
        raise FileNotFoundError(f"{d}: {split}_logits.npy / {split}_labels.npy missing")
    v = arr("valid", bool)
    v = np.ones(y.shape, bool) if v is None else v
    p = os.path.join(d, f"frame_ids_{split}.txt")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            ids = [ln.strip() for ln in f if ln.strip()][: z.shape[0]]
    else:
        ids = [f"{split}_{i:06d}" for i in range(z.shape[0])]
    sp = os.path.join(d, f"{split}_speed.npy")
    speed = np.load(sp).astype(np.float64)[: z.shape[0]] if os.path.exists(sp) else np.zeros(z.shape[0])
    if len(_CACHE) > 4:
        _CACHE.clear()
    _CACHE[key] = Split(z, y, v, ids, speed)
    return _CACHE[key]


def load_external(cfg, run, path, split):
    """External score map (probabilities) or None."""
    p = os.path.join(cfg["data"]["root"], run, path, f"{split}_prob.npy")
    if not os.path.exists(p):
        return None
    m = cfg["data"].get("max_frames")
    a = np.load(p, mmap_mode="r")
    return _orient(np.asarray(a[:m] if m else a, np.float32), cfg)


def _orient(a, cfg):
    if cfg["data"].get("range_axis", 1) == 2:
        a = np.swapaxes(a, 1, 2)
    if not cfg["data"].get("near_first", True):
        a = a[:, ::-1, :]
    return np.ascontiguousarray(a)


def sequence_groups(frame_ids, regex, block=20, fallback=False):
    """Sequence index per frame (frame id without its trailing number).

    With fewer than four sequences the grouping is not usable: it raises ValueError, because contiguous blocks of `block` frames
    would silently replace the sequences of every block-level and split-by-sequence result. fallback=True (config data.block_fallback)
    accepts the blocks on purpose and warns."""
    rx = re.compile(regex)
    seq = [(rx.match(f).group(1) if rx.match(f) else f) for f in frame_ids]
    _, inv = np.unique(np.array(seq), return_inverse=True)
    if inv.max() + 1 < 4:
        if not fallback:
            raise ValueError(f"only {inv.max() + 1} sequence(s) found in {len(frame_ids)} frame ids with the pattern {regex!r} "
                             f"(first ids: {list(frame_ids[:3])}); give frame_ids with sequence names, or set data.block_fallback: true "
                             f"to use blocks of {block} frames instead")
        warnings.warn(f"fewer than four sequences: using contiguous blocks of {block} frames as groups", stacklevel=2)
        inv = np.arange(len(frame_ids)) // block
    return inv


# --------------------------------------------------------------------------- output helpers
def out_path(cfg, *parts):
    p = os.path.join(cfg["output"]["dir"], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _atomic_bytes(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    buf = _io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    _atomic_bytes(path, buf.getvalue().encode("utf-8"))


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    _atomic_bytes(path, json.dumps(obj, indent=1, default=_json_default).encode("utf-8"))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_npz(path, **arrays):
    buf = _io.BytesIO()
    np.savez(buf, **arrays)
    _atomic_bytes(path, buf.getvalue())


def write_text(path, text):
    _atomic_bytes(path, text.encode("utf-8"))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)
