"""Post-hoc calibrators: logit z -> occupancy score s in [0, 1].

Every calibrator has   fit(z, y, valid) -> self,   apply(z) -> s,   to_dict() / from_dict().
Fitting uses the validation split only. Add a new calibrator by subclassing `Calibrator`
and registering it in REGISTRY.

    name                 map                                         changes the DET curve?
    uncalibrated         s = sigmoid(z)                              no (reference)
    temperature          sigmoid(z / T)                              no
    range_temperature    sigmoid(z / T_b), one T per range bin       only across bins
    platt                sigmoid(a z + c)                            no (a > 0)
    isotonic / spline    monotone table on sigmoid(z)                no (can merge points)
    range_isotonic       one monotone table per range bin            only across bins
    spatial_hist         one reliability table per image region      only across regions
    llc                  logistic regression on 11 local features    yes, in principle
    lts                  sigmoid(z / T_u), T_u from a small CNN      no (needs PyTorch)
    external             score map read from disk (e.g. RAC)         --
"""
import numpy as np
from scipy import ndimage, optimize
from scipy.special import expit

from .detection import range_bins, sigmoid


class Calibrator:
    kind = "base"

    def __init__(self, name, **opts):
        self.name, self.opts, self.params = name, opts, {}

    def fit(self, z, y, valid):
        return self

    def apply(self, z):
        raise NotImplementedError

    def to_dict(self):
        return {"name": self.name, "kind": self.kind, "opts": self.opts, "params": self.params}

    @staticmethod
    def from_dict(d):
        c = REGISTRY[d["kind"]](d["name"], **d.get("opts", {}))
        c.params = d["params"]
        return c


# --------------------------------------------------------------------------- helpers
def subsample(z, y, valid, max_pixels=2_000_000, batch_frames=4, seed=2026):
    """Uniform pixel subsample drawn per batch of frames (as in the original experiments)."""
    n = z.shape[0]
    nb = int(np.ceil(n / batch_frames))
    zs, ys, remaining = [], [], int(max_pixels)
    for i, s in enumerate(range(0, n, batch_frames)):
        v = valid[s:s + batch_frames]
        zz, yy = z[s:s + batch_frames][v], y[s:s + batch_frames][v]
        per = max(1, min(remaining, int(max_pixels) // max(1, nb)))
        if zz.size > per:
            idx = np.random.default_rng(seed + i).choice(zz.size, per, replace=False)
            zz, yy = zz[idx], yy[idx]
        zs.append(zz)
        ys.append(yy)
        remaining -= zz.size
        if remaining <= 0:
            break
    return np.concatenate(zs).astype(np.float64), np.concatenate(ys).astype(np.float64)


def _fit_temperature(z, y):
    def nll(logt):
        lz = z / np.exp(logt)
        return np.mean(np.logaddexp(0.0, lz) - y * lz)
    r = optimize.minimize_scalar(nll, bounds=(np.log(1e-3), np.log(100.0)), method="bounded",
                                 options={"xatol": 1e-7})
    return float(np.exp(r.x))


def _pava(y, w):
    lv, wt, st, en = [], [], [], []
    for i, (yi, wi) in enumerate(zip(y, w)):
        lv.append(float(yi)); wt.append(float(max(wi, 1e-12))); st.append(i); en.append(i)
        while len(lv) >= 2 and lv[-2] > lv[-1]:
            nw = wt[-2] + wt[-1]
            lv[-2] = (lv[-2] * wt[-2] + lv[-1] * wt[-1]) / nw
            wt[-2] = nw; en[-2] = en[-1]
            lv.pop(); wt.pop(); st.pop(); en.pop()
    out = np.zeros(len(y))
    for l, s, e in zip(lv, st, en):
        out[s:e + 1] = l
    return out


def _fit_table(z, y, n_bins=25, mode="isotonic", smoothing=1.0):
    """Reliability table on sigmoid(z): 'histogram' (raw), 'isotonic' (PAVA), 'spline'
    (smoothed with [1,2,3,2,1]/9, then PAVA)."""
    p = sigmoid(np.asarray(z, np.float64)).ravel()
    y = np.asarray(y, np.float64).ravel()
    if p.size == 0:
        return {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.minimum(np.searchsorted(edges, p, side="right") - 1, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(float)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    emp = np.where(cnt > 0, (sy + smoothing * y.mean()) / (cnt + smoothing), np.nan)
    good = np.isfinite(emp)
    e = np.interp(centers, centers[good], emp[good]) if good.any() else centers.copy()
    if mode == "isotonic":
        vals = _pava(e, np.maximum(cnt, 1.0))
    elif mode == "spline":
        k = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
        vals = _pava(np.convolve(np.pad(e, (2, 2), mode="edge"), k, mode="valid"), np.maximum(cnt, 1.0))
    else:
        vals = e
    vals = np.clip(vals, 1e-6, 1 - 1e-6)
    return {"x": [0.0] + centers.tolist() + [1.0], "y": [float(vals[0])] + vals.tolist() + [float(vals[-1])]}


def _apply_table(p, t):
    xs = np.clip(np.asarray(t["x"], float), 0, 1)
    ys = np.clip(np.asarray(t["y"], float), 1e-6, 1 - 1e-6)
    return np.clip(np.interp(np.clip(p, 0, 1), xs, ys), 1e-6, 1 - 1e-6)


def _bounds(edges, n):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = int(round(lo * n))
        out.append((s, min(n, max(s + 1, int(round(hi * n))))))
    return out


# --------------------------------------------------------------------------- calibrators
class Uncalibrated(Calibrator):
    kind = "uncalibrated"

    def apply(self, z):
        return sigmoid(z).astype(np.float32)


class Temperature(Calibrator):
    kind = "temperature"

    def fit(self, z, y, valid):
        zs, ys = subsample(z, y, valid, self.opts.get("max_pixels", 2_000_000), seed=self.opts.get("subsample_seed", 2026))
        self.params = {"T": _fit_temperature(zs, ys)}
        return self

    def apply(self, z):
        return sigmoid(z / self.params["T"]).astype(np.float32)


class RangeTemperature(Calibrator):
    kind = "range_temperature"

    def fit(self, z, y, valid):
        edges = self.opts.get("edges", [0.0, 0.33, 0.66, 1.0])
        temps = []
        for s, e in _bounds(edges, z.shape[1]):
            v = valid[:, s:e, :]
            temps.append(_fit_temperature(z[:, s:e, :][v].astype(np.float64), y[:, s:e, :][v].astype(np.float64)))
        self.params = {"edges": edges, "T": temps}
        return self

    def apply(self, z):
        out = np.empty(z.shape, np.float32)
        for (s, e), T in zip(_bounds(self.params["edges"], z.shape[1]), self.params["T"]):
            out[:, s:e, :] = sigmoid(z[:, s:e, :] / T)
        return out


class Platt(Calibrator):
    kind = "platt"

    def fit(self, z, y, valid):
        zs, ys = subsample(z, y, valid, self.opts.get("max_pixels", 2_000_000), seed=self.opts.get("subsample_seed", 2026))

        def nll(a, c):                                 # mean negative log-likelihood, stable for large |a z + c|
            t = a * zs + c
            return float(np.mean(np.logaddexp(0.0, t) - ys * t))
        a, c = 1.0, 0.0
        f = nll(a, c)
        for _ in range(100):                          # Newton iterations on the log-likelihood
            p = sigmoid(a * zs + c)
            ga, gc = np.mean((p - ys) * zs), np.mean(p - ys)
            w = p * (1 - p)
            haa, hac, hcc = np.mean(w * zs * zs) + 1e-12, np.mean(w * zs), np.mean(w) + 1e-12
            det = haa * hcc - hac ** 2
            da, dc = (hcc * ga - hac * gc) / det, (-hac * ga + haa * gc) / det
            if not (np.isfinite(da) and np.isfinite(dc)):
                break
            step = 1.0                                 # a full Newton step unless it increases the loss (then halve it)
            for _ in range(40):
                f2 = nll(a - step * da, c - step * dc)
                if f2 <= f + 1e-15 * abs(f):
                    break
                step /= 2
            else:
                break                                  # no step lowers the loss: keep the current parameters
            a, c, f = a - step * da, c - step * dc, f2
            if step * (abs(da) + abs(dc)) < 1e-10 or max(abs(a), abs(c)) > 1e6:   # converged, or separable data (the optimum is at infinity)
                break
        self.params = {"a": float(a), "c": float(c)}
        return self

    def apply(self, z):
        return sigmoid(self.params["a"] * z + self.params["c"]).astype(np.float32)


class Table(Calibrator):
    """Global reliability table: opts mode = 'isotonic' | 'spline' | 'histogram'."""
    kind = "table"

    def fit(self, z, y, valid):
        zs, ys = subsample(z, y, valid, self.opts.get("max_pixels", 2_000_000), seed=self.opts.get("subsample_seed", 2026))
        self.params = _fit_table(zs, ys, self.opts.get("n_bins", 25), self.opts.get("mode", "isotonic"))
        return self

    def apply(self, z):
        return _apply_table(sigmoid(z.astype(np.float64)), self.params).astype(np.float32)


class RegionTable(Calibrator):
    """One reliability table per region: opts row_edges (range), col_edges (azimuth), mode."""
    kind = "region_table"

    def fit(self, z, y, valid):
        re_, ce = self.opts.get("row_edges", [0.0, 0.33, 0.66, 1.0]), self.opts.get("col_edges", [0.0, 1.0])
        mode, nb = self.opts.get("mode", "isotonic"), self.opts.get("n_bins", 25)
        tabs = []
        for rs, rend in _bounds(re_, z.shape[1]):
            for cs, cend in _bounds(ce, z.shape[2]):
                v = valid[:, rs:rend, cs:cend]
                tabs.append(_fit_table(z[:, rs:rend, cs:cend][v], y[:, rs:rend, cs:cend][v], nb, mode))
        self.params = {"row_edges": re_, "col_edges": ce, "tables": tabs}
        return self

    def apply(self, z):
        p = sigmoid(z.astype(np.float64))
        out = p.copy()
        k = 0
        for rs, rend in _bounds(self.params["row_edges"], z.shape[1]):
            for cs, cend in _bounds(self.params["col_edges"], z.shape[2]):
                out[:, rs:rend, cs:cend] = _apply_table(p[:, rs:rend, cs:cend], self.params["tables"][k])
                k += 1
        return out.astype(np.float32)


LLC_FEATURES = ["bias", "z", "z*range", "range", "range^2", "azimuth^2", "entropy",
                "mean7x7", "max3x3", "min3x3", "z*mean7x7"]


def llc_features(z):
    n, H, W = z.shape
    zc = np.clip(z.astype(np.float32), -15, 15)
    p = expit(zc)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ent = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
    r = np.broadcast_to(np.linspace(0, 1, H, dtype=np.float32)[None, :, None], z.shape)
    a = np.broadcast_to(np.linspace(-1, 1, W, dtype=np.float32)[None, None, :], z.shape)
    d7 = ndimage.uniform_filter(p, size=(1, 7, 7), mode="nearest")
    pmax = ndimage.maximum_filter(p, size=(1, 3, 3), mode="nearest")
    pmin = ndimage.minimum_filter(p, size=(1, 3, 3), mode="nearest")
    return np.stack([np.ones(z.shape, np.float32), zc, zc * r, r, r * r, a * a, ent, d7, pmax, pmin, zc * d7],
                    -1).astype(np.float32)


class LLC(Calibrator):
    """Local logistic calibration: logistic regression on 11 local features, plain NLL."""
    kind = "llc"

    def fit(self, z, y, valid, chunk=16):
        rng = np.random.default_rng(self.opts.get("seed", 2026))
        per = max(1, int(self.opts.get("max_pixels", 2_000_000)) // max(z.shape[0], 1))
        X, Y = [], []
        for s in range(0, z.shape[0], chunk):
            F = llc_features(np.asarray(z[s:s + chunk]))
            for k in range(F.shape[0]):
                idx = np.flatnonzero(valid[s + k])
                if idx.size > per:
                    idx = rng.choice(idx, per, replace=False)
                X.append(F[k].reshape(-1, F.shape[-1])[idx])
                Y.append(y[s + k].reshape(-1)[idx])
        X = np.concatenate(X).astype(np.float64)
        Y = np.concatenate(Y).astype(np.float64)
        mu, sd = X.mean(0), X.std(0)
        mu[0], sd[0] = 0.0, 1.0
        sd[sd < 1e-8] = 1.0
        Xs = (X - mu) / sd
        l2 = self.opts.get("l2", 1e-4)

        def loss(w):
            s_ = Xs @ w
            g = Xs.T @ (expit(s_) - Y) / len(Y)
            g[1:] += 2 * l2 * w[1:]
            return np.mean(np.logaddexp(0.0, s_) - Y * s_) + l2 * np.sum(w[1:] ** 2), g
        w0 = np.zeros(X.shape[1])
        w0[1] = sd[1]
        r = optimize.minimize(loss, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.params = {"features": LLC_FEATURES, "w": r.x.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}
        return self

    def apply(self, z, chunk=16):
        w, mu, sd = (np.asarray(self.params[k]) for k in ("w", "mu", "sd"))
        out = np.empty(z.shape, np.float32)
        for s in range(0, z.shape[0], chunk):
            F = llc_features(np.asarray(z[s:s + chunk])).astype(np.float64)
            out[s:s + chunk] = expit(((F - mu) / sd) @ w)
        return out


class LTS(Calibrator):
    """Local temperature scaling: a small CNN on [z, range, azimuth] predicts T_u > 0.
    Requires PyTorch; trained by NLL on a sequence-level split of the validation frames."""
    kind = "lts"

    def _net(self):
        import torch.nn as nn
        ch, layers = self.opts.get("channels", 16), self.opts.get("layers", 4)
        mods, cin = [], 3
        for _ in range(layers):
            mods += [nn.Conv2d(cin, ch, 3, padding=1), nn.ReLU(inplace=True)]
            cin = ch
        mods.append(nn.Conv2d(cin, 1, 1))
        net = nn.Sequential(*mods)
        nn.init.zeros_(net[-1].weight)
        nn.init.constant_(net[-1].bias, float(np.log(np.expm1(0.9))))   # T = 1 at start
        return net

    def _logits(self, net, z, device, batch=8):
        import torch
        import torch.nn.functional as F
        H, W = z.shape[1:]
        r = np.broadcast_to(np.linspace(0, 1, H, dtype=np.float32)[:, None], (H, W))
        a = np.broadcast_to(np.linspace(0, 1, W, dtype=np.float32)[None, :], (H, W))
        geo = torch.from_numpy(np.stack([r, a])[None].copy()).to(device)
        out = np.empty(z.shape, np.float32)
        with torch.no_grad():
            for i in range(0, z.shape[0], batch):
                t = torch.from_numpy(np.ascontiguousarray(z[i:i + batch][:, None])).to(device)
                T = 0.1 + F.softplus(net(torch.cat([t, geo.expand(t.shape[0], -1, -1, -1)], 1)))
                out[i:i + batch] = (t / T).cpu().numpy()[:, 0]
        return out

    def fit(self, z, y, valid, fit_mask=None):
        import torch
        import torch.nn.functional as F
        torch.manual_seed(self.opts.get("seed", 2026))
        rng = np.random.default_rng(self.opts.get("seed", 2026))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = self._net().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.opts.get("lr", 1e-3))
        n = z.shape[0]
        fit_idx = np.flatnonzero(fit_mask) if fit_mask is not None else np.arange(n)[: int(0.7 * n)]
        sel_idx = np.setdiff1d(np.arange(n), fit_idx)
        H, W = z.shape[1:]
        r = np.broadcast_to(np.linspace(0, 1, H, dtype=np.float32)[:, None], (H, W))
        a = np.broadcast_to(np.linspace(0, 1, W, dtype=np.float32)[None, :], (H, W))
        geo = torch.from_numpy(np.stack([r, a])[None].copy()).to(dev)
        bs = self.opts.get("batch", 8)

        def batch_loss(idx):
            t = lambda x, dt=np.float32: torch.from_numpy(np.ascontiguousarray(x[idx][:, None].astype(dt))).to(dev)  # noqa: E731
            zz, yy, vv = t(z), t(y), t(valid)
            T = 0.1 + F.softplus(net(torch.cat([zz, geo.expand(zz.shape[0], -1, -1, -1)], 1)))
            l = F.binary_cross_entropy_with_logits(zz / T, yy, reduction="none")
            return (l * vv).sum(), vv.sum()
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.opts.get("epochs", 50)):
            net.train()
            perm = fit_idx[rng.permutation(len(fit_idx))]
            for i in range(0, len(perm), bs):
                l, c = batch_loss(np.sort(perm[i:i + bs]))
                opt.zero_grad(); (l / c.clamp_min(1)).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                tot = cnt = 0.0
                for i in range(0, len(sel_idx), bs):
                    l, c = batch_loss(sel_idx[i:i + bs])
                    tot += float(l); cnt += float(c)
            sc = tot / max(cnt, 1)
            if sc < best:
                best, bad = sc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.opts.get("patience", 8):
                    break
        self.params = {"state": {k: v.numpy().tolist() for k, v in best_state.items()}}
        return self

    def apply(self, z):
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = self._net()
        net.load_state_dict({k: torch.tensor(np.asarray(v, np.float32)) for k, v in self.params["state"].items()})
        return sigmoid(self._logits(net.to(dev).eval(), z, dev)).astype(np.float32)


class External(Calibrator):
    """Score map produced elsewhere (e.g. RAC); opts path = sub-folder of the run folder."""
    kind = "external"


REGISTRY = {c.kind: c for c in (Uncalibrated, Temperature, RangeTemperature, Platt, Table, RegionTable, LLC, LTS, External)}


def build(spec):
    """spec = {name, kind, **opts} from the configuration."""
    spec = dict(spec)
    name, kind = spec.pop("name"), spec.pop("kind")
    return REGISTRY[kind](name, **spec)


def bins_of(cfg, H):
    return range_bins(H, cfg["geometry"]["range_bin_edges"])
