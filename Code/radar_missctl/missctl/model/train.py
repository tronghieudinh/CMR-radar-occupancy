"""Occupancy networks for the prepared grids and export of their logits in the layout read by the pipeline:
<out>/seed<seed>/{val,test}_{logits,labels,speed}.npy and frame_ids_{val,test}.txt.

model "unet"   small U-Net (PyTorch), used in the paper
model "logreg" per-cell logistic regression in NumPy, only for tests without PyTorch
"""
import json
import os
import time

import numpy as np


# --------------------------------------------------------------------------- data
class Data:
    def __init__(self, root):
        self.root = root
        self.X = np.load(os.path.join(root, "inputs.npy"), mmap_mode="r")
        self.Y = np.load(os.path.join(root, "labels.npy"), mmap_mode="r")
        self.speed = np.load(os.path.join(root, "speed.npy"))
        with open(os.path.join(root, "frame_ids.txt")) as f:
            self.ids = [ln.strip() for ln in f if ln.strip()]
        with open(os.path.join(root, "split.json")) as f:
            self.split = {k: np.array(v, int) for k, v in json.load(f)["frames"].items()}
        tr = self.split["train"]
        sub = tr[np.linspace(0, len(tr) - 1, min(len(tr), 400)).astype(int)]
        x = np.asarray(self.X[sub], np.float32)
        self.mu = x.mean(axis=(0, 2, 3)).reshape(1, -1, 1, 1)
        self.sd = (x.std(axis=(0, 2, 3)) + 1e-3).reshape(1, -1, 1, 1)

    def batch(self, idx):
        x = (np.asarray(self.X[idx], np.float32) - self.mu) / self.sd
        return x, np.asarray(self.Y[idx], np.float32)


def export(d, out_dir, predict):
    os.makedirs(out_dir, exist_ok=True)
    for split in ("val", "test"):
        idx = d.split[split]
        z = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_logits.npy"), "w+", np.float32,
                                      (len(idx),) + d.Y.shape[1:])
        for s in range(0, len(idx), 16):
            z[s:s + 16] = predict(idx[s:s + 16])
        z.flush()
        np.save(os.path.join(out_dir, f"{split}_labels.npy"), np.asarray(d.Y[idx], np.uint8))
        np.save(os.path.join(out_dir, f"{split}_speed.npy"), d.speed[idx].astype(np.float32))
        with open(os.path.join(out_dir, f"frame_ids_{split}.txt"), "w") as f:
            f.writelines(d.ids[i] + "\n" for i in idx)
    print(f"  exported val/test to {out_dir}", flush=True)


# --------------------------------------------------------------------------- NumPy baseline (pipeline test only)
def _features(x):
    H = x.shape[2]
    r = np.broadcast_to(np.linspace(0, 1, H, dtype=np.float32)[None, None, :, None], (x.shape[0], 1) + x.shape[2:])
    pad = np.pad(x[:, :1], ((0, 0), (0, 0), (2, 2), (2, 2)), mode="edge")
    near = np.max(np.stack([pad[:, :, i:i + H, j:j + x.shape[3]] for i in range(5) for j in range(5)]), axis=0)
    return np.concatenate([x, r, r ** 2, near, np.ones_like(r)], axis=1)


def train_logreg(d, seed, a):
    rng = np.random.default_rng(seed)
    tr = d.split["train"]
    nf = d.X.shape[1] + 4
    w = np.zeros(nf, np.float64)
    for it in range(a.logreg_iters):
        idx = np.sort(rng.choice(tr, min(8, len(tr)), replace=False))
        x, y = d.batch(idx)
        f = _features(x).transpose(0, 2, 3, 1).reshape(-1, nf)
        y = y.reshape(-1)
        k = rng.choice(len(y), min(20000, len(y)), replace=False)
        p = 1 / (1 + np.exp(-(f[k] @ w)))
        w -= 0.5 * f[k].T @ (p - y[k]) / len(k)
    return lambda idx: (_features(d.batch(idx)[0]).transpose(0, 2, 3, 1) @ w).astype(np.float32)


# --------------------------------------------------------------------------- U-Net (PyTorch)
def train_unet(d, seed, a, ckpt):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if dev.type == "cpu" and a.threads:
        torch.set_num_threads(a.threads)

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

    net = UNet(d.X.shape[1], a.base).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    pw = torch.tensor(a.pos_weight, device=dev)
    start, best = 0, np.inf
    if os.path.exists(ckpt):                                     # resume
        st = torch.load(ckpt, map_location=dev)
        net.load_state_dict(st["net"]), opt.load_state_dict(st["opt"]), sched.load_state_dict(st["sched"])
        start, best = st["epoch"] + 1, st["best"]
        print(f"  resumed at epoch {start}", flush=True)

    def loss_fn(z, y):
        bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=pw)
        p = torch.sigmoid(z)
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        return bce + a.dice * dice

    tr, va = d.split["train"], d.split["val"]
    rng = np.random.default_rng(seed)
    for ep in range(start, a.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        perm = rng.permutation(tr)
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            x, y = d.batch(np.sort(perm[s:s + a.batch]))
            if rng.random() < 0.5:                               # left-right flip of the azimuth axis
                x, y = x[..., ::-1].copy(), y[..., ::-1].copy()
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            loss = loss_fn(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        sched.step()
        net.eval()
        vl = 0.0
        with torch.no_grad():
            for s in range(0, len(va), 16):
                x, y = d.batch(va[s:s + 16])
                vl += loss_fn(net(torch.from_numpy(x).to(dev)), torch.from_numpy(y).to(dev)).item() * len(x)
        vl /= max(len(va), 1)
        if vl < best:
            best = vl
            torch.save(net.state_dict(), ckpt + ".best")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best), ckpt)
        print(f"  epoch {ep + 1}/{a.epochs}  train {tot / max(len(tr), 1):.4f}  val {vl:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    net.load_state_dict(torch.load(ckpt + ".best", map_location=dev))
    net.eval()

    def predict(idx):
        with torch.no_grad():
            return net(torch.from_numpy(d.batch(idx)[0]).to(dev)).float().cpu().numpy()
    return predict


def train(a):
    """a: data, out, seeds, model, epochs, batch, base, lr, pos_weight, dice, cpu, threads, logreg_iters."""
    out = a.out or os.path.join(a.data, "runs")
    d = Data(a.data)
    print(f"frames train/val/test: {len(d.split['train'])}/{len(d.split['val'])}/{len(d.split['test'])}", flush=True)
    for seed in a.seeds:
        run_dir = os.path.join(out, f"seed{seed}")
        if os.path.exists(os.path.join(run_dir, "test_logits.npy")):
            print(f"seed {seed}: already exported, skipped (delete {run_dir} to redo)")
            continue
        print(f"seed {seed}: training {a.model}", flush=True)
        os.makedirs(run_dir, exist_ok=True)
        pred = train_logreg(d, seed, a) if a.model == "logreg" else train_unet(d, seed, a, os.path.join(run_dir, "model.pt"))
        export(d, run_dir, pred)
