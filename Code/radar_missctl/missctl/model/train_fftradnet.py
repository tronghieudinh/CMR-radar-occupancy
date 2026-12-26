"""Train FFT-RadNet (free-space branch) on RADIal and export logits in the layout read by the pipeline.

Purpose: network A of the RADIal experiments. The network sees the raw range-Doppler spectrum of the radar and
predicts, for every cell of the 256 x 224 range-azimuth grid, whether the cell is free. The pipeline works with
occupancy, so the exported logit is the negative free-space logit (positive = occupied) and the labels are the
occupied labels written by missctl.data.radial_valeo.

Inputs:
    --data     folder written by missctl.data.radial_valeo (labels.npy, sample_ids.npy, frame_ids.txt, split_*.json)
    --root     extracted RADIal archive (radar_FFT/fft_<sample_id:06d>.npy, complex64 [512, 256, 16])
    --cache    optional folder of missctl.data.radial_fft_cache (normalised float16 frames); read instead of --root
    --split    'balanced' (recording-disjoint 60/20/20, primary), 'official' (benchmark validation and test recordings) or
               'session' (sessions of recordings closer than 60 s kept whole; sensitivity branch, missctl.data.radial_sessions)
    --out      folder that receives seed<seed>/{val,test}_{logits,labels}.npy and frame_ids_{val,test}.txt
Training follows the benchmark script (Adam, learning rate 1e-4, step schedule 10 epochs x 0.9, batch 4, plain
binary cross-entropy on the free-space map, per-channel input statistics of the benchmark); the model with the
lowest validation loss is exported. Only the free-space branch is trained: the occupancy task does not use boxes.
Run:  python -m missctl.model.train_fftradnet --data D --root R --out O --seeds 2026 [--epochs 20] [--max_batches 50]
"""
import argparse
import json
import os
import time

import numpy as np

# Per-channel statistics of the benchmark (FFTRadNet/config/config_FFTRadNet_192_56.json): 16 real, then 16 imaginary.
INPUT_MEAN = np.array([
    -2.6244e-03, -2.1335e-01, 1.8789e-02, -1.4427e+00, -3.7618e-01, 1.3594e+00, -2.2987e-01, 1.2244e-01,
    1.7359e+00, -6.5345e-01, 3.7976e-01, 5.5521e+00, 7.7462e-01, -1.5589e+00, -7.2473e-01, 1.5182e+00,
    -3.7189e-01, -8.8332e-02, -1.6194e-01, 1.0984e+00, 9.9929e-01, -1.0495e+00, 1.9972e+00, 9.2869e-01,
    1.8991e+00, -2.3772e-01, 2.0000e+00, 7.7737e-01, 1.3239e+00, 1.1817e+00, -6.9696e-01, 4.4288e-01], np.float32)
INPUT_STD = np.array([
    20775.3809, 23085.5000, 23017.6387, 14548.6357, 32133.5547, 28838.8047, 27195.8945, 33103.7148,
    32181.5273, 35022.1797, 31259.1895, 36684.6133, 33552.9258, 25958.7539, 29532.6230, 32646.8984,
    20728.3320, 23160.8828, 23069.0449, 14915.9053, 32149.6172, 28958.5840, 27210.8652, 33005.6602,
    31905.9336, 35124.9180, 31258.4316, 31086.0273, 33628.5352, 25950.2363, 29445.2598, 32885.7422], np.float32)


def normalise_fft(spectrum):
    """complex [512, 256, 16] -> float32 [32, 512, 256]: real parts then imaginary parts, standardised per channel."""
    if spectrum.shape != (512, 256, 16):
        raise ValueError(f"spectrum must be 512 x 256 x 16, got {spectrum.shape}")
    x = np.concatenate([spectrum.real, spectrum.imag], axis=2).astype(np.float32)
    x = (x - INPUT_MEAN) / INPUT_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def occupied_logit(free_logit):
    """The network scores 'free'; the pipeline wants 'occupied' (label 1 = occupied), so the logit changes sign."""
    return -np.asarray(free_logit, np.float32)


def read_split(data, name):
    """{split: int array of row indices} from <data>/split_<name>.json."""
    with open(os.path.join(data, f"split_{name}.json"), encoding="utf-8") as f:
        return {k: np.array(v, int) for k, v in json.load(f)["frames"].items()}


def export(data, split, net_predict, out_dir, ids, labels):
    """Write {val,test}_logits/labels.npy and frame_ids for the rows in `split`; net_predict(rows) -> [n,256,224]."""
    os.makedirs(out_dir, exist_ok=True)
    for name in ("val", "test"):
        rows = split[name]
        z = np.lib.format.open_memmap(os.path.join(out_dir, f"{name}_logits.npy"), "w+", np.float32,
                                      (len(rows),) + labels.shape[1:])
        for s in range(0, len(rows), 16):
            z[s:s + 16] = occupied_logit(net_predict(rows[s:s + 16]))
        z.flush()
        np.save(os.path.join(out_dir, f"{name}_labels.npy"), np.asarray(labels[rows], np.uint8))
        with open(os.path.join(out_dir, f"frame_ids_{name}.txt"), "w", encoding="utf-8") as f:  # overwrite-ok: the seed folder holds only this run; a half-written export is redone
            f.writelines(ids[i] + "\n" for i in rows)
    print(f"  exported val/test to {out_dir}", flush=True)


def run(a):
    """a: data, root, cache, split, out, seeds, epochs, batch, lr, workers, max_batches, amp, valeo_repo."""
    import torch
    import torch.nn as nn
    from torch.optim import Adam, lr_scheduler
    from torch.utils.data import DataLoader, Dataset

    from missctl.model.valeo_fftradnet import build_segmentation_net

    labels = np.load(os.path.join(a.data, "labels.npy"), mmap_mode="r")
    sample_ids = np.load(os.path.join(a.data, "sample_ids.npy"))
    # the session split exports ids that start with the session name (frame_ids_session.txt), so the pipeline groups by session
    with open(os.path.join(a.data, "frame_ids_session.txt" if a.split == "session" else "frame_ids.txt"), encoding="utf-8") as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    split = read_split(a.data, a.split)
    print(f"frames train/val/test: {len(split['train'])}/{len(split['val'])}/{len(split['test'])}", flush=True)
    dev = torch.device("cuda")

    class Frames(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = int(self.rows[i])
            if a.cache:
                x = np.load(os.path.join(a.cache, f"fft_{sample_ids[r]:06d}.npy"), allow_pickle=False).astype(np.float32)
            else:
                x = normalise_fft(np.load(os.path.join(a.root, "radar_FFT", f"fft_{sample_ids[r]:06d}.npy"), allow_pickle=False))
            free = 1.0 - np.asarray(labels[r], np.float32)
            return torch.from_numpy(x), torch.from_numpy(free)

    def loader(rows, shuffle, batch):
        return DataLoader(Frames(rows), batch_size=batch, shuffle=shuffle, num_workers=a.workers, pin_memory=True,
                          drop_last=shuffle, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)

    def new_net():
        return build_segmentation_net(a.valeo_repo).to(dev)

    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(net, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp):
            return net(x)["Segmentation"][:, 0].float()

    for seed in a.seeds:
        run_dir = os.path.join(a.out, f"seed{seed}")
        if os.path.exists(os.path.join(run_dir, "test_logits.npy")):
            print(f"seed {seed}: already exported, skipped (delete {run_dir} to redo)")
            continue
        os.makedirs(run_dir, exist_ok=True)
        ckpt = os.path.join(run_dir, "model.pt")
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = new_net()
        opt = Adam(net.parameters(), lr=a.lr)
        sched = lr_scheduler.StepLR(opt, step_size=10, gamma=0.9)
        start, best = 0, np.inf
        if os.path.exists(ckpt):
            st = torch.load(ckpt, map_location=dev)
            net.load_state_dict(st["net"]), opt.load_state_dict(st["opt"]), sched.load_state_dict(st["sched"])
            start, best = st["epoch"] + 1, st["best"]
            print(f"  resumed at epoch {start}", flush=True)
        train_loader = loader(split["train"], True, a.batch)
        val_loader = loader(split["val"], False, a.batch)
        print(f"seed {seed}: training FFT-RadNet, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)
        for ep in range(start, a.epochs):
            net.train()
            t0, tot, n, wait = time.time(), 0.0, 0, 0.0
            t_last = time.time()
            for b, (x, y) in enumerate(train_loader):
                wait += time.time() - t_last
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                loss = loss_fn(forward(net, x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot, n = tot + loss.item() * len(x), n + len(x)
                t_last = time.time()
                if a.max_batches and b + 1 >= a.max_batches:
                    break
            sched.step()
            dt = time.time() - t0
            if a.max_batches:                                                  # timing test: report and stop
                print(f"  timing: {n // a.batch} batches in {dt:.1f}s = {dt / max(n // a.batch, 1):.2f}s/batch, "
                      f"waiting for data {wait:.1f}s, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
                      f"full epoch would take {dt / max(n // a.batch, 1) * len(train_loader) / 60:.1f} min", flush=True)
                return
            net.eval()
            vl, vn = 0.0, 0
            with torch.no_grad():
                for x, y in val_loader:
                    vl += loss_fn(forward(net, x.to(dev)), y.to(dev)).item() * len(x)
                    vn += len(x)
            vl /= max(vn, 1)
            if vl < best:
                best = vl
                torch.save(net.state_dict(), ckpt + ".best")
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best), ckpt)
            print(f"  epoch {ep + 1}/{a.epochs}  train {tot / max(n, 1):.4f}  val {vl:.4f}  ({dt:.0f}s, data wait {wait:.0f}s)",
                  flush=True)
        net.load_state_dict(torch.load(ckpt + ".best", map_location=dev))
        net.eval()

        def predict(rows):
            xs = torch.stack([Frames(rows)[i][0] for i in range(len(rows))]).to(dev)
            with torch.no_grad():
                return forward(net, xs).cpu().numpy()
        export(a.data, split, predict, run_dir, ids, labels)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True), p.add_argument("--root", required=True), p.add_argument("--out", required=True)
    p.add_argument("--cache", default=None, help="float16 cache folder built by missctl.data.radial_fft_cache")
    p.add_argument("--split", choices=["balanced", "official", "session"], default="balanced")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_batches", type=int, default=0, help="timing test: run this many batches of one epoch, then stop")
    p.add_argument("--valeo_repo", default=os.environ.get("VALEO_RADIAL_REPO"),
                   help="checkout of valeoai/RADIal at the pinned commit (see missctl.model.valeo_fftradnet); default: $VALEO_RADIAL_REPO")
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast (the benchmark script uses float32)")
    run(p.parse_args())


if __name__ == "__main__":
    main()
