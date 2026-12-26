"""Prepare run folders whose exported checkpoint is the last-epoch state instead of the best-validation state.

Purpose : the trainers (missctl.model.train, train_fftradnet) export val/test logits from <run>/model.pt.best after the loop; when
          model.pt already holds all epochs the loop is empty and only the export runs (the way export_new_data.py works). This
          script builds new run folders in which model.pt is a copy of the source model.pt and model.pt.best is a state dict taken
          from model.pt["net"] (--weights last) or a copy of the source model.pt.best (--weights best, the control that must
          reproduce the stored logits). Re-running the unchanged trainer on the new folder then exports the chosen weights.
Input   : --src_runs folders that hold seed<k>/model.pt and model.pt.best; --out_root (new, must not exist per run);
          --seeds; --weights last|best.
Output  : <out_root>/<basename(src)>/seed<k>/{model.pt, model.pt.best} and <out_root>/prepare_manifest_<timestamp>.json with the
          last epoch, the best validation loss, and SHA-256 of the files written. Sources are never modified.
"""
import argparse
import hashlib
import json
import os
import shutil
import time


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_one(src_seed_dir, dst_seed_dir, weights):
    """Create dst_seed_dir with model.pt (copy) and model.pt.best (last or best weights). Returns a manifest row."""
    import torch
    src_pt, src_best = os.path.join(src_seed_dir, "model.pt"), os.path.join(src_seed_dir, "model.pt.best")
    for p in (src_pt, src_best):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    if os.path.exists(dst_seed_dir):
        raise FileExistsError(f"{dst_seed_dir} exists; refusing to overwrite")
    os.makedirs(dst_seed_dir)
    dst_pt, dst_best = os.path.join(dst_seed_dir, "model.pt"), os.path.join(dst_seed_dir, "model.pt.best")
    shutil.copy2(src_pt, dst_pt)  # overwrite-ok: dst_seed_dir was created above and did not exist
    st = torch.load(src_pt, map_location="cpu", weights_only=False)
    if weights == "last":
        torch.save(st["net"], dst_best)
    elif weights == "best":
        shutil.copy2(src_best, dst_best)  # overwrite-ok: dst_seed_dir was created above and did not exist
    else:
        raise ValueError(weights)
    return dict(src=src_seed_dir, dst=dst_seed_dir, weights=weights, last_epoch=int(st["epoch"]) + 1,
                best_val_loss=float(st["best"]), sha_model_pt=sha256(dst_pt), sha_model_pt_best=sha256(dst_best))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src_runs", nargs="+", required=True)
    p.add_argument("--out_root", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    p.add_argument("--weights", choices=["last", "best"], default="last")
    a = p.parse_args()
    rows = []
    for src in a.src_runs:
        for s in a.seeds:
            rows.append(prepare_one(os.path.join(src, f"seed{s}"),
                                    os.path.join(a.out_root, os.path.basename(os.path.normpath(src)), f"seed{s}"), a.weights))
            print(rows[-1]["dst"], "last epoch", rows[-1]["last_epoch"], flush=True)
    out = os.path.join(a.out_root, f"prepare_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, "x", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print("manifest", out)


if __name__ == "__main__":
    main()
