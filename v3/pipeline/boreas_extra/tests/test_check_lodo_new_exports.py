"""Known-answer tests of check_lodo_new_exports on a synthetic export tree."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import check_lodo_new_exports as K  # noqa: E402


def build(root, held=("h1", "h2"), drives=("boreas-d1", "boreas-d2"), seeds=(0, 1), n=3):
    rng = np.random.default_rng(0)
    for h in held:
        for d in drives:
            lab = (np.random.default_rng(abs(hash(d)) % 1000).random((n, 4, 5)) > 0.5).astype(np.uint8)
            for s in seeds:
                p = f"{root}/{h}/b1/{d}/seed{s}"
                os.makedirs(p)
                np.save(f"{p}/test_logits.npy", rng.normal(size=(n, 4, 5)).astype(np.float32))
                np.save(f"{p}/test_labels.npy", lab)
                np.save(f"{p}/test_speed.npy", np.zeros(n, np.float32))
                open(f"{p}/frame_ids_test.txt", "x").write("\n".join(f"{d}-000_{k}" for k in range(n)) + "\n")


def test_clean_tree_passes(tmp_path):
    build(str(tmp_path))
    rows, prob = K.check_tree(str(tmp_path), 2, 2, 2)
    assert len(rows) == 8 and prob == []


def test_nan_short_ids_and_copy_are_found(tmp_path):
    build(str(tmp_path))
    p = f"{tmp_path}/h1/b1/boreas-d1/seed0"
    a = np.load(f"{p}/test_logits.npy"); a[1, 0, 0] = np.nan; np.save(f"{p}/test_logits.npy", a)
    q = f"{tmp_path}/h2/b1/boreas-d2/seed1"
    open(f"{q}/frame_ids_test.txt", "w").write("boreas-d2-000_0\n")  # overwrite-ok: temporary test tree
    np.save(f"{tmp_path}/h2/b1/boreas-d1/seed1/test_logits.npy", np.load(f"{tmp_path}/h2/b1/boreas-d1/seed0/test_logits.npy"))
    _, prob = K.check_tree(str(tmp_path), 2, 2, 2)
    text = "\n".join(prob)
    assert "non-finite" in text and "counts" in text and "copied export" in text


def test_missing_seed_and_wrong_labels_are_found(tmp_path):
    build(str(tmp_path))
    import shutil
    shutil.rmtree(f"{tmp_path}/h1/b1/boreas-d1/seed1")  # overwrite-ok: temporary test tree
    q = f"{tmp_path}/h2/b1/boreas-d2/seed0"
    np.save(f"{q}/test_labels.npy", 1 - np.load(f"{q}/test_labels.npy"))
    _, prob = K.check_tree(str(tmp_path), 2, 2, 2)
    text = "\n".join(prob)
    assert "1 seeds instead of 2" in text and "labels" in text
