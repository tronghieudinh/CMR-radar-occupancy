"""Known-answer tests of prepare_last_epoch_runs: the new model.pt.best holds the last weights (or the best weights as control),
the sources are untouched, and nothing is overwritten."""
import pytest

torch = pytest.importorskip("torch")
import prepare_last_epoch_runs as P


def make_source(root, last=(1.0, 2.0), best=(9.0,), epoch=19, best_val=0.145):
    d = root / "seed2026"
    d.mkdir(parents=True)
    torch.save(dict(net={"w": torch.tensor(last)}, opt={}, sched={}, epoch=epoch, best=best_val), d / "model.pt")
    torch.save({"w": torch.tensor(best)}, d / "model.pt.best")
    return d


def test_last_weights_become_the_exported_checkpoint(tmp_path):
    src = make_source(tmp_path / "src")
    before = (P.sha256(src / "model.pt"), P.sha256(src / "model.pt.best"))
    row = P.prepare_one(str(src), str(tmp_path / "dst" / "seed2026"), "last")
    w = torch.load(tmp_path / "dst" / "seed2026" / "model.pt.best", weights_only=False)["w"]
    assert w.tolist() == [1.0, 2.0]
    assert row["last_epoch"] == 20 and abs(row["best_val_loss"] - 0.145) < 1e-9
    assert P.sha256(tmp_path / "dst" / "seed2026" / "model.pt") == before[0]       # model.pt copied unchanged
    assert (P.sha256(src / "model.pt"), P.sha256(src / "model.pt.best")) == before    # source untouched


def test_best_control_reproduces_the_source_best_file(tmp_path):
    src = make_source(tmp_path / "src")
    P.prepare_one(str(src), str(tmp_path / "dst" / "seed2026"), "best")
    assert P.sha256(tmp_path / "dst" / "seed2026" / "model.pt.best") == P.sha256(src / "model.pt.best")


def test_existing_destination_and_missing_source_are_refused(tmp_path):
    src = make_source(tmp_path / "src")
    P.prepare_one(str(src), str(tmp_path / "dst" / "seed2026"), "last")
    with pytest.raises(FileExistsError):
        P.prepare_one(str(src), str(tmp_path / "dst" / "seed2026"), "last")
    with pytest.raises(FileNotFoundError):
        P.prepare_one(str(tmp_path / "nothing"), str(tmp_path / "dst2" / "seed2026"), "last")


def test_unknown_weights_name_is_rejected(tmp_path):
    src = make_source(tmp_path / "src")
    with pytest.raises(ValueError):
        P.prepare_one(str(src), str(tmp_path / "dst" / "seed2026"), "median")
