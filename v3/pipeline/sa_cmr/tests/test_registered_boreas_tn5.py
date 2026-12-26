"""Known-answer tests for the registered Boreas planning driver (tiny synthetic LODO folders)."""
import numpy as np

import g4_planning as G4
import registered_boreas_tn5 as T5
from tests.test_registered_boreas import write_part, CFG

D = ["boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19", "boreas-2021-05-13-16-11"]
SCENE = (0.0, 25.0, 3.0)


def test_sampling_and_task_layout(tmp_path):
    assert T5.sample(10, 4).tolist() == [0, 4, 8] and T5.sample(3, 20).tolist() == [0]
    lodo, new = str(tmp_path / "lodo"), str(tmp_path / "new")
    for j in D:
        run = f"{lodo}/{j}/runs/seed2026"
        write_part(run, "test", j, 6, 1)
        ids, lg, lab = [], [], []
        for d, sd in zip([o for o in D if o != j], (11, 12)):
            a, b = write_part(str(tmp_path / "tmp"), "val", d, 6, sd)
            ids += [f"{d}-000_{k:06d}" for k in range(6)]; lg.append(a); lab.append(b)
        np.save(f"{run}/val_logits.npy", np.concatenate(lg)); np.save(f"{run}/val_labels.npy", np.concatenate(lab))
        open(f"{run}/frame_ids_val.txt", "w").write("\n".join(ids))
        write_part(f"{new}/{j}/b1/boreas-2021-03-02-13-38/seed2026", "test", "boreas-2021-03-02-13-38", 6, 30)
    tasks = T5.net_tasks(D[0], 2026, lodo, new, CFG, SCENE, ("astar",), 3, 2)
    keys = [t[0][2] for t in tasks]
    assert keys == [D[1], D[2], "boreas-2021-03-02-13-38", "EVAL"]
    assert [len(t[3]) for t in tasks] == [2, 2, 2, 3]                              # strides 3 (calibration) and 2 (evaluation) on 6 frames
    assert tasks[0][3].tolist() == [0, 3] and tasks[1][3].tolist() == [6 + 0, 6 + 3]  # val indices are offset by the preceding drive
    # end to end on the toy folders: run the planning for every task and compare with a direct select_rows on the same arrays
    parts = {}
    for t in tasks:
        k, arrs, fa = T5.drive_task(t)
        parts[k[2]] = (arrs, fa)
    P, units, fe = T5.assemble(parts, [D[1], D[2], "boreas-2021-03-02-13-38"], ("astar",))
    assert units == [(0, 2), (2, 4), (4, 6)] and fe.tolist() == [6, 7, 8] and P["found"].shape[0] == 9
    rows = T5.net_rows(D[0], 2026, parts, {"primary_25": [D[1], D[2], "boreas-2021-03-02-13-38"]}, [0.5], ("astar",))
    direct = G4.select_rows(P, "x", 0, units, fe, "record", [0.5], 0.1, ("astar",))
    assert [(r["method"], r["k"], r["pr_found"], r["pr_found_and_coll"]) for r in rows] == [(r["method"], r["k"], r["pr_found"], r["pr_found_and_coll"]) for r in direct]
    assert {r["pool"] for r in rows} == {"primary_25"} and rows[0]["run"].startswith("primary_25:") and rows[0]["n_units"] == 3
    # the evaluation false-alarm curves come from the evaluation frames: fa(+inf) = 0 and fa(-inf) = 1 where free cells exist
    assert np.allclose(parts["EVAL"][1][:, 0], 1.0)
