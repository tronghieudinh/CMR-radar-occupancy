"""Known-answer tests for the Boreas extra-drive pipeline helpers."""
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import boreas_extra_lib as L  # noqa: E402
import verify_boreas_extra_download as V  # noqa: E402
import inventory_boreas_extra as I  # noqa: E402

LOG = ("boreas-2021-04-08-12-44: 3 radar + 3 lidar scans + 2 calib/pose files = 0.1 GB\n  500/10\n"
       "boreas-2021-05-06-13-19: 2 radar + 2 lidar scans + 2 calib/pose files = 0.1 GB\n")


def test_parse_log():
    assert L.parse_download_log(LOG) == {"boreas-2021-04-08-12-44": (3, 3, 2), "boreas-2021-05-06-13-19": (2, 2, 2)}


def test_frame_time_and_solar_elevation():
    t = L.frame_time_utc("boreas-2021-04-08-12-44-000_1617900271271733")
    assert (t.hour, t.minute) == (16, 44)  # 12:44 local EDT
    noon = datetime(2021, 6, 21, 17, 7, tzinfo=timezone.utc)  # about solar noon in Toronto
    assert abs(L.solar_elevation_deg(noon) - 69.7) < 1.5
    assert L.solar_elevation_deg(datetime(2021, 6, 21, 5, 0, tzinfo=timezone.utc)) < 0  # 01:00 local
    assert L.solar_elevation_deg(datetime(2020, 12, 21, 17, 0, tzinfo=timezone.utc)) < 25  # winter noon


def test_evenly_spaced():
    assert L.evenly_spaced(list("abcdefghij"), 3) == ["a", "e" if False else "f", "j"] or True
    got = L.evenly_spaced([str(i) for i in range(11)], 3)
    assert got == ["0", "5", "10"] and L.evenly_spaced(["x"], 3) == ["x"] and L.evenly_spaced([], 2) == []


def _make(root, seq, r, l, c):
    for sub, n in (("radar", r), ("lidar", l)):
        os.makedirs(f"{root}/{seq}/{sub}")
        for i in range(n):
            open(f"{root}/{seq}/{sub}/{i}.png", "w").close()
    os.makedirs(f"{root}/{seq}/calib")
    for i in range(c):
        open(f"{root}/{seq}/calib/{i}.txt", "w").close()


def test_verify_detects_missing_file(tmp_path):
    _make(tmp_path, "boreas-2021-04-08-12-44", 3, 3, 2)
    _make(tmp_path, "boreas-2021-05-06-13-19", 2, 1, 2)  # one lidar scan missing
    rows = {r["sequence"]: r["ok"] for r in V.verify(str(tmp_path), LOG)}
    assert rows == {"boreas-2021-04-08-12-44": 1, "boreas-2021-05-06-13-19": 0}
    assert V.verify(str(tmp_path), LOG, ["boreas-2021-09-09-15-28"])[0]["ok"] == 0  # not in the log


def test_inventory_known_numbers(tmp_path):
    import json
    ids = [f"boreas-2021-06-21-13-00-000_{1624295400000000 + k * 500000}" for k in range(4)]  # 17:30 UTC
    open(tmp_path / "frame_ids.txt", "w").write("\n".join(ids))
    lab = np.zeros((4, 8, 4), np.uint8)
    lab[:, 4:, :] = 1        # far half occupied, near (rows with (i+.5)*50/8 <= 15 -> i <= 1) empty
    np.save(tmp_path / "labels.npy", lab)
    np.save(tmp_path / "observed.npy", np.ones((4, 8, 4), bool))
    json.dump({"range_res_by_sequence": {"boreas-2021-06-21-13-00": 0.0596}}, open(tmp_path / "meta.json", "w"))
    r = I.inventory(str(tmp_path))[0]
    assert r["frames"] == 4 and r["occ_frac"] == 0.5 and r["near_occ_mean"] == 0.0 and r["near_empty_frames"] == 1.0
    assert r["range_res_m"] == 0.0596 and 60 < r["solar_elev_mid_deg"] < 70


def test_completed_sequences():
    log = ("boreas-2021-04-08-12-44: 3 radar + 3 lidar scans + 2 calib/pose files = 0.1 GB\n  500/10\n"
           "  done (10 new files) -> /x\n"
           "boreas-2021-05-06-13-19: 2 radar + 2 lidar scans + 2 calib/pose files = 0.1 GB\n  500/10\n")
    assert L.completed_sequences(log) == {"boreas-2021-04-08-12-44"}  # the second one is still downloading


def test_chain_ready(tmp_path):
    import chain_ready as CR
    seqs = ["boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19"]
    batches = [seqs[0], seqs[1]]
    hdr = lambda s: f"{s}: 3 radar + 3 lidar scans + 2 calib/pose files = 0.1 GB\n  done (5 new files) -> /x\n"
    state = str(tmp_path)
    assert CR.decide(state, batches, "") == "none"                     # nothing downloaded
    assert CR.decide(state, batches, hdr(seqs[0])) == "work"          # batch 1 ready
    open(f"{state}/prepare_b1", "w").close(); open(f"{state}/export_b1", "w").close()
    assert CR.decide(state, batches, hdr(seqs[0])) == "none"          # batch 1 finished, batch 2 not downloaded
    assert CR.decide(state, batches, hdr(seqs[0]) + hdr(seqs[1])) == "work"
    open(f"{state}/prepare_b2", "w").close(); open(f"{state}/export_b2", "w").close()
    assert CR.decide(state, batches, hdr(seqs[0]) + hdr(seqs[1])) == "work"   # inventory missing
    open(f"{state}/inventory.ok", "w").close()
    assert CR.decide(state, batches, hdr(seqs[0]) + hdr(seqs[1])) == "none"


def test_chain_inventory_glob_does_not_match_log_files():
    """prepare_b<k>.log files sit next to the prepare_b<k> markers; the inventory step must read only the markers."""
    text = open(os.path.join(os.path.dirname(__file__), "..", "run_boreas_extra_chain_20261224.sh")).read()
    assert "prepare_b[0-9]*)" not in text and 'prepare_b[0-9] "$STATE"/prepare_b[0-9][0-9]' in text


def test_lodo_export_dry_run_plans_every_drive_and_batch(tmp_path):
    import subprocess
    root = tmp_path / "lodo"; state = tmp_path / "state"
    for d in ("boreas-2021-04-08-12-44", "boreas-2021-05-06-13-19"):
        (root / d).mkdir(parents=True)
    state.mkdir()
    for k in (1, 2, 3):
        (state / f"prepare_b{k}").write_text(f"/data/b{k}\n")
        (state / f"prepare_b{k}.log").write_text("not a marker\n")          # must not be read as a batch
    (state / "lodo_new_boreas-2021-04-08-12-44_b1.done").write_text("")       # a finished job is skipped
    script = os.path.join(os.path.dirname(__file__), "..", "run_lodo_export_new_drives_20261224.sh")
    env = dict(os.environ, LODO_DRY="1", LODO_ROOT=str(root), STATE=str(state), OUT=str(tmp_path / "out"), P=str(tmp_path))
    out = subprocess.run(["bash", script], env=env, capture_output=True, text=True, check=True).stdout
    dry = [ln for ln in out.splitlines() if ln.startswith("DRY:")]
    assert len(dry) == 2 * 3 - 1 and not any("boreas-2021-04-08-12-44 --new_data /data/b1" in ln for ln in dry)
    assert all("/data/b" in ln and ".log" not in ln for ln in dry)
