# Lists of the frames and drives of every split

Identifier and index lists only; no radar, lidar, or camera data. RADIal and Boreas must be obtained from their owners.

- `radial/frame_ids.txt`: the 8252 labeled RADIal frames, one identifier per line (`RECORD@<recording>_<frame>`).
  `radial/split_main.json` (registered split) and `radial/split3001.json` to `split3004.json` (alternative splits) hold, under `frames`,
  the line indices (0-based) of the train, val, and test frames.
- `boreas/frame_ids_original_drives.txt`: the frames of the ten original Boreas drives. `split_lodo_<drive>.json`: leave-one-drive-out
  split with that drive held out (`held_out`, and `frames` with train, val, test indices); `split_stratified.json` and `split_crossday.json`:
  the other two splits of the same frames.
- `boreas/frame_ids_weather_drives.txt` and `split_weather_drives.json`: the weather and low-light drives of the shift study.
- `boreas/frame_ids_extra_batch<k>.txt` and `drives_extra_batch<k>.txt`: the additional clear drives, by batch (first line of each
  drives file: the drives of that batch). The roles of the drives (nominal pool, remnant snow, weather, low light) are in
  `v3/plan/config_prereg.yaml`, section `boreas.extra_drives`.
- `MANIFEST.json`: size, number of lines, and SHA-256 of every file.
