"""Range-azimuth input maps for RADIal, computed from the range-Doppler spectra (input of the second network family).

Purpose: turn one RADIal frame (range-Doppler spectra of 16 receivers, complex64 [512 range, 256 Doppler, 16 Rx]) into
three real channels on the label grid [256 range, 224 azimuth]:
    channel 0  mean over Doppler of the azimuth spectrum, in dB
    channel 1  maximum over Doppler of the azimuth spectrum, in dB
    channel 2  channel 0 minus its median over range, per azimuth column (static clutter removed)
Method (own code, written from the description of the sensor, not copied):
    1. TDM-MIMO decoding. 12 transmitters share the 16 receivers; transmitter k is shifted by 16*k Doppler bins, and
       the transmitters that are used sit at k = 0 and 5..15. For Doppler bin d the virtual array of 12*16 = 192
       elements is the 12 bins (d + 16*k) mod 256, 16 receivers each, ordered transmitter first, receiver second.
    2. Beamforming. The array is multiplied by a window (192 values) and by the calibration matrix [751 azimuth, 192],
       one elevation only, giving 751 azimuth bins from -75 to +75 degrees in 0.2 degree steps; the magnitude is kept.
    3. Resampling to the label grid: two range rows are merged (2n, 2n+1); label column n lies between table bins
       152+2n and 153+2n (the label grid is the central 448 of 900 columns at 0.2 degrees, every second one), and the
       two bins are averaged. The azimuth direction of the label columns is decided by a separate check (see
       azimuth_direction_auc in the design); `reverse_azimuth` mirrors the table.
Calibration data (CalibrationTable.npy) belongs to its publisher and is read from the user's own checkout; it is not
part of this repository.
Inputs: a frame array, the calibration dict. Outputs: float32 arrays. Needs numpy; torch is optional (GPU matmul).
"""
import numpy as np

NUM_TX = 12
NUM_RX = 16
TX_OFFSETS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)    # transmitters in use, in units of 16 Doppler bins
DOPPLER_STEP = 16                                           # Doppler shift between neighbouring transmitters (bins)
ELEVATION_INDEX = 5                                         # elevation parallel to the road
AZIMUTH_FIRST_BIN = 152                                     # table bin of label column 0 (and 153 for its pair)
EPS = 1e-6                                                  # guard against log(0), in the unit of |spectrum|


def load_calibration(path):
    """Read CalibrationTable.npy of the user's checkout; returns (matrix [751,192] complex64, window [192], azimuth_deg [751]).

    The file stores a pickled dict; only open a file you downloaded from the data publisher.
    """
    table = np.load(path, allow_pickle=True).item()
    matrix = np.ascontiguousarray(table["Signal"][..., ELEVATION_INDEX]).astype(np.complex64)
    return matrix, np.asarray(table["H"][0], dtype=np.float32), np.asarray(table["Azimuth_table"], dtype=np.float64)


def doppler_gather_indices(num_doppler=256):
    """Doppler bins of the 12 transmitters for every base Doppler bin: int array [num_doppler, 12]."""
    base = np.arange(num_doppler)[:, None]
    return (base + DOPPLER_STEP * np.asarray(TX_OFFSETS)[None, :]) % num_doppler


def virtual_array(fft):
    """Decode TDM-MIMO: fft [R, D, 16] -> [R, D, 192], element index = transmitter * 16 + receiver."""
    r, d, rx = fft.shape
    if rx != NUM_RX:
        raise ValueError(f"expected {NUM_RX} receivers, got {rx}")
    return fft[:, doppler_gather_indices(d), :].reshape(r, d, NUM_TX * NUM_RX)


def numpy_matmul(a, b):
    return a @ b


def torch_matmul(device="cuda"):
    """Matrix product on a GPU (complex64) for use as the `matmul` argument; imports torch only when called."""
    import torch

    def run(a, b):
        return (torch.from_numpy(a).to(device) @ torch.from_numpy(b).to(device)).cpu().numpy()
    return run


def range_azimuth_maps(fft, matrix, window, matmul=numpy_matmul, range_chunk=32):
    """Azimuth spectra reduced over Doppler. Returns dict of float32 [R, A] maps:
    `linear_sum` (sum over Doppler of |spectrum|), `mean_db` and `max_db` (mean and maximum over Doppler of 20*log10(|.|+EPS)).
    """
    array = virtual_array(fft)
    r, d, _ = array.shape
    a = matrix.shape[0]
    out = {k: np.empty((r, a), np.float32) for k in ("linear_sum", "mean_db", "max_db")}
    for start in range(0, r, range_chunk):
        block = array[start:start + range_chunk]
        n = block.shape[0]
        x = (block.reshape(n * d, -1) * window[None, :]).astype(np.complex64)
        mag = np.abs(matmul(matrix, np.ascontiguousarray(x.T))).reshape(a, n, d)
        db = 20.0 * np.log10(mag + EPS)
        out["linear_sum"][start:start + n] = mag.sum(axis=2).T
        out["mean_db"][start:start + n] = db.mean(axis=2).T
        out["max_db"][start:start + n] = db.max(axis=2).T
    return out


def make_torch_maps(matrix, window, device="cuda", range_chunk=32):
    """Same maps as range_azimuth_maps, with the product, the logarithm and the reductions over Doppler all on the GPU.

    Returns a function fft [R, D, 16] (numpy) -> dict of float32 numpy arrays [R, A]; the calibration matrix and window stay on the device.
    """
    import torch

    cal = torch.from_numpy(np.ascontiguousarray(matrix)).to(device)
    win = torch.from_numpy(np.asarray(window, np.float32)).to(device)

    def maps(fft):
        r, d, _ = fft.shape
        idx = torch.from_numpy(doppler_gather_indices(d)).to(device)
        spectrum = torch.from_numpy(np.ascontiguousarray(fft)).to(device)
        out = {k: [] for k in ("linear_sum", "mean_db", "max_db")}
        for start in range(0, r, range_chunk):
            block = spectrum[start:start + range_chunk][:, idx, :]               # [n, D, 12, 16]
            n = block.shape[0]
            x = block.reshape(n * d, NUM_TX * NUM_RX) * win[None, :]
            mag = (cal @ x.T).abs().reshape(cal.shape[0], n, d)                  # [A, n, D]
            db = 20.0 * torch.log10(mag + EPS)
            out["linear_sum"].append(mag.sum(dim=2).T)
            out["mean_db"].append(db.mean(dim=2).T)
            out["max_db"].append(db.amax(dim=2).T)
        return {k: torch.cat(v).float().cpu().numpy() for k, v in out.items()}
    return maps


def clutter_channel(mean_db):
    """Channel 2: the mean-over-Doppler map minus its median over range, per azimuth column. [R, A] -> [R, A]."""
    return (mean_db - np.median(mean_db, axis=0, keepdims=True)).astype(np.float32)


def to_label_grid(channel, how="mean", reverse_azimuth=False, first_bin=AZIMUTH_FIRST_BIN, columns=224):
    """Resample a full-resolution map [R, A] to [R/2, columns]: merge range row pairs (`how` = mean or max) and average the table bin pair of each label column."""
    r, a = channel.shape
    pair = channel.reshape(r // 2, 2, a)
    rows = pair.max(axis=1) if how == "max" else pair.mean(axis=1)
    lo = first_bin + 2 * np.arange(columns)
    if reverse_azimuth:
        lo, hi = (a - 1) - lo, (a - 1) - (lo + 1)
    else:
        hi = lo + 1
    return ((rows[:, lo] + rows[:, hi]) / 2.0).astype(np.float32)


def frame_to_channels(fft, matrix, window, matmul=numpy_matmul, reverse_azimuth=False, range_chunk=32, maps=None):
    """One frame -> float32 [3, R/2, 224] (mean dB, max dB, mean dB minus range median), not yet standardised.

    `maps` (optional) replaces the numpy computation of the maps, e.g. the function returned by make_torch_maps.
    """
    m = maps(fft) if maps is not None else range_azimuth_maps(fft, matrix, window, matmul, range_chunk)
    return np.stack([to_label_grid(m["mean_db"], "mean", reverse_azimuth),
                     to_label_grid(m["max_db"], "max", reverse_azimuth),
                     to_label_grid(clutter_channel(m["mean_db"]), "mean", reverse_azimuth)])


def standardise(channels, mean, std):
    """Per-channel standardisation with statistics computed on the training split only; arrays [..., 3, H, W]."""
    mean = np.asarray(mean, np.float32).reshape(-1, 1, 1)
    std = np.asarray(std, np.float32).reshape(-1, 1, 1)
    return ((channels - mean) / std).astype(np.float32)


def spectrum_from_normalised(x, mean, std):
    """Invert the input normalisation of the float16 cache: [32, R, D] (16 real parts, then 16 imaginary parts, standardised per channel) -> complex64 [R, D, 16]."""
    x = np.asarray(x, np.float32) * np.asarray(std, np.float32)[:, None, None] + np.asarray(mean, np.float32)[:, None, None]
    return (x[:NUM_RX] + 1j * x[NUM_RX:]).transpose(1, 2, 0).astype(np.complex64)
