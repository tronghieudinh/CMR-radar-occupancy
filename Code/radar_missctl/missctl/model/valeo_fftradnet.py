"""Build the free-space (segmentation) branch of FFT-RadNet from a local checkout of the authors' repository.

Purpose: the occupancy network of the RADIal experiments is the free-space branch of FFT-RadNet (Rebut et al., CVPR 2022). Its code belongs
to Valeo (valeoai/RADIal) and is not redistributed here; the repository snapshot we used ships no LICENSE file (its FFTRadNet README names
Apache-2.0). This module therefore contains only our own code: it loads FFTRadNet/model/FFTRadNet.py from a checkout that the user obtained
from the authors and builds the network with the detection head switched off, as the trained networks of the paper were built.
Input: path of the checkout (argument, or environment variable VALEO_RADIAL_REPO). Pinned snapshot: commit PINNED_COMMIT of valeoai/RADIal.
Output: a torch.nn.Module whose forward returns {'Detection': [], 'Segmentation': logits [B, 1, 256, 224]} (row 0 nearest range).
Get the model:  git clone https://github.com/valeoai/RADIal && git -C RADIal checkout 02f52fc13ee41feacec82fd8e05f5b1f0bf4ce26
Their file imports Sequence from torchvision without using it; when torchvision is not installed a stub module with that one name is
registered before the file is executed (no torchvision code is needed).
"""
import collections.abc
import importlib
import importlib.util
import os
import subprocess
import sys
import types
import warnings

PINNED_COMMIT = "02f52fc13ee41feacec82fd8e05f5b1f0bf4ce26"
ENV_VAR = "VALEO_RADIAL_REPO"
MODEL_FILE = os.path.join("FFTRadNet", "model", "FFTRadNet.py")
HELP = (f"Clone https://github.com/valeoai/RADIal, check out commit {PINNED_COMMIT}, and pass its folder "
        f"(argument or environment variable {ENV_VAR}).")


def model_path(repo):
    """Path of FFTRadNet.py inside the checkout `repo`; FileNotFoundError with instructions if it is missing."""
    if not repo:
        raise FileNotFoundError(f"no path of the valeoai/RADIal checkout given. {HELP}")
    path = os.path.join(repo, MODEL_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found. {HELP}")
    return path


def checkout_commit(repo):
    """Commit hash of the git checkout `repo`, or None if it is not a git checkout (or git is not available)."""
    if not os.path.exists(os.path.join(repo, ".git")):
        return None
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _torchvision_stub():
    """Register torchvision.transforms.transforms.Sequence if torchvision is missing (the original file only imports it)."""
    try:
        importlib.import_module("torchvision.transforms.transforms")
        return
    except ImportError:
        pass
    names = ("torchvision", "torchvision.transforms", "torchvision.transforms.transforms")
    mods = {n: types.ModuleType(n) for n in names}
    mods["torchvision.transforms.transforms"].Sequence = collections.abc.Sequence
    for n in names:
        sys.modules[n] = mods[n]


def load_module(repo):
    """The module object of the authors' FFTRadNet.py (executed from the checkout; warns if the commit differs from the pinned one)."""
    path = model_path(repo)
    commit = checkout_commit(repo)
    if commit is not None and commit != PINNED_COMMIT:
        warnings.warn(f"{repo} is at commit {commit}, the paper used {PINNED_COMMIT}; layer definitions may differ.")
    _torchvision_stub()
    spec = importlib.util.spec_from_file_location("valeo_fftradnet_original", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_segmentation_net(repo=None):
    """FFT-RadNet with the free-space head only (3.16 million parameters), freshly initialised."""
    module = load_module(repo or os.environ.get(ENV_VAR))
    return module.FFTRadNet(blocks=[3, 6, 6, 3], mimo_layer=192, channels=[32, 40, 48, 56], detection_head=False,
                            segmentation_head=True)
