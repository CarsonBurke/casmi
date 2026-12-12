"""Measured-drawing roster for post-grade TRAIN weight attribution only."""

import hashlib
import io
from pathlib import Path

import numpy as np

from scripts.discovery import isomer_exchange as exchange
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_scan_weights_20261211")
PATH = ROOT / "pairs.npz"
PIN = "75c64b8cff258f817280d000e157cab4006b021da86266bc83bb4261308f8323"


def build(bits, groups):
    """Use the first 2,048 bits, the Morgan-2 block, on the drawn identities."""
    left, right, _ = exchange.pairs(groups, np.arange(len(groups)))
    word = bits[:, :256]
    count = np.bitwise_count(word).sum(axis=1, dtype=np.int32)
    require((count > 0).all(), "missing Morgan features")
    hit = np.bitwise_count(word[left] & word[right]).sum(axis=1, dtype=np.int32)
    return left, right, hit / (count[left] + count[right] - hit)


def publish(inputs):
    left, right, tan = build(inputs.bits, inputs.groups)
    require(len(inputs.bits) == 18038, "wrong measured bank")
    selected = np.unique(np.r_[left[tan >= 0.65], right[tan >= 0.65]])
    require(len(selected) == 823, "wrong close population")
    ROOT.mkdir(parents=True, exist_ok=True)
    with PATH.open("xb") as f:
        np.savez(
            f,
            left=left,
            right=right,
            tan=tan,
            binding=np.array([data.sha(a) for a in (inputs.spectra.owners, inputs.bits, inputs.groups)]),
        )
    print("Roster", data.digest(PATH), len(tan), int((tan >= 0.65).sum()), int((tan >= 0.80).sum()))


def load(inputs):
    payload = PATH.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == PIN, "unsigned pair roster")
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        require(
            np.array_equal(
                f["binding"], [data.sha(a) for a in (inputs.spectra.owners, inputs.bits, inputs.groups)]
            ),
            "changed pair inputs",
        )
        return f["left"], f["right"], f["tan"]
