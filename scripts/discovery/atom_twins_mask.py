"""FIT row masks for sensitivity to tie order within the orbit selector."""

from typing import NamedTuple

import numpy as np

from scripts.discovery import atom_twins_store as store
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "3d722476de78d17e7c58638b9db98b01455377ef3990847a695dd474423981dc"


class Masks(NamedTuple):
    observed: np.ndarray
    ambiguous: np.ndarray
    multiplicity: np.ndarray


def load():
    """True means affected. observed = stored signature changes, multiplicity = stored class-count changes.

    ambiguous includes either issue under any competing priority tie."""
    spec = read_receipt(store.ROOT / "ties.json", PIN)
    require(
        spec["release"] == store.PIN and not spec["allow_evaluation"] and not spec["allow_promotion"],
        "changed orbit metadata",
    )
    status = archive.load(store.ROOT / "ties.npz", spec["sha256"]).status
    require(
        status.shape == (70902, 8, 2) and np.all((status[:, :, 1] | status[:, :, 0]) == status[:, :, 1]),
        "bad sensitivity axis",
    )
    return Masks(
        np.any(status[:, :, 0] & 3 != 0, axis=1),
        np.any(status[:, :, 1] != 0, axis=1),
        np.any(status[:, :, 0] & 4 != 0, axis=1),
    )
