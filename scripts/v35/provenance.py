"""Load one authenticated role's complete V35 grid before independent permutations."""

import hashlib
from pathlib import Path

import numpy as np

from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import require

ROOT = Path("data/tmp/v35_provenance_20261211")
SCHEMA = "casmi.v35.uniform-grid.v1"
HISTORICAL = {
    "fit": "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c",
    "held": "5980bb34db704f1e904214222d0806e78b2d29f6aada35f7a4e69b1d085c2eed",
}
FIT = "016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a"
HELD = "c803065d25ab3f39a9a60bb64c9da108f39ac8b944888fd40dfc5dd8a799a698"


def load(role, sha):
    """Same candidate and ion axes as the signed nomination grid, without source fields."""
    require(role in HISTORICAL and sha and sha == {"fit": FIT, "held": HELD}[role], "unregistered role")
    root = ROOT / role
    meta = tape.receipt(root, sha)
    require(
        meta["role"] == role
        and meta["parent"] == HISTORICAL[role]
        and meta["schema"] == SCHEMA
        and meta["training"] == tape.TRAINING
        and meta["forward"] == tape.FORWARD
        and meta["allow_promotion"] is False
        and meta["graph_first"]
        and tuple(meta["obs_channels"]) == tape.OBS
        and tuple(meta["global_channels"]) == tape.GLOBAL,
        "wrong role or physical source",
    )
    arrays = {}
    for name in ("start", "candidate", "ion_off", "obs", "global"):
        file = name + ".npy"
        require(tape.digest(root / file) == meta["files"][file], f"changed uniform {name}")
        a = np.load(root / file, mmap_mode="c", allow_pickle=False)
        require(list(a.shape) == meta["shapes"][file] and str(a.dtype) == meta["dtypes"][file], "wrong array")
        if name in ("start", "candidate", "ion_off"):
            require(hashlib.sha256(a).hexdigest() == meta["axes"][name], "changed parent axis")
        arrays[name] = a
    require(arrays["obs"].dtype == arrays["global"].dtype == np.float32, "unexpected grid precision")
    return arrays
