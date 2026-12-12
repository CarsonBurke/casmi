"""Apply the single measured Structure state once to each surviving physical address."""

import numpy as np
import torch

from scripts.discovery import observed_writer_c_issue as io
from scripts.discovery.observed_bundle import require
from scripts.discovery.refit_model_data import digest


@torch.inference_mode()
def score(root, role, pin):
    report = io.read(root, "build", role, pin)
    prepare = io.read(root, "prepare", role, report["upstream"])
    requests = io.load(root / "requests.npz", prepare["requests"])
    require(
        digest(root / "ledger.npz") == report["ledger"] and digest(root / "bits.u8") == report["bits"],
        "different proposal release",
    )
    with np.load(root / "ledger.npz", allow_pickle=False) as f:
        source = np.repeat(requests.owner, np.diff(f["cut"]))
        addresses = f["slots"]
    bits = np.memmap(root / "bits.u8", mode="r", dtype="u1", shape=(report["physical"], 1152))
    roles = io.query.TEST if role == "test" else io.query.DEV
    torch.set_float32_matmul_precision("highest")
    with io.query.reader(roles) as reader:
        axis = reader.proof["reports"]
        require(
            axis[role]["owners"] == prepare["owners"] and len(requests.ptr) == axis[role]["n"] + 1,
            "incompatible query order",
        )
        start = sum(axis[r]["n"] for r in roles[: roles.index(role)])
        native = reader(bits, source + start, addresses)
    with (root / "native.npy").open("xb") as f:
        np.save(f, native, allow_pickle=False)
    return dict(
        native=digest(root / "native.npy"),
        positions=len(native),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        producer=digest(__file__),
    )
