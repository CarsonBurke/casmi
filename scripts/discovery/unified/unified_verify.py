"""Replay one unselected proposal per nonempty query without the GPU scatter or catalogue."""

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import isomer, refit
from scripts.discovery import rotation_fit, rotation_grade_issue
from scripts.discovery import unified_writer as writer
from scripts.discovery.frontier_real import require


@torch.inference_mode()
def run():
    fit = rotation_fit.ROOT / "fit"
    meta = rotation_grade_issue.read_receipt(fit / "fit.json", writer.FIT)
    file = checked(fit / "weights.pt", meta["weights"])
    with torch.device("meta"):
        network = isomer.Isomer("catalogue")
    network.load_state_dict(
        torch.load(file, map_location="cpu", weights_only=True, mmap=True)["pair"], strict=True, assign=True
    )
    network.eval()
    root = writer.ROOT
    menu, meta = writer.support()
    doc = rotation_grade_issue.read_receipt(
        root / "prices.json", "6d37ec0be4f577a998c8ce716cd684c116aa0212862c746df9107771e126cff1"
    )
    require(doc["binding"] == writer.binding(), "unexpected score policy")
    query = np.memmap(
        checked(root / "encoded.f32", writer.menus.source()["query"]),
        mode="r",
        dtype="<f4",
        shape=(len(menu["owners"]), refit.BITS + refit.HIDDEN),
    )
    bits = np.memmap(
        checked(root / "bits.u8", meta["bits"]), mode="r", dtype=np.uint8, shape=(meta["unique"], 1152)
    )
    prices = np.fromfile(checked(root / "prices.f32", doc["costs"]), dtype="<f4")
    sizes = np.diff(menu["ptr"])
    axis = np.flatnonzero(sizes)
    # One interior slot for all nonempty lists, irrespective of score or role.
    positions = menu["ptr"][axis] + sizes[axis] // 2
    delta = []
    for k in range(0, len(axis), 64):
        ids = positions[k : k + 64]
        packed = bits[menu["slots"][ids]]
        graph = torch.from_numpy(np.unpackbits(packed, axis=1, bitorder="big")).float()
        vector = network.candidate(graph)
        measured = torch.from_numpy(query[axis[k : k + 64]])
        got = (measured.double() * vector.double()).sum(1).numpy()
        delta.extend(abs(got - prices[ids]))
    require(len(delta) == 1466 and max(delta) < 0.00005, "unexpected graph prices")
    return dict(count=len(delta), max_abs=float(max(delta)), mean_abs=float(np.mean(delta)))


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    print(result, usage.process(), scope.report())
