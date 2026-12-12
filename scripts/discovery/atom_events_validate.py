"""Intervene only on reaction association at the selected checkpoint."""

from pathlib import Path

import torch

from casmi import usage
from scripts.discovery import atom_events as events
from scripts.discovery import atom_lab
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_events_20261212")
PIN = "1806d4756d577377a9a92e4ee202bc56cbb26af63cf0021cd5ef9c18bff8d6e2"


class Intervention(events.Reader):
    control = "joint"

    def scores(self, z, s):
        return super().scores(z, s, control=self.control)


def run():
    receipt = read_receipt(ROOT / "fit.json", PIN)
    path = ROOT / "model.pt"
    require(
        digest(path) == receipt["model"] and atom_lab.binding(events, None) == receipt["binding"],
        "training drift",
    )
    fit = events.contest.Fit()
    fit.net = Intervention(fit.net.core)
    fit.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    fit.net.eval()
    for control in ("joint", "separate", "count"):
        fit.net.control = control
        report = fit.validate()
        print(control, report)
        if control == "joint":
            ref = receipt["epochs"][receipt["selected"] - 1]["val"]
            require(
                max(abs(a - b) for a, b in zip(ref["values"], report["values"], strict=True)) < 1e-4, "drift"
            )


if __name__ == "__main__":
    events.contest.base.refit_model.configure()
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
