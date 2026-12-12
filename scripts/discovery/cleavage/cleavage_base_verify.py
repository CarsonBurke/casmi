"""Independent consumer checks for the three calibrated energy roles."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay, refit_catalogue, rel_bank
from scripts.discovery import cleavage_base as base
from scripts.discovery.refit_model_data import require


def verify_fit():
    # Check Python-level data access during FIT loading. The two shared
    # structure files are mapped during catalogue validation. Neither is an
    # acquisition table, positive structure ledger or answer witness.
    permitted = {
        base.ROOT: ("scores.json", "logits", "miss"),
        base.rel_issue.ROOT / "fit": ("owners", "sid", "scores", "menu.json"),
        base.transfer_fit.ROOT: (base.transfer_fit.FOLD.name,),
        rel_bank.ROOT: ("receipt.json", "layout.npz", "bits.u8"),
        catalogue_replay.ROOT: ("receipt.json", "bits.u8"),
        refit_catalogue.ROOT: ("receipt.json",),
    }
    allowed = {(directory / name).resolve() for directory, names in permitted.items() for name in names}
    observed = set()
    root = Path("data").resolve()
    checking = True

    def audit(event, args):
        if checking and event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(root):
                require(path in allowed, f"unexpected FIT data access {path}")
                observed.add(path)

    sys.addaudithook(audit)
    x = base.load("fit")
    checking = False
    require(observed == allowed, "incomplete expected FIT verification")
    print("FIT data paths", len(observed))
    check("fit", x)


def check(role, x):
    n, k = base.transfer_prior.SHAPES[role]
    require(
        x.sha256 == base.pin(role)
        and x.menu == base.transfer_prior.binding(role)["menu"]
        and not hasattr(x, "target"),
        "wrong signed role",
    )
    live = np.isfinite(x.transfer)
    require(live.shape == (n, k) and live.any(1).all(), "missing positions")
    for name in base.ARMS:
        z = getattr(x, name)
        miss = getattr(x, name + "_miss")
        require(
            not z.flags.writeable
            and not miss.flags.writeable
            and z.dtype == miss.dtype == np.float32
            and np.array_equal(np.isfinite(z), live)
            and np.isneginf(z[~live]).all()
            and miss.shape == (n,)
            and np.isfinite(miss).all(),
            "nonimmutable or incomplete energies",
        )
        if role != "fit":
            # Independent direct address into the authenticated source. No derivative files.
            i = base.transfer_issue.ARMS.index(name)
            root = base.transfer_issue.ROOT / role
            for file, values in (("logits", z), ("miss", miss)):
                view = np.memmap(
                    root / file, mode="r", dtype="<f4", shape=values.shape, offset=i * values.nbytes
                )
                require(
                    np.array_equal(values.view(np.uint32), view.view(np.uint32)),
                    "different original energies",
                )
    print(role, x.menu, x.sha256, int(live.sum()))


if __name__ == "__main__":
    with usage.Scope() as scope:
        verify_fit()
        for role in ("receiver", "historical"):
            check(role, base.load(role))
    print(usage.process(), scope.report())
