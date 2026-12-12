"""Verify both complete slot maps and the neutral composition of every B4 training positive."""

import numpy as np
import torch

from casmi import chem, usage
from scripts.discovery import atom_deployment_graphs as extra
from scripts.discovery import atom_menu_deployment as inputs
from scripts.discovery import fit_routes_menu
from scripts.discovery.refit_model_data import require, sha


def composition(table, index):
    """Direct count on packed atom words, including all attached hydrogen and formal charge."""
    off = table.atom_off.numpy()
    size = off[index + 1] - off[index]
    require(size.min() >= 1 and size.max() <= 128, "invalid positive")
    take = np.arange(size.sum()) + np.repeat(off[index] - np.r_[0, size.cumsum()[:-1]], size)
    words = table.atom.numpy()[take]
    owner = np.repeat(np.arange(len(index)), size)
    counts = np.zeros((len(index), len(chem.ELEMENTS)), np.int32)
    np.add.at(counts, (owner, words & 15), 1)
    np.add.at(counts[:, chem.ELEMENT_INDEX["H"]], owner, (words >> 7) & 15)
    charge = np.bincount(owner, ((words >> 11) & 31) - 16)
    return counts, charge


def verify():
    from scripts.discovery.atom_deployment_release import PIN

    record = inputs.read_receipt(inputs.ROOT / "receipt.json", PIN)
    archive = fit_routes_menu.load(extra.fit_inputs.MENU)
    fit = extra.fit_inputs.Menu(
        "fit",
        archive.owners,
        archive.sid,
        archive.groups,
        archive.valid,
        archive.scores.astype(np.float32),
        archive.native,
    )
    del archive
    original = extra.store.load("fit", extra.FIT, fit, device="cpu")
    menu, labels = inputs.load()
    merged = inputs.graphs(menu, device="cpu", fit=original)
    index = merged.index.numpy().reshape(-1, 129)
    split = len(fit.owners)
    require(
        np.array_equal(index[:split, :128], original.index.numpy().reshape(-1, 128))
        and not index[:split, 128].any(),
        "shifted FIT addresses",
    )
    del original
    head = np.unique(fit.sid[fit.valid])
    tail = np.setdiff1d(np.unique(menu.sid[menu.valid]), head, assume_unique=True)
    require(sha(tail) == record["tail"], "changed supplement dictionary")
    rows = np.r_[-1, head, tail]
    require(np.array_equal(rows[index[split:]], menu.sid), "unreconciled supplement address")
    for name in ("atom", "bond"):
        off = getattr(merged, name + "_off").numpy()
        require(
            len(off) == len(rows) + 1
            and off[0] == off[1] == 0
            and off[-1] == len(getattr(merged, name))
            and np.all(np.diff(off[1:]) > 0),
            "bad CSR extension",
        )
    # Every supplemental target, including every positive outside the original offers.
    address = index[split + np.arange(len(menu.owners)), labels.target]
    counts, charge = composition(merged, address)
    truth = inputs.targets.load()
    print(
        "positive formula disagreement",
        np.count_nonzero((counts != truth.formula).any(1)),
        "charged",
        np.count_nonzero(charge),
        flush=True,
    )
    require(np.array_equal(counts, truth.formula) and not charge.any(), "wrong neutral assignment")
    positions = torch.arange(0, index.size, 997)
    batch = merged.gather(positions, 128)
    require(torch.equal(batch.valid.sum(1), merged.lengths(positions).long()), "incomplete gather")
    print(
        "owners",
        len(index),
        "slots",
        index.size,
        "unique",
        len(rows) - 1,
        "verified",
        len(address),
        "bytes",
        sum(getattr(merged, k).nbytes for k in extra.FIELDS),
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        verify()
    print(usage.process(), scope.report())
