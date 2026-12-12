"""Draw each Structure replica's catalogue alternatives from its own donors only.

The complete native FIT catalogue is indexed by physical slot. The pair of
samplers share that index and no mutable state. Each signed map addresses
only its own release. No proposal is conditioned on a recipient witness.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import fit_projection, rel_bank, rel_oof, rotation_plan, rotation_support
from scripts.discovery import isomer_support_issue as first
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_fit_structure_20261212/bank")
EPOCHS = rotation_plan.EPOCHS
TYPES = dict(owners="<u4", groups="<i8", off="<i8", slots="<i4", family="<i4", log_weight="<f4", maps="<i4")


@dataclass(frozen=True, slots=True)
class Draw:
    owners: np.ndarray
    groups: np.ndarray
    off: np.ndarray
    slots: np.ndarray
    family: np.ndarray
    log_weight: np.ndarray
    maps: np.ndarray


def _groups(bank, donors):
    """Global formula ordinals are only join keys. Sampling uses physical intervals."""
    ids = np.searchsorted(bank.owners, donors)
    require(
        donors.dtype == np.dtype("<u4")
        and donors.ndim == 1
        and 0 < len(ids) < len(bank.owners)
        and np.all(donors[1:] > donors[:-1])
        and ids[-1] < len(bank.owners)
        and np.array_equal(bank.owners[ids], donors),
        "invalid donor axis",
    )
    formula, lex = np.unique(bank.formula, axis=0, return_index=True)
    require(len(formula) == len(bank.formula), "repeated catalogue formula")
    groups = np.argsort(lex)[bank.group[ids]]
    return lex, groups


def draw(bank, donor_owners, donor_slots):
    """Return a 24-pass schedule. -1 means the donor is absent from its native inventory."""
    lex, groups = _groups(bank, donor_owners)
    active, local = np.unique(groups, return_inverse=True)
    physical = lex[active]
    start, sizes = bank.off[physical], np.diff(bank.off)[physical]
    require(
        donor_slots.shape == donor_owners.shape
        and donor_slots.dtype.kind == "i"
        and np.all(sizes > 0)
        and bank.off[-1] < 2**31,
        "invalid donor witnesses",
    )
    hit = donor_slots != -1
    offset = donor_slots[hit] - start[local[hit]]
    require(np.all((offset >= 0) & (offset < sizes[local[hit]])), "foreign donor witness")
    prefix = np.r_[np.int64(0), sizes.cumsum()]
    holes = np.sort(offset + prefix[local[hit]])
    require(np.all(np.diff(holes) > 0), "duplicate donor witness")
    # Draw in native slot coordinates, which have the same within-formula
    # order as the public physical representatives. Seeds are formula bytes.
    formula = bank.formula[physical]
    proposal = SimpleNamespace(formula=formula, **first.sample(formula, start, sizes, holes))
    order, extra = rotation_plan.sample(proposal, holes)
    maps, tail = rotation_support.address_maps(proposal, order)

    # Canonical increasing slots permit a single sequential feature stream.
    # No selected structure or feature bytes are written to a parallel store.
    raw = np.r_[proposal.address, extra].astype("<i4")
    permutation = np.argsort(raw, kind="stable")
    slots = raw[permutation]
    require(np.all(np.diff(slots) > 0), "duplicate proposal")
    inverse = np.empty(len(raw) + 1, dtype="<i4")
    inverse[permutation] = np.arange(len(raw), dtype="<i4")
    inverse[-1] = len(raw)
    family = np.r_[np.repeat(active, np.diff(proposal.off)), active[tail]][permutation].astype("<i4")
    weights = np.zeros(len(lex), dtype="<f4")
    weights[active] = proposal.log_weight
    off = np.zeros(len(lex) + 1, dtype="<i8")
    off[active + 1] = np.diff(proposal.off)
    np.cumsum(off, out=off)
    return Draw(donor_owners, groups, off, slots, family, weights, inverse[maps])


def _contract():
    return dict(
        schema="casmi.discovery.donor-only-negatives.v1",
        catalogue=rel_bank.RECEIPT_SHA,
        donor_projection=rel_bank.ANSWER_SHA,
        role=fit_projection.RECEIPT_SHA,
        assignment=rel_oof.panel_inner.ASSIGNMENT_SHA,
        teachers=[list(x) for x in rel_oof.TEACHERS],
        epochs=EPOCHS,
        k=first.K,
        policy="donor-witness-only",
        allow_evaluation=False,
        allow_promotion=False,
        producer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                first,
                first.catalogue,
                rotation_plan,
                rotation_plan.fixed,
                rotation_support,
                rel_oof,
                rel_bank,
                fit_projection,
                data,
            )
        },
    )


def _write(root, i, table, role, donors):
    files = {}
    for name, dtype in TYPES.items():
        x = getattr(table, name)
        require(x.dtype == np.dtype(dtype), "wrong schedule dtype")
        path = root / f"{i}.{name}"
        with path.open("xb") as out:
            require(out.write(x) == x.nbytes, "truncated array")
        path.chmod(0o400)
        files[name] = data.sha(x)
        require(data.digest(path) == files[name], "changed schedule")
    return dict(
        route=i,
        pairs=data.sha(role),
        donor_slots=data.sha(donors),
        files=files,
        owners=len(table.owners),
        formulas=len(np.unique(table.groups)),
        slots=len(table.slots),
        width=int(table.off[-1]),
        drawn=int(np.diff(table.off)[table.groups].sum()) * EPOCHS,
    )


def publish():
    """Restrict signed FIT witnesses by physical donor identity before each draw."""
    started = perf_counter()
    require(ROOT.resolve() == Path.cwd() / ROOT and not ROOT.exists(), "existing or aliased release")
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    contract = _contract()
    plan = rel_oof._plan()
    owners, routes = rel_oof._axes(plan)
    bank, _ = rel_bank.open_bank()
    require(np.array_equal(owners, bank.owners), "wrong catalogue owner axis")
    # Authenticate the published FIT witness file once. Each sampler gets a
    # fresh projection, with no reference to the opposite positive array.
    witnesses = rel_bank.answers(bank)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".bank-") as tmp:
        root = Path(tmp)
        draws = []
        for i, teacher in enumerate(rel_oof.TEACHERS):
            role = plan.fit_rows(teacher)
            donors = np.unique(role[:, 1])
            require(np.array_equal(donors, owners[routes != i]), "changed donor axis")
            positive = witnesses[routes != i]
            table = draw(bank, donors, positive)
            draws.append(_write(root, i, table, role, positive))
            print("Draw", draws[-1], perf_counter() - started, flush=True)
            del table
        require(contract == _contract(), "changed sampler source")
        doc = dict(contract=contract, plan=plan.sha256, draws=draws)
        pin = first.catalogue._record(root / "receipt.json", doc)
        root.rename(ROOT)
    print("Bank", pin, "seconds", perf_counter() - started)


def receipt(pin):
    doc = json.loads(fit_projection._read(ROOT / "receipt.json", pin))
    require(
        set(doc) == {"contract", "plan", "draws"}
        and doc["contract"] == _contract()
        and [x["route"] for x in doc["draws"]] == [0, 1]
        and all(x["files"].keys() == TYPES.keys() for x in doc["draws"])
        and {x.name for x in ROOT.iterdir()}
        == {"receipt.json", *(f"{i}.{k}" for i in (0, 1) for k in TYPES)},
        "wrong negative release",
    )
    return doc


def read(i, pin):
    require(i in (0, 1), "invalid donor route")
    proof = receipt(pin)["draws"][i]
    n, groups, slots = proof["owners"], 18_957, proof["slots"]
    sizes = dict(
        owners=n,
        groups=n,
        off=groups + 1,
        slots=slots,
        family=slots,
        log_weight=groups,
        maps=EPOCHS * (proof["width"] + 1),
    )
    arrays = {}
    for k, dtype in TYPES.items():
        path = ROOT / f"{i}.{k}"
        raw = fit_projection._read(path, proof["files"][k], sizes[k] * np.dtype(dtype).itemsize)
        arrays[k] = np.frombuffer(raw, dtype)
    arrays["maps"] = arrays["maps"].reshape(EPOCHS, -1)
    return Draw(**arrays)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
