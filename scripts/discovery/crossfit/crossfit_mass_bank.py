"""Physical addresses for an independent uniform tail and a family-blind head.

Only positions and inclusion metadata are released. Training can read the
same packed catalogue for every arm without opening the OOF search prices.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import (
    fit_projection,
    fit_structure,
    fit_structure_issue,
    panel_ancestry,
    panel_inner,
    panel_spectra,
    rel_bank,
    rel_issue,
)
from scripts.discovery import fit_structure_issue_release as release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_crossfit_mass_20261212/bank")
DOMAIN = b"casmi.crossfit-mass.uniform.tail.v1/"
RANK_DOMAIN = b"casmi.crossfit-mass.strata.v1/"
K, EPOCHS = 32, 24
BOUNDARIES = (0, 1, 2, 4, 7, 11, 16, 23, 31)
DEPTH = BOUNDARIES[-1]
HEAD = len(BOUNDARIES) - 1
TYPES = dict(
    owners="<u4",
    groups="<i8",
    off="<i8",
    population="<i8",
    slots="<i4",
    maps="<i4",
    prefix="<i4",
    turn="u1",
)


@dataclass(frozen=True, slots=True)
class Bank:
    owners: np.ndarray
    groups: np.ndarray
    off: np.ndarray
    population: np.ndarray
    slots: np.ndarray
    maps: np.ndarray
    prefix: np.ndarray
    turn: np.ndarray

    @property
    def heads(self):
        return self.prefix[:, :HEAD]


def parents():
    """Both underlying Structure producers must exclude their own recipients and fold 0."""
    doc = read_receipt(fit_structure.ROOT / "fit.json", release.OOF)
    plan = fit_structure._plan()
    require(
        doc["profile"] is False
        and doc["contract"] == fit_structure._contract(plan)
        and doc["contract"]["bank"] == release.SUPPORT
        and doc["contract"]["routes"] == fit_structure_issue.ROUTES
        and fit_structure.TEACHERS == ((0, 1, 2), (0, 3, 4)),
        "wrong search policy",
    )
    audit = panel_inner._Audit(plan._a)
    result = {}
    for i, (teacher, fit) in enumerate(zip(fit_structure.TEACHERS, doc["fits"], strict=True)):
        fit_structure._check(fit, plan.fit_rows(teacher))
        parent = panel_ancestry.Parent(**fit["parent"])
        decl = fit_structure._declaration(i)
        meta = audit.document(parent)
        require(
            Path(parent.artifact) == decl["output"]
            and Path(parent.receipt) == decl["receipt"]
            and meta["producer"]["file"] == str(parent.receipt) + ".training.json"
            and plan._pin(teacher, meta["producer"]["sha256"]) == doc["contract"]["pins"][i],
            "swapped search parent",
        )
        plan._check(teacher, meta, audit)
        result[f"route{i}"] = parent
    return result


def _rng(domain):
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(domain).digest(), "little")))


def rotate(vector, n, holes):
    """One random permutation prefix, cycled with a different random domain than the search."""
    require(
        n >= 0 and holes.ndim == 1 and np.all(np.diff(holes) > 0) and np.all((holes >= 0) & (holes < n)),
        "invalid excluded positions",
    )
    size = n - len(holes)
    if size <= K:
        ranks = np.arange(size, dtype=np.int64)
    else:
        rng = _rng(DOMAIN + np.asarray(vector, dtype="<i2").tobytes())
        ranks = rng.choice(size, size=min(size, EPOCHS * K), replace=False)
    physical = ranks + np.searchsorted(holes - np.arange(len(holes)), ranks, side="right")
    if size <= K:
        return np.broadcast_to(physical, (EPOCHS, size))
    return np.resize(physical, (EPOCHS, K))


def prefix(bank, targets, sid, *, complete=None):
    """The released menu is ordered by price, breaking ties by physical representative."""
    n = len(bank.owners)
    require(len(targets) == len(sid) == n, "wrong witness population")
    eligible = np.ones(bank.off[-1], dtype=bool)
    present = targets[targets >= 0]
    eligible[present] = False
    require(
        eligible.sum() + len(present) == len(eligible)
        and (
            (targets == -1) | ((targets >= bank.off[bank.group]) & (targets < bank.off[bank.group + 1]))
        ).all(),
        "duplicate or foreign witness",
    )
    population = np.add.reduceat(eligible, bank.off[:-1], dtype=np.int64)
    out = np.full((n, DEPTH), -1, np.int32)
    for a in range(0, n, 4096):
        b = min(n, a + 4096)
        g = bank.group[a:b]
        ids = sid[a:b]
        rel = ids - bank.rep_start[g, None]
        valid = ids >= 0
        require(np.all(~valid | ((rel >= 0) & (rel < np.diff(bank.off)[g, None]))), "foreign position")
        slots = np.where(valid, rel + bank.off[g, None], 0)
        use = valid & eligible[slots]
        order = use.cumsum(1, dtype=np.int32)
        i, j = np.nonzero(use & (order <= DEPTH))
        out[a + i, order[i, j] - 1] = slots[i, j]
    expected = np.minimum(population[bank.group], DEPTH)
    missing = np.flatnonzero((out >= 0).sum(1) < expected)
    if len(missing):
        require(complete is not None, "censored leader inventory")
        for i, row in zip(missing, complete(missing), strict=True):
            start, stop = bank.off[bank.group[i] : bank.group[i] + 2]
            candidates = np.flatnonzero(eligible[start:stop])
            positions = candidates[rel_issue.top(row[candidates], int(expected[i]))] + start
            observed = out[i, out[i] >= 0]
            require(np.array_equal(positions[: len(observed)], observed), "inconsistent fallback search")
            out[i, : len(positions)] = positions
    ordered = np.sort(out, axis=1)
    require(
        np.all((ordered[:, 1:] < 0) | (np.diff(ordered, axis=1) > 0))
        and np.array_equal(out >= 0, np.arange(DEPTH) < expected[:, None]),
        "incomplete or duplicate leaders",
    )
    return out, population, eligible, len(missing)


def build(bank, targets, sid, *, complete=None):
    head, population, eligible, fallback = prefix(bank, targets, sid, complete=complete)
    lex = np.unique(bank.formula, axis=0, return_index=True)[1]
    groups = np.argsort(lex)[bank.group]
    size = population[lex]
    off = np.r_[np.int64(0), np.minimum(size, K).cumsum()]
    raw = np.full((EPOCHS, off[-1] + 1), -1, np.int32)
    for j, g in enumerate(lex):
        start, stop = bank.off[g : g + 2]
        holes = np.flatnonzero(~eligible[start:stop])
        raw[:, off[j] : off[j + 1]] = start + rotate(bank.formula[g], stop - start, holes)
    # A common cache is addressed exclusively through private per-owner
    # head and formula-specific uniform maps. The last code is padding.
    included = np.zeros(len(eligible) + 1, dtype=bool)
    included[raw] = True
    regular = int(included[:-1].sum())
    included[head] = True
    slots = np.flatnonzero(included[:-1]).astype("<i4")
    require(
        eligible[slots].all() and regular == np.minimum(size, EPOCHS * K).sum(),
        "positive in proposal or repeated draw",
    )
    index = np.full(len(included), -1, np.int32)
    index[slots] = np.arange(len(slots), dtype=np.int32)
    index[-1] = len(slots)
    lengths = np.clip(size[groups, None] - np.asarray(BOUNDARIES[:-1]), 0, np.diff(BOUNDARIES))
    start = _rng(RANK_DOMAIN).integers(np.maximum(1, lengths)).astype("u1")
    table = Bank(bank.owners, groups, off, size, slots, index[raw], index[head], start)
    return table, dict(
        fallback=fallback,
        uniform=regular,
        union=len(slots),
        eligible=int(size.sum()),
        comparisons=int(np.diff(off)[groups].sum()) * EPOCHS,
        exact=int((table.heads < len(slots)).sum()),
        prefix=int((table.prefix < len(slots)).sum()),
        exhaustive=int((size[groups] <= K).sum()),
    )


def _contract():
    return dict(
        schema="casmi.crossfit-mass.proposal.v1",
        producer=data.digest(__file__),
        catalogue=rel_bank.RECEIPT_SHA,
        witnesses=rel_bank.ANSWER_SHA,
        role=fit_projection.RECEIPT_SHA,
        menu=release.FIT,
        prices=release.TAPE,
        search=release.OOF,
        support=release.SUPPORT,
        parents={k: p.reference() for k, p in parents().items()},
        teachers=[[0, 1, 2], [0, 3, 4]],
        epochs=EPOCHS,
        uniform=K,
        ranks=list(BOUNDARIES),
        domains=[DOMAIN.decode(), RANK_DOMAIN.decode()],
        allow_promotion=False,
        allow_evaluation=False,
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                rel_bank,
                rel_issue,
                fit_structure,
                fit_structure_issue,
                release,
                fit_projection,
                panel_ancestry,
                panel_inner,
                panel_spectra,
                data,
            )
        },
    )


def publish():
    started = perf_counter()
    require(ROOT.resolve() == Path.cwd() / ROOT and not ROOT.exists(), "existing or aliased bank")
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    contract = _contract()
    hashes = panel_ancestry.verify(parents(), **panel_spectra.observed_sources())
    doc = read_receipt(fit_structure.ROOT / "fit.json", release.OOF)
    require(hashes == {f"route{i}": x["weights"] for i, x in enumerate(doc["fits"])}, "changed parent")
    menu = fit_structure_issue.load_fit()
    bank = menu.bits.bank
    targets = rel_bank.answers(bank)

    def complete(missing):
        tape, _ = fit_structure_issue.tape()
        _, layout = rel_bank.open_bank()
        for i in missing:
            yield tape[layout.scores[i] : layout.scores[i + 1]]

    table, stats = build(bank, targets, menu.sid, complete=complete)
    require(
        stats["eligible"] == 31_766_682
        and stats["uniform"] == 9_808_756
        and stats["comparisons"] == 54_002_784
        and data.sha(table.owners) == fit_projection.OWNERS_SHA
        and data.sha(table.groups) == fit_structure_bank_groups(),
        "changed proposal or owner groups",
    )
    with TemporaryDirectory(dir=ROOT.parent, prefix=".crossfit-") as tmp:
        root = Path(tmp)
        files = {}
        for name, dtype in TYPES.items():
            x = getattr(table, name)
            require(x.dtype == np.dtype(dtype), "wrong physical dtype")
            path = root / name
            with path.open("xb") as stream:
                require(stream.write(x) == x.nbytes, "truncated proposal")
            path.chmod(0o400)
            files[name] = data.sha(x)
            require(data.digest(path) == files[name], "changed signed addresses")
        require(contract == _contract(), "policy drift during proposal")
        header = dict(contract=contract, files=files, stats=stats)
        raw = panel_ancestry._encode(header)
        (root / "receipt.json").write_bytes(raw)
        root.rename(ROOT)
    print("Proposal", hashlib.sha256(raw).hexdigest(), stats, perf_counter() - started, flush=True)


def fit_structure_bank_groups():
    doc = json.loads(fit_projection._read(fit_projection.ROOT / "receipt.json", fit_projection.RECEIPT_SHA))
    return doc["files"]["groups"]


def receipt(pin):
    doc = json.loads(fit_projection._read(ROOT / "receipt.json", pin))
    require(
        doc["contract"] == _contract()
        and doc["files"].keys() == TYPES.keys()
        and {x.name for x in ROOT.iterdir()} == {*TYPES, "receipt.json"},
        "invalid alternative policy",
    )
    return doc


def read(pin):
    doc = receipt(pin)
    n, g = 70_902, 18_957
    shapes = dict(
        owners=(n,),
        groups=(n,),
        off=(g + 1,),
        population=(g,),
        slots=(doc["stats"]["union"],),
        maps=(EPOCHS, 588_273),
        prefix=(n, DEPTH),
        turn=(n, HEAD),
    )
    result = {}
    for name, dtype in TYPES.items():
        block = fit_projection._read(
            ROOT / name, doc["files"][name], int(np.prod(shapes[name])) * np.dtype(dtype).itemsize
        )
        result[name] = np.frombuffer(block, dtype).reshape(shapes[name])
    return Bank(**result)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
