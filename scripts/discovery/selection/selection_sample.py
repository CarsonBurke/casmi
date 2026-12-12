"""Structure-only public contrasts. Blocked addresses have no sampling probability."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.e2s.isomers import COCONUT, LOTUS, RADICAL
from scripts.discovery import observed_early_issue, observed_search
from scripts.discovery import refit_model_data as data
from scripts.discovery import transfer_prior_lookup as lookup
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_selection_sample_20261212")
AXIS = ROOT / "axis"
MAX_PAIRS = 65536
NP = COCONUT | LOTUS


def binding():
    return dict(
        schema="casmi.public.nominal-matched.v1",
        limit=MAX_PAIRS,
        mask=lookup.MASK_HASH,
        visibility="historical",
        inventory=observed_search.PINS,
        flags=lookup.provenance(True)["flags"],
        source=data.digest(__file__),
        code={m.__name__: data.digest(m.__file__) for m in (observed_search, lookup, observed_early_issue)},
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
    )


def eligible(off, reps, blocked, flags):
    """Representative prefixes, charged/free-radical and removed positions vetoed.

    The authenticated catalogue already excluded charged structures. Ignore every
    duplicate suffix, even if its own flags differ from the representative.
    """
    require(
        off.ndim == flags.ndim == blocked.ndim == 1
        and reps.shape == (len(off) - 1,)
        and flags.dtype == np.uint8
        and blocked.dtype.kind == "i"
        and off[0] == 0
        and off[-1] == len(flags)
        and np.all((reps > 0) & (reps <= np.diff(off)))
        and np.all((blocked >= 0) & (blocked < len(flags))),
        "bad public physical axis",
    )
    allow = (flags & RADICAL) == 0
    tail = off[1:] - off[:-1] - reps
    ids = np.flatnonzero(tail)
    if len(ids):
        ends = off[1:][ids]
        start = off[:-1][ids] + reps[ids]
        offset = np.r_[0, np.cumsum(ends - start, dtype=np.int64)]
        rows = np.arange(offset[-1]) + np.repeat(start - offset[:-1], tail[ids].astype(np.int64))
        allow[rows] = False
    allow[blocked] = False
    return allow


def audit(mass, off, flags, active, pairs):
    require(
        pairs.ndim == 2
        and pairs.shape[1] == 2
        and pairs.dtype == np.int32
        and np.all((pairs >= 0) & (pairs < len(flags)))
        and np.unique(pairs).size == pairs.size
        and active[pairs].all()
        and np.array_equal((flags[pairs] & NP) != 0, np.broadcast_to([True, False], pairs.shape)),
        "invalid public pair assignment",
    )
    group = np.searchsorted(off, pairs, side="right") - 1
    nominal = np.floor(mass[group] + 0.5)
    require(np.array_equal(nominal[:, 0], nominal[:, 1]), "unmatched nominal mass")
    return group


def sample(mass, off, reps, flags, blocked, limit):
    """Randomly match disjoint cases and controls exactly at nominal neutral mass."""
    require(
        len(mass) == len(reps) and np.isfinite(mass).all() and np.all(mass[1:] >= mass[:-1]) and limit > 0,
        "bad nominal masses",
    )
    allow = eligible(off, reps, blocked, flags)
    case = (flags & NP) != 0
    positive = np.flatnonzero(case & allow)
    available = allow & ~case
    # Compact catalogue groups are sorted by mass. A slice within one nominal
    # mass has a local index, so there is no need to materialize a 91M row axis.
    nominal = np.floor(mass + 0.5).astype(np.int64)
    cuts = np.r_[0, np.flatnonzero(np.diff(nominal)) + 1, len(mass)]
    start = off[cuts]
    ptr = np.searchsorted(positive, start)
    rng = np.random.default_rng(20261212)
    pairs = np.empty((len(positive), 2), np.int32)
    live = 0
    for i in np.flatnonzero(np.diff(ptr)):
        p = positive[ptr[i] : ptr[i + 1]]
        n = np.flatnonzero(available[start[i] : start[i + 1]])
        k = min(len(p), len(n))
        if k:
            pairs[live : live + k, 0] = rng.choice(p, k, replace=False)
            pairs[live : live + k, 1] = start[i] + rng.choice(n, k, replace=False)
            live += k
    require(live > 0, "no matched pairs")
    selected = pairs[rng.choice(live, min(live, limit), replace=False)]
    group = audit(mass, off, flags, allow, selected)
    return (
        selected,
        group,
        dict(
            positive=len(positive),
            controls=int(available.sum()),
            feasible=live,
            sampled=len(selected),
        ),
    )


def issue():
    cfg = binding()
    source = lookup.ISO / "flags.npy"
    require(data.digest(source) == cfg["flags"], "different public flags")
    flags = np.load(source, mmap_mode="r", allow_pickle=False)
    bank = observed_search.catalogue()
    blocked, _ = lookup.mask_rows()
    pairs, group, counts = sample(bank.mass, bank.off, bank.reps, flags, blocked, MAX_PAIRS)
    sid = np.sort(pairs.ravel())
    rows = np.searchsorted(sid, pairs).astype(np.int32)
    require(len(sid) == 2 * MAX_PAIRS and np.array_equal(sid[rows], pairs), "pair mapping changed")
    proof = observed_early_issue.assert_history(sid)
    counts["nominal"] = len(np.unique(np.floor(bank.mass[group[:, 0]] + 0.5)))
    counts["same_formula"] = int((group[:, 0] == group[:, 1]).sum())
    counts["oxygen_rich_no_n"] = np.sum(
        (bank.formula[group, 2] == 0) & (bank.formula[group, 3] >= 4), axis=0
    ).tolist()
    fields = dict(sid=sid, rows=rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "axis"
        stage.mkdir()
        for name, value in fields.items():
            np.save(stage / (name + ".npy"), value, allow_pickle=False)
        hashes = {k: data.digest(stage / (k + ".npy")) for k in fields}
        receipt = dict(binding=cfg, counts=counts, proof=proof, hashes=hashes)
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        require(not AXIS.exists() and not AXIS.is_symlink(), "already issued")
        stage.rename(AXIS)
    return receipt


def load(pin):
    path = AXIS / "receipt.json"
    require(path.resolve() == path.absolute() and data.digest(path) == pin, "different public draw")
    doc = json.loads(path.read_bytes())
    require(
        doc["binding"] == binding() and set(doc["hashes"]) == {"sid", "rows"}, "different physical contract"
    )
    out = {}
    for k, v in doc["hashes"].items():
        blob = AXIS / (k + ".npy")
        require(not blob.is_symlink() and data.digest(blob) == v, "different draw file")
        out[k] = np.load(blob, mmap_mode="r", allow_pickle=False)
    sid, rows = out["sid"], out["rows"]
    require(
        sid.shape == (2 * MAX_PAIRS,)
        and sid.dtype == rows.dtype == np.int32
        and rows.shape == (MAX_PAIRS, 2)
        and (np.diff(sid) > 0).all()
        and np.array_equal(np.sort(rows.ravel()), np.arange(len(sid))),
        "bad pairs",
    )
    return sid, rows


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    print(
        data.digest(AXIS / "receipt.json"),
        doc["hashes"],
        doc["counts"],
        doc["proof"],
        usage.process(),
        scope.report(),
    )
