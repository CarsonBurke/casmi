"""Exchange only common metric-key positions. The overlap never selects a query."""

import argparse
import json
from collections import defaultdict

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import incumbent_transfer as archive
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery import v13_weights_replay as replay
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.v33.masked_policy import opaque

ROOT = audit.ROOT
ENGINES = ("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd6_lce_bilat")
ARM = ("release", "s2", *ENGINES)
FWD = ("final", "formula", "members", *ARM, "ensemble")
BACK = ("reverse", "reverse_formula", "reverse_members")
ALL = ("scalar", "v13", *FWD, *BACK)


def replace(base, ranks, groups=None):
    result = base.copy()
    bins = defaultdict(list)
    for i, k in enumerate(base):
        if k in ranks:
            bins[groups[k] if groups else 0].append(i)
    for subset in bins.values():
        keys = sorted((base[i] for i in subset), key=ranks.__getitem__)
        for i, k in zip(subset, keys, strict=True):
            result[i] = k
    return result


def exchange(base, keys, groups, member, features):
    old = {k: i for i, k in enumerate(keys)}
    common = {k: i for i, k in enumerate(base) if k in old}
    own = {k: old[k] for k in common}
    listed = {k: v for k, v in own.items() if member[v]}
    yield base
    yield keys
    yield replace(base, own)
    yield replace(base, own, groups)
    yield replace(base, listed)
    for col in features.T:
        ranks = {k: -col[v] for k, v in own.items() if np.isfinite(col[v])}
        yield replace(base, ranks)
    complete = {k: v for k, v in own.items() if np.isfinite(features[v, 2:]).all()}
    subset = features[list(complete.values()), 2:]
    if len(subset):
        ranks = np.stack([np.searchsorted(np.sort(-col), -col) for col in subset.T], axis=1).sum(1)
        yield replace(base, dict(zip(complete, ranks, strict=True)))
    else:
        yield base
    yield replace(keys, common)
    yield replace(keys, common, groups)
    yield replace(keys, {k: common[k] for k in listed})


def release():
    db, _ = inputs.catalogue("history")
    panel = pl.read_parquet(
        checked(audit.hist.ROOT / "ledger.parquet", audit.hist.SHA), columns=["qid", "uid"]
    )
    qid = {opaque(u): q for q, u in panel.iter_rows()}
    require(len(qid) == len(db.owners) == 845 and set(qid) == set(db.owners), "wrong owners")
    for field, pin in rank.KEY_TABLES.items():
        checked(rank.catalogue.ISO / (field + ".npy"), pin)
    ids = np.unique(db.sid[db.sid >= 0])
    codes = rank.witnesses(ids).astype("U14")
    print("resolved", len(ids), flush=True)
    stage, saved = replay.offers(np.sort(panel["qid"].to_numpy()))
    require(stage.select(replay.KEYS).equals(saved.select(replay.KEYS)), "shuffled features")
    data = saved.hstack(stage.select(ARM)).sort(["qid", "score", "ik14"], descending=[False, True, False])
    require(not data["mk"].null_count() and data["score"].is_finite().all(), "wrong issuer")
    issued = pl.read_parquet(checked(archive.ROOT / "v13_issued.parquet", archive.ISSUED)).filter(
        pl.col("variant") == "ship_raw"
    )
    check = dict(issued.select("qid", "issued").iter_rows())
    ranges = {}
    lo = 0
    for q, n in data.group_by("qid", maintain_order=True).len().iter_rows():
        ranges[q] = slice(lo, lo + n)
        lo += n
    order = np.full((len(ALL), len(db.owners), 25), "", "U14")
    coverage = np.zeros((len(db.owners), len(ARM) + 3), np.int32)
    features = data.select(ARM).to_numpy()
    members = (data["member"] & ~data["written"]).to_numpy()
    words = data["mk"].to_list()
    for i, owner in enumerate(db.owners):
        q = qid[owner]
        s = ranges.get(q, slice(0, 0))
        keys = words[s]
        require(keys[:25] == check.get(q, []) and len(set(keys)) == len(keys), "different issued order")
        valid = np.flatnonzero(db.sid[i] >= 0)
        idx = valid[np.argsort(-db.prices[i, valid], kind="stable")]
        require((np.diff(db.prices[i, idx]) < 0).all(), "ambiguous scalar order")
        base = codes[np.searchsorted(ids, db.sid[i, idx])].tolist()
        require(len(set(base)) == len(base), "alias in scalar slate")
        groups = dict(zip(base, db.groups[i, idx], strict=True))
        sub = np.asarray([j for j, k in enumerate(keys) if k in groups], int)
        observed = np.isfinite(features[s][sub])
        coverage[i] = [
            len(sub),
            int(members[s][sub].sum()),
            *observed.sum(0),
            int(observed[:, 2:].all(1).sum()),
        ]
        for row, sequence in zip(
            order[:, i], exchange(base, keys, groups, members[s], features[s]), strict=True
        ):
            row[: min(25, len(sequence))] = sequence[:25]
    return dict(
        owners=sha(db.owners),
        authority=inputs.CATALOGUE,
        archive=archive.SLATES,
        program=digest(__file__),
        arms=ALL,
        coverage=coverage.sum(0).tolist(),
        payload=io.save(ROOT / "swaps.npz", order=order, owners=db.owners, coverage=coverage),
    )


def grade(pin):
    doc = json.loads(checked(ROOT / "swaps.json", pin).read_bytes())
    require(doc["program"] == digest(__file__) and tuple(doc["arms"]) == ALL, "different comparisons")
    z = io.load(ROOT / "swaps.npz", doc["payload"])
    d = audit.align(z.owners)
    truth = d["truth_key"].to_numpy().astype("U14")
    hit = z.order == truth[None, :, None]
    require((hit.sum(2) <= 1).all(), "duplicate")
    rr = np.where(hit.any(2), 1 / (hit.argmax(2) + 1), 0)
    values = dict(zip(ALL, rr, strict=True))
    ctl = io.ROOT / "history"
    report = json.loads(checked(ctl / "grade.json", audit.modern.CONTROL["history"]).read_bytes())
    control = io.load(ctl / "grades.npz", report["payload"])
    require(
        np.array_equal(values["v13"], d["v13_raw_window"].to_numpy())
        and np.allclose(values["scalar"], control.credits[0, :, 0], rtol=0, atol=1e-12),
        "baseline differs",
    )
    pairs = [("v13", "scalar")] + [(k, "scalar") for k in FWD] + [(k, "v13") for k in BACK]
    return dict(**audit.summarize(d, values, pairs, {}), lock=pin, draws=8192)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            io.publish(ROOT / "swap_grade.json", scope, **grade(args.pin))
        else:
            io.publish(ROOT / "swaps.json", scope, **release())
