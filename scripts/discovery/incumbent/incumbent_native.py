"""A zero-fit test of canonical search/writer agreement as an absence signal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as arb
from scripts.discovery.arbitrate_sensitivity import PRIMARY, exclusion
from scripts.discovery.incumbent_transfer import ROOT, K, rr25
from scripts.discovery.verify_arbiter import reconstruct
from scripts.posterior.domains import _design

NAMES = ("equal", "agreement", "permuted", "writer_mass", "search_mass")
PRIMARY_TRANSFER = "48d04edf088c288c6e0821e89a29bdf26bd0335549eb72ec6b47958bf151f81e"


def evidence(search, writer, generated, depth=K):
    """Expected endorsement of one draw from the search head, with a neutral abstention."""
    require(
        search.shape == writer.shape == generated.shape
        and generated.dtype == bool
        and np.isfinite(writer).all()
        and np.all((writer >= 0) & (writer <= 1))
        and not np.isinf(search).any()
        and (np.isfinite(search) | (writer > 0)).all(),
        "malformed channel evidence",
    )
    # Caller uses the v32 issuer's score-desc, canonical-key-asc order before this function.
    top = np.flatnonzero(np.isfinite(search))[:depth]
    require(len(top) > 0 and np.all(np.diff(search[top]) <= 0), "invalid search order")
    z = search[top]
    p = np.exp(z - np.logaddexp.reduce(z))
    h = generated[top]
    sign = np.where(h, 1.0, -1.0)
    match = writer[top]
    # The mean is the exact expectation over permutations separately in each channel.
    permuted = match.copy()
    for mask in (h, ~h):
        if mask.any():
            permuted[mask] = match[mask].mean()
    return {
        "equal": 0.5,
        "agreement": 0.5 + 0.5 * (sign * p) @ match,
        "permuted": 0.5 + 0.5 * (sign * p) @ permuted,
        "writer_mass": writer[generated].sum() / writer.sum() if writer.any() else 0.5,
        "search_mass": p[h].sum(),
    }


def intervention(keys, scores, search, writer, generated):
    """Every treatment changes only the offset between the two modern channels."""
    require(len(set(keys)) == len(keys) == len(scores) and np.isfinite(scores).all(), "bad union")
    base = np.lexsort((keys, -scores))
    orders = {"base": keys[base].tolist()}
    if generated.all() or not generated.any():
        orders.update(dict.fromkeys(NAMES, orders["base"]))
        return orders
    probabilities = evidence(search, writer, generated)
    h = generated[base]
    ranked = scores[base]
    offset = np.logaddexp.reduce(ranked[h][:K]) - np.logaddexp.reduce(ranked[~h][:K])
    for arm, p in probabilities.items():
        probability = np.clip(p, 1e-6, 1 - 1e-6)
        shift = np.log(probability / (1 - probability)) - offset
        idx = np.argsort(-(ranked + h * shift), kind="stable")
        orders[arm] = keys[base[idx]].tolist()
    return orders


def provenance(search):
    """A generated alias can never remove evidence that the same canonical key was retrieved."""
    require(set(search["is_c3"].unique()) <= {0, 1}, "invalid route")
    group = search.group_by("uid", "mk").agg(
        db=pl.col("is_c3").min() == 0,
        generated=pl.col("is_c3").max() == 1,
    )
    return {
        uid: (set(db), set(mixed))
        for uid, db, mixed in group.group_by("uid")
        .agg(
            db=pl.col("mk").filter(pl.col("db")),
            mixed=pl.col("mk").filter(pl.col("db") & pl.col("generated")),
        )
        .iter_rows()
    }


def issue(ids, folds, primary):
    search = (
        pl.scan_parquet(checked(ROOT / "v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "score", "is_c3")
        .collect()
    )
    source = provenance(search)
    keys, d = arb.design(ids, search.drop("is_c3"), arb.read_writer(ids))
    require(len(keys) == primary["n_keys"], "changed offers")
    scores = reconstruct("global", d, primary["fits"], folds)
    for uid, lo, hi in zip(ids, d.start, np.r_[d.start[1:], len(keys)], strict=True):
        db, mixed = source[uid]
        part = slice(lo, hi)
        local, union, base, votes = keys[part], scores[part], d.base[part], np.nan_to_num(d.writer[part])
        h = np.array([key not in db for key in local])
        orders = intervention(local, union, base, votes, h)
        orders["generated_wins"] = orders["agreement"]
        if mixed:
            alt = np.array([key not in db or key in mixed for key in local])
            orders["generated_wins"] = intervention(local, union, base, votes, alt)["agreement"]
        yield (
            orders,
            {
                "single_channel": int(h.all() or not h.any()),
                "mixed_keys": len(mixed),
                "n_shared_top25": int((votes[np.flatnonzero(np.isfinite(base))[:K]] > 0).sum()),
                "n_offers": len(local),
            },
        )


def run():
    primary = json.loads(checked(arb.ROOT / "arbiter.json", PRIMARY).read_bytes())
    checked(Path(arb.__file__), primary["program"]["sha256"])
    previous = json.loads(checked(arb.ROOT / "incumbent_transfer.json", PRIMARY_TRANSFER).read_bytes())
    require(primary["writer_release"] == arb.RELEASE, "changed writer")
    panel, masks = roster(arb.DATA)
    frame, qids = _design(arb.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    families = frame[qids]["family"].to_numpy()
    ids = rows["uid"]
    path = arb.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    require(len(ids) == 845 and len(set(families)) == 581, "changed population")
    rr = {a: [] for a in ("base", *NAMES, "generated_wins")}
    logs = []
    for (orders, info), y in zip(issue(ids, folds, primary), rows["truth_key"], strict=True):
        for a, order in orders.items():
            rr[a].append(rr25(order, y))
        logs.append(info)
    rr = {k: np.array(v) for k, v in rr.items()}
    cells = {
        k: masks[k][exact]
        for k in ("v13_C1C2", "c3", "v13_C1", "v13_C2", "v13_C3", "pub", "e180", "np_lowlit", "np_highlit")
    }
    for k, ref in previous["anchors"].items():
        require(abs(rr["base"][cells[k]].mean() - ref["global"]) < 1e-12, "changed base score")
    clean = ~exclusion(ids, families)
    cells["arm_a_members"] = cells["v13_C1C2"] & clean
    cells["arm_a_masked"] = cells["c3"] & clean
    contrasts = [(a, "base") for a in NAMES] + [
        ("agreement", "equal"),
        ("agreement", "permuted"),
        ("generated_wins", "agreement"),
    ]
    report = paired(families, cells, rr, contrasts, draws=8192)
    for generic, name in [
        ("arm_a_members", "clean_members"),
        ("arm_a_masked", "clean_c3"),
        ("arm_a_sensitivity", "clean_exact"),
    ]:
        for tab in [report["counts"], report["scores"], *report["contrasts"].values()]:
            if generic in tab:
                tab[name] = tab.pop(generic)
    counts = pl.DataFrame(logs)
    report.update(
        program=file_digest(Path(__file__)),
        arbiter=PRIMARY,
        writer_release=arb.RELEASE,
        allow_promotion=False,
        inputs=counts.sum().row(0, named=True),
        no_shared_top25=counts.filter(pl.col("n_shared_top25") == 0).height,
        wins_losses={
            cell: {
                name: [int(((x > rr["base"]) & m).sum()), int(((x < rr["base"]) & m).sum())]
                for name, x in rr.items()
            }
            for cell, m in cells.items()
            if cell in {"v13_C1C2", "c3"}
        },
        usage=process(),
    )
    return report


if __name__ == "__main__":
    report = run()
    with (arb.ROOT / "incumbent_native.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    for k in ("v13_C1C2", "c3", "exact"):
        print(k, report["scores"][k])
    print(report["inputs"], report["usage"])
