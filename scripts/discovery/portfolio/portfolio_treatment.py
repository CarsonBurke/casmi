"""Stress fixed prefix permutations, never generating or fitting release parameters."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import portfolio_response as resp

shelf = resp.shelf
DATA = resp.DATA
PRIOR = "c695b575c42cccbf57cd00a18879379436937a3363fa4bf3206ffdd3a21fc1db"
ROUTE = "a4fa5e2a6e2bac3cacf47632e057c7eb739ddde55a4ccec0eb229ce0a849b755"
WEAK = "cf3d954bf6c70e0b2edb98868b8754ae11ac655dd591d5c9fd09fb93e6692a0e"
SLOTS = "d32a5a1b8f1f7f44a57e4150acd731ecda9466af4cacfbe96b42c920abb7a40f"
STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def alignment():
    prior = json.loads(checked(shelf.ROOT / "response.json", PRIOR).read_bytes())
    require(
        hashlib.sha256(Path(resp.__file__).read_bytes()).hexdigest() == prior["code"], "changed projection"
    )
    route = json.loads(checked(DATA / "discovery_atom_routing_20261212/four.json", ROUTE).read_bytes())
    require(route["pins"]["weak"] == WEAK, "changed weak tape")
    root = DATA / "discovery_atom_weak_20261212"
    spec = json.loads(checked(root / "issue.json", WEAK).read_bytes())
    require(spec["binding"]["names"][2] == "joint", "wrong residual")
    with np.load(checked(root / "prices.npz", spec["sha256"]), allow_pickle=False) as f:
        weak = f["w1"][2].astype(float)
    with np.load(checked(shelf.HEAD / "w1.npz", shelf.PINS["w1"]["head"]), allow_pickle=False) as f:
        mask, rank, anchor, listed = f["valid"], f["rank"], f["v13"], f["member"]
    roster = pl.read_parquet(checked(shelf.LABELS["w1"], shelf.PINS["w1"]["label"]), columns=["uid", "qid"])
    d = (
        roster.with_columns(pl.Series("id", [resp.opaque(s) for s in roster["uid"]]))
        .sort("id")
        .with_row_index("owner")
    )
    t = (
        pl.scan_parquet(checked(DATA / "reach_vs_order_20261211/v13_slates.parquet", SLOTS))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(d["qid"].to_list()))
        .select("qid", "ik14", "member", "written", "mk", "score")
        .collect()
        .join(d.select("qid", "owner"), on="qid", how="left", maintain_order="left", validate="m:1")
    )
    require(t.height == 421417, "different W1")
    n = len(d)
    own = t["owner"].to_numpy()
    price = t["score"].to_numpy()
    order = np.lexsort((t["ik14"].rank("dense").to_numpy(), -price, own))
    key = t["mk"].to_numpy().astype("S14")
    slot = (t["member"] & ~t["written"]).to_numpy()
    counts = np.bincount(own, minlength=n)
    starts = counts.cumsum() - counts
    offsets = np.empty(len(own), int)
    offsets[np.argsort(own, kind="stable")] = np.arange(len(own)) - np.repeat(starts, counts)
    present = counts[:, None] > np.arange(15)
    rows = order[np.where(present, starts[:, None] + np.arange(15), 0)]
    pos = np.where(present, np.arange(n)[:, None] * counts.max() + offsets[rows], -1)
    require(
        dict(addresses=resp.sha(pos), anchor=resp.sha(np.where(mask, anchor, 0.0)), slots=int(mask.sum()))
        == spec["panels"]["w1"],
        "unmatched weak addresses",
    )
    unique = t[order].select(pl.struct("owner", "mk").is_first_distinct()).to_series().to_numpy()
    reps = order[unique]
    lens = np.bincount(own[reps], minlength=n)
    avail = lens[:, None] > np.arange(16)
    top = reps[np.where(avail, (lens.cumsum() - lens)[:, None] + np.arange(16), 0)]
    leaders = top[:, :15]
    require(
        np.array_equal(mask, avail[:, :15])
        and np.array_equal(rows[mask], leaders[mask])
        and np.array_equal(slot[leaders][mask], listed[mask])
        and np.array_equal(price[leaders][mask], anchor[mask]),
        "nonidentical leading literal",
    )
    prices = np.where(avail, price[top], -np.inf)
    tied = (prices[:, :-1] == prices[:, 1:]) & avail[:, 1:]
    valid = mask.all(1) & ~tied.any(1)
    require(np.isfinite(weak).all() and not weak[~mask].any(), "missing weak graph")
    early = valid[own] & (price >= anchor[own, -1])
    at = np.flatnonzero(early)
    match = key[at, None] == key[leaders[own[at]]]
    require((match.sum(1) == 1).all(), "unmapped alias")
    index = match.argmax(1)
    # A shifted row above the floor can only be overtaken by another such row.
    # Later aliases stay below the floor, including when their representative is demoted.
    return SimpleNamespace(
        valid=valid,
        anchor=anchor,
        mask=mask,
        weak=weak,
        listed=listed,
        rank=rank,
        owner=own[at],
        prior=price[at],
        idx=index,
        reference=route["reports"]["w1"]["points"],
        stats=dict(
            complete=int(mask.all(1).sum()),
            eligible=int(valid.sum()),
            tied=int((mask.all(1) & tied.any(1)).sum()),
            earlier_aliases=int(len(at) - 15 * valid.sum()),
            all_aliases=int((~unique).sum()),
            blank_updates=int(((~weak.any(1)) & valid).sum()),
        ),
    )


def replay(d, base, offset, weak, portable=True):
    score = d.anchor + offset * d.listed
    if weak:
        score += 0.25 * d.weak
    order = np.argsort(-np.where(d.mask, score, -np.inf), axis=1, kind="stable")
    if portable:
        order[~d.valid] = np.arange(15)
        moved = np.empty_like(d.anchor)
        np.put_along_axis(moved, order, d.anchor, axis=1)
        assigned = d.prior + (moved - d.anchor)[d.owner, d.idx]
        best = np.full_like(d.anchor, -np.inf)
        np.maximum.at(best, (d.owner, d.idx), assigned)
        require(
            np.array_equal(order[d.valid], np.argsort(-best[d.valid], axis=1, kind="stable"))
            and np.allclose(best[d.valid], moved[d.valid], atol=1e-12, rtol=1e-12),
            "alias changed rank",
        )
    active = (d.rank >= 1) & (d.rank <= 15)
    new = (order[active] == (d.rank[active, None] - 1)).argmax(1) + 1
    delta = np.zeros_like(base)
    delta[active] = 1 / new - base[active]
    return delta


def summarize(p, delta):
    c = p.groups["masked"]
    m, n = float(delta[~c].mean()), float(delta[c].mean())
    return dict(
        weighted=float(p.w @ delta),
        members=m,
        masked=n,
        mix=[(1 - j) * m + j * n for j in (0.05, 0.15, 0.25, 0.35, 0.45)],
        changed=int((delta != 0).sum()),
        plus=int((delta > 0).sum()),
        minus=int((delta < 0).sum()),
        owner_max=float(np.max(abs(p.w * delta))),
    )


def scenarios(p, rr, oracle, delta, profile):
    out = {}
    for regime in ["raw", "raw_probe", "oracle", "oracle_probe", "omit_v159"]:
        block = rr.copy()
        if regime.startswith("oracle"):
            block[resp.HEADER] = oracle
        if regime.endswith("_probe"):
            block.update(first=(rr["v7-fix"] == 1).astype(float), reach=(rr["v7-fix"] > 0).astype(float))
        if regime == "omit_v159":
            del block["v15.9"]
        x = np.column_stack(list(block.values()))
        y = np.array([resp.TARGET[k] for k in block])
        a, _ = resp.projection(p.w, x, y)
        require(a is not None, "unmatched public projection")
        estimates = {k: float(a @ v) for k, v in delta.items()}
        limits = {}
        if regime.startswith("raw"):
            for k, v in delta.items():
                if (not profile or k == "weak_0") and v.any():
                    limits[k] = resp.bounds(a, x, y, v)
        out[regime] = dict(estimate=estimates, limits=limits)
        if profile:
            break
    return out


def main(scope, profile):
    d = alignment()
    p, rr, oracle, missing = resp.inputs()
    require(
        not missing and np.array_equal(p.s[:, 0], ((d.rank > 0) & (d.rank <= 25)) / np.maximum(d.rank, 1)),
        "wrong panel",
    )
    anchor = p.s[:, 0]
    check = replay(d, anchor, 0, True, False)
    require(abs(p.w @ (check + anchor) - d.reference["weak_full"]) < 1e-12, "unmatched 41761")
    print(d.stats, usage.process(), flush=True)
    delta = {}
    for step in STEPS:
        tag = f"{step:g}"
        original = replay(d, anchor, step, False)
        joint = replay(d, anchor, step, True)
        delta["listed_" + tag] = original
        delta["weak_" + tag] = joint
        if step:
            delta["increment_" + tag] = joint - original
    require(not delta["listed_0"].any(), "baseline changed")
    reports = {k: summarize(p, v) for k, v in delta.items()}
    stress = scenarios(p, rr, oracle, delta, profile)
    path = shelf.ROOT / ("treatment_profile.json" if profile else "treatment.json")
    with path.open("x") as out:
        json.dump(
            dict(
                scope=scope.report(),
                process=usage.process(),
                reports=reports,
                stats=d.stats,
                stress=stress,
                prior=PRIOR,
                route=ROUTE,
                weak=WEAK,
                slots=SLOTS,
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                allow_evaluation=False,
                promotion=False,
            ),
            out,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    path.chmod(0o444)
    print(path, hashlib.sha256(path.read_bytes()).hexdigest(), usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope, parser.parse_args().profile)
