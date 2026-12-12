"""Read only the physically projected donor bank and the two matching trained models."""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logsumexp

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from casmi import usage
from scripts.discovery import attachment_rank_graph as graph
from scripts.discovery.attachment_rank_score import AttachmentScorer
from scripts.discovery.far_proposer import (
    decode,
    donor_cosines,
    identity,
    ordered,
    owner_index,
    product,
    spelling,
)
from scripts.discovery.far_proposer_grammar import require
from scripts.discovery.parent_rank import N_FEATURES, Parts, joint, rescore
from scripts.discovery.ring_assembly import sites
from scripts.discovery.ring_assembly_search import _positions, ordered_rings

FILES = {"test.arrow", "parts.arrow", "measured.npz", "weights.npy", "site.npz"}
LISTS = ("fit_bridge", "fit_ring", "fit_joint", "site_bridge", "site_joint", "parent_bridge", "parent_joint")
COUNTS = (
    "leaders",
    "classified",
    "multi",
    "opposed",
    "available_alternatives",
    "live_first",
    "protected_equal",
    "protected_chem",
    "participating",
    "live_slots",
    "movement",
    "parent_eligible",
    "parent_movement",
)


def oriented(pair, sizes):
    a, b = pair
    return (a, b) if sizes[a] >= sizes[b] else (b, a)


def locate(key, pairs):
    i = int(np.searchsorted(pairs, key))
    return i if i < len(pairs) and pairs[i] == key else None


def live(keys, index, partner, sizes, pairs):
    """Find all physically present matching routes in the same legal precursor windows."""
    n = len(sizes)
    rows = []
    for site, key in enumerate(keys):
        core = index.get(key)
        if core is None:
            continue
        pair = (min(core, partner), max(core, partner))
        if oriented(pair, sizes) != (core, partner):
            continue
        ix = locate(pair[0] * n + pair[1], pairs)
        if ix is not None:
            rows.append((site, pair, ix))
    return rows


def shift(decision):
    """Evidence relative to all hypothetical positions on this same core."""
    prior = decision.structural
    signed = decision.logits
    return (signed - logsumexp(signed)) - (prior - logsumexp(prior))


def confident(odds):
    return np.exp(odds.max() - logsumexp(odds)) >= 0.8


def protected_swap(original, plans, draw):
    """Fill each active group's existing slots, reserving every unrelated incumbent."""
    output = list(original)
    if not plans:
        return output
    ids = [draw(pair) for pair in original]
    reserved = set(ids)
    require(len(reserved) == len(original), "duplicate before site replacement")
    assigned = set()
    for slots, ranked in plans:
        require(not assigned.intersection(slots) and len(set(slots)) == len(slots), "overlapping live slots")
        assigned.update(slots)
        # Earlier groups have no access to these slots until now.
        reserved.difference_update(ids[i] for i in slots)
        filled = 0
        for pair in ranked:
            key = draw(pair)
            if key in reserved:
                continue
            reserved.add(key)
            output[slots[filled]] = pair
            filled += 1
            if filled == len(slots):
                break
        require(filled == len(slots), "an original slot disappeared")
    require(len(reserved) == len(original), "duplicate site replacement")
    return output


def contest(model, scans, space, scores, drawings, index, sizes):
    """Score a bounded set of distinct leader routes. Never admit an unissued donor."""
    pairs = space.pairs
    lead = ordered(scores, pairs, drawings, limit=64)
    main = lead[:25]
    groups = defaultdict(list)
    pos = np.array([locate(a * len(drawings) + b, pairs) for a, b in lead], np.int64)
    second = scores[pos].copy()
    obs = model.observations(scans)
    stats = Counter(leaders=len(main))
    for rank, pair in enumerate(lead):
        core, partner = oriented(pair, sizes)
        if not (6 <= sizes[core] <= 63):
            continue
        signature = graph.unmark(drawings[core])
        if signature is None:
            continue
        groups[(*signature, partner)].append((rank, core))
        stats["classified"] += int(rank < 25)
    plans = []
    for (_, _, partner), rows in groups.items():
        decision = model.predict(drawings[rows[0][1]], drawings[partner], obs)
        if decision is None:
            continue
        delta = shift(decision)
        slots = [rank for rank, _ in rows if rank < 25]
        stats["multi"] += len(slots)
        if not decision.equal_one_cut and not confident(decision.structural):
            for rank, core in rows:
                second[rank] += delta[decision.keys.index(drawings[core])]
                stats["parent_eligible"] += 1
        if not slots:
            continue
        candidates = live(decision.keys, index, partner, sizes, pairs)
        require(set(main[j] for j in slots).issubset(c[1] for c in candidates), "missing original sites")
        if len(candidates) < 2:
            continue
        stats["opposed"] += 1
        stats["available_alternatives"] += len(candidates) - 1
        stats["live_slots"] += len(slots)
        stats["live_first"] += int(0 in slots)
        if decision.equal_one_cut:
            stats["protected_equal"] += 1
            continue
        if confident(decision.structural[[s for s, _, _ in candidates]]):
            stats["protected_chem"] += 1
            continue
        stats["participating"] += 1
        ranking = sorted(candidates, key=lambda row: (-(scores[row[2]] + delta[row[0]]), row[1]))
        plans.append((slots, [pair for _, pair, _ in ranking]))
    local = protected_swap(main, plans, lambda pair: identity(drawings[pair[0]], drawings[pair[1]]))
    across = [lead[i] for i in np.argsort(-second, kind="stable")[:25]]
    stats["movement"] = sum(a != b for a, b in zip(main, local, strict=True))
    stats["parent_movement"] = sum(a != b for a, b in zip(main, across, strict=True))

    def spell(rows):
        return [product(drawings[a], drawings[b]) for a, b in rows]

    return spell(main), spell(local), spell(across), stats


def issue(folder):
    require(
        {p.name for p in folder.iterdir()} == FILES
        and all((folder / f).is_file() and not (folder / f).is_symlink() for f in FILES),
        "unexpected inputs",
    )
    weights = np.load(folder / "weights.npy", allow_pickle=False)
    require(weights.shape == (N_FEATURES,) and np.isfinite(weights).all(), "invalid parent model")
    with np.load(folder / "site.npz", allow_pickle=False) as f:
        require(set(f) == {"prior", "full"}, "unexpected site inputs")
        model = AttachmentScorer(f["prior"], f["full"])
    require(
        model.prior.shape == (60,)
        and model.full.shape == (92,)
        and np.isfinite(model.prior).all()
        and np.isfinite(model.full).all(),
        "invalid site model",
    )
    raw = pl.read_ipc(folder / "test.arrow")
    names, _ = owner_index(raw)
    cosine = donor_cosines(raw, folder / "measured.npz")
    table = pl.read_ipc(folder / "parts.arrow")
    require(table.columns == ["drawing", "mass", "atom", "partners", "owners"], "unexpected part fields")
    bank = Parts(table)
    require(bank.owner.min() >= 0 and bank.owner.max() < cosine.shape[1], "unknown contributor")
    drawings = bank.drawings
    index = {v: i for i, v in enumerate(drawings)}
    sizes = np.fromiter((int.from_bytes(v[:4], "little") for v in drawings), int)
    require(len(index) == len(drawings), "duplicate inventory")
    out = []
    for scans, sim in zip(raw.partition_by("molecule_id", maintain_order=True), cosine, strict=True):
        evidence = bank.query(scans, sim)
        space = bank.space(evidence, False)
        base, site, parent, stats = contest(
            model, scans, space, rescore(space, weights), drawings, index, sizes
        )
        ring_space = bank.space(evidence, True)
        ring = ordered_rings(rescore(ring_space, weights), ring_space.pairs, drawings)[0]
        out.append(
            (
                base,
                ring,
                joint(base, ring),
                site,
                joint(site, ring),
                parent,
                joint(parent, ring),
                *(stats[k] for k in COUNTS),
            )
        )
    schema = {**{k: pl.List(pl.String) for k in LISTS}, **{k: pl.Int32 for k in COUNTS}}
    frame = pl.DataFrame(out, schema=schema, orient="row").with_columns(names.alias("molecule_id"))
    frame.write_ipc(folder / "response.arrow")


if __name__ == "__main__":
    for line in sys.stdin:
        require(line.strip() == "issue", "unexpected request")
        issue(Path.cwd())
        for f in (decode, spelling, sites, _positions, graph.sites):
            f.cache_clear()
        print("done", usage.process()["cpu_s"], usage.process()["peak_rss_gb"], flush=True)
