"""Bound missing scaffold overlap without generating chemistry or retraining.

This pass also binds simulated *inputs* to their graph catalogue addresses. An
identity can have a different drawing in the prior used for output supervision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.oof_folds import _build_ik14_ht, _lookup_ik14_ht
from casmi.structure.graph import graph_cache
from scripts.bench.refit_rank_graph import core_hashes, find_drawings
from scripts.discovery.lineage import (
    CORPUS,
    DATA,
    ORIGIN,
    PACK,
    SCAFFOLDS,
    SCAFFOLDS_SHA,
    base_inputs,
    cached_bits,
    population_views,
    summarize,
)
from scripts.discovery.lineage_core import ROOT, THRESHOLD, check, nearest
from scripts.discovery.lineage_prior import CORPUS_SHA, OTHER, PRIOR, UNRESOLVED, Scaffolds
from scripts.discovery.lineage_report import CONTEXT, read_guards
from scripts.discovery.lineage_report import PRIOR as PRIOR_SHA
from scripts.discovery.writer_offers import _signed

ISOMERS = DATA / "e2s/isomers"


def simulation_lookup(keys, catalogue):
    """Recover graph row ordinals with the archived 14-byte lookup in one scan."""
    check(keys.dtype == catalogue.dtype == np.dtype("S14"), "bad key width")
    targets = np.ascontiguousarray(keys).view(np.uint8).reshape(-1, 14)
    ht = _build_ik14_ht(targets)
    ids = np.arange(1, len(targets) + 1, dtype=np.uint64)
    order = np.full(len(keys), -1, np.int64)
    step = 1 << 20
    for start in range(0, len(catalogue), step):
        block = np.ascontiguousarray(catalogue[start : start + step]).view(np.uint8).reshape(-1, 14)
        index = _lookup_ik14_ht(block, *ht, ids)
        loc = np.flatnonzero(index)
        target = index[loc] - 1
        check((order[target] < 0).all(), "duplicate catalogue owner")
        order[target] = start + loc
    return order


def sparse(values):
    # Never fault all pages from the 27 GiB shared graph arrays.
    if isinstance(values, np.memmap):
        values._mmap.madvise(mmap.MADV_RANDOM)
    return values


def signatures(cols, rows):
    selected = np.flatnonzero(rows >= 0)
    pos = selected[np.argsort(rows[selected])]
    sig = np.zeros(len(rows), np.uint64)
    sig[pos] = core_hashes(rows[pos], *[cols[name] for name in ("atom", "bond", "atom_off", "bond_off")])
    return sig


def annotate(graph, cols, smiles):
    names = smiles.unique()
    found = find_drawings(graph, names)
    aligned = smiles.to_frame().join(found, on="smiles", how="left", validate="m:1", maintain_order="left")
    positions = aligned["row"].fill_null(-1).to_numpy()
    return positions, signatures(cols, positions)


def flag(targets, bits, ids):
    best = np.zeros(len(targets), np.float32)
    close = np.zeros(len(ids), bool)
    order = np.argsort(ids)
    for start in range(0, len(order), 32768):
        block = order[start : start + 32768]
        fp = bits[ids[block]]
        check(fp.any(axis=1).all(), "empty input fingerprint")
        values, veto = nearest(targets, fp, np.ones((1, len(block)), bool))
        best = np.maximum(best, values[0])
        close[block] = veto
    return best, close


def project(table, active):
    # Avoid reconstructing complete token arrays or an 8M Python-object roster.
    keep = np.flatnonzero(active)
    parts = []
    n = 0
    for frame in (
        pl.scan_parquet(table)
        .with_row_index("idx")
        .filter(~pl.col("excluded"))
        .select("idx", "smiles", "ik14")
        .collect_batches(chunk_size=262144, engine="streaming")
    ):
        parts.append(frame.filter(pl.Series(active[n : n + len(frame)])))
        n += len(frame)
    check(n == 8378423 and keep[-1] < n, "wrong prior ordering")
    return keep, pl.concat(parts, rechunk=True)


def main(context_sha=CONTEXT, prior_sha=PRIOR_SHA):
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    maps, (m, p, c) = read_guards(context_sha, prior_sha)
    prior = json.loads(checked(ROOT / "prior.json", prior_sha).read_bytes())
    check(not prior["counts"]["prior"]["identity_unresolved"], "unresolved active owner")
    q, views = population_views()
    i, _, synth, _, _ = base_inputs()
    graph = graph_cache()
    check(
        receipt.file_digest(graph.root / "database.json") == synth["graph_catalogue_prefix"]
        and receipt.file_digest(ISOMERS / "meta.json") == synth["catalogue"]
        and graph.generation() == synth["drawn_cache"],
        "wrong graph lineage",
    )

    def get(key):
        return np.load(i.bind(ORIGIN + "synth/" + key, synth["outputs"][key]), mmap_mode="r")

    eligible, ok, rows = get("eligible.npy"), get("ok.npy"), get("rows.npy")
    active = ~np.load(i.bind(PACK + "prior_held.npy", i.guard["overlays"]["prior_held.npy"]))
    check((~eligible | active).all() and active[rows].all(), "simulated prior support")
    source = i.bind(PRIOR + "corpus.parquet", _signed(i.roles["inputs"], PRIOR + "corpus.parquet"))
    keep, table = project(source, active)
    sim_pos = np.searchsorted(keep, rows)
    check(np.array_equal(keep[sim_pos], rows), "simulation prior positions")
    lookup = simulation_lookup(
        table["ik14"].gather(sim_pos).to_numpy().astype("S14"), np.load(ISOMERS / "ik14.npy", mmap_mode="r")
    )
    check(
        receipt.frame_digest(pl.DataFrame({"row": lookup})) == synth["graph_rows"],
        "catalogue address mismatch",
    )
    check((lookup[ok] >= 0).all(), "unlocatable simulation")
    print("verified simulation graph positions", len(lookup), flush=True)

    corpus = pl.read_parquet(
        i.bind(CORPUS, _signed(i.roles["inputs"], CORPUS)), columns=["mol_id", "key", "smiles"]
    )
    full = corpus.join(
        pl.read_parquet(checked(DATA / SCAFFOLDS, SCAFFOLDS_SHA)),
        on=["mol_id", "key"],
        maintain_order="left",
        validate="1:1",
    )
    check(np.array_equal(full["mol_id"].to_numpy(), np.arange(len(full))), "owner ordering")
    owners = full[q["mol_id"].to_numpy()]
    qb = cached_bits(owners["smiles"])
    store = Scaffolds(owners["scaffold"])
    check(hashlib.sha256(store.tags.tobytes()).hexdigest() == prior["murcko_tags"], "scaffold prefix drift")
    tags = np.concatenate([store.map(s["smiles"]) for s in table.select("smiles").iter_slices(196608)])
    ref = store.classify(owners["scaffold"])
    unknown = tags == UNRESOLVED
    check(unknown.sum() == prior["counts"]["prior"]["unknown_scaffold"], "coverage change")
    cols = {k: sparse(v) for k, v in graph.columns().items()}
    _, target = annotate(graph, cols, owners["smiles"])
    check((target != 0).all(), "unavailable query graph")
    specific = target[ref != OTHER]
    # Validate against known matches, capping duplicate witnesses per scaffold
    # without dropping rare query families from this check.
    witness = np.zeros(len(tags), bool)
    _, at = np.unique(tags, return_index=True)
    witness[at] = True
    witness &= tags >= 0
    todo = unknown | eligible[keep] | witness
    positions, core = annotate(graph, cols, table["smiles"].filter(pl.Series(todo)))
    row = np.full(len(table), -1, np.int64)
    sig = np.zeros(len(table), np.uint64)
    row[todo], sig[todo] = positions, core
    cert = np.zeros(len(store.labels), np.uint64)
    cert[ref[ref >= 0]] = specific
    check(np.array_equal(cert[ref[ref >= 0]], specific), "inconsistent query cores")
    validation = todo & (tags >= 0) & (sig != 0)
    check(
        validation.sum() > 100 and np.array_equal(sig[validation], cert[tags[validation]]),
        "cached exact scaffold check",
    )
    extra = unknown & (sig != 0) & ~np.isin(sig, specific)
    print(
        "signature coverage",
        int((sig[unknown] > 0).sum()),
        "eligible pre-chemistry",
        int(extra.sum()),
        flush=True,
    )
    fp = np.load(
        i.bind(
            PRIOR + "fps.npy",
            json.loads(checked(DATA / PRIOR / "manifest.json", CORPUS_SHA).read_bytes())["artifacts"][
                "fps.npy"
            ],
        ),
        mmap_mode="r",
    )
    _, too_close = flag(qb, fp, table["idx"].to_numpy()[extra])
    expanded = maps["prior"].copy()
    expanded[keep[extra]] = ~too_close
    check(
        not (expanded & ~active).any() and not (expanded[keep] & (tags >= 0)).any(), "invalid prior admission"
    )
    strict = expanded[rows] & ok
    mismatch = ok & (lookup != row[sim_pos])
    sim_bits = sparse(np.load(ISOMERS / "fp.npy", mmap_mode="r"))
    input_peak, input_close = flag(qb, sim_bits, lookup[mismatch])
    actual_core = signatures(cols, lookup[mismatch])
    strict[mismatch] &= ~(input_close | np.isin(actual_core, specific) | (actual_core == 0))
    check((strict <= expanded[rows]).all() and not (strict & ~ok).any(), "invalid synthetic eligibility")
    possible = (ref >= 0) & np.isin(target, np.r_[sig[unknown], actual_core])
    unresolved = int((unknown & (sig == 0)).sum())
    certified = not unresolved and not (actual_core == 0).any()
    full_best = np.maximum.reduce([m["t_teacher"], p["t_prior"], input_peak])
    clear_observed = (full_best < THRESHOLD) & ~m["s_teacher"] & ~p["s_prior"]
    certified_far = clear_observed & ~possible & certified
    metrics = {
        "new_close": (input_peak >= THRESHOLD) & (p["t_prior"] < THRESHOLD),
        "peak": full_best,
        "far": full_best < THRESHOLD,
        "clear_observed": clear_observed,
        "no_possible_core": clear_observed & ~possible,
        "certified_far": certified_far,
        "certified_context": certified_far & c["strict_identical"],
    }
    report = {
        "measured_context": context_sha,
        "prior": prior_sha,
        "input_sha": synth["graph_rows"],
        "input_drawing_unaligned": int(mismatch.sum()),
        "active_input": int(ok.sum()),
        "missing_graphs": unresolved,
        "input_unknown": int((actual_core == 0).sum()),
        "witnesses": int(validation.sum()),
        "unknown_ruled_out": int(extra.sum()),
        "expanded_prior": int(expanded.sum()),
        "expanded_sim": int(strict.sum()),
        "views": summarize(views, metrics),
    }
    output = ROOT / "topology.npz"
    np.savez_compressed(
        output, prior=expanded, synth=strict, certified_far=certified_far, additional_input_peak=input_peak
    )
    print(
        {k: v for k, v in report.items() if k != "views"},
        report["views"]["gains"],
        usage.process(),
        flush=True,
    )
    receipt.write(
        ROOT / "topology.json",
        report
        | {
            "source": receipt.file_digest(Path(__file__)),
            "arrays": receipt.file_digest(output),
            "usage": scope.report(),
            "process": usage.process(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default=CONTEXT)
    parser.add_argument("--prior", default=PRIOR_SHA)
    args = parser.parse_args()
    main(args.context, args.prior)
