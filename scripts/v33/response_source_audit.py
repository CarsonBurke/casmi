"""Issue the fixed non-Enveda fit mask and report held support without grading a model."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery.lineage import cached_bits
from scripts.v33 import response_checks as checks
from scripts.v33 import response_checks_run as signed
from scripts.v33 import response_source as source
from scripts.v33 import response_source_repeats as repeats

AUDIT = "5891f7cbd9b1f9b0963bc61aba4b763d5e882d7450ab7d92aefcb7ecac9c4035"


def effective(components):
    counts = np.array(list(Counter(components).values()))
    return dict(
        pairs=int(counts.sum()),
        components=len(counts),
        kish=float(counts.sum() ** 2 / (counts @ counts)) if len(counts) else 0.0,
        largest=int(counts.max(initial=0)),
    )


def masks(pairs, rows):
    """Quarantine before exposure. Raw provenance covers every registered source on the selected owners."""
    prior = pl.read_parquet(checked(signed.DEST / "held.parquet", AUDIT))
    held = pairs["fold"].to_numpy() == 0
    require(source.row_sha(prior) == source.HELD_SHA == source.row_sha(pairs.filter(held)), "prior order")
    for key in ("graph_overlap", "skeleton_missing", "identity_missing", "exact_spectrum", "partner_copy"):
        require(not prior[key].any(), f"uncertified {key}")
    all_sources = (
        pl.scan_parquet(signed.LIBRARY / "spectra_store/meta.parquet")
        .filter(pl.col("mol_id").is_in(rows["mol_id"].implode()))
        .select("mol_id", "lib", "domain")
        .unique()
        .collect()
    )
    require(all_sources["mol_id"].n_unique() == len(rows), "incomplete provenance")
    env_ids = all_sources["mol_id"].filter(source.source_flags(all_sources)).unique()
    env = rows["mol_id"].is_in(env_ids.implode()).to_numpy().reshape(-1, 2).any(1)
    # Interrogate only the original fit against the flagged held queries. All other
    # held queries have already been checked against its full superset.
    candidate = held.copy()
    candidate[held] = prior["acquisition_copy"].to_numpy()
    copy = np.zeros(len(pairs), bool)
    if candidate.any():
        # The reversed guard identifies training-side components to drop for
        # both fits, without changing the original diagnosis population.
        small = ~held | candidate
        flags = signed.physical(rows.filter(np.repeat(small, 2)), ~held[small])
        copy[~held] = flags["acquisition_copy"] | flags["exact_spectrum"]
        require(copy.any(), "unresolved acquisition crossing")
    embargo = np.column_stack((env, copy))
    roles = source.assign(pairs, embargo)
    summary = dict(
        public=int((~held & ~source.source_flags(pairs)).sum()),
        owner_exclusive=int((~held & ~env).sum()),
        copied_fit=int(copy.sum()),
        observed=Counter(pairs["lib"].filter(roles.fit)),
        ignored=int(roles.ignored.sum()),
    )
    return embargo, roles, summary


def conditions(rows, sp):
    roster = repeats.conditions(rows, sp)
    require(len(roster) == len(rows), "unmeasurable condition")
    require(checks.verify_acquisition(rows, sp).all(), "unequal recorded conditions")
    return roster.with_columns(side=pl.Series(np.arange(len(rows)) % 2))


def overlaps(pairs, rows, roles):
    used = roles.fit | roles.diagnose
    people = rows.filter(np.repeat(used, 2))
    grade = roles.diagnose[used]
    scores = checks.transfer(cached_bits(people["smiles"]), grade, pairs["similarity"].to_numpy()[used])
    fit = rows.filter(np.repeat(roles.fit, 2))
    held = rows.filter(np.repeat(roles.diagnose, 2) & (rows["side"].to_numpy() == 0))
    masks = {}
    for name, keys in (
        ("ion", ["charge", "adduct"]),
        ("energy", ["energy"]),
        ("condition", ["charge", "adduct", "energy"]),
        ("domain", ["domain"]),
    ):
        masks[name] = np.isin(held["pair"], held.join(fit.select(keys).unique(), on=keys, how="semi")["pair"])
    # Give the common judge order only aggregate-source overlap, never the counterpart's identity.
    return (
        pairs.filter(roles.diagnose)
        .select("s", "t", "row_x", "row_y", "component", "similarity")
        .with_columns(
            pl.Series("tx", scores[:, 0]),
            pl.Series("ty", scores[:, 1]),
            pl.Series("t_pair", scores[:, 2]),
            *(pl.Series(k, v) for k, v in masks.items()),
        )
    )


def run():
    pairs, rows, lengths = signed.load()
    sp = PackedSpectra.load(signed.SPECTRA)
    embargo, roles, summary = masks(pairs, rows)
    print("roles", summary, process(), flush=True)
    roster = conditions(rows, sp)
    hold = overlaps(pairs, roster, roles)
    similarity = hold.select("tx", "ty", "t_pair").to_numpy()
    near = pairs["similarity"].to_numpy() >= 0.5
    for label, mask in (
        ("fit", roles.fit),
        ("target", roles.target),
        ("control", roles.diagnose & ~roles.target),
    ):
        for k, select in (("", mask), ("_near", mask & near)):
            ix = select[roles.diagnose]
            row = effective(pairs["component"].filter(select))
            row["peaks"] = int(lengths[np.repeat(select, 2)].sum())
            if label != "fit":
                row["chemistry"] = checks.rates(similarity, ix)
                row["condition"] = {
                    key: int(hold[key].filter(ix).sum()) for key in ("ion", "energy", "condition", "domain")
                }
            summary[label + k] = row
    print("inventory", summary["fit"], summary["target_near"], process(), flush=True)
    original = roster.filter(np.repeat(roles.target, 2))
    available = (
        pl.scan_parquet(signed.EPOCH / "scan_meta.parquet")
        .filter(
            pl.col("mol_id").is_in(original["mol_id"].implode()) & ~pl.col("lib").str.contains("multiplex")
        )
        .collect()
    )
    raw = (
        pl.scan_parquet(signed.LIBRARY / "spectra_store/meta.parquet", row_index_name="scan_id")
        .filter(pl.col("scan_id").is_in(available["scan_id"].implode()))
        .select("scan_id", "mol_id", "lib", "domain", "adduct", "precursor_mz", "high_res")
        .collect()
    )
    available = signed.aligned(available, raw, "scan_id")
    require(available["high_res"].all() and len(available) == len(raw), "unknown alternative")
    ids = available["scan_id"].to_numpy()
    require(np.array_equal(available["precursor_mz"], sp.precursor_mz[ids]), "changed alternate precursor")
    both, single = repeats.choose(original, repeats.conditions(available, sp))
    proposed = repeats.observations(both, single, pairs)
    require(
        proposed["pair"].is_in(pl.Series(np.flatnonzero(roles.target)).cast(pl.UInt32).implode()).all(),
        "non-target replay",
    )
    bank = repeats.bank(signed.LIBRARY / "spectra_store", sp)
    replay = repeats.grade(proposed, bank)
    summary["replay"] = repeats.summary(replay)
    summary["replay_near"] = repeats.summary(replay.filter(pl.col("similarity") >= 0.5))
    summary.update(
        embargo_sha256=hashlib.sha256(embargo.tobytes()).hexdigest(),
        pairs=source.PAIR_SHA,
        projection=signed.PROJECTION,
        audit=AUDIT,
        fit_order=source.row_sha(pairs.filter(roles.fit)),
        held_order=source.HELD_SHA,
    )
    source.OUT.mkdir(exist_ok=False)
    np.save(source.OUT / "embargo.npy", embargo, allow_pickle=False)
    hold.write_parquet(source.OUT / "diagnosis.parquet")
    replay.write_parquet(source.OUT / "replicates.parquet")
    return summary


def main():
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    require(not source.OUT.exists(), "source audit already issued")
    with Scope() as scope:
        report = run()
    report.update(usage=process(), scope=scope.report())
    (source.OUT / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
