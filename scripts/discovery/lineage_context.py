"""Trace Writer retrieval and extra simulator exposure on the development roster."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery.lineage import (
    CORPUS,
    MEMBERS,
    PACK,
    SCAFFOLDS,
    SCAFFOLDS_SHA,
    base_inputs,
    cached_bits,
    population_views,
    summarize,
)
from scripts.discovery.lineage_core import MANIFEST, ROOT, THRESHOLD, check, same_context
from scripts.discovery.prepare_blind import DATA, RAW, RAW_SHA, REF, REF_PINS, REF_SHA, outside_copies, read
from scripts.discovery.writer_offers import _signed

DONORS = "4d496d35d3f03cdde701e2767979c755e77005cea34ed725c6e3e48b8db6271f"


def trace_teacher(inputs, queries, teacher_keep):
    """Link the six newly identified simulator exposures to physical queries."""
    from casmi.retrieval.reflib_v2 import Reflib, is_query_copy_mask, prepare
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    signed = inputs.roles["inputs"]
    all_t = pl.read_parquet(inputs.bind(MEMBERS, _signed(signed, MEMBERS)), columns=["mol_id", "spectra"])
    held = all_t.filter(pl.Series(~teacher_keep) & (pl.col("spectra").list.len() > 0))
    teacher = held.explode("spectra", empty_as_null=False)
    scans = pl.read_parquet(
        inputs.bind(PACK + "spectra.parquet", _signed(signed, "wpack2_p128_guarded/spectra.parquet")),
        columns=["spec_id"],
    )
    fit = np.load(inputs.bind(PACK + "s_role.npy", inputs.guard["overlays"]["s_role.npy"])) & 1
    ids = teacher["spectra"].to_numpy()
    delta = ~np.isin(ids, scans["spec_id"].to_numpy()[fit != 0])
    rows, owners = ids[delta], teacher["mol_id"].to_numpy()[delta]
    orig = np.load(checked(REF / "spec_orig_row.npy", REF_PINS["spec_orig_row"]))
    global_rows = np.asarray(
        json.loads(checked(RAW / "references.json", REF_SHA).read_bytes())["global_rows"]
    )
    lib_ids = global_rows[np.isin(orig[global_rows], rows)]
    # Original guard already restricted the 29,226 additional scans to exactly
    # six matches globally. Verify no match is outside our exclusion map.
    extra_ids = outside_copies(np.setdiff1d(rows, orig), rows, owners)
    check(len(lib_ids) + len(extra_ids) == 6, "unaccounted simulator match")
    library = SimpleNamespace(
        **{k: read(REF, k) for k in ("precursor_mz", "is_neg", "peak_off", "peak_mz", "peak_in")}
    )
    corpus = DATA / "corpus/spectra_store"
    meta = pl.read_parquet(corpus / "meta.parquet", columns=["precursor_mz", "mode"])
    ext = SimpleNamespace(
        precursor_mz=meta["precursor_mz"].to_numpy(),
        is_neg=(meta["mode"] == "negative").to_numpy(),
        peak_off=read(corpus, "peak_off"),
        peak_mz=read(corpus, "mz"),
        peak_in=read(corpus, "intensity"),
    )
    raw = load_test_bags(checked(RAW / "test.parquet", RAW_SHA))
    check(list(queries) == [q.molecule_id for q in raw], "raw order")
    acquisitions = [bag_to_reflib_scans(q) for q in raw]
    q = prepare([scan for group in acquisitions for scan in group])
    parents = np.repeat(np.arange(len(raw)), [len(g) for g in acquisitions])
    exposed = np.zeros(len(raw), bool)
    for bank, ids in ((library, lib_ids), (ext, extra_ids)):
        if len(ids):
            bank._sims = Reflib._sims.__get__(bank)
            used = np.zeros(len(ids), bool)
            for j in range(len(q.pmz)):
                found = is_query_copy_mask(bank, q, ids, scan_idx=j)
                exposed[parents[j]] |= found.any()
                used |= found
            check(used.all(), "simulator physical mismatch")
    return exposed


def main(donors_sha=DONORS):
    scope = usage.Scope()
    q, views = population_views()
    i, *_ = base_inputs()
    meta = json.loads(checked(ROOT / "donors.json", donors_sha).read_bytes())
    tm = json.loads(checked(ROOT / "measured.json", meta["measured"]).read_bytes())
    check(tm["bundle"] == meta["bundle"] == MANIFEST, "inconsistent release")
    msk = np.load(checked(ROOT / "measured.npz", tm["arrays"]["sha256"]))
    donors = np.load(checked(ROOT / "donors.npz", meta["arrays"]["sha256"]))
    m = pl.read_parquet(
        i.bind(PACK + "molecules.parquet", i.guard["overlays"]["molecules.parquet"]), columns=["mol_id"]
    )
    full = pl.read_parquet(
        i.bind(CORPUS, _signed(i.roles["inputs"], CORPUS)), columns=["mol_id", "key", "smiles"]
    )
    full = full.join(
        pl.read_parquet(checked(DATA / SCAFFOLDS, SCAFFOLDS_SHA)),
        on=["mol_id", "key"],
        maintain_order="left",
        validate="1:1",
    )
    check(np.array_equal(full["mol_id"].to_numpy(), np.arange(len(full))), "wrong chemistry order")
    x = q["mol_id"].to_numpy()
    qb = cached_bits(full[x]["smiles"])
    qsc = full[x]["scaffold"].to_numpy()
    metrics = {"teacher_extra_copy": trace_teacher(i, q["id"], msk["teacher"])}
    original = donors["original_id"], donors["original_sim"]
    for name in ("original", "near", "strict"):
        ids = donors[name + "_id"]
        if name != "original":
            check(msk["donor_" + name][ids[ids >= 0]].all(), "unmasked donor")
            same = same_context(original, (ids, donors[name + "_sim"]))
            metrics[name + "_identical"] = same
            metrics[name + "_owner_identical"] = (original[0] == ids).all(1)
        target = m["mol_id"].to_numpy()[ids.clip(min=0)]
        owner, inverse = np.unique(target, return_inverse=True)
        bits = cached_bits(full[owner]["smiles"])[inverse.reshape(ids.shape)]
        num = np.bitwise_count(bits & qb[:, None]).sum(-1)
        den = np.bitwise_count(bits | qb[:, None]).sum(-1)
        scores = np.where(ids >= 0, num / den, 0)
        best = scores.max(1)
        match = full[owner]["scaffold"].to_numpy()[inverse.reshape(ids.shape)]
        common = ((match == qsc[:, None]) & (ids >= 0) & (match != "")).any(1)
        if name == "strict":
            check(not (common | (best >= THRESHOLD)).any(), "strict context veto violated")
        if name != "original":
            check(not (best >= THRESHOLD).any(), "threshold violated")
        metrics[name + "_empty"] = ~(ids >= 0).any(1)
        metrics[name + "_median"] = best
        metrics[name + "_ge50"] = best >= 0.50
        metrics[name + "_ge65"] = best >= THRESHOLD
        metrics[name + "_murcko"] = common
        metrics[name + "_series"] = common | (best >= THRESHOLD)
    output = ROOT / "context.npz"
    np.savez_compressed(output, **metrics)
    details = summarize(views, metrics)
    for key in ("all", "members", "gains", "unrecovered"):
        print(key, details[key], flush=True)
    receipt.write(
        ROOT / "context.json",
        {
            "donors": donors_sha,
            "arrays": receipt.file_digest(output),
            "views": details,
            "source": receipt.file_digest(Path(__file__)),
            "usage": scope.report(),
            "process": usage.process(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--donors", default=DONORS)
    main(parser.parse_args().donors)
