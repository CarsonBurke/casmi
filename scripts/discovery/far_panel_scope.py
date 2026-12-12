"""Additional training-custody projection for a larger fresh measured-only model.

No archived prior, simulation, graph task, candidate list or fitted checkpoint is
admissible. The compact role is already physically projected in frozen/fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery.far_panel import DATA, ROOT
from scripts.discovery.far_panel_release import BUNDLE, copy_indices, inputs, observed
from scripts.discovery.lineage import (
    CORPUS,
    MEMBERS,
    PACK,
    SCAFFOLDS,
    SCAFFOLDS_SHA,
    base_inputs,
    cached_bits,
    summarize,
)
from scripts.discovery.lineage_core import THRESHOLD, check, nearest
from scripts.discovery.lineage_release import TOPOLOGY, resolve
from scripts.discovery.prepare_blind import read
from scripts.discovery.writer_offers import _signed

RELEASE = "4e00c0188d91427bd5c8c9a6aec0ba263775b7648ad11819836d7d1bce0423cd"
META = "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd"


def provenance(panel, test):
    own = panel.select("owner_id", "scan_ids").explode("scan_ids", empty_as_null=False)
    meta = pl.read_parquet(
        checked(DATA / "library_open_v2/spectra_store/meta.parquet", META),
        columns=["mol_id", "precursor_mz", "adduct", "spec_id", "lib"],
    )
    chosen = meta[own["scan_ids"].to_numpy()]
    check(
        chosen["mol_id"].equals(own["owner_id"])
        and chosen["adduct"].equals(test["adduct"])
        and np.allclose(
            chosen["precursor_mz"].to_numpy(), test["precursor_mz"].to_numpy(), rtol=0, atol=1e-5
        ),
        "physical footprint",
    )
    return chosen


def protect_copies(inputs, panel, test, teacher):
    """Check every recording admitted before the new panel, including extra corpus rows."""
    chosen = provenance(panel, test)
    name = "corpus/spectra_store/meta.parquet"
    meta = pl.read_parquet(
        inputs.bind(name, _signed(inputs.roles["inputs"], name)),
        columns=["mol_id", "mode", "precursor_mz", "lib", "spec_id"],
    )
    scans = teacher.explode("spectra", empty_as_null=False)
    ids = scans["spectra"].to_numpy()
    check(np.array_equal(meta["mol_id"].to_numpy()[ids], scans["mol_id"].to_numpy()), "foreign simulator row")
    # Source IDs may be reindexed across releases. Same source and ID are a
    # conservative exclusion even if an acquisition no longer matches.
    linked = (
        meta.select("lib", "spec_id")
        .with_row_index("row")
        .join(chosen.select("lib", "spec_id"), on=["lib", "spec_id"], how="semi")["row"]
        .to_numpy()
    )
    active = np.intersect1d(ids, linked)
    corpus = DATA / "corpus/spectra_store"
    bank = SimpleNamespace(
        precursor_mz=meta["precursor_mz"].to_numpy(),
        is_neg=(meta["mode"] == "negative").to_numpy(),
        peak_off=read(corpus, "peak_off"),
        peak_mz=read(corpus, "mz"),
        peak_in=read(corpus, "intensity"),
    )
    copy = copy_indices(observed(test), bank, ids)
    denied = np.unique(meta["mol_id"].to_numpy()[np.union1d(active, copy)])
    return denied, {
        "teacher_scans": len(ids),
        "same_source_id": len(active),
        "copy_predicate": len(copy),
        "denied_owners": len(denied),
    }


def main(release):
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    stamp = json.loads(checked(BUNDLE / "release.json", release).read_bytes())
    _, panel, _ = inputs(stamp["population"])
    test = pl.read_parquet(
        checked(BUNDLE / "query/test.parquet", stamp["outputs"]["query/test.parquet"]["sha256"])
    )
    old, _ = resolve()
    i, *_ = base_inputs()

    def bind(path):
        return i.bind(path, _signed(i.roles["inputs"], path))

    full = pl.read_parquet(bind(CORPUS), columns=["mol_id", "key", "metric_key", "smiles"]).join(
        pl.read_parquet(checked(DATA / SCAFFOLDS, SCAFFOLDS_SHA)),
        on=["mol_id", "key"],
        maintain_order="left",
        validate="1:1",
    )
    check(np.array_equal(full["mol_id"].to_numpy(), np.arange(len(full))), "corpus index")
    measured = pl.read_parquet(
        i.bind(PACK + "molecules.parquet", i.guard["overlays"]["molecules.parquet"]), columns=["mol_id"]
    )
    all_t = pl.read_parquet(bind(MEMBERS), columns=["mol_id", "spectra"])
    teacher = all_t.filter(pl.Series(old.teacher))
    denied, copy = protect_copies(i, panel, test, teacher)
    print("copy", copy, flush=True)
    ids = teacher["mol_id"].to_numpy()
    owners = full[ids]
    match = panel["closure"].explode(empty_as_null=False).implode()
    identity = (owners["key"].is_in(match) | owners["metric_key"].is_in(match)).to_numpy()
    shared = ((owners["scaffold"] != "") & owners["scaffold"].is_in(panel["scaffold"].implode())).to_numpy()
    loc = graph_cache().found(owners["smiles"])
    digests = DigestStore()
    digests.check()
    known = loc.filter(pl.col("row") < len(digests))
    aligned = owners.select("smiles").join(
        known, on="smiles", how="left", maintain_order="left", validate="m:1"
    )
    skeleton = np.zeros(len(owners), np.uint64)
    skeleton[aligned["row"].is_not_null().to_numpy()] = digests.skeleton[
        aligned["row"].drop_nulls().to_numpy()
    ]
    family = np.isin(skeleton, panel["skeleton"].to_numpy())
    blocked = np.isin(ids, denied)
    bits = cached_bits(owners["smiles"])
    qb = cached_bits(panel["smiles"])
    possible = ~identity
    maxima, close = nearest(qb, bits, np.array([possible]))
    reject = identity | shared | family | close | blocked | (skeleton == 0)
    aliases = owners["metric_key"].filter(pl.Series(reject))
    reject = reject | owners["metric_key"].is_in(aliases.implode()).to_numpy()
    allow = ~reject
    final_max, _ = nearest(qb, bits[allow], np.ones((1, int(allow.sum())), bool))
    check(
        final_max.max() < THRESHOLD and not (identity | shared | family | blocked)[allow].any(),
        "retained prohibited teacher",
    )
    teacher_ok = np.zeros(len(all_t), bool)
    teacher_ok[old.teacher] = allow
    writer_ok = old.measured & np.isin(measured["mol_id"].to_numpy(), ids[allow])
    donor_ok = old.donor & writer_ok
    spectra = pl.read_parquet(
        i.bind(PACK + "spectra.parquet", _signed(i.roles["inputs"], "wpack2_p128_guarded/spectra.parquet")),
        columns=["mol", "spec_id"],
    )
    fit = (np.load(i.bind(PACK + "s_role.npy", i.guard["overlays"]["s_role.npy"])) & 1) != 0
    valid = fit & writer_ok[spectra["mol"].to_numpy()]
    teacher_rows = teacher.filter(pl.Series(allow))["spectra"].explode(empty_as_null=False).to_numpy()
    check(
        np.isin(spectra["spec_id"].to_numpy()[valid], teacher_rows).all(),
        "measured scan outside teacher projection",
    )
    qsc = panel["scaffold"]
    observed_shared = (
        (qsc != "") & qsc.is_in(owners["scaffold"].filter(pl.Series(possible)).implode())
    ).to_numpy()
    outcomes = {
        "max_nonidentity_median": maxima[0],
        "nonidentity_ge65": maxima[0] >= THRESHOLD,
        "nonidentity_murcko": observed_shared,
        "old_measured_positive": panel["writer_positive"].to_numpy(),
        "old_teacher_positive": panel["teacher_positive"].to_numpy(),
        "new_donor_upper_median": final_max[0],
    }
    masked = (panel["regime"] == "C3").to_numpy()
    natural = panel["naturally_absent"].to_numpy()
    metrics = summarize(
        {
            "all": np.ones(len(panel), bool),
            "natural": natural,
            "masked_member": masked & ~natural,
            "controls": ~masked,
        },
        outcomes,
    )
    target = ROOT / "large.npz"
    check(not target.exists(), "occupied larger projection")
    np.savez_compressed(target, measured=writer_ok, teacher=teacher_ok, donor=donor_ok, scan=valid)
    sizes = {
        "measured": int(writer_ok.sum()),
        "teacher": int(teacher_ok.sum()),
        "donors": int(donor_ok.sum()),
        "measured_scans": int(valid.sum()),
        "teacher_scans": len(teacher_rows),
    }
    drops = {
        "identity": int(identity.sum()),
        "scaffold": int(shared.sum()),
        "family": int(family.sum()),
        "similarity": int(close.sum()),
        "missing_skeleton": int((skeleton == 0).sum()),
    }
    record = {
        "release": release,
        "topology": TOPOLOGY,
        "bindings": i.hashes,
        "meta": META,
        "scaffolds": SCAFFOLDS_SHA,
        "arrays": receipt.file_digest(target),
        "inputs": copy,
        "sizes": sizes,
        "rejected": drops,
        "metrics": metrics,
        "source": receipt.file_digest(Path(__file__)),
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(ROOT / "large.json", record)
    print(sizes, drops, metrics["natural"], record["process"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--release", default=RELEASE)
    main(cli.parse_args().release)
