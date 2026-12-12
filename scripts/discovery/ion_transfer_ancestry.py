"""Judge-only chemistry, owner, family and raw-acquisition exclusions for the signed teacher."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import random_access
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.forward.serve_scorer import _map_domain_name
from casmi.molstore import mol_cache
from casmi.oof_folds import resolve_ik14_to_skel
from casmi.retrieval.reflib_v2 import (
    COPY_ADDUCT_DELTAS_NEG,
    COPY_ADDUCT_DELTAS_POS,
    COPY_ADDUCT_TOL,
    COPY_PREC,
    Scan,
    is_query_copy_mask,
    prepare,
)
from casmi.spectra import AdductVocab
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import arbitrate_sensitivity, prepare_blind
from scripts.posterior import domains
from scripts.posterior.route_audit_inputs import alias_graph, expand
from scripts.v33 import ion_pairs
from scripts.v33.ion_teacher import PAIR_SHA
from scripts.v33.isomer_evidence import OpenPeaks

DATA = Path("data")
LIB = DATA / "library_open_v2"
META_SHA = "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd"
ADDUCT_SHA = "154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6"
PAIR_META = "6310865d6be7985119e646845733890dc006486130706c52ae696e1b6a95b979"


def read_ancestors():
    meta = json.loads(checked(ion_pairs.OUT / "pairs.json", PAIR_META).read_bytes())
    p = pl.read_parquet(checked(ion_pairs.OUT / "pairs.parquet", PAIR_SHA))
    ancestor = pl.concat(
        [
            p.select(
                "fold", "component", "formula", pl.col("owner_" + g).alias("mol_id"), pl.col(s).alias("row")
            )
            for g, s in (("x", "s"), ("y", "t"))
        ]
    ).sort("row")
    inventory = LIB / "structures.parquet"
    library = pl.read_parquet(
        checked(inventory, meta["input_hashes"][str(inventory)]),
        columns=["mol_id", "key", "smiles", "train_ik14s", "formula"],
    )
    train = ancestor.join(
        library, on=["mol_id", "formula"], how="left", validate="1:1", maintain_order="left"
    )
    require(
        len(train) == 33700 and train["row"].n_unique() == len(train) and not train["key"].null_count(),
        "wrong measured ancestry",
    )
    scans = (
        pl.scan_parquet(checked(LIB / "spectra_store/meta.parquet", META_SHA))
        .with_row_index("row")
        .filter(pl.col("row").is_in(train["row"].implode()))
        .select("row", "mol_id", "spec_id", "mode", "precursor_mz", "adduct", "domain")
        .collect()
        .sort("row")
    )
    require(
        scans["row"].equals(train["row"]) and train["mol_id"].equals(scans["mol_id"]), "training row drift"
    )
    return train, scans, library


def query_data(panel):
    """Map raw opaque rows back to corpus IDs in the judge and check the recorded adduct."""
    raw = pl.read_parquet(checked(prepare_blind.RAW / "test.parquet", prepare_blind.RAW_SHA))
    queries = pl.read_parquet(
        checked(DATA / domains.Q, domains.INPUTS[domains.Q]), columns=["mol_id", "formula", "spectra", "key"]
    )
    owners = {int(s.split(":")[1]): i for i, s in enumerate(panel["uid"])}
    ordered = pl.DataFrame({"mol_id": list(owners)}).join(
        queries, on="mol_id", how="left", validate="1:1", maintain_order="left"
    )
    require(
        ordered["key"].equals(panel["key"]) and not ordered["spectra"].null_count(),
        "unregistered development owner",
    )
    source = np.argsort(panel["id"].to_numpy())
    row = np.array([s for scans in ordered["spectra"].gather(source) for s in scans])
    index = np.repeat(source, ordered["spectra"].list.len().to_numpy()[source])
    require(
        len(row) == len(raw) == 2053 and raw["molecule_id"].equals(panel["id"].gather(index)),
        "different projection",
    )
    md = (
        pl.scan_parquet(checked(DATA / domains.S, domains.INPUTS[domains.S]))
        .with_row_index("row")
        .filter(pl.col("row").is_in(row))
        .select(
            "row", "mol_id", "spec_id", "mode", "adduct", "domain", "precursor_mz", "adduct_id", "high_res"
        )
        .collect()
        .sort("row")
    )
    md = md[np.searchsorted(md["row"].to_numpy(), row)]
    require(
        np.array_equal(md["row"].to_numpy(), row)
        and md["mol_id"].equals(ordered["mol_id"].gather(index))
        and md["precursor_mz"].equals(raw["precursor_mz"])
        and md["domain"].equals(raw["instrument_type"]),
        "acquisition projection drift",
    )
    dev, cells = roster(DATA)
    frame, ix = domains._design(DATA, dev, cells)
    family = frame[ix]["family"].to_numpy()
    return ordered, raw, md, index, family


class Physical:
    def __init__(self, raw, *, legacy_zero_domain: bool = False):
        """Map the measured instrument exactly as serving does. Only old replays use all-zero domains."""
        names = checked(LIB / "spectra_store/adducts.txt", ADDUCT_SHA).read_text().splitlines()
        self.adducts = AdductVocab(names)
        self.adduct_id = np.array([self.adducts.index[s] for s in raw["adduct"]])
        self.lib_id = np.zeros(len(raw), np.int64)
        if legacy_zero_domain:
            self.domain_id = np.zeros(len(raw), np.int64)
        else:
            require(
                "instrument_type" in raw.columns and not raw["instrument_type"].null_count(),
                "missing measured instrument",
            )
            self.domain_id = np.array([_map_domain_name(name) for name in raw["instrument_type"]], np.int64)
        self.precursor_mz = raw["precursor_mz"].to_numpy()
        self.ce = np.full((len(raw), 6), np.nan, np.float32)
        for i, values in enumerate(raw["collision_energy_ev"]):
            if values is not None:
                self.ce[i, : len(values)] = values.to_numpy()
        self.offset = np.r_[0, raw["ms2_mzs"].list.len().to_numpy().cumsum()]
        self.mz = raw["ms2_mzs"].explode(empty_as_null=False).to_numpy()
        self.it = raw["ms2_normalized_intensities"].explode(empty_as_null=False).to_numpy().astype(np.float32)

    def peaks(self, i):
        sl = slice(self.offset[i], self.offset[i + 1])
        return self.mz[sl], self.it[sl]


def copies(physical, md, source):
    """Index adduct-shifted mass intervals then apply the production copy predicate."""
    ids = source["row"].to_numpy()
    bank = OpenPeaks(LIB / "spectra_store", source)
    query = prepare(
        [
            Scan(*physical.peaks(i), physical.precursor_mz[i], neg)
            for i, neg in enumerate(md["mode"] == "negative")
        ]
    )
    require(len(query.pmz) == len(md), "query loss in copy detector")
    result = np.zeros((2, len(md)), bool)
    for neg, delta in ((False, COPY_ADDUCT_DELTAS_POS), (True, COPY_ADDUCT_DELTAS_NEG)):
        subset = ids[bank.is_neg[ids] == neg]
        subset = subset[np.argsort(bank.precursor_mz[subset])]
        mass = bank.precursor_mz[subset]
        shifts = np.r_[0.0, delta, -delta]
        tol = np.full(len(shifts), COPY_ADDUCT_TOL)
        tol[0] = COPY_PREC
        for j in np.flatnonzero(query.neg == neg):
            center = query.pmz[j] + shifts
            lo, hi = mass.searchsorted(center - tol - 1e-9), mass.searchsorted(center + tol + 1e-9)
            test = np.unique(np.concatenate([subset[a:b] for a, b in zip(lo, hi, strict=True)]))
            matches = test[is_query_copy_mask(bank, query, test, scan_idx=j)]
            if len(matches):
                result[source["selection"].to_numpy()[np.searchsorted(ids, matches)].astype(int), j] = True
    return result


def graph_ids(names):
    """Read only registered graph and digest rows. Zero means unsupported."""
    found = graph_cache().found(names.unique())
    sid = names.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
    store = DigestStore()
    store.check()
    ids = sid.fill_null(len(store)).to_numpy()
    ok = ids < len(store)

    def read(col):
        random_access(col)
        values = np.zeros(len(names), np.uint64)
        values[ok] = col[ids[ok]]
        return values

    return read(store.identity), read(store.skeleton)


def exposure(ids, sk, formulas, alias, lookup):
    test = (ids != 0) & np.isin(ids, lookup["ident"])
    family = (sk != 0) & np.isin(sk, lookup["skel"])
    keys = np.fromiter((k in lookup["alias"] for k in alias), bool)
    return {
        "alias": keys,
        "identity": test,
        "skeleton": family,
        "formula": np.isin(formulas, lookup["formula"]),
        "unresolved": (ids == 0) | (sk == 0),
    }


def closed_family(family, mask):
    return np.isin(family, family[mask])


def measure(panel, rows, issued, duels, *, legacy_zero_domain: bool = False):
    train, scans, library = read_ancestors()
    query, raw, md, index, family = query_data(panel)
    selection = train["fold"].to_numpy() == 0
    physical = Physical(raw, legacy_zero_domain=legacy_zero_domain)
    copy = copies(physical, md, scans.with_columns(selection=pl.Series(selection)))
    conditions = set(scans.filter(~selection).select("domain", "adduct").iter_rows())
    compatible = np.array([pair in conditions for pair in md.select("domain", "adduct").iter_rows()])
    ok = (
        compatible
        & md["high_res"].to_numpy()
        & (md["adduct_id"].to_numpy() >= 0)
        & (md["adduct"] == raw["adduct"]).to_numpy()
    )
    ok &= (np.isfinite(physical.ce) & (physical.ce > 0)).any(1)
    packed = PackedSpectra.build(physical)
    sizes = np.bincount(index[ok], minlength=len(panel))
    endpoints = rows[duels[:, 1:].ravel()]
    aliases = library.select("key", "train_ik14s").explode("train_ik14s", empty_as_null=False)
    ref = [
        pl.Series(
            np.load(checked(prepare_blind.REF / f"{key}.npy", prepare_blind.REF_PINS[key])), dtype=pl.Binary
        ).cast(pl.String)
        for key in ("mol_ik14", "mol_metric_key")
    ]
    graph = alias_graph(
        (aliases["key"], aliases["train_ik14s"]),
        tuple(ref),
        (issued["mk"], issued["ik14"]),
        (issued["mk"], issued["metric_key"]),
        (panel["truth_key"], panel["truth_ik14"]),
        (panel["truth_key"], panel["key"]),
    )
    names = pl.concat([train["smiles"], panel["smiles"], endpoints["smiles"]])
    digest, sk = graph_ids(names)
    source_id, dev_id, candidate_id = np.split(digest, [len(train), len(train) + len(panel)])
    source_sk, dev_sk, candidate_sk = np.split(sk, [len(train), len(train) + len(panel)])
    official = resolve_ik14_to_skel(
        [col.to_numpy().astype("S14") for col in (train["key"], panel["key"], endpoints["mk"])]
    )
    require((official[0] > 0).all(), "missing teacher skeleton")
    # Use both conventions for the teacher. A registered OOF key resolves its exact family
    # even when the graph digest store does not carry the drawing.
    query_flags = {}
    candidate_flags = {}
    source_counts = {}
    for a, (name, use) in enumerate((("fit", ~selection), ("selection", selection))):
        lookup = {
            "ident": source_id[use],
            "skel": np.union1d(source_sk[use], official[0][use]),
            "formula": np.unique(train["formula"].to_numpy()[use]),
            "alias": expand(graph, train["key"].to_numpy()[use]),
        }
        source_counts[name] = {
            "owners": int(use.sum()),
            "unresolved_digests": int((source_id[use] == 0).sum()),
            "skeleton_conflicts": int(((source_sk[use] != 0) & (source_sk[use] != official[0][use])).sum()),
        }
        flags = exposure(dev_id, dev_sk, query["formula"].to_numpy(), panel["truth_key"], lookup)
        flags["oof_skeleton"] = (official[1] != 0) & np.isin(official[1], lookup["skel"])
        flags["owner"] = np.isin(query["mol_id"].to_numpy(), train["mol_id"].to_numpy()[use])
        flags["key"] = np.isin(panel["truth_key"].to_numpy(), train["key"].to_numpy()[use])
        for key in ("row", "spec_id"):
            direct = np.isin(md[key].to_numpy(), scans[key].to_numpy()[use])
            flags[key] = np.isin(np.arange(len(panel)), index[direct])
        flags["copy"] = np.isin(np.arange(len(panel)), index[copy[a]])
        query_flags[name] = flags
        exposed = exposure(
            candidate_id, candidate_sk, endpoints["formula"].to_numpy(), endpoints["mk"], lookup
        )
        exposed["oof_skeleton"] = (official[2] != 0) & np.isin(official[2], lookup["skel"])
        candidate_flags[name] = {k: v.reshape(-1, 2).any(1) for k, v in exposed.items()}
    cache = mol_cache()
    found = cache.found(endpoints["smiles"].unique())
    mols = (
        endpoints.select("smiles")
        .join(found, on="smiles", how="left", maintain_order="left")["row"]
        .cast(pl.Int64)
        .fill_null(-1)
        .to_numpy()
        .reshape(-1, 2)
    )
    good = (mols >= 0).all(1)
    status = cache.columns()["status"]
    good &= (status[np.maximum(0, mols)] < 2).all(1)
    return dict(
        train=source_counts,
        query=query_flags,
        candidate=candidate_flags,
        graphs=good,
        rows=mols,
        sizes=sizes,
        query_index=index,
        valid=ok,
        packed=packed,
        family=family,
        historical=arbitrate_sensitivity.exclusion(panel["uid"], family),
    )
