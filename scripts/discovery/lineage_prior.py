"""Trace formula-only rows, simulated owners and synthetic context through the V5 guard."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.cache import CACHE, ValueStore
from casmi.chem import morgan_cache
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery.lineage import (
    CORPUS,
    ORIGIN,
    PACK,
    ROLES,
    SCAFFOLDS,
    SCAFFOLDS_SHA,
    base_inputs,
    cached_bits,
    population_views,
    role_metrics,
    summarize,
    touched,
)
from scripts.discovery.lineage_core import ROOT, THRESHOLD, check, nearest
from scripts.discovery.writer_offers import DATA, _signed

CORPUS_SHA = "dddf8bff5977529be228ab8e686c81987e0b06132017e48561f1f0e757a29655"
PRIOR = "denovo/corpus/"
UNRESOLVED, OTHER = -2, -1


class Scaffolds:
    """Index cached chemistry once. 16-bit tags avoid a 2.56M string join."""

    def __init__(self, targets):
        self.store = ValueStore(
            CACHE / "murcko_stereo_free_v1",
            {"parsed_scaffold": pl.String, "parsed_hill": pl.String},
        )
        self.labels = targets.filter(targets != "").unique().sort()
        self.codes = np.arange(len(self.labels), dtype=np.int16)
        self.tags = np.full(len(self.store), UNRESOLVED, np.int16)
        first = 0
        for path in self.store.value_parts():
            check(int(path.stem) == first, "unindexed scaffold part")
            sc = pl.read_ipc(path, columns=["parsed_scaffold"], memory_map=False)["parsed_scaffold"]
            self.tags[first : first + len(sc)] = self.classify(sc)
            first += len(sc)
        check(first == len(self.tags), "uncommitted scaffold rows")

    def classify(self, sc):
        return (
            sc.fill_null("UNRESOLVED")
            .replace_strict(
                pl.concat([self.labels, pl.Series(["UNRESOLVED"])]),
                pl.Series(np.r_[self.codes, np.int16(UNRESOLVED)]),
                default=OTHER,
                return_dtype=pl.Int16,
            )
            .to_numpy()
        )

    def map(self, smiles):
        found = self.store.found(smiles)
        values = smiles.to_frame().join(found, on="smiles", how="left", maintain_order="left", validate="m:1")
        out = np.full(len(smiles), UNRESOLVED, np.int16)
        known = values["row"].is_not_null().to_numpy()
        out[known] = self.tags[values["row"].drop_nulls().to_numpy()]
        return out


def heavy(series):
    """Hill formula without charge or hydrogen. Retain Hf, Hg, etc."""
    return series.str.replace(r"[+-][0-9]*$", "").str.replace(r"H[0-9]*([A-Z]|$)", "${1}")


def bind_roles(i, synth, aug, queries):
    def src(key, parent=ROLES, stamp=None):
        if stamp is None:
            stamp = i.roles
        return np.load(i.bind(parent + key, stamp["outputs"][key]), mmap_mode="r")

    active = ~np.load(i.bind(PACK + "prior_held.npy", i.guard["overlays"]["prior_held.npy"]))
    rows = src("rows.npy", ORIGIN + "synth/", synth)
    ok = src("ok.npy", ORIGIN + "synth/", synth)
    eligible = src("eligible.npy", ORIGIN + "synth/", synth)
    check(
        eligible.sum() == ok.sum() == 638619 and np.array_equal(eligible[rows], ok), "simulation eligibility"
    )
    check(active.sum() == 2563670 and active[rows[ok]].all(), "prior membership")
    iso = touched(src("iso_nb.npy", ORIGIN + "synth-analog/", aug), ok, len(ok))
    check(ok[iso].all(), "ineligible synthetic context")
    names = {"prior": active, "sim": eligible, "iso": np.zeros(len(active), bool)}
    names["iso"][rows[iso]] = True
    norm = src("normalized_prior.npy")
    check(len(norm) == 8378423 and not active[len(norm) :].any(), "added query catalogue rows")
    answers = queries["truth_key"].to_numpy().astype("S14")
    check(np.isin(answers, src("forbidden_keys.npy")).all(), "missing target embargo")
    certified = np.zeros(len(active), bool)
    certified[: len(norm)] = norm != b""
    known = norm[active[: len(norm)]]
    check(not np.isin(known[known != b""], answers).any(), "normalized prior overlap")
    for band in ("heavy", "light"):
        k = band + "-prior-certificate.parquet"
        witness = pl.read_parquet(i.bind(ROLES + k, i.roles["outputs"][k])).filter(pl.col("admitted"))
        pos = witness["prior_row"].to_numpy()
        check(
            active[pos].all() and not np.isin(witness["key"].to_numpy().astype("S14"), answers).any(),
            "certificate alias",
        )
        certified[pos] = True
    return names, rows, certified


def archive(inputs):
    manifest = json.loads(checked(DATA / PRIOR / "manifest.json", CORPUS_SHA).read_bytes())
    data = PRIOR + "corpus.parquet"
    table = inputs.bind(data, _signed(inputs.roles["inputs"], data))
    check(inputs.hashes[data] == manifest["artifacts"]["corpus.parquet"]["sha256"], "wrong formula source")
    fps = np.load(inputs.bind(PRIOR + "fps.npy", manifest["artifacts"]["fps.npy"]), mmap_mode="r")
    check(fps.shape == (manifest["rows"], 32) and fps.dtype == np.uint64, "wrong prior fingerprint shape")
    return table, fps


def run():
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    q, views = population_views()
    i, _, synth, aug, _ = base_inputs()
    roles, rows, certified = bind_roles(i, synth, aug, q)
    table, fps = archive(i)
    corpus = pl.read_parquet(
        i.bind(CORPUS, _signed(i.roles["inputs"], CORPUS)), columns=["mol_id", "key", "smiles"]
    )
    full = corpus.join(
        pl.read_parquet(checked(DATA / SCAFFOLDS, SCAFFOLDS_SHA)),
        on=["mol_id", "key"],
        maintain_order="left",
        validate="1:1",
    )
    check(np.array_equal(full["mol_id"].to_numpy(), np.arange(len(full))), "missing owner")
    owners = full[q["mol_id"].to_numpy()]
    qb = cached_bits(owners["smiles"])
    store = Scaffolds(owners["scaffold"])
    reference = store.classify(owners["scaffold"])
    actual = store.map(owners["smiles"])
    check(((actual == reference) | (actual == UNRESOLVED)).all(), "incompatible Murcko definition")
    print("Murcko cache", len(store.tags), "bound", int((actual != UNRESOLVED).sum()), flush=True)
    norm_keys = q["truth_key"].implode()
    heavy_q = heavy(q["formula"]).implode()
    tags = np.full(len(roles["prior"]), UNRESOLVED, np.int16)
    close = np.zeros(len(tags), bool)
    chances = np.zeros(len(tags), bool)
    best = np.zeros((len(roles), len(q)), np.float32)
    offset = 0
    proof = 0
    # Keep the physical corpus ordinals for fps.npy, and the *filtered*
    # ordinals for every pack, prior and synthetic lookup.
    chunks = (
        pl.scan_parquet(table)
        .with_row_index("idx")
        .filter(~pl.col("excluded"))
        .select("idx", "ik14", "smiles", "formula")
        .collect_batches(chunk_size=196608, engine="streaming")
    )
    for block in chunks:
        eligible = roles["prior"][offset : offset + len(block)]
        pos = offset + np.flatnonzero(eligible)
        offset += len(block)
        if not len(pos):
            continue
        subset = block.filter(pl.Series(eligible))
        check(
            not subset["ik14"].is_in(norm_keys).any() and not any(subset.null_count().row(0)),
            "drawn prior exposure",
        )
        bits = np.ascontiguousarray(fps[subset["idx"].to_numpy()])
        if not proof:
            sample = subset["smiles"].head(4096)
            known = sample.is_in(morgan_cache().found(sample)["smiles"].implode()).to_numpy()
            if known.any():
                proof = int(known.sum())
                check(
                    np.array_equal(cached_bits(sample.filter(known)), bits[: len(sample)][known]),
                    "incompatible FP row order",
                )
        tags[pos] = store.map(subset["smiles"])
        chances[pos] = heavy(subset["formula"]).is_in(heavy_q).to_numpy()
        values, veto = nearest(qb, bits, np.stack([role[pos] for role in roles.values()]))
        close[pos] = veto
        best = np.maximum(best, values)
    check(offset == 8378423 and proof > 0, "incomplete prior")
    missing = tags == UNRESOLVED
    unresolved = chances & ~certified
    strict = roles["prior"] & ~close & ~missing & ~unresolved & (tags == OTHER)
    masks = {"prior": strict, "synth": strict[rows] & roles["sim"][rows]}
    check(not (strict & (close | missing | (tags >= 0) | unresolved)).any(), "prior veto")
    counts = {}
    family = {}
    for name, active in roles.items():
        family[name] = (reference >= 0) & np.isin(reference, tags[active])
        counts[name] = {
            k: int((active & mask).sum())
            for k, mask in {
                "active": active,
                "unknown_scaffold": missing,
                "shared_scaffold": tags >= 0,
                "heavy_possible": chances,
                "identity_unresolved": unresolved,
                "near": close,
                "allowed": strict,
            }.items()
        }
    peaks = dict(zip(roles, best, strict=True))
    output = ROOT / "prior.npz"
    np.savez_compressed(
        output, **masks, **{"t_" + k: v for k, v in peaks.items()}, **{"s_" + k: v for k, v in family.items()}
    )
    report = {
        "inputs": i.hashes,
        "scaffold": SCAFFOLDS_SHA,
        "denovo": CORPUS_SHA,
        "murcko_gen": store.store.generation(),
        "murcko_tags": hashlib.sha256(store.tags.tobytes()).hexdigest(),
        "checks": proof,
        "counts": counts,
        "arrays": receipt.file_digest(output),
        "threshold": THRESHOLD,
        "source": receipt.file_digest(Path(__file__)),
        "usage": scope.report(),
        "process": usage.process(),
        "views": summarize(views, role_metrics(peaks, family)),
    }
    receipt.write(ROOT / "prior.json", report)
    print(counts, report["process"], report["views"]["gains"], flush=True)


if __name__ == "__main__":
    run()
