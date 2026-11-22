"""Read and fit Occam explanation features on the signed .510 fixed roster."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import random_access
from casmi.chem import hill, parse_formula
from casmi.e2s.occam import (
    N_COSTS,
    attenuation_table,
    explanation_states,
    fit_costs,
    heavy_keys,
    support_features,
    unit_cost_counts,
)
from casmi.forward.spectrum_subset import SpectrumSubset
from casmi.inverse.annotate import formula_counts
from casmi.molstore import mol_cache
from casmi.receipt import file_digest, write
from scripts.c2rank.explain import peak_tokens

DATA = Path("data")
LISTS = DATA / "eval_lists/v1"
PLACEMENT = DATA / "tmp/toys_20261119/astra/challenge_c2_510/placement"
RELEASE = PLACEMENT.parents[1] / "challenge_f0_placement/policy/release_order.parquet"
REGISTRY = DATA / "tmp/hardneg_20261120/c2/draw_split"
TRAIN = REGISTRY / "c2rank/allowed_bags.parquet"
PANEL = DATA / "splits/panel_enveda_ext_frozen.parquet"
PANEL_SHA = "36e61d184bb2d7cc8ae1785b61437c55f6b028a1ea03f5647a85c869f854441a"
SPECTRA = DATA / "corpus/spectra_store"
KEYS = ["qid", "ik14"]
EXPLANATION = ["occam_support", "occam_prior", "occam_exact"]


@lru_cache(maxsize=16384)
def neutral_formula(formula):
    if formula is None:
        return None
    try:
        return hill(parse_formula(formula))
    except ValueError:
        return None


def embargo():
    if file_digest(PANEL)["sha256"] != PANEL_SHA:
        raise ValueError("External panel differs from the frozen embargo")
    panel = pl.read_parquet(PANEL, columns=["key", "formula"])
    keys = set(panel["key"])
    formulas = {neutral_formula(value) for value in panel["formula"]}
    if len(keys) != 110 or len(formulas) != 109 or None in formulas:
        raise ValueError("External key or formula universe has changed")
    return keys, formulas


def admitted(frame, key, formula, blocked):
    keys, formulas = blocked
    norm = pl.col(formula).map_elements(neutral_formula, return_dtype=pl.String)
    return frame.filter(pl.col(key).is_not_null(), ~pl.col(key).is_in(sorted(keys)),
                        norm.is_not_null(), ~norm.is_in(sorted(formulas)))


def verify_file(path, digest):
    if file_digest(path)["sha256"] != digest:
        raise ValueError(f"Frozen input drift: {path}")


def training(blocked):
    src = TRAIN.parent
    binding = json.loads((src / "split.json").read_text())
    frame = pl.read_parquet(TRAIN).filter(pl.col("role") == "fit", pl.col("external_split") == "TRAIN")
    # The authored registry owns acquisition mirror and development exclusions.
    # Check its actual output digest when loading rather than regenerating it.
    verify_file(TRAIN, binding["outputs"]["allowed_bags"]["sha256"])
    return (admitted(frame, "truth_key", "formula", blocked)
            .select("bag_id", "mol_id", "spectra", "formula", smiles=pl.col("truth_smiles"))
            .sort("bag_id").with_row_index("owner"))


def candidates(blocked):
    binding = json.loads((PLACEMENT / "binding.json").read_text())
    verify_file(PLACEMENT / "slot_inputs.parquet", binding["slot_inputs_sha256"])
    verify_file(RELEASE, binding["release_sha256"])
    for name, info in json.loads((LISTS / "build.json").read_text())["outputs"].items():
        if name in {"queries.parquet", "structures.parquet", "rows.parquet"}:
            verify_file(LISTS / name, info["sha256"])
    queries = pl.read_parquet(LISTS / "queries.parquet")
    queries = admitted(queries, "key", "formula", blocked)
    slots = (pl.scan_parquet(PLACEMENT / "slot_inputs.parquet")
             .filter(pl.col("eligible") & pl.col("compatible"))
             .select("qid", "metric_key", "old_rank", "drawing_id"))
    representatives = (pl.scan_parquet(RELEASE).filter(pl.col("source") == "listed")
                       .select("qid", "metric_key", "old_rank", "ik14"))
    listed = (pl.scan_parquet(LISTS / "rows.parquet").filter(pl.col("source") == "listed")
              .select(*KEYS, "drawing_id", "metric_key", "prow", "formula", "is_true", "weight2_score", "q_cond"))
    allowed = (slots.join(representatives, on=["qid", "old_rank", "metric_key"], validate="1:1")
               .join(listed, on=[*KEYS, "drawing_id", "metric_key"], validate="1:1")
               .join(queries.lazy().select("qid", "spectra", "mol_id"), on="qid", validate="m:1")
               .collect())
    drawings = (pl.scan_parquet(LISTS / "structures.parquet")
                .select("drawing_id", "smiles", graph_key="metric_key").collect())
    allowed = (admitted(allowed, "metric_key", "formula", blocked)
               .join(drawings, on="drawing_id", validate="m:1"))
    # Exact physical drawings whose resolved identity differs are left in the
    # incumbent arrangement. No replacement graph or formula is inferred.
    allowed = allowed.filter(pl.col("graph_key") == pl.col("metric_key")).drop("graph_key")
    return queries, allowed.sort("qid", "old_rank").rename({"qid": "owner"})


def groups(frame):
    ids = frame["owner"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    return [frame.slice(int(lo), int(hi - lo)) for lo, hi in zip(starts[:-1], starts[1:], strict=True)]


class Reader:
    def __init__(self, frame):
        basis = np.unique(frame.select(pl.col("spectra").explode(empty_as_null=False)).to_series().to_numpy())
        expected = hashlib.sha256((SPECTRA / "adducts.txt").read_bytes()).hexdigest()
        self.spectra = SpectrumSubset(SPECTRA, basis, expected_vocabulary_sha256=expected)
        self.basis = basis
        self.cache = mol_cache()
        exact = frame["smiles"].unique()
        lookup = self.cache.found(exact)
        self.measure = {"requested_drawings": len(exact), "cached_drawings": lookup.height,
                        "cache": str(self.cache.root), "generation": self.cache.generation(),
                        "source_stamps": self.spectra.source_stamps}
        self.rows = dict(lookup.iter_rows())
        mapped = self.cache.columns()
        names = ("formula_off", "formulas", "frag_off", "frag_formula", "frag_cuts", "status")
        self.fragments = [mapped[name] for name in ("formulas", "frag_formula", "frag_cuts")]
        for column in self.fragments:
            random_access(column)
        self.cols = {name: np.asarray(mapped[name]) for name in names}
        names = frame["formula"].unique().sort().to_list()
        self.formulas = dict(zip(names, formula_counts(names).astype(np.int64), strict=True))

    def release_fragment_pages(self):
        # Drop the process's mappings at a block boundary. The shared OS
        # cache retains file pages for repeated structures and other readers.
        for column in self.fragments:
            column._mmap.madvise(mmap.MADV_DONTNEED)

    def tokens(self, scans, formula, owner):
        sp = self.spectra
        ids = np.searchsorted(self.basis, scans)
        if not np.all(sp.meta["mol_id"].to_numpy()[ids] == owner):
            raise ValueError("Acquisition positions do not belong to the declared molecule")
        keep = sp.adduct_id[ids] >= 0
        keep &= np.abs(sp.adducts.charge[np.maximum(sp.adduct_id[ids], 0)]) == 1
        if not np.all(keep):
            return None
        tok, weights = peak_tokens(sp, ids.tolist(), formula)
        total = weights.sum()
        if not len(tok) or not np.isfinite(total) or total <= 0:
            return None
        return tok, heavy_keys(tok), weights / total

    def states(self, smiles, formula, tok, keys):
        row = self.rows.get(smiles)
        col = self.cols
        if row is None or col["status"][row] != 0:
            return None
        fs = slice(col["formula_off"][row], col["formula_off"][row + 1])
        fr = slice(col["frag_off"][row], col["frag_off"][row + 1])
        return explanation_states(col["formulas"][fs], col["frag_formula"][fr], col["frag_cuts"][fr],
                                  formula, tok, keys)

    def truth_counts(self, group):
        scans, name, owner, smile = group.select("spectra", "formula", "mol_id", "smiles").row(0)
        if smile not in self.rows:
            return None
        formula = self.formulas[name]
        token = self.tokens(scans, formula, owner)
        if token is None:
            return None
        tok, keys, weights = token
        states = self.states(smile, formula, tok, keys)
        return unit_cost_counts(states, weights) if states is not None else None

    def features(self, group, retention):
        _, owner, scans = group.select("owner", "mol_id", "spectra").row(0)
        tokens, expanded = {}, {}
        result = np.full((group.height, len(EXPLANATION)), np.nan, np.float32)
        for i, (name, smiles) in enumerate(group.select("formula", "smiles").iter_rows()):
            if smiles not in self.rows:
                continue
            formula = self.formulas[name]
            if name not in tokens:
                tokens[name] = self.tokens(scans, formula, owner)
            token = tokens[name]
            if token is None:
                continue
            key = (name, smiles)
            if key not in expanded:
                tok, keys, weights = token
                states = self.states(smiles, formula, tok, keys)
                expanded[key] = None if states is None else support_features(states, weights, retention)
            if expanded[key] is not None:
                result[i] = expanded[key]
        return result


def costs(out, blocked, workers):
    frame = training(blocked)
    reader = Reader(frame)
    counts = np.zeros(N_COSTS)
    used = 0
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(reader.truth_counts, groups(frame)):
            if result is not None and result.sum() > 0:
                counts += result
                used += 1
    cut, shift = fit_costs(counts)
    report = {"truth_bags": frame.height, "used_truth_bags": used, "weighted_states": counts.tolist(),
              "extra_cut_cost": cut, "hydrogen_cost": shift, "reader": reader.measure,
              "train_sha256": file_digest(TRAIN)["sha256"], "external_panel_sha256": PANEL_SHA}
    write(out / "costs.json", report)
    return report


def read_features(out, blocked, workers, stride):
    cost_path = out / "costs.json"
    fitted = json.loads(cost_path.read_text())
    if (fitted["external_panel_sha256"] != PANEL_SHA
            or fitted["train_sha256"] != file_digest(TRAIN)["sha256"]):
        raise ValueError("Occam costs were fitted with different TRAIN or embargo inputs")
    _, frame = candidates(blocked)
    if stride > 1:
        cohort = frame["owner"].unique().sort().gather_every(stride)
        frame = frame.filter(pl.col("owner").is_in(cohort.implode()))
    reader = Reader(frame)
    retention = attenuation_table(fitted["extra_cut_cost"], fitted["hydrogen_cost"])
    tasks = groups(frame)
    features = np.empty((len(frame), len(EXPLANATION)), np.float32)
    at = 0
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(tasks), 32):
            for result in pool.map(lambda group: reader.features(group, retention), tasks[start:start + 32]):
                features[at:at + len(result)] = result
                at += len(result)
            reader.release_fragment_pages()
    assert at == len(frame)
    output = frame.select(pl.col("owner").alias("qid"), "ik14", "drawing_id", "metric_key", "prow", "is_true",
                          "formula", "old_rank", "weight2_score", "q_cond").with_columns(
        pl.Series(name, features[:, j]).fill_nan(None) for j, name in enumerate(EXPLANATION))
    if stride == 1:
        output.write_parquet(out / "features.parquet")
    return {"rows": len(frame), "queries": len(tasks), "views": int(frame["spectra"].list.len().sum()),
            "scored": output["occam_prior"].count(), "costs": file_digest(cost_path), "reader": reader.measure}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("costs", "features"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("stride must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    wall = time.monotonic()
    with usage.Scope() as scope:
        blocked = embargo()
        if args.phase == "costs":
            report = costs(args.out, blocked, args.workers)
        else:
            report = read_features(args.out, blocked, args.workers, args.stride)
    report.update(scope=scope.report(), process=usage.process(), wall_s=time.monotonic() - wall)
    filename = f"{args.phase}-stride{args.stride}-usage.json"
    write(args.out / filename, report)
    print(json.dumps({key: val for key, val in report.items() if key != "reader"}, indent=2))


if __name__ == "__main__":
    main()
