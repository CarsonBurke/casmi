"""Read exact blocker chemistry, acquisition geometry, and catalogue witnesses."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.chem import formula_mass, morgan_cache, pack_morgan, parse_adduct, parse_formula
from casmi.forward.refit import signed

EVAL = Path("tmp/iso_unified_20261124/eval")
DRAW = ["qid", "ik14"]
ID = [*DRAW, "key"]
POP = ["in_pubchem", "pc_synonyms", "pc_literature", "pc_sids"]
W1_DRAWINGS = Path("eval_v2g/shortlist_v3_frag_nosid_f.parquet")
W1_PRIOR = Path("tmp/omnifull_20261120/readout/cands_base.parquet")
H1_PRIOR = Path("tmp/lead/h1e2e/run/stage2/3308800-0.parquet")
NP_ORDINALS = Path("tmp/verifier_20261122/np500/rows.parquet")


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _project(path: Path, positions: np.ndarray, fields: list[str]) -> pl.DataFrame:
    """Read selected columns from occupied row groups and gather exact ordinals."""
    source = pq.ParquetFile(path, memory_map=True)
    offsets = np.cumsum([0] + [source.metadata.row_group(j).num_rows for j in range(source.num_row_groups)])
    if len(positions) == 0:
        schema = pa.schema([source.schema_arrow.field(name) for name in fields])
        return pl.from_arrow(pa.Table.from_batches([], schema=schema)).with_columns(
            pl.lit(None, pl.Int64).alias("_physical"))
    if positions[0] < 0 or positions[-1] >= offsets[-1] or np.any(np.diff(positions) <= 0):
        raise ValueError(f"{path} does not contain sorted unique physical ordinals")
    boundary = np.searchsorted(positions, offsets)
    parts = []
    for group, (lo, hi) in enumerate(zip(boundary[:-1], boundary[1:], strict=True)):
        if hi == lo:
            continue
        values = source.read_row_group(group, columns=fields, use_threads=False)
        requested = positions[lo:hi]
        parts.append(pl.from_arrow(values.take(requested - offsets[group])).with_columns(
            pl.Series("_physical", requested)))
    return pl.concat(parts)


def _ion(raw_adduct: str | None, raw_mode: str | None) -> tuple[int | None, bool, bool, object]:
    parsed = parse_adduct(raw_adduct) if raw_adduct else None
    mode = raw_mode.lower() if raw_mode else ""
    reported = {"positive": 1, "negative": -1, "pos": 1, "neg": -1, "+": 1, "-": -1}.get(mode)
    polarity = reported if reported else (np.sign(parsed.charge).item() if parsed is not None else None)
    carrier = dict(parsed.delta) if parsed is not None else {}
    return polarity, carrier.get("Na", 0) > 0, carrier.get("Cl", 0) > 0, parsed


def _formula_mass(formula: str | None) -> float | None:
    if not formula:
        return None
    try:
        return float(formula_mass(parse_formula(formula)))
    except (KeyError, ValueError):
        return None


def acquisitions(panel) -> tuple[pl.DataFrame, dict, list[Path]]:
    """Measure actual issued scans; zero numeric CE differs from absent CE."""
    queries = panel.queries.select("qid", "spectra", "truth_formula", "mass")
    rows = np.unique([int(row) for scans in queries["spectra"] for row in scans if row is not None]).astype(np.int64)
    meta, ce_path = (panel.spectra / name for name in ("meta.parquet", "ce.npy"))
    peaks = _project(meta, rows, ["adduct", "mode", "precursor_mz", "n_peaks"])
    ce = np.load(ce_path, mmap_mode="r", allow_pickle=False)
    if ce.ndim != 2 or (len(rows) and (rows[0] < 0 or rows[-1] >= len(ce))):
        raise ValueError(f"{panel.name} has a scan outside its signed CE array")
    measured = {i: (ad, mode, mz, n, _ion(ad, mode)) for i, ad, mode, mz, n in
                peaks.select("_physical", "adduct", "mode", "precursor_mz", "n_peaks").iter_rows()}
    used, scans_audit = [], Counter()
    for qid, scans, truth_formula, raw_mass in queries.iter_rows():
        ordinals = sorted({int(i) for i in scans if i is not None})
        ce_observed = ce[ordinals] if ordinals else ce[:0]
        known = np.isfinite(ce_observed)
        n_ce = int(known.any(axis=1).sum())
        zero = bool(n_ce and not np.any(ce_observed[known] != 0))
        ion_counts: Counter[str] = Counter()
        masses, sizes = [], []
        raw_adducts = set()
        for scan in ordinals:
            raw_adduct, _, mz, n, (polarity, na, cl, parsed) = measured[scan]
            if raw_adduct:
                raw_adducts.add(raw_adduct)
            ion_counts["sodium"] += na
            ion_counts["chloride"] += cl
            ion_counts["negative"] += polarity == -1
            ion_counts["positive"] += polarity == 1
            ion_counts["unknown"] += polarity is None
            if parsed is not None and polarity != np.sign(parsed.charge):
                scans_audit["polarity_disagreements"] += 1
            if parsed is not None and mz is not None and np.isfinite(mz) and mz > 0:
                neutral = parsed.neutral_mass(float(mz))
                if neutral > 0:
                    masses.append(neutral)
            if n is not None:
                sizes.append(n)
        adduct_class = "unknown"
        if len(raw_adducts) > 1:
            adduct_class = "mixed"
        elif ion_counts["sodium"]:
            adduct_class = "sodium"
        elif ion_counts["chloride"]:
            adduct_class = "chloride"
        elif ion_counts["negative"]:
            adduct_class = "other_negative"
        elif ion_counts["positive"]:
            adduct_class = "other_positive"
        mass = float(raw_mass) if raw_mass is not None and np.isfinite(raw_mass) else _formula_mass(truth_formula)
        used.append({
            "qid": qid, "neutral_mass": mass, "heavy": mass >= 550. if mass is not None else None,
            "physical_neutral_mass": float(np.median(masses)) if masses else None,
            "n_scans": len(ordinals), "n_ce_scans": n_ce,
            "ce_fraction": n_ce / len(ordinals) if ordinals else None,
            "no_ce": not n_ce if ordinals else None, "zero_ce_only": zero,
            "adduct_class": adduct_class, "physical_adducts": sorted(raw_adducts),
            "has_na": bool(ion_counts["sodium"]), "has_cl": bool(ion_counts["chloride"]),
            "has_negative": bool(ion_counts["negative"]), "has_positive": bool(ion_counts["positive"]),
            "n_polarity_unknown": ion_counts["unknown"], "median_peaks": float(np.median(sizes)) if sizes else None,
        })
    table = pl.DataFrame(used, infer_schema_length=None).cast({"qid": queries.schema["qid"]})
    mode_audit = {"distinct_physical_scans": len(rows), "scan_instances": int(table["n_scans"].sum()),
                  "reported_ce_instances": int(table["n_ce_scans"].sum()),
                  "bags_with_no_ce": int(table["no_ce"].sum()), **scans_audit}
    return table, mode_audit, [meta, ce_path]


@lru_cache(maxsize=2)
def _database(data: Path) -> tuple[Path, np.ndarray, np.ndarray, dict]:
    index = data / "e2s/isomers"
    meta = _read(index / "meta.json")
    stamp = {k: meta["database"][k] for k in ("bytes", "sha256")}
    path = signed(data / "db/structures.parquet", stamp)
    db_rows = np.load(index / "db_row.npy", mmap_mode="r", allow_pickle=False)
    if hashlib.sha256(memoryview(db_rows)).hexdigest() != meta["build"]:
        raise ValueError("the database ordinal map differs from the archived isomer index")
    keys = np.load(index / "ik14.npy", mmap_mode="r", allow_pickle=False)
    return path, db_rows, keys, {"database": str(path), "database_stamp": stamp, "ordinal_sha256": meta["build"]}


def _catalogue(data: Path, panel, want: pl.DataFrame) -> tuple[pl.DataFrame, dict, list[Path]]:
    """Read archived catalogue counts on identified drawings, with nullable misses."""
    # The full W1 and H1 sources are bound in their existing evaluator receipts.
    if panel.name.startswith("w1"):
        proof = data / EVAL / "w1/eval.json"
        binding = _read(proof)["inputs"]
        prior = signed(data / W1_PRIOR, binding["writer_q"])
        drawings = signed(data / W1_DRAWINGS, binding["drawings"])
        wanted = want.select(*DRAW, "formula").unique()
        state = (pl.scan_parquet(prior).select(*DRAW, "formula", *POP)
                 .join(wanted.lazy(), on=[*DRAW, "formula"], how="semi").collect())
        physical = (pl.scan_parquet(drawings).select(*DRAW, "formula", "smiles")
                    .join(wanted.lazy(), on=[*DRAW, "formula"], how="semi").collect())
        source = state.join(physical, on=[*DRAW, "formula"], validate="1:1", how="left")
        ids = [*DRAW, "formula"]
        audit = {"catalogue": "archived W1 e-m1 parent PubChem fields", "prior_rows": len(state)}
        inputs = [proof, prior, drawings]
    elif panel.name == "h1-k128":
        proof = data / EVAL / "h1-k128/eval.json"
        prior = signed(data / H1_PRIOR, _read(proof)["inputs"]["stage2"])
        source = (pl.scan_parquet(prior).select(*DRAW, "formula", "smiles", *POP)
                  .join(want.select(*DRAW, "formula").unique().lazy(), on=[*DRAW, "formula"], how="semi").collect())
        ids = [*DRAW, "formula"]
        audit = {"catalogue": "H1 published stage2 PubChem fields", "prior_rows": len(source)}
        inputs = [proof, prior]
    else:
        witness = data / NP_ORDINALS
        wanted = want.select(*DRAW, "formula", "smiles").filter(pl.col("smiles").is_not_null()).unique()
        ids = [*DRAW, "formula", "smiles"]
        chosen = (pl.scan_parquet(witness).filter(pl.col("pool") == "db").select(*ids, "isomer_row")
                  .join(wanted.lazy(), on=ids, how="semi").collect())
        if len(chosen):
            path, ordinals, keys, index_audit = _database(data)
            k = chosen["isomer_row"].to_numpy()
            if np.any((k < 0) | (k >= len(ordinals))) or not np.array_equal(
                    keys[k], chosen["ik14"].to_numpy().astype("S14")):
                raise ValueError("the NP500 drawing witness differs from the exact isomer index")
            mapped = ordinals[k].astype(np.int64)
            props = _project(path, np.unique(mapped), ["ik14", "formula", *POP])
            selected = chosen.with_columns(pl.Series("_physical", mapped))
            binding = ["_physical", "ik14", "formula"]
            if selected.join(props.select(binding), on=binding, how="anti").height:
                raise ValueError("the NP500 selected identities failed physical catalogue key/formula binding")
            source = selected.join(props, on=binding, how="left", validate="m:1").drop("_physical", "isomer_row")
        else:
            index_audit = {}
            source = chosen.drop("isomer_row").with_columns(pl.lit(None, pl.Boolean).alias("in_pubchem"),
                        *(pl.lit(None, pl.Float64).alias(c) for c in POP[1:]))
        audit = {"catalogue": "isomer-to-PubChem physical ranker database", "prior_rows": len(chosen), **index_audit}
        inputs = [witness, data / "e2s/isomers/meta.json"]
    if len(source) and source.select(pl.col("pc_synonyms").min()).item() is not None and source["pc_synonyms"].min() < 0:
        raise ValueError("catalogue synonym counts must be nonnegative")
    return source, audit | {"catalogue_join": ids}, inputs


def _fingerprints(pairs: pl.DataFrame) -> tuple[pl.Series, dict]:
    names = pl.concat([pairs["truth_smiles"], pairs["winner_smiles"]]).drop_nulls().unique().sort().rename("smiles")
    cache = morgan_cache()
    if not len(names):
        return pl.Series("blocker_tanimoto", [None] * len(pairs), dtype=pl.Float64), {}
    found = cache.found(names).sort("smiles")
    idx, _, offsets = cache.arrays()
    ids = found["row"].to_numpy()
    bits = pack_morgan(idx, offsets, ids)
    have = {name: i for i, name in enumerate(found["smiles"])}
    values = []
    for t, b in pairs.select("truth_smiles", "winner_smiles").iter_rows():
        ti, bi = have.get(t), have.get(b)
        if ti is None or bi is None:
            values.append(None)
            continue
        x, y = bits[ti], bits[bi]
        union = int(np.bitwise_count(x | y).sum())
        values.append(float(np.bitwise_count(x & y).sum() / union) if union else None)
    return pl.Series("blocker_tanimoto", values, dtype=pl.Float64), {
        "morgan_drawings_requested": len(names), "morgan_drawings_cached": len(found),
        "morgan_store": str(cache.root), "morgan_generation": cache.generation(),
    }


def metadata(panel, cases: pl.DataFrame, data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict, list[Path]]:
    """Return one acquisition row per query, and exact chemistry per labelled blocker case."""
    acquisition, audits, inputs = acquisitions(panel)
    queries = panel.queries.select("qid", "truth_key", "truth_smiles", "truth_formula")
    cases = cases.cast({"qid": queries.schema["qid"]})
    if cases.join(queries.select("qid"), on="qid", how="anti").height:
        raise ValueError(f"{panel.name} cases refer to another query population")
    wanted = cases.select("qid", ik14="winner_ik14", key="winner_key").drop_nulls().unique()
    fields = [*ID, "formula", "smiles"]
    native = panel.rows.select(fields)
    selection = native.join(wanted, on=ID, how="semi")
    truth_want = (native.join(queries.select("qid", key="truth_key"), on=["qid", "key"], how="semi"))
    shelf = getattr(panel, "shelf", None)
    if shelf is not None and panel.name.startswith("w1"):
        # The deployed winner and a truth pruned from the neural window can still live on the archived shelf.
        base = shelf.select(*ID, "formula")
        outside = wanted.join(selection.select(ID), on=ID, how="anti")
        more_winners = base.join(outside, on=ID, how="semi")
        more_truth = base.join(queries.select("qid", key="truth_key"), on=["qid", "key"], how="semi")
        def add_parent(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
            tail = right.join(left.select(ID), on=ID, how="anti").with_columns(
                pl.lit(None, pl.String).alias("smiles")).select(fields)
            return pl.concat([left, tail], how="vertical_relaxed")
        selection, truth_want = add_parent(selection, more_winners), add_parent(truth_want, more_truth)
    if panel.name.startswith(("h1", "np500")):
        # Use signed parent truth drawings to diagnose nomination misses without promoting them.
        h1 = panel.name.startswith("h1")
        panel_path = data / EVAL / ("h1-k128" if h1 else "np500-k128") / "eval.json"
        registered_path = data / "tmp/simdata_20261124" / ("h1-compact" if h1 else "np500-native") / "panel.parquet"
        registered = signed(registered_path, _read(panel_path)["inputs"]["registered_rows"])
        missing = queries.join(truth_want.select("qid").unique(), on="qid", how="anti")
        if len(missing):
            tail = (pl.scan_parquet(registered).select(*DRAW, "smiles", key="mkey")
                    .join(missing.select("qid", key="truth_key", formula="truth_formula").lazy(),
                          on=["qid", "key"], how="inner", validate="m:1").collect())
            truth_want = pl.concat([truth_want, tail.select(fields)], how="vertical_relaxed")
        inputs.extend((panel_path, registered))
    source, catalog_audit, paths = _catalogue(data.resolve(), panel, pl.concat([selection, truth_want]).unique(ID))
    ids = catalog_audit["catalogue_join"]
    if "smiles" in ids:
        pop_source = source
        catalogue_smiles = pl.lit(None, pl.String).alias("_catalogue_smiles")
    else:
        pop_source = source.rename({"smiles": "_catalogue_smiles"})
        catalogue_smiles = pl.col("_catalogue_smiles")
    def attach(rows):
        return rows.join(pop_source, on=ids, how="left", validate="m:1").with_columns(catalogue_smiles).with_columns(
            pl.coalesce("smiles", "_catalogue_smiles").alias("smiles")).drop("_catalogue_smiles")
    selection, truth_want = attach(selection), attach(truth_want)
    pair_cols = [*ID, "formula", "smiles", *POP]
    pairs = (cases.join(selection.select(pair_cols).rename({c: f"winner_{c}" for c in pair_cols if c != "qid"}),
                        on=["qid", "winner_ik14", "winner_key"], how="left", validate="m:1", maintain_order="left")
             .join(queries, on="qid", validate="m:1", maintain_order="left"))
    truth_meta = (truth_want.join(queries.select("qid", truth_drawing="truth_smiles"), on="qid", validate="m:1")
                  .with_columns(exact_drawing=pl.col("smiles").eq_missing("truth_drawing"))
                  .sort(["qid", "exact_drawing", "ik14"], descending=[False, True, False])
                  .unique("qid", keep="first", maintain_order=True)
                  .select("qid", truth_catalog_ik14="ik14", **{f"truth_{c}": c for c in POP}))
    query_meta = acquisition.join(truth_meta, on="qid", how="left", validate="1:1", maintain_order="left")
    tani, memo = _fingerprints(pairs)
    pairs = (pairs.with_columns(tani).join(truth_meta, on="qid", how="left", validate="m:1", maintain_order="left")
             .with_columns(close_isomer=pl.col("blocker_tanimoto") >= .7,
                           same_formula=pl.col("winner_formula") == pl.col("truth_formula"),
                           pc_synonyms_gap=pl.col("truth_pc_synonyms").cast(pl.Float64) -
                           pl.col("winner_pc_synonyms").cast(pl.Float64),
                           log1p_pc_synonyms_gap=pl.col("truth_pc_synonyms").cast(pl.Float64).log1p() -
                           pl.col("winner_pc_synonyms").cast(pl.Float64).log1p()))
    return query_meta, pairs, audits | catalog_audit | memo | {
        "truth_catalogue_support": len(query_meta) - query_meta["truth_pc_synonyms"].null_count(),
        "blocker_catalogue_support": len(pairs) - pairs["pc_synonyms_gap"].null_count(),
        "blocker_tanimoto_support": len(pairs) - pairs["blocker_tanimoto"].null_count(),
        "gap_sign": "truth minus blocker in archived PubChem synonym count",
    }, [*inputs, *paths]
