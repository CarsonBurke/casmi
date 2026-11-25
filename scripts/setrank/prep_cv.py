"""Prepare physical, guarded SetRank slates and group-held fit masks on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from casmi import usage
from casmi.cache import CACHE, cached_values, write_durable
from casmi.chem import morgan_cache, pack_morgan, tanimoto
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.receipt import file_digest, receipt
from casmi.setrank_cache import ScoreRoster, group_fold
from casmi.setrank_features import pair_features, spectrum_regime
from casmi.setrank_nomination import nominate
from casmi.spectra import SpectrumStore
from scripts.bench.refit_rank_data import structure_chunk
from scripts.bench.series_confirmation import group_links
from scripts.setrank.audit import DRAWING, ID, attach
from scripts.setrank.current_w1 import current_rows
from scripts.setrank.qualification import ISO, MATCHED, NP500, S1P_NP500, SIM
from scripts.setrank.union_w1 import kin2_prefix

ANALOG = Path("tmp/analog_ctx_20261124")
NP_SCANS = Path("bench/np-series/input-v1/input/spectra_store")
H1_SCANS = Path("tmp/lead/h1e2e/run/tree/data/test/spectra_store")
W1_SCANS = Path("corpus/spectra_store")
NP_META = Path("bench/np-series/v1/queries.parquet")
NP_GROUPS = Path("bench/series-guard/weights-v3/per-query.parquet")
NP_COPIES = Path("bench/np-series/processed-guard-v2/witnesses.parquet")
H1_SOURCE = Path("splits/panel_policy_fresh.parquet")
H1_TRUTH = Path("tmp/lead/h1e2e/truth.parquet")
ANALOG_CHANNEL = "analog_ctx"
SHARED_CHANNELS = (*SIM, ANALOG_CHANNEL)
S1P_GUARD = Path("tmp/inverse2_20261121/refit/s1-novel-z/inverse-prepared/manifest.json")
NP_CHANNELS = ("score", "ll", "r_cell", "iso1b", "r_iso", "s1p_xe", *SHARED_CHANNELS)
W1_CHANNELS = ("score", "ll", "r_cell", "spec_min", ANALOG_CHANNEL)
SPECTRUM_NAMES = ("scan_count", "precursor_mz", "peak_entropy")


def structures(rows: pl.DataFrame, store: IsomerStore) -> tuple[np.ndarray, np.ndarray]:
    ids = rows.select("smiles").unique(maintain_order=True).with_row_index("drawing")
    if "isomer_row" in rows:
        db = rows.group_by("smiles").agg(pl.col("isomer_row").max()).filter(pl.col("isomer_row") >= 0)
        ids = ids.join(db, on="smiles", how="left", maintain_order="left", validate="1:1")
        dense = ids["isomer_row"].is_not_null().to_numpy()
    else:
        dense = np.zeros(ids.height, dtype=bool)
    fp = np.empty((ids.height, 32), dtype=np.uint64)
    if dense.any():
        fp[dense] = store.fp[ids["isomer_row"].drop_nulls().to_numpy()]
    if (~dense).any():
        cache = morgan_cache()
        want = cache.rows(ids.filter(~dense)["smiles"], grant())
        idx, _, off = cache.arrays()
        fp[~dense] = pack_morgan(idx, off, want)
    fields = cached_values(CACHE / "murcko_stereo_free_v1", ids["smiles"].to_list(), structure_chunk,
                           {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, grant())
    ordered = ids.join(fields.select("smiles", "parsed_scaffold"), on="smiles", how="left",
                       maintain_order="left", validate="1:1")
    row = rows.select("smiles").join(ids.select("smiles", "drawing"), on="smiles", how="left",
                                     maintain_order="left", validate="m:1")["drawing"].to_numpy()
    return fp[row], ordered["parsed_scaffold"].fill_null("").to_numpy()[row]


def analog(data: Path, panel: str, rows: pl.DataFrame) -> pl.DataFrame:
    base = data / ANALOG
    source = base / "scores" / f"{panel}.parquet"
    scores = json.loads((base / "scores/scores.json").read_text())
    if file_digest(source) != scores["panels"][panel]["scores"]:
        raise ValueError(f"{panel}: AnalogCtx score digest changed")
    pl_rows = pl.read_parquet(source, columns=[*ID, "mkey", "formula", "analog_ctx", "context_available"])
    pl_rows = pl_rows.with_columns(pl.when("context_available").then("analog_ctx").alias("analog_ctx")).drop(
        "context_available",
    )
    keys = [*ID, "mkey", "formula"] if "formula" in rows else [*ID, "mkey"]
    x = rows.join(pl_rows, on=keys, how="inner", validate="1:1")
    if x.height != rows.height:
        raise ValueError(f"{panel}: AnalogCtx physical row coverage changed")
    return x


def np500(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    q_path = data / NP500 / "query_list.parquet"
    q = pl.read_parquet(q_path, columns=["qid", "key", "formula", "smiles", "spectra"])
    groups = pl.read_parquet(data / NP_GROUPS).filter(pl.col("panel").str.to_lowercase() == "np-series")
    if groups.is_empty():
        raise ValueError("NP series family witness missing")
    q = (q.join(groups.select("key", "cluster"), on="key", validate="1:1")
         .join(pl.read_parquet(data / NP_META, columns=["key", "mol_id"]), on="key", validate="1:1")
         .rename({"key": "metric_key", "spectra": "scans"})
         .with_columns(group=pl.concat_str(pl.lit("np:"), pl.col("cluster"))).drop("cluster"))
    if q.height != 500:
        raise ValueError("NP500 family or query coverage changed")
    native = data / MATCHED / "np500-native/panel.parquet"
    physical = (pl.scan_parquet(data / NP500 / "rows.parquet").filter((pl.col("pool") == "db") | pl.col("is_true"))
                .select(*DRAWING, "isomer_row", "formula").collect())
    x = pl.read_parquet(native, columns=[*DRAWING, "mkey"]).join(physical, on=DRAWING, validate="1:1")
    sim_files = sorted((data / MATCHED).glob("np500-matched-*/scores.parquet"))
    sim = pl.concat([pl.read_parquet(path, columns=[*DRAWING, *SIM]) for path in sim_files])
    x = x.join(sim, on=DRAWING, validate="1:1")
    if x.height != physical.height or x.height != sim.height:
        raise ValueError("NP500 physical rows differ across the guarded readers")
    x = analog(data, "np500", x)
    return q, x, {"np500_queries": q_path, "np500_stage": native, "np500_sim": sim_files,
                  "np500_drawings": data / NP500 / "rows.parquet", "np500_groups": data / NP_GROUPS,
                  "np500_copies": data / NP_COPIES, "np500_owners": data / NP_META}


def h1(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    base = data / MATCHED
    q_path = base / "h1-compact/queries.parquet"
    sources = (pl.scan_parquet(data / H1_SOURCE).select("key", "formula", "drawing", "strict_family")
               .unique("key", keep="first").collect().rename({"key": "metric_key", "drawing": "smiles"}))
    truth = pl.read_parquet(data / H1_TRUTH).rename({"key": "metric_key"})
    q = (pl.read_parquet(q_path, columns=["qid", "spectra", "molecule_id"])
         .join(truth, on="molecule_id", validate="1:1").join(sources, on="metric_key", validate="1:1")
         .cast({"qid": pl.UInt32}).rename({"spectra": "scans"})
         .with_columns(group=pl.concat_str(pl.lit("h1:"), pl.col("strict_family"))))
    if q.height != 154:
        raise ValueError("H1 physical truth or query coverage changed")
    sim = base / "h1-matched-gate/scores.parquet"
    x = pl.read_parquet(sim, columns=[*DRAWING, "mkey", *SIM])
    x = analog(data, "h1", x)
    return q, x, {"h1_queries": q_path, "h1_truth": data / H1_TRUTH, "h1_families": data / H1_SOURCE,
                  "h1_sim": sim}


def family_arms(n: pl.DataFrame, h: pl.DataFrame | None, data: Path, store: IsomerStore):
    q = n.select("qid", "metric_key", "formula", "smiles", "group").with_columns(panel=pl.lit("np"))
    if h is not None:
        q = pl.concat([q, h.select("qid", "metric_key", "formula", "smiles", "group").with_columns(panel=pl.lit("h1"))])
    q = q.with_row_index("node")
    fp, scaffold = structures(q, store)
    if not fp.any(axis=1).all():
        raise ValueError("a held truth has no Morgan fingerprint for family closure")
    q = q.with_columns(pl.Series("scaffold", scaffold.tolist()))
    links = [group_links(q, key, "node") for key in ("metric_key", "formula", "group")]
    links.append(group_links(q.filter(pl.col("scaffold") != ""), "scaffold", "node"))
    owners = n.select("qid", "mol_id").join(q.filter(pl.col("panel") == "np").select("qid", "node"),
                                              on="qid", validate="1:1")
    copies = pl.read_parquet(data / NP_COPIES, columns=["query_mol_id", "reference_mol_id"])
    closed = (copies.join(owners.rename({"mol_id": "query_mol_id", "node": "a"}), on="query_mol_id")
              .join(owners.rename({"mol_id": "reference_mol_id", "node": "b"}), on="reference_mol_id")
              .select("a", "b").unique())
    links.append(closed.to_numpy())
    for lo in range(0, len(fp), 16):
        a, b = np.where(tanimoto(fp[lo:lo + 16], fp) >= .7)
        keep = a + lo < b
        links.append(np.column_stack((a[keep] + lo, b[keep])))
    edges = np.concatenate(links).astype(np.int64, copy=False)
    _, family = connected_components(coo_matrix((np.ones(len(edges), dtype=np.uint8), edges.T),
                                               shape=(q.height, q.height)), directed=False)
    q = q.with_columns(pl.Series("family", family))
    n = n.join(q.filter(pl.col("panel") == "np").select("qid", "family"), on="qid", validate="1:1")
    if h is None:
        return n, None
    h = h.join(q.filter(pl.col("panel") == "h1").select("qid", "family"), on="qid", validate="1:1")
    return n, h


def folds(queries: pl.DataFrame) -> pl.DataFrame:
    counts = dict(queries.group_by("family").len().iter_rows())
    order = sorted(counts, key=lambda c: (-counts[c], hashlib.sha256(f"setrank/{c}".encode()).digest()))
    usage = np.zeros(5, dtype=np.int64)
    assignments = {}
    for c in order:
        fold = int(usage.argmin())
        usage[fold] += counts[c]
        assignments[c] = fold
    return queries.with_columns(pl.col("family").replace_strict(assignments).alias("fold"))


def slate(queries: pl.DataFrame, rows: pl.DataFrame, channels, width: int, spectra: SpectrumStore,
          store: IsomerStore, *, stem: Path, external: pl.DataFrame | None = None):
    q = queries.sort("qid").with_row_index("bag")
    x = (rows.join(q.select("qid", "bag", "metric_key"), on="qid", how="inner", validate="m:1", maintain_order="left")
         .sort("bag", maintain_order=True).with_columns(slot=pl.col("bag").cum_count().over("bag") - 1)
         .with_columns(correct=pl.col("mkey") == pl.col("metric_key")))
    if x.select("qid", "mkey").is_duplicated().any() or x["slot"].max() >= width:
        raise ValueError("slate needs one row per metric key inside the physical cap")
    q_path, x_path = stem.with_suffix(".queries.parquet"), stem.with_suffix(".slots.parquet")
    q.write_parquet(q_path)
    x.write_parquet(x_path)
    bag, slot = x["bag"].to_numpy(), x["slot"].to_numpy()
    nq = q.height
    readers = np.full((nq, width, len(channels)), np.nan, dtype=np.float32)
    readers[bag, slot] = x.select(channels).cast(pl.Float32).to_numpy()
    formula = np.full((nq, width), -1, dtype=np.int16)
    formula[bag, slot] = x.select(pl.col("formula").rank(method="dense").over("bag") - 1).to_series().to_numpy()
    sim = np.zeros((nq, width, width), dtype=np.uint8)
    relation = np.zeros_like(sim)
    fp, scaffold = structures(x, store)
    edges = np.r_[0, np.flatnonzero(bag[1:] != bag[:-1]) + 1, len(bag)]
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        i, n = bag[lo], hi - lo
        sim[i, :n, :n], relation[i, :n, :n] = pair_features(fp[lo:hi], scaffold[lo:hi])
    target = np.full(nq, -1, dtype=np.int16)
    exact = x["correct"].to_numpy()
    target[bag[exact]] = slot[exact]
    features = dict(readers=readers, candidates=np.empty((nq, width, 0), dtype=np.float32),
                    spectrum=np.stack([spectrum_regime(spectra, scans) for scans in q["scans"]]),
                    formula=formula, similarity=sim, relations=relation,
                    reader_names=np.asarray(channels), candidate_names=np.asarray([], dtype=str),
                    spectrum_names=np.asarray(SPECTRUM_NAMES))
    fit_counts = []
    if "fold" in q:
        roster = ScoreRoster.open(q_path, x_path, drawing="ik14")
        fit_valid = np.zeros((5, nq, width), dtype=bool)
        sites = x.select("qid", "bag", "slot", metric_key=pl.col("mkey"))
        for outer in range(5):
            plan = group_fold(roster, q.select("qid", "fold"), outer, external=external)
            if plan.queries.height != q.height:
                raise ValueError("external-touched families must be removed before packing")
            allowed = plan.fit_candidates(sites)
            fit_valid[outer, allowed["bag"].to_numpy(), allowed["slot"].to_numpy()] = True
            fit_counts.append(allowed.height)
        features.update(target=target, folds=q["fold"].to_numpy(), fit_valid=fit_valid)
    np.savez(stem.with_suffix(".npz"), **features)
    return dict(queries=nq, candidates=x.height, width=width, truth_in_slate=int((target >= 0).sum()),
                fit_candidates=fit_counts, families=q["family"].n_unique())


def w1(data: Path):
    q, x, inputs, _ = current_rows(data)
    x = analog(data, "w1", x)
    full = data / "eval_v2g/shortlist_v3_frag_nosid_f.parquet"
    drawings = pl.read_parquet(full, columns=[*ID, "smiles"])
    x = x.join(drawings, on=ID, validate="1:1")
    catalogue = data / "tmp/omnifull_20261120/readout/cands_base.parquet"
    flags = pl.read_parquet(catalogue, columns=[*ID, "in_library", "in_pubchem", "in_coconut", "in_lotus"])
    physical = pl.read_parquet(full, columns=ID)
    if not flags.select(ID).equals(physical):
        raise ValueError("candidate class inventory no longer binds to W1 physical rows")
    flags = flags.select(*ID, reference=pl.col("in_library").fill_null(False),
                         catalogue=pl.any_horizontal(pl.col(c).fill_null(False)
                                                     for c in ("in_pubchem", "in_coconut", "in_lotus")))
    # Pool witnesses across drawings of an equivalent key, for this query
    # only. These proxy class codes stay out of the neural ranker features.
    x = x.join(flags, on=ID, validate="1:1").with_columns(
        candidate_class=pl.when(pl.col("reference").any().over("qid", "mkey")).then(0)
        .when(pl.col("catalogue").any().over("qid", "mkey")).then(1).otherwise(2),
    ).drop("reference", "catalogue")
    q = q.rename({"fold_family": "fold"})
    return q, x, inputs | {"w1_drawings": full, "proposal_class_inventory": catalogue}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--panel", required=True, choices=("np500", "shared", "w1"))
    args = cli.parse_args()
    data, out = args.data, args.out
    if CACHE.parent.resolve() != (data / "cache").resolve():
        cli.error("set CASMI_CACHE_ROOT to the shared --data/cache directory")
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    with usage.Scope() as scope:
        if args.panel == "w1":
            q, x, inputs = w1(data)
            x = nominate(x, ("score", ANALOG_CHANNEL))
            read = {"w1": slate(q, x, W1_CHANNELS, 128, SpectrumStore(data / W1_SCANS), store, stem=out / "w1")}
        else:
            q, x, inputs = np500(data)
            spectra = SpectrumStore(data / NP_SCANS)
            if args.panel == "shared":
                h, h_rows, h_inputs = h1(data)
                q, h = family_arms(q, h, data, store)
                before = q.height
                q = folds(q.filter(~pl.col("family").is_in(h["family"].implode())))
                x = x.join(q.select("qid"), on="qid", how="semi")
                read = {
                    "np500_shared": slate(q, nominate(x, SHARED_CHANNELS, limit=64), SHARED_CHANNELS, 64,
                                           spectra, store, stem=out / "np500_shared",
                                           external=h.select("metric_key", "family")),
                    "h1": slate(h, nominate(h_rows, SHARED_CHANNELS, limit=64), SHARED_CHANNELS, 64,
                                SpectrumStore(data / H1_SCANS), store, stem=out / "h1"),
                    "np500_removed_for_h1_family": before - q.height,
                }
                inputs.update(h_inputs)
            else:
                q, _ = family_arms(q, None, data, store)
                q = folds(q)
                k_path = data / NP500 / "table/scores/kin2_channels.parquet"
                x = attach(x, k_path, {"score": "score", "ll": "ll", "r_cell": "r_cell"})
                iso_path = data / ISO / "1b_np500_k64.parquet"
                iso = (pl.read_parquet(iso_path, columns=[*ID, "score", "r_iso", "scored_by_iso"])
                       .filter("scored_by_iso").drop("scored_by_iso").rename({"score": "iso1b"}))
                x = x.join(iso, on=ID, how="left", validate="1:1")
                x = attach(x, data / S1P_NP500, {"xe_mean": "s1p_xe"})
                read = {"np500": slate(q, kin2_prefix(x, 64), NP_CHANNELS, 64, spectra, store, stem=out / "np500")}
                inputs.update(np500_kin2=k_path, np500_iso1b=iso_path,
                              np500_s1p=data / S1P_NP500, np500_s1p_guard=data / S1P_GUARD)
        inputs.update(analog_scores=data / ANALOG / "scores/scores.json",
                      sim_guard=data / MATCHED / "guard-v2/manifest.json")
        report = {"binding": receipt(inputs, {"panel": args.panel}), "pack": read}
    report["usage"] = scope.report()
    write_durable(json.dumps(report, indent=2) + "\n", out / f"prep-{args.panel}.json")
    print(json.dumps(read, indent=2), flush=True)


if __name__ == "__main__":
    main()
