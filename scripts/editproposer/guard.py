"""Bind measured edit-pair endpoints to the joint registered holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.holdout import nearest_of, skeleton_matches
from casmi.cache import CACHE, cached_values, write_part
from casmi.chem import morgan_cache, pack_morgan
from casmi.compile_cache import grant
from casmi.data.held_panels import SCAFFOLDS
from casmi.forward.refit import selection_copy_mask
from casmi.spectra import SpectrumStore
from casmi.structure.digests import skeletons
from scripts.analog_ctx.coverage import copies_from_store
from scripts.bench.refit_rank_data import structure_chunk
from scripts.simdata.prepare import CORE_FEATURES, CORE_STORE, NOVEL, novel_series

SIM = Path("tmp/simdata_20261124/guard-v2")
CLEAN_NP_POOL = Path("tmp/simdata_20261124/pool-v2/manifest.json")
C3 = Path("tmp/c3_search_20261124/inputs")
ANALOG = Path("tmp/analog_ctx_20261124/coverage/coverage.json")
ANALOG_INDEX = Path("eval/analog_index/index.json")
NATIVE_AUDIT = Path("tmp/setrank_20261124/cv/h1-acquisition-guard.json")
ATLAS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
CORPUS = Path("corpus/structures.parquet")
CORPUS_META = Path("corpus/spectra_store/meta.parquet")
LIBRARY = Path("library/spectra_store")
W1 = Path("splits/queries.parquet")
W1_COPIES = Path("tmp/mirror_20261120/c1_rows.parquet")
H1 = Path("splits/panel_policy_fresh.parquet")
H1_TRUTH = Path("tmp/lead/h1e2e/truth.parquet")
H1_QUERIES = Path("tmp/simdata_20261124/h1-compact/queries.parquet")
H1_STORE = Path("tmp/lead/h1e2e/run/tree/data/test/spectra_store")
NP_STORE = Path("bench/np-series/input-v1/input/spectra_store")
ANCHORS = Path("e2s/isomers/anchors")
SERIES = Path("bench/series-guard/v2/manifest.json")
MIN_FAMILY_TANIMOTO = .70
PEAK_FILES = ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy")


def checked(path: Path, expected: dict) -> Path:
    digest = receipt.file_digest(path)
    if digest != {name: expected[name] for name in ("sha256", "bytes")}:
        raise ValueError(f"registered input changed: {path}")
    return path


def input_path(data: Path, binding: dict, role: Path) -> Path:
    return checked(data / role, binding["inputs"][str(role)])


def output_path(root: Path, binding: dict, name: str) -> Path:
    return checked(root / name, binding["outputs"][name])


def endpoint_ids(path: Path, count: int) -> np.ndarray:
    pairs = pl.read_parquet(path, columns=["parent_id", "child_id"])
    if (pairs.is_empty() or any(pairs.null_count().row(0)) or
            any(not field.is_integer() for field in pairs.dtypes)):
        raise ValueError("measured training pair endpoints must be nonempty integer corpus IDs")
    ids = pl.concat([col.cast(pl.Int64).rename("mol_id") for col in pairs]).unique().sort().to_numpy()
    if ids[0] < 0 or ids[-1] >= count:
        raise ValueError("pair input uses owner IDs outside the bound corpus")
    return ids


def endpoints_with_scans(corpus: pl.DataFrame, endpoints: np.ndarray, fit: np.ndarray, scan_owner: np.ndarray,
                         exclude_scan: np.ndarray) -> pl.DataFrame:
    owner_kept = np.zeros(corpus.height, dtype=bool)
    owner_kept[endpoints] = True
    scans = fit[owner_kept[scan_owner[fit]] & ~exclude_scan[fit]]
    by_owner = (pl.DataFrame({"mol_id": scan_owner[scans], "scan": scans.astype(np.int64, copy=False)})
                .group_by("mol_id").agg(scans=pl.col("scan").sort()))
    return corpus.select("mol_id", "metric_key").join(by_owner, on="mol_id", validate="1:1").sort("mol_id")


def read_held(data: Path, sim: dict, c3: dict, keys: pl.Series) -> tuple[pl.DataFrame, pl.DataFrame, pl.Series]:
    znp = pl.read_parquet(output_path(data / C3, c3, "truths.parquet"))
    expected = {"z_np": 204, "z_other": 534, "np500": 500}
    if dict(znp.group_by("pool").len().iter_rows()) != expected or znp.select("panel", "qid").is_duplicated().any():
        raise ValueError("the measured 738-query clean-z or 500-query NP500 roster changed")
    if not znp["mkey"].is_in(keys.implode()).all():
        raise ValueError("c3-search truth outside the exact-key embargo")
    w1 = pl.read_parquet(input_path(data, sim, W1), columns=["smiles", "formula", "key"])
    if w1.height != 2750 or not w1["key"].is_in(keys.implode()).all():
        raise ValueError("W1 truths disagree with the bound simdata key embargo")
    h1 = pl.read_parquet(input_path(data, sim, H1), columns=["drawing", "formula", "key", "strict_family"]).unique()
    served = pl.read_parquet(input_path(data, sim, H1_TRUTH), columns=["key"])["key"]
    registered_h1_groups = h1["strict_family"].drop_nulls()
    if (h1["key"].n_unique() != 156 or served.n_unique() != 154 or
            not served.is_in(h1["key"].implode()).all() or not h1["key"].is_in(keys.implode()).all() or
            not registered_h1_groups.is_in(h1["key"].implode()).all()):
        raise ValueError("H1 truth or strict family records disagree with the bound release")
    # H1 also supplies drawings for unregistered family IDs. Every H1 truth
    # enters the direct formula, Morgan and scaffold embargo below.
    targets = pl.concat([znp["smiles"], w1["smiles"], h1["drawing"].rename("smiles")]).unique().sort()
    family_formulas = pl.concat([w1["formula"], h1["formula"]]).unique().sort()
    if targets.null_count() or family_formulas.null_count() or (family_formulas == "").any():
        raise ValueError("a held structural comparison requires a complete drawing and formula")
    return znp, targets.to_frame(), family_formulas


def copy_mask(data: Path, sim_path: Path, analog: dict, c3: dict, meta: pl.DataFrame,
              fit: np.ndarray) -> tuple[np.ndarray, dict, dict[str, Path | list[Path]]]:
    if analog["guard"]["guard"] != receipt.file_digest(sim_path):
        raise ValueError("the registered acquisition audit used another simdata population")
    library = SpectrumStore(data / LIBRARY)
    mirror = analog["guard"]["mirrors"]
    index_path = checked(data / ANALOG_INDEX, analog["index"])
    index = json.loads(index_path.read_text())["definition"]["inputs"]
    if index["meta.parquet"] != mirror["serving_meta"]:
        raise ValueError("registered analogue index and copy graph index different stores")
    for name in PEAK_FILES:
        checked(library.path / name, index[name])
    if c3["stats"]["mirror"]["serving_meta"] != mirror["serving_meta"]:
        raise ValueError("c3-search and AnalogCtx copy rows index different stores")
    copied_path = output_path(data / C3, c3, "guard_rows.npy")
    c3_rows = np.load(copied_path, mmap_mode="r", allow_pickle=False)
    w1_path = checked(data / W1_COPIES, analog["guard"]["processed_copy_input"])
    w1_rows = pl.read_parquet(w1_path, columns=["kind", "row"]).filter(
        pl.col("kind").is_in(["copy", "processed"]))["row"].to_numpy()
    np_path = output_path(data / C3, c3, "queries.parquet")
    np_q = pl.read_parquet(np_path, columns=["panel", "qid", "spectra"]).filter(panel="np500")
    h1_path = checked(data / H1_QUERIES, analog["inputs"]["h1"]["queries.parquet"])
    h1_q = pl.read_parquet(h1_path, columns=["spectra"])
    if np_q.height != 500 or h1_q.height != 154:
        raise ValueError("native acquisition-copy inputs changed query coverage")
    native_path = data / NATIVE_AUDIT
    native = json.loads(native_path.read_text())["binding"]["inputs"]
    sources: dict[str, Path | list[Path]] = {
        "c3_copy_rows": copied_path, "w1_copy_rows": w1_path, "c3_query_scans": np_path, "h1_query_scans": h1_path,
        "serving_analog_index": index_path, "native_payload_audit": native_path,
    }
    direct = {}
    arrays = [c3_rows, w1_rows]
    for name, q, relative in (("np500", np_q, NP_STORE), ("h1", h1_q, H1_STORE)):
        bound_peaks = native[f"{name}_store"]
        if bound_peaks[0] != analog["inputs"][name]["spectrum_meta"]:
            raise ValueError(f"{name}: native and analogue receipts bind different sources")
        sources[f"{name}_native_peaks"] = [checked(data / relative / part, digest)
                                           for part, digest in zip(PEAK_FILES, bound_peaks, strict=True)]
        query = SpectrumStore(data / relative)
        rows = q["spectra"].explode(empty_as_null=False).drop_nulls().unique().sort().to_numpy()
        if not len(rows) or rows[0] < 0 or rows[-1] >= len(query):
            raise ValueError(f"{name}: copy queries point outside the native acquisition release")
        if name == "np500" and not np.array_equal(query.mol_id[q["spectra"].explode(empty_as_null=False).to_numpy()],
                                                  np.repeat(q["qid"].to_numpy(), q["spectra"].list.len().to_numpy())):
            raise ValueError("NP500 native acquisitions differ from the signed query owners")
        copies = copies_from_store(library, query, rows)
        if len(copies) != analog["guard"]["external_direct_copies"][name]:
            raise ValueError(f"{name}: equal-count native copy parity failed")
        direct[name] = len(copies)
        arrays.append(copies)
    selected = np.unique(np.concatenate(arrays).astype(np.int64, copy=False))
    if not len(selected) or selected[0] < 0 or selected[-1] >= len(library):
        raise ValueError("registered copy rows do not address the served reference")
    excluded, closure = selection_copy_mask(data, meta, selected)
    expected = mirror["arrays"]
    if closure["arrays"] != expected or closure["serving_meta"] != mirror["serving_meta"]:
        raise ValueError("the registered mirror components address another release")
    stats = {"native_equal_count_copies": direct, "registered_w1_c1_copy_rows": int(np.unique(w1_rows).size),
             "extra_fit_scans_removed": int(excluded[fit].sum()), "closure": closure,
             "scope": "registered copy and processed-copy closures, plus native NP500/H1 equal-count matches"}
    return excluded, stats, sources


def held_fingerprints(drawings: pl.DataFrame, corpus: pl.DataFrame, anchors: np.ndarray, workers: int) -> np.ndarray:
    rows = drawings.join(corpus.select("smiles", "mol_id").unique("smiles", keep="first"),
                         on="smiles", how="left", validate="m:1", maintain_order="left")
    known = rows["mol_id"].is_not_null().to_numpy()
    fps = np.zeros((rows.height, anchors.shape[1]), np.uint64)
    fps[known] = anchors[rows["mol_id"].drop_nulls().to_numpy()]
    # Isomer admission can leave a blank anchor for a drawing that still
    # has a valid Morgan fingerprint, including charged and large truths.
    without_anchor = ~fps.any(axis=1)
    missing = rows.filter(without_anchor)["smiles"]
    if len(missing):
        cache = morgan_cache()
        wanted = cache.rows(missing, workers=workers)
        idx, _, off = cache.arrays()
        fps[without_anchor] = pack_morgan(idx, off, wanted)
    if not fps.any(axis=1).all():
        raise ValueError("a protected truth has no Morgan fingerprint")
    return fps


def family_eligible(data: Path, endpoints: pl.DataFrame, corpus: pl.DataFrame, znp: pl.DataFrame,
                    targets: pl.DataFrame, family_formulas: pl.Series, workers: int) -> tuple[pl.DataFrame, dict]:
    anchor_dir = data / ANCHORS
    if json.loads((anchor_dir / "manifest.json").read_text())["corpus"] != receipt.file_digest(data / CORPUS):
        raise ValueError("Morgan anchors address another corpus")
    fps = np.load(anchor_dir / "fp.npy", mmap_mode="r", allow_pickle=False)
    if fps.dtype != np.uint64 or fps.shape != (corpus.height, 32):
        raise ValueError("Morgan anchors lack a physical row for every corpus owner")
    specific = cached_values(CACHE / "murcko_stereo_free_v1", targets["smiles"].to_list(), structure_chunk,
                             {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, workers)
    if specific["parsed_scaffold"].null_count() or specific["parsed_hill"].null_count():
        raise ValueError("a protected truth lacks a typed Murcko representation")
    scaffold_path = data / "tmp/e2s_20261109" / SCAFFOLDS[0].name
    if receipt.file_digest(scaffold_path)["sha256"] != SCAFFOLDS[1]:
        raise ValueError("the registered corpus scaffold table changed")
    scaffolds = pl.read_parquet(scaffold_path, columns=["mol_id", "key", "scaffold"])
    endpoints = endpoints.join(scaffolds, on=["mol_id", "key"], how="left", validate="1:1")
    same_formula = endpoints["formula"].is_in(family_formulas.implode()).fill_null(True)
    shared_scaffold = endpoints["scaffold"].is_in(specific["parsed_scaffold"].filter(
        specific["parsed_scaffold"] != "").implode()).fill_null(True)
    remaining = endpoints.filter(~same_formula & ~shared_scaffold)
    own = fps[remaining["mol_id"].to_numpy()]
    held_fp = held_fingerprints(targets, corpus, fps, workers)
    nearest = nearest_of(own, held_fp, MIN_FAMILY_TANIMOTO - 1e-12)
    far = own.any(axis=1) & (nearest < MIN_FAMILY_TANIMOTO)
    remaining = remaining.filter(pl.Series(far))
    clean_z = znp.filter(panel="clean_z").select("smiles", "formula", key="mkey")
    skel = skeletons(clean_z["smiles"].to_list(), workers, extend=False)
    if not skel.all():
        raise ValueError("a clean-z truth lacks a heavy-atom skeleton witness")
    same_skel = skeleton_matches(remaining, clean_z.with_columns(skel=pl.Series(skel)), workers, heavy=True)
    remaining = remaining.filter(~pl.int_range(pl.len()).is_in(same_skel["i"].implode()))
    half_core, missing_cuts, _ = novel_series(data, remaining)
    result = remaining.filter(~pl.col("metric_key").is_in(half_core.implode()))
    stats = {"held_formula_or_unknown": int(same_formula.sum()), "held_murcko_or_unknown": int(shared_scaffold.sum()),
             "near_morgan_or_unknown": int((~far).sum()), "clean_z_heavy_skeleton": same_skel["i"].n_unique(),
             "clean_z_half_core_or_unknown": len(half_core), "missing_cut_rows": missing_cuts}
    return result, stats


def family_sources(data: Path, c3: dict, sim_path: Path) -> dict[str, Path | list[Path]]:
    series_path = checked(data / SERIES, c3["inputs"][str(data / SERIES)])
    series = json.loads(series_path.read_text())
    fingerprints = checked(data / ANCHORS / "fp.npy", series["fingerprints"])
    pool_path = data / CLEAN_NP_POOL
    pool = json.loads(pool_path.read_text())
    if pool["format"] != 2 or pool["inputs"]["guard"] != receipt.file_digest(sim_path):
        raise ValueError("the half-core reference uses another joint guard")
    core_path = checked(data / CORE_FEATURES, pool["inputs"]["clean_z_cores"])
    parts = sorted((data / CORE_STORE).glob("cuts_*.parquet"))
    hashes = pool["inputs"]["cut_parts"]
    if not parts or {path.name for path in parts} != hashes.keys():
        raise ValueError("the clean-z single-cut parts differ from the registered source")
    for path in parts:
        checked(path, hashes[path.name])
    return {"series_guard": series_path, "morgan_anchors": fingerprints, "novel_z_half_cores": core_path,
            "np_pool_guard": pool_path, "cut_parts": parts}


def build(data: Path, pairs: Path, workers: int) -> tuple[pl.DataFrame, dict, dict[str, Path | list[Path]]]:
    sim_path, c3_path, analog_path = (data / prefix for prefix in (SIM / "manifest.json", C3 / "panels.json", ANALOG))
    sim, c3, analog = (json.loads(path.read_text()) for path in (sim_path, c3_path, analog_path))
    if sim["format"] != 2:
        raise ValueError("edit supervision requires the current format-2 fit population")
    raw = pl.read_parquet(input_path(data, sim, CORPUS), columns=["mol_id", "smiles", "key", "formula"])
    corpus = pl.read_parquet(input_path(data, sim, ATLAS), columns=[*raw.columns, "metric_key"])
    if not corpus.select(raw.columns).equals(raw) or not np.array_equal(corpus["mol_id"], np.arange(corpus.height)):
        raise ValueError("the metric-key atlas indexes a different corpus")
    ids = endpoint_ids(pairs, corpus.height)
    outer_path = output_path(data / SIM, sim, "outer-keys.parquet")
    c3_key_path = output_path(data / C3, c3, "guard_keys.parquet")
    input_path(data, sim, NOVEL)
    keys = (pl.concat([pl.read_parquet(outer_path)["metric_key"],
                       pl.read_parquet(c3_key_path)["mkey"].rename("metric_key")]).unique().sort())
    znp, targets, formulas = read_held(data, sim, c3, keys)
    meta_path = input_path(data, sim, CORPUS_META)
    meta = pl.read_parquet(meta_path, columns=["spec_id", "mol_id"])
    if meta["mol_id"].null_count() or meta["mol_id"].min() < 0 or meta["mol_id"].max() >= corpus.height:
        raise ValueError("measured acquisitions point outside the corpus")
    fit_path = output_path(data / SIM, sim, "fit-scans.npy")
    fit = np.load(fit_path, mmap_mode="r", allow_pickle=False)
    if (fit.ndim != 1 or not np.issubdtype(fit.dtype, np.integer) or len(fit) != sim["fit_scans"] or
            fit[0] < 0 or fit[-1] >= meta.height or (fit[1:] <= fit[:-1]).any()):
        raise ValueError("signed fit scan ordinals are invalid")
    owner_at = meta["mol_id"].to_numpy()
    present = np.zeros(corpus.height, dtype=bool)
    present[owner_at[fit]] = True
    endpoints = corpus[ids].filter(pl.Series(present[ids]))
    before = endpoints.height
    endpoints = endpoints.filter((~pl.col("key").is_in(keys.implode())) &
                                 (~pl.col("metric_key").is_in(keys.implode())) &
                                 pl.col("metric_key").str.contains(r"^[A-Z]{14}$") &
                                 pl.col("smiles").is_not_null() & pl.col("formula").is_not_null())
    exact_safe = endpoints.height
    family_binding = family_sources(data, c3, sim_path)
    endpoints, family = family_eligible(data, endpoints, corpus, znp, targets, formulas, workers)
    blocked_scan, copies, source = copy_mask(data, sim_path, analog, c3, meta, fit)
    out = endpoints_with_scans(corpus, endpoints["mol_id"].to_numpy(), fit, owner_at, blocked_scan)
    if out.is_empty():
        raise ValueError("no endpoint survives the joint registered holdout")
    stats = {"candidate_owners": len(ids), "with_signed_fit_scan": before, "exact_safe_owners": exact_safe,
             "family_safe_owners": endpoints.height, "eligible_owners": out.height,
             "eligible_scans": int(out["scans"].list.len().sum()), "outer_key_union": len(keys),
             "family": family, "copies": copies}
    source.update({"pairs": pairs, "simdata_guard": sim_path, "c3_panel_guard": c3_path, "analog_copy_audit": analog_path,
                   "fit_scans": fit_path, "outer_keys": outer_path, "c3_keys": c3_key_path, "corpus": data / CORPUS,
                   "corpus_keys": data / ATLAS, "corpus_meta": meta_path, "native_z_truths": data / C3 / "truths.parquet",
                   "h1_full_truths": data / H1, "h1_served_truths": data / H1_TRUTH, "w1_truths": data / W1,
                   "novel_z": data / NOVEL, "anchor_manifest": data / ANCHORS / "manifest.json",
                   "corpus_scaffolds": data / "tmp/e2s_20261109" / SCAFFOLDS[0].name})
    source.update(family_binding)
    return out, stats, source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    if CACHE.parent.resolve() != (data / "cache").resolve():
        parser.error("CASMI_CACHE_ROOT must point to the shared data/cache")
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        rows, stats, sources = build(data, args.pairs, grant())
        path = out / "eligible-owners.parquet"
        write_part(rows, path)
        result = {"binding": receipt.receipt(sources, {"family_tanimoto": MIN_FAMILY_TANIMOTO,
                                                      "w1_h1_shared_formula": True}),
                  "stats": stats, "outputs": {path.name: receipt.file_digest(path)}}
    result["usage"] = scope.report()
    receipt.write(out / "guard.json", result)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
