"""Stream deterministic formula features from signed, label-free acquisition roles."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from time import monotonic, process_time

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.chem import ELEMENTS, hill, parse_adduct
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.formula_picker_panels import SCORE_FORMAT

FORMAT = "casmi-formula-selector-features-v1"
PROFILE_FORMAT = "casmi-formula-selector-profile-v1"
RECIPIENT_FORMAT = "casmi-specworld-formula-picker-recipient-roles-v1"
STOCK_FEATURE_ARCHIVE = Path("data/tmp/c3_formula_fit_20261125/features/manifest.json")
STOCK_FEATURE_SHA = "28874b998baaa6b0c3be70500a90b6cfbaba24b620d7a20309b7fd13289a5eda"
INDEX_FILES = {"native_index": "meta.json", "native_mass": "group_mass.npy", "native_formula": "group_formula.npy"}
PHYSICAL_FILES = ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy")
WORK_CHUNK = 16
WRITE_CHUNKS = 8


def physical_role(queries: Path, role_file: Path, role: dict, lane: str) -> tuple[Path, dict, dict, int, bool]:
    """Recover the exact query witness and the physical files covered by its signed role."""
    if role["format"] == SCORE_FORMAT and lane in role["panels"]:
        panel = role["panels"][lane]
        path = role_file.parent / lane / "queries.parquet"
        raw = Path(panel["raw_store"])
        witness = panel["outputs"]["queries.parquet"]
        physical, count, rebound = panel["physical"], panel["counts"]["queries"], False
    elif role["format"] == RECIPIENT_FORMAT and lane in {f"fold{i}" for i in range(5)}:
        path = role_file.parent / f"{lane}.parquet"
        binding = role["outputs"][path.name]
        raw = Path(role["raw"])
        witness = binding["digest"]
        physical, count, rebound = role["physical"], binding["owners"], True
    else:
        raise ValueError("unknown signed formula selector lane")
    if queries != check_unsealed(path) or not set(PHYSICAL_FILES).issubset(physical):
        raise ValueError("formula selector role does not bind the requested roster and physical files")
    return check_unsealed(raw), {name: physical[name] for name in PHYSICAL_FILES}, witness, count, rebound


def _snapshot(raw: Path, rebound: bool) -> dict:
    stamp = receipt.file_identity if rebound else receipt.raw_file_identity
    return {name: stamp(check_unsealed(raw / name)) for name in PHYSICAL_FILES}


def open_queries(path: Path, expected: int) -> pl.DataFrame:
    """Read only serving columns. An explicit null mass means the lane has no window."""
    schema = pl.read_parquet_schema(path)
    columns = {"qid": pl.Int64, "spectra": pl.List(pl.Int64)}
    columns.update({name: dtype for name, dtype in (("bag_id", pl.Int64), ("query_mass", pl.Float64))
                    if name in schema})
    if (not schema["qid"].is_integer() or schema["spectra"].base_type() != pl.List
            or not schema["spectra"].inner.is_integer()):
        raise ValueError("formula selector needs integer query and physical scan ordinals")
    queries = pl.read_parquet(path, columns=list(columns)).cast(columns).sort("qid")
    rows = queries["spectra"].explode(empty_as_null=False)
    if (len(queries) != expected or not len(queries) or queries["qid"].null_count()
            or queries["qid"].is_duplicated().any() or queries["spectra"].null_count()
            or rows.null_count() or rows.is_duplicated().any() or (len(rows) and rows.min() < 0)):
        raise ValueError("invalid or reused physical scan assignments in the signed lane")
    if "query_mass" in columns and queries.filter(
        pl.col("query_mass").is_not_null() & (~pl.col("query_mass").is_finite() | (pl.col("query_mass") <= 0))
    ).height:
        raise ValueError("formula selector mass overrides must be null or finite and positive")
    return queries


class RawScans:
    """Map the signed raw peak arrays and project the required scan metadata once."""

    def __init__(self, raw: Path, queries: pl.DataFrame):
        self.mz, self.intensity, self.off = (
            np.asarray(np.load(check_unsealed(raw / name), mmap_mode="r", allow_pickle=False))
            for name in ("mz.npy", "intensity.npy", "peak_off.npy")
        )
        slots = queries["spectra"].explode(empty_as_null=False).rename("scan").to_frame().sort("scan")
        metadata = (pl.scan_parquet(check_unsealed(raw / "meta.parquet")).with_row_index("scan")
                    .select(pl.col("scan").cast(pl.Int64), "precursor_mz", "adduct", "mode", "high_res")
                    .join(slots.lazy(), on="scan", how="semi").sort("scan").collect())
        if (not slots["scan"].equals(metadata["scan"]) or (len(slots) and slots["scan"].max() + 1 >= len(self.off))
                or self.mz.ndim != 1 or self.mz.shape != self.intensity.shape or self.off.ndim != 1
                or not len(self.off) or self.off.dtype.kind not in "iu"
                or self.off[0] != 0 or self.off[-1] != len(self.mz)):
            raise ValueError("formula selector scan ordinals do not resolve in the signed raw arrays")
        self.metadata = metadata
        self.slots = metadata["scan"].to_numpy()

    def bag(self, ordinals: list[int], scan_type: type) -> list:
        if not ordinals:
            return []
        metadata = self.metadata[np.searchsorted(self.slots, ordinals)]
        scans = []
        for scan, precursor, adduct, mode, high_res in metadata.iter_rows():
            start, stop = self.off[scan : scan + 2]
            if not 0 <= start <= stop <= len(self.mz):
                raise ValueError("invalid raw peak slice in the signed acquisition")
            polarity = {"positive": 1, "negative": -1}.get(mode, 0)
            scans.append(scan_type(self.mz[start:stop], self.intensity[start:stop],
                                   float("nan") if precursor is None else precursor,
                                   adduct or "", polarity=polarity, high_res=bool(high_res)))
        return scans


def _index(index: Path, stock: Path, inputs: Inputs) -> tuple[np.ndarray, np.ndarray]:
    archive = json.loads(inputs.bind(stock, STOCK_FEATURE_SHA).read_text())
    files = {role: inputs.bind(check_unsealed(index / name), archive["inputs"][role])
             for role, name in INDEX_FILES.items()}
    masses, formulas = (np.load(files[role], mmap_mode="r", allow_pickle=False)
                        for role in ("native_mass", "native_formula"))
    if masses.ndim != 1 or formulas.shape != (len(masses), len(ELEMENTS)):
        raise ValueError("native formula index has the wrong mass/count geometry")
    return masses, formulas


def feature_blocks(queries, raw, scan_type, make_scorer, formulas, feature_names, *, override: bool, workers: int):
    @lru_cache(maxsize=32768)
    def formula_name(group: int) -> str:
        return hill({e: int(n) for e, n in zip(ELEMENTS, formulas[group], strict=True) if n})

    query_columns = ["qid", "spectra"]
    if override:
        query_columns.append("query_mass")
    contexts = local()

    def score_chunk(chunk):
        if not hasattr(contexts, "scorer"):
            contexts.scorer = make_scorer()
        qids, names, features = [], [], []
        for qid, ordinals, *mass in chunk.iter_rows():
            if override and mass[0] is None:
                continue
            groups, values = contexts.scorer.score(raw.bag(ordinals, scan_type), neutral_mass=mass[0] if override else None)
            if (groups.ndim != 1 or not np.issubdtype(groups.dtype, np.integer)
                    or values.shape != (len(groups), len(feature_names)) or np.any(np.isinf(values))
                    or (len(groups) and (groups.min() < 0 or groups.max() >= len(formulas)))):
                raise ValueError("formula selector scorer changed its group or feature geometry")
            if not len(groups):
                continue
            formulas_here = [formula_name(int(group)) for group in groups]
            if len(set(formulas_here)) != len(formulas_here):
                raise ValueError("formula selector emitted duplicate formula hypotheses")
            qids.extend([qid] * len(groups))
            names.extend(formulas_here)
            features.append(values)
        if not features:
            return None
        values = np.concatenate(features).astype(np.float32, copy=False)
        return pl.DataFrame({"qid": np.asarray(qids, dtype=np.int64), "formula": names,
                             **{name: values[:, i] for i, name in enumerate(feature_names)}}).sort("qid", "formula")

    chunks = iter(queries.select(query_columns).iter_slices(WORK_CHUNK))
    if workers == 1:
        for chunk in chunks:
            block = score_chunk(chunk)
            if block is not None:
                yield block
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(score_chunk, chunk) for chunk in next(batched(chunks, 2 * workers), ()))
        for chunk in chunks:
            block = pending.popleft().result()
            pending.append(pool.submit(score_chunk, chunk))
            if block is not None:
                yield block
        for future in pending:
            block = future.result()
            if block is not None:
                yield block


def profile_sample(roster: pl.DataFrame, raw: RawScans, count: int) -> tuple[pl.DataFrame, list[dict]]:
    """Take proportional systematic samples of measured mass and scan count strata."""
    meta = raw.metadata.select("scan", "precursor_mz", "adduct")
    valid = []
    for adduct, block in meta.partition_by("adduct", as_dict=True, include_key=False).items():
        ion = parse_adduct(adduct[0]) if adduct[0] else None
        if ion is not None and ion.charge:
            valid.append(block.with_columns(
                neutral=pl.col("precursor_mz") * (abs(ion.charge) / ion.n_mol) + ion.neutral_mass(0.),
            ).select("scan", "neutral"))
    mass = pl.concat(valid) if valid else pl.DataFrame(schema={"scan": pl.Int64, "neutral": pl.Float64})
    by_query = (roster.select("qid", scan="spectra").explode("scan", empty_as_null=False)
                .join(mass, on="scan", how="inner", validate="1:1")
                .filter(pl.col("neutral").is_finite() & (pl.col("neutral") > 0))
                .group_by("qid").agg(neutral=pl.col("neutral").median()))
    strata = (roster.join(by_query, on="qid", how="left", validate="1:1")
              .with_columns(n_scans=pl.col("spectra").list.len(),
                            mass_50da=(pl.col("neutral") / 50.).floor().cast(pl.Int64))
              .sort("n_scans", "mass_50da", "qid"))
    rows = ((np.arange(count) + .5) * len(roster) / count).astype(np.int64)
    chosen = strata[rows]
    key = ["n_scans", "mass_50da"]
    census = (strata.group_by(key).len(name="owners").join(chosen.group_by(key).len(name="sampled"),
                                                         on=key, how="left", nulls_equal=True)
              .with_columns(pl.col("sampled").fill_null(0)).sort(key))
    return chosen.select(roster.columns).sort("qid"), census.to_dicts()


def _warm(queries, scans, scan_type, make_scorer):
    at = process_time()
    scorer = make_scorer()
    for ordinals in queries["spectra"].head(16).to_list():
        groups, _ = scorer.score(scans.bag(ordinals, scan_type))
        if len(groups):
            break
    return process_time() - at


def _timed_sample(selected, scans, scan_type, make_scorer, formulas, feature_names, workers):
    widths = selected.select("qid", scan_count=pl.col("spectra").list.len())
    start_cpu, start_wall = process_time(), monotonic()
    rows = covered = candidate_scan_pairs = adduct_formula_observations = 0
    digest = hashlib.sha256()
    for block in feature_blocks(selected, scans, scan_type, make_scorer, formulas, feature_names,
                                override=False, workers=workers):
        rows += len(block)
        covered += block["qid"].n_unique()
        digest.update(receipt.frame_digest(block.drop("formula")).encode())
        digest.update("\0".join(block["formula"]).encode())
        counts = block.join(widths, on="qid", validate="m:1")
        candidate_scan_pairs += counts["scan_count"].sum()
        adduct_formula_observations += counts.select(
            (pl.col("adduct_scan_support") * pl.col("scan_count")).round(0).sum(),
        ).item()
    cpu_s, wall_s = process_time() - start_cpu, monotonic() - start_wall
    return {
        "sampled_scored_queries": covered, "sampled_rows": rows,
        "sampled_candidate_scan_pairs_upper_bound": candidate_scan_pairs,
        "sampled_adduct_formula_observations": int(adduct_formula_observations),
        "sampled_cpu_s": cpu_s, "sampled_wall_s": wall_s, "feature_digest": digest.hexdigest(),
    }


def _profile(roster, scans, scan_type, make_scorer, formulas, feature_names, profile_owners, workers):
    selected, strata = profile_sample(roster, scans, profile_owners)
    first_owner_cpu_s = _warm(selected, scans, scan_type, make_scorer)
    serial = _timed_sample(selected, scans, scan_type, make_scorer, formulas, feature_names, 1)
    parallel = (_timed_sample(selected, scans, scan_type, make_scorer, formulas, feature_names, workers)
                if workers > 1 else serial)
    if serial["feature_digest"] != parallel["feature_digest"]:
        raise ValueError("parallel formula extraction changed exact sample features")
    ratio = len(roster) / len(selected)
    return parallel | {
        "sampled_queries": len(selected), "sampled_scans": selected["spectra"].list.len().sum(),
        "sample_digest": receipt.frame_digest(selected.select("qid")), "strata": strata,
        "first_owner_cpu_s": first_owner_cpu_s, "serial_baseline": serial,
        "wall_speedup": serial["sampled_wall_s"] / parallel["sampled_wall_s"],
        "projected_lane_cpu_s": parallel["sampled_cpu_s"] * ratio,
        "projected_lane_wall_s": parallel["sampled_wall_s"] * ratio,
        "projected_lane_rows": round(parallel["sampled_rows"] * ratio),
    }


def build(queries: Path, queries_sha256: str, role_receipt: Path, role_sha256: str, lane: str, out: Path,
          index: Path = Path("data/e2s/isomers"), stock_archive: Path = STOCK_FEATURE_ARCHIVE,
          ppm: float = 20., profile_owners: int | None = None, workers: int = 1) -> dict:
    from casmi.specworld.formula_selector import FEATURE_NAMES, QueryScorer, Scan

    queries, role_receipt, out, index, stock_archive = map(check_unsealed, (queries, role_receipt, out, index, stock_archive))
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    role_file = inputs.bind(role_receipt, role_sha256)
    role = json.loads(role_file.read_text())
    raw, physical, query_proof, count, rebound = physical_role(queries, role_file, role, lane)
    inputs.bind(queries, queries_sha256)
    inputs.bind(queries, query_proof)
    if _snapshot(raw, rebound) != physical:
        raise ValueError("formula selector physical source changed before inference")
    if not np.isfinite(ppm) or ppm <= 0:
        raise ValueError("formula selector needs a finite positive mass window")
    if not 1 <= workers <= min(grant(), 4) or workers > 1 and role["format"] != RECIPIENT_FORMAT:
        raise ValueError("formula selector parallel workers require a V4 role and granted CPU slots")
    if profile_owners is not None and (role["format"] != RECIPIENT_FORMAT
                                       or not 300 <= profile_owners <= min(1000, count)):
        raise ValueError("a V4-only diagnostic profile needs 300–1,000 owners from one signed fit fold")
    override = lane == "w1-legacy-mass"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "sealed"
        stage.mkdir()
        roster = open_queries(queries, count)
        if override and "query_mass" not in roster.columns:
            raise ValueError("the legacy-mass lane must bind explicit query mass overrides")
        scans = RawScans(raw, roster)
        masses, formulas = _index(index, stock_archive, inputs)
        def make_scorer():
            return QueryScorer(masses, formulas, ppm=ppm)

        common = {
            "lane": lane, "feature_names": list(FEATURE_NAMES), "feature_scope": "label-free-deterministic",
            "ppm": ppm, "workers": workers, "neutral_window": "signed_query_mass" if override else "measured_acquisitions",
            "queries": len(roster), "inputs": inputs.digests, "role_receipt": str(role_file),
            "query_roster": str(queries), "physical_source": {"raw": str(raw), "files": physical},
            "source": receipt.source_digests(), "versions": receipt.versions(),
        }
        if profile_owners is not None:
            result = _profile(roster, scans, Scan, make_scorer, formulas, FEATURE_NAMES, profile_owners, workers)
            if _snapshot(raw, rebound) != physical:
                raise ValueError("formula selector physical source changed during profiling")
            report = common | {"format": PROFILE_FORMAT, "usage": scope.report()} | result
            receipt.write(out, report)
            return report
        arrow = pl.DataFrame(schema={"qid": pl.Int64, "formula": pl.String,
                                     **dict.fromkeys(FEATURE_NAMES, pl.Float32)}).to_arrow().schema
        rows = owners = 0
        first_owner_cpu_s = _warm(roster, scans, Scan, make_scorer) if workers > 1 else 0.
        blocks = feature_blocks(roster, scans, Scan, make_scorer, formulas, FEATURE_NAMES,
                                override=override, workers=workers)
        with pq.ParquetWriter(stage / "features.parquet", arrow, compression="zstd") as writer:
            for group in batched(blocks, WRITE_CHUNKS):
                block = pl.concat(group)
                writer.write_table(block.to_arrow())
                rows += len(block)
                owners += block["qid"].n_unique()
        roster.write_parquet(stage / "queries.parquet")
        if _snapshot(raw, rebound) != physical:
            raise ValueError("formula selector physical source changed during inference")
        report = common | {
            "format": FORMAT, "scored_queries": owners, "rows": rows, "first_owner_cpu_s": first_owner_cpu_s,
            "usage": scope.report(),
            "outputs": {name: receipt.file_digest(stage / name) for name in ("features.parquet", "queries.parquet")},
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queries", "role-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("queries-sha256", "role-sha256", "lane"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--index", type=Path, default=Path("data/e2s/isomers"))
    parser.add_argument("--stock-archive", type=Path, default=STOCK_FEATURE_ARCHIVE)
    parser.add_argument("--ppm", type=float, default=20.)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profile-owners", type=int, help="V4-only stratified sample; --out is a JSON cost report")
    result = build(**vars(parser.parse_args()))
    print({key: result[key] for key in ("lane", "queries", "rows", "sampled_queries", "sampled_cpu_s")
           if key in result}, flush=True)


if __name__ == "__main__":
    main()
