"""Measure precursor-matched GeMS hits and matched-query species discrimination."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads

from casmi import usage
from casmi.chem import parse_adduct
from casmi.data.mirrors import ICOS as COPY_COS
from casmi.data.mirrors import TOL as COPY_ION_TOL
from casmi.studies.netseed import modified_cosine

ROOT = Path("data")
GE = ROOT / "raw/gems"
SHARDS = (GE / "GeMS_C.0.hdf5", GE / "GeMS_A1_DreaMS_rand500k.hdf5")
EVAL = ROOT / "eval_lists/v1"
CORPUS = ROOT / "corpus"
TAXA = ROOT / "tmp/aligned_20261116/agents/collection-prior/taxa.parquet"
META = GE / "massive_metadata.tsv"
TOP = 16
PPM = 10e-6
ION_TOL = 0.01
COPY_PMZ_TOL = 0.02
PROCESSED_COPY_COS = 0.995
COS_THRESHOLDS = (0.80, 0.90)
MIN_MATCH = 4
MSV = re.compile(r"^MSV(\d{9})(?!\d)")
SCIENTIFIC = re.compile(r"^([A-Z][a-z]+)(?:[ -]([a-z][a-z-]+))?")
NON_SPECIES = {"sp", "spp", "cf", "aff", "uncultured", "bacterium", "metagenome"}
DENIED = re.compile(r"\b(?:nist|metabobase|mzcloud|wiley|proprietary)\b", re.IGNORECASE)
SOURCE = re.compile(
    r"\b(?:enveda|massbank|mona|riken|ms[ -]?dial|pluskal|spectraverse|masaryk)\b"
    r"|(?:reference|gnps) (?:spectra|spectral|compound) librar(?:y|ies)",
    re.IGNORECASE,
)
SOURCE_PROVENANCE = re.compile(
    r"\b(?:from|derived from|provided by|downloaded from|reprocessed from) "
    r"(?:the )?(?:enveda|massbank|mona|riken|ms[ -]?dial|pluskal|spectraverse|masaryk)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Dataset:
    title: str
    species: frozenset[str]
    genera: frozenset[str]
    exclusion: str | None


def msv_code(label: str) -> int:
    match = MSV.match(label)
    return int(match[1]) if match else -1


def msv_name(code: int) -> str:
    return f"MSV{code:09d}"


def taxonomy(parts: list[str]) -> tuple[frozenset[str], frozenset[str]]:
    """Use literal genus and binomial, dropping ranks or strain suffixes."""
    species, genera = set(), set()
    for part in parts:
        match = SCIENTIFIC.match(part.strip())
        if not match:
            continue
        genus, epithet = match.groups()
        genera.add(genus.casefold())
        if epithet and epithet not in NON_SPECIES:
            species.add(f"{genus} {epithet}".casefold())
    return frozenset(species), frozenset(genera)


def metadata(path: Path) -> dict[int, Dataset]:
    result = {}
    with path.open(encoding="utf-8", errors="replace", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            code = msv_code(row["dataset"] or "")
            title, description = row["title"] or "", row["description"] or ""
            if code < 0 or not title.strip():
                continue
            descriptors = (row["species_resolved"] or "", row["species"] or "")
            species, genera = taxonomy([part for field in descriptors for part in field.split("###")])
            exclusion = (
                "disallowed_source_mention" if DENIED.search(f"{title} {description}") else
                "eval_source_mention" if SOURCE.search(title) or SOURCE_PROVENANCE.search(description) else None
            )
            # Repeated metadata records may refine taxonomy but cannot erase an earlier exclusion.
            if previous := result.get(code):
                species |= previous.species
                genera |= previous.genera
                exclusion = previous.exclusion or exclusion
            result[code] = Dataset(title, species, genera, exclusion)
    return result


@njit(cache=True)
def top_fragments(mz, intensity, precursor):
    """Sixteen strongest positive fragments, sorted by m/z with unit L2 sqrt weights."""
    keep = (mz > 0) & (mz < precursor - 1.5) & (intensity > 0) & np.isfinite(intensity)
    masses, weights = mz[keep], intensity[keep]
    if len(masses) > TOP:
        top = np.argsort(-weights, kind="mergesort")[:TOP]
        masses, weights = masses[top], weights[top]
    order = np.argsort(masses, kind="mergesort")
    weights = np.sqrt(weights[order] / np.sum(weights)) if len(weights) else weights
    return masses[order], weights


@dataclass(frozen=True)
class Observations:
    precursor: np.ndarray
    qid: np.ndarray
    sid: np.ndarray
    charge: np.ndarray
    positive: np.ndarray
    raw_off: np.ndarray
    raw_mz: np.ndarray
    raw_i: np.ndarray
    top_mz: np.ndarray
    top_w: np.ndarray
    top_n: np.ndarray


def observation_meta(queries: pl.DataFrame) -> pl.DataFrame:
    scans = queries.select("qid", "pool", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "sid"})
    return (pl.scan_parquet(CORPUS / "spectra_store/meta.parquet").with_row_index("sid")
            .select("sid", "precursor_mz", "mode", "adduct")
            .filter(pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0))
            .join(scans.lazy(), on="sid")
            .with_columns(positive=((pl.col("mode") == "positive") & pl.col("pool").is_in(["np", "pub"])).fill_null(False))
            .sort("precursor_mz", "sid", "qid").collect())


def observations(queries: pl.DataFrame) -> Observations:
    store = CORPUS / "spectra_store"
    meta = observation_meta(queries)
    sid = meta["sid"].to_numpy()
    precursor = meta["precursor_mz"].to_numpy()
    off, store_mz, store_i = (np.load(store / f"{name}.npy", mmap_mode="r")
                              for name in ("peak_off", "mz", "intensity"))
    raw_mz, raw_i, bounds = [], [], [0]
    top_mz, top_w = (np.zeros((len(sid), TOP)) for _ in range(2))
    top_n = np.zeros(len(sid), np.int32)
    for row, (index, pmz) in enumerate(zip(sid, precursor, strict=True)):
        span = slice(off[index], off[index + 1])
        mz, weights = store_mz[span], store_i[span]
        use = (mz > 0) & np.isfinite(mz) & (weights > 0) & np.isfinite(weights)
        mz, weights = mz[use], weights[use].astype(np.float64)
        order = np.argsort(mz, kind="stable")
        mz, weights = mz[order], weights[order]
        mass, weight = top_fragments(mz, weights, pmz)
        top_mz[row, :len(mass)], top_w[row, :len(mass)] = mass, weight
        top_n[row] = len(mass)
        norm = np.linalg.norm(weights)
        raw_mz.append(mz)
        raw_i.append(weights / norm if norm else weights)
        bounds.append(bounds[-1] + len(mz))
    charges = [parse_adduct(name) if name else None for name in meta["adduct"]]
    return Observations(precursor, meta["qid"].to_numpy(), sid,
                        np.array([abs(ad.charge) if ad else 0 for ad in charges], np.int16),
                        meta["positive"].to_numpy(),
                        np.array(bounds, np.int64), np.concatenate(raw_mz), np.concatenate(raw_i),
                        top_mz, top_w, top_n)


@njit(cache=True)
def exact_copy(mz_a, norm_i_a, mz_b, i_b):
    if len(mz_a) < MIN_MATCH or len(mz_a) != len(mz_b):
        return False
    dot, norm = 0.0, 0.0
    for k in range(len(mz_a)):
        if abs(mz_a[k] - mz_b[k]) > COPY_ION_TOL:
            return False
        dot += norm_i_a[k] * i_b[k]
        norm += i_b[k] * i_b[k]
    return norm > 0 and dot >= COPY_COS * np.sqrt(norm)


@njit(cache=True)
def processed_copy(mz_a, w_a, mz_b, w_b):
    if len(mz_a) != TOP or len(mz_b) != TOP:
        return False
    dot = 0.0
    for k in range(TOP):
        if abs(mz_a[k] - mz_b[k]) > COPY_ION_TOL:
            return False
        dot += w_a[k] * w_b[k]
    return dot >= PROCESSED_COPY_COS


@njit(cache=True, parallel=True)
def score_rows(peaks, pmz, charge, rows, lo, hi, off, qprec, qcharge, qpositive,
               raw_off, raw_mz, raw_i, top_mz, top_w, top_n):
    """Return only high-score or copy pairs from the per-block precursor windows."""
    score = np.full(off[-1], -1.0, np.float64)
    copy = np.zeros(off[-1], np.uint8)
    for g in prange(len(rows)):
        row = rows[g]
        gmz, gi = peaks[row, 0], peaks[row, 1]
        valid = (gmz > 0) & np.isfinite(gmz) & (gi > 0) & np.isfinite(gi)
        gmz, gi = gmz[valid], gi[valid]
        order = np.argsort(gmz, kind="mergesort")
        gmz, gi = gmz[order], gi[order]
        mz, w = top_fragments(gmz, gi, pmz[row])
        for q in range(lo[g], hi[g]):
            p = off[g] + q - lo[g]
            charge_agrees = charge[row] <= 0 or qcharge[q] == 0 or charge[row] == qcharge[q]
            start, stop = raw_off[q], raw_off[q + 1]
            n = top_n[q]
            qmz, qw = top_mz[q, :n], top_w[q, :n]
            delta = abs(qprec[q] - pmz[row])
            if delta <= COPY_PMZ_TOL:
                if exact_copy(raw_mz[start:stop], raw_i[start:stop], gmz, gi):
                    copy[p] = 1
                elif processed_copy(qmz, qw, mz, w):
                    copy[p] = 2
            if qpositive[q] and charge_agrees and delta <= qprec[q] * PPM and n >= MIN_MATCH and len(mz) >= MIN_MATCH:
                value, matches = modified_cosine(qmz, qw, mz, w, 0.0, ION_TOL)
                if matches >= MIN_MATCH and value >= COS_THRESHOLDS[0]:
                    score[p] = value
    return score, copy


def search_windows(precursor: np.ndarray, query_pmz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width = np.maximum(COPY_PMZ_TOL, precursor * PPM / (1 - PPM))
    low = np.searchsorted(query_pmz, precursor - width, side="left")
    high = np.searchsorted(query_pmz, precursor + width, side="right")
    return low, high


def scan(path, observed, datasets, stride):
    import h5py

    hits, copies = {}, {}
    counts = defaultdict(int)
    timing = defaultdict(float)
    with h5py.File(path, "r") as file:
        spec, names = file["spectrum"], file["name"].astype("T")
        storage_rows = spec.chunks[0]
        peaks = np.empty((storage_rows, 2, spec.shape[2]), np.float64)
        precursor, charge = file["precursor_mz"], file["charge"]
        for start in range(0, len(spec), storage_rows * stride):
            stop = min(start + storage_rows, len(spec))
            t0 = time.process_time()
            pmz = precursor[start:stop].astype(np.float64)
            low, high = search_windows(pmz, observed.precursor)
            rows = np.flatnonzero(high > low)
            counts["rows_screened"] += len(pmz)
            counts["precursor_candidate_rows"] += len(rows)
            timing["precursor_cpu_s"] += time.process_time() - t0
            if not len(rows):
                continue
            t0 = time.process_time()
            slab_names = names[start:stop]
            ids = np.array([msv_code(s) for s in slab_names[rows]], np.int32)
            admitted = []
            for i in ids:
                dataset = datasets.get(int(i))
                reason = "unattributed" if dataset is None else dataset.exclusion
                admitted.append(reason is None)
                if reason is not None:
                    counts[f"withheld_{reason}_candidate_rows"] += 1
            admit = np.asarray(admitted, dtype=bool)
            rows, ids = rows[admit], ids[admit]
            timing["name_cpu_s"] += time.process_time() - t0
            counts["admitted_candidate_rows"] += len(rows)
            if not len(rows):
                continue
            t0 = time.process_time()
            # A full native slab avoids repeatedly inflating its column-aligned DEFLATE chunks.
            spec.read_direct(peaks[:len(pmz)], source_sel=np.s_[start:stop, :, :])
            charges = charge[start:stop]
            timing["peak_hdf5_cpu_s"] += time.process_time() - t0
            counts["peak_rows_decoded"] += len(pmz)
            t0 = time.process_time()
            lo, hi = low[rows], high[rows]
            offsets = np.concatenate((np.zeros(1, np.int64), np.cumsum(hi - lo, dtype=np.int64)))
            score, copy = score_rows(peaks, pmz, charges, rows, lo, hi, offsets, observed.precursor, observed.charge, observed.positive,
                                     observed.raw_off, observed.raw_mz, observed.raw_i,
                                     observed.top_mz, observed.top_w, observed.top_n)
            counts["pairs_scored"] += len(score)
            keep = np.flatnonzero((score >= COS_THRESHOLDS[0]) | (copy != 0))
            g_rows = np.searchsorted(offsets, keep, side="right") - 1
            q_rows = lo[g_rows] + keep - offsets[g_rows]
            for p, g, q in zip(keep, g_rows, q_rows, strict=True):
                code, qid, sid = int(ids[g]), int(observed.qid[q]), int(observed.sid[q])
                row = start + int(rows[g])
                if copy[p]:
                    counts["copy_pairs"] += 1
                    copies.setdefault((code, int(copy[p])), (qid, sid, row))
                if score[p] >= COS_THRESHOLDS[0]:
                    counts["high_cosine_pairs"] += 1
                    key = qid, code
                    if key not in hits or score[p] > hits[key][0]:
                        hits[key] = float(score[p]), sid, row
            timing["score_cpu_s"] += time.process_time() - t0
    return hits, copies, dict(counts), dict(timing)


def taxonomy_candidates(queries: pl.DataFrame) -> pl.DataFrame:
    """One competition key per truth/rival comparison, joining known exact aliases."""
    truth = queries.select("qid", "mol_id", pl.col("key").alias("metric_key"), "formula")
    roster = (pl.scan_parquet(EVAL / "rows.parquet")
              .filter((pl.col("source") == "listed") & pl.col("qid").is_in(truth["qid"].implode()))
              .select("qid", "metric_key", "ik14", "formula")
              .join(truth.lazy().select("qid", "formula"), on=["qid", "formula"])
              .select("qid", "metric_key", "ik14"))
    native = (pl.scan_parquet(CORPUS / "structures.parquet").select("mol_id", "train_ik14s")
              .join(truth.lazy().select("qid", "mol_id", "metric_key"), on="mol_id")
              .explode("train_ik14s", empty_as_null=False)
              .select("qid", "metric_key", pl.col("train_ik14s").alias("ik14")))
    keys = truth.lazy().select("qid", "metric_key").with_columns(ik14=pl.col("metric_key"))
    aliases = (pl.concat([roster, native, keys]).unique(["qid", "metric_key", "ik14"])
               .sort("qid", "metric_key").collect(engine="streaming"))
    relevant = aliases["ik14"].unique().drop_nulls()
    taxa = (pl.scan_parquet(TAXA).select("ik14", "species", "genus")
            .filter(pl.col("ik14").is_in(relevant.implode())).collect(engine="streaming"))
    labels = {ik14: (species or (), genera or ()) for ik14, species, genera in taxa.iter_rows()}
    truths = dict(truth.select("qid", "metric_key").iter_rows())
    rows = []
    for (qid, metric_key), group in groupby(aliases.iter_rows(), itemgetter(0, 1)):
        species, genera = set(), set()
        for _, _, alias in group:
            if labels_for_alias := labels.get(alias):
                species.update(labels_for_alias[0])
                genera.update(labels_for_alias[1])
        rows.append((qid, metric_key, truths[qid], sorted(species), sorted(genera)))
    return pl.DataFrame(rows, schema={"qid": pl.Int64, "metric_key": pl.String, "truth": pl.String,
                                      "species": pl.List(pl.String), "genus": pl.List(pl.String)}, orient="row")


def score_candidate(candidate: frozenset[str], query_tags: set[str],
                    datasets: list[frozenset[str]]) -> float:
    # Query tags allow the common no-intersection path to avoid looking at every source.
    if not candidate.intersection(query_tags):
        return 0.0
    return sum(1.0 / len(tags) for tags in datasets if candidate.intersection(tags))


def auc_report(data: pl.DataFrame) -> dict:
    n = data.height
    if not n:
        return {"targets": 0, "pairs": 0, "macro_auc": None, "pair_weighted_auc": None}
    pairs = int(data["rivals"].sum())
    return {"targets": n, "pairs": pairs, "macro_auc": float(data["auc"].mean()),
            "pair_weighted_auc": float((data["auc"] * data["rivals"]).sum() / pairs)}


def summarize(queries, eligible, candidates, metadata_by_code, hits, copies):
    hit_by_query = defaultdict(dict)
    for (qid, code), item in hits.items():
        hit_by_query[qid][code] = item
    copies_by_type = {k: {code for code, flag in copies if k == flag} for k in (1, 2)}
    stages = {
        "metadata_screened": set(),
        "raw_copies_excluded": copies_by_type[1],
        "raw_and_top16_copies_excluded": copies_by_type[1] | copies_by_type[2],
    }
    all_coverage, all_auc, receipt = {}, {}, []
    for pool in ("np", "pub"):
        panel = queries.filter(pl.col("pool") == pool)
        ids = set(panel["qid"].to_list())
        all_coverage[pool] = {"queries": len(ids), "positive_eligible": len(ids & eligible)}
        pool_coverage = all_coverage[pool]
        for stage, excluded in stages.items():
            pool_coverage[stage] = {}
            for threshold in COS_THRESHOLDS:
                matched = [qid for qid in ids if any(
                    hit[0] >= threshold and code not in excluded for code, hit in hit_by_query[qid].items())]
                pool_coverage[stage][str(threshold)] = {
                    "hits": len(matched), "all_rate": len(matched) / len(ids),
                    "positive_rate": len(matched) / len(ids & eligible),
                }
        all_auc[pool] = {}
        for member in ("species", "genera"):
            rows = []
            for (qid,), group in candidates.filter(pl.col("qid").is_in(list(ids))).group_by("qid"):
                retained = [code for code in hit_by_query[qid] if code not in stages["raw_and_top16_copies_excluded"]]
                if not retained:
                    continue
                source_tags = [getattr(metadata_by_code[code], member) for code in retained]
                query_tags = set().union(*source_tags)
                truth, rivals = None, []
                for key, gt, species, genera in group.select("metric_key", "truth", "species", "genus").iter_rows():
                    tags = (taxonomy(species)[0] if member == "species"
                            else frozenset(g.casefold() for g in genera))
                    score = score_candidate(tags, query_tags, source_tags)
                    if key == gt:
                        truth = score
                    else:
                        rivals.append(score)
                if rivals and truth is not None:
                    # Each rivalry uses the same dataset order, but different terms may sum to the same rational.
                    diff = np.asarray(rivals) - truth
                    auc = float(np.mean((diff < -1e-12) + 0.5 * (np.abs(diff) <= 1e-12)))
                    rows.append((qid, len(rivals), auc, bool(query_tags), truth > 0, len(retained)))
            paired = pl.DataFrame(rows, schema={"qid": pl.Int64, "rivals": pl.Int64, "auc": pl.Float64,
                                                 "has_tags": pl.Boolean, "truth_match": pl.Boolean,
                                                 "datasets": pl.Int64}, orient="row")
            all_auc[pool][member] = {
                "all_hits_with_rivals": auc_report(paired), "tagged_hits_with_rivals": auc_report(paired.filter("has_tags")),
                "truth_matches": int(paired["truth_match"].sum()),
            }
            receipt.extend(paired.with_columns(pool=pl.lit(pool), rank=pl.lit(member)).to_dicts())
    return all_coverage, all_auc, receipt


def input_stamps(paths: tuple[Path, ...]) -> dict[str, dict]:
    stamps = {}
    for path in paths:
        stat = path.stat()
        stamps[str(path)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return stamps


def run(out: Path, stride: int):
    wall = time.monotonic()
    with usage.Scope() as scope:
        store = CORPUS / "spectra_store"
        source = input_stamps((*SHARDS, EVAL / "build.json", EVAL / "queries.parquet", EVAL / "rows.parquet",
                               META, TAXA, CORPUS / "structures.parquet",
                               *(store / name for name in ("meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy"))))
        q = pl.read_parquet(EVAL / "queries.parquet")
        obs = observations(q)
        datasets = metadata(META)
        hits, copies, shards = {}, {}, {}
        for path in SHARDS:
            shard_hits, shard_copies, counts, timing = scan(path, obs, datasets, stride)
            for key, best in shard_hits.items():
                if key not in hits or best[0] > hits[key][0]:
                    hits[key] = (*best, path.name)
            for key, witness in shard_copies.items():
                copies.setdefault(key, (*witness, path.name))
            shards[path.name] = {"counts": counts, "timing": timing}
            print(json.dumps({path.name: shards[path.name]}), flush=True)
        report = {
            "profile_stride": stride, "shards": shards, "inputs": source,
            "eval_acquisitions": len(obs.sid), "positive_np_pub_acquisitions": int(obs.positive.sum()),
            "metadata_datasets": len(datasets),
            "metadata_source_exclusions": {msv_name(code): {"why": item.exclusion, "title": item.title}
                                           for code, item in datasets.items() if item.exclusion},
        }
        if stride == 1:
            report["scan_usage"] = {"scope": scope.report(), "process": usage.process()}
            report["copy_witnesses"] = [
                {"dataset": msv_name(code), "type": kind, "qid": row[0], "sid": row[1], "row": row[2], "shard": row[3]}
                for (code, kind), row in sorted(copies.items())]
            pl.DataFrame([(qid, msv_name(code), *value) for (qid, code), value in sorted(hits.items())],
                         schema=["qid", "dataset", "cosine", "sid", "row", "shard"],
                         orient="row").write_parquet(out / "gems-hits.parquet")
            positive_qids = set(obs.qid[obs.positive].tolist())
            del obs
            report.update(score_retained(q, positive_qids, datasets, hits, copies, out))
        assert source == input_stamps(tuple(Path(p) for p in source)), "input changed during probe"
    report["usage"] = {"scope": scope.report(), "process": usage.process(), "wall_s": time.monotonic() - wall}
    (out / ("gems.json" if stride == 1 else "gems-profile.json")).write_text(json.dumps(report, indent=2) + "\n")


def score_retained(queries, positive_qids, datasets, hits, copies, out):
    focus = queries.filter(pl.col("pool").is_in(["np", "pub"]))
    excluded = {code for code, _ in copies}
    hit_qids = {qid for (qid, code), result in hits.items() if code not in excluded and result[0] >= COS_THRESHOLDS[0]}
    candidates = taxonomy_candidates(focus.filter(pl.col("qid").is_in(sorted(hit_qids))))
    coverage, auc, receipt = summarize(focus, positive_qids, candidates, datasets, hits, copies)
    pl.DataFrame(receipt).sort("pool", "rank", "qid").write_parquet(out / "gems-taxonomy.parquet")
    gate = (coverage["np"]["raw_and_top16_copies_excluded"]["0.8"]["all_rate"] >= 0.25
            and (auc["np"]["species"]["all_hits_with_rivals"]["macro_auc"] or 0.0) >= 0.80)
    return {"coverage": coverage, "auc": auc, "gate": gate, "candidate_metric_keys": candidates.height}


def rescore(out: Path):
    """Rebuild taxonomy against the exact recorded scan without opening either GeMS shard."""
    wall = time.monotonic()
    with usage.Scope() as scope:
        original = json.loads((out / "gems.json").read_text())
        source = original["inputs"]
        paths = tuple(Path(p) for p in source)
        if source != input_stamps(paths):
            raise ValueError("GeMS probe inputs changed since the original scan")
        hits = {(qid, msv_code(dataset)): (value, sid, row, shard)
                for qid, dataset, value, sid, row, shard in pl.read_parquet(out / "gems-hits.parquet").iter_rows()}
        copies = {(msv_code(x["dataset"]), x["type"]): (x["qid"], x["sid"], x["row"], x["shard"])
                  for x in original["copy_witnesses"]}
        queries = pl.read_parquet(EVAL / "queries.parquet")
        eligible = set(observation_meta(queries).filter("positive")["qid"].to_list())
        report = score_retained(queries, eligible, metadata(META), hits, copies, out)
        if source != input_stamps(paths):
            raise ValueError("GeMS probe inputs changed during taxonomy read")
    report["usage"] = {"scope": scope.report(), "process": usage.process(), "wall_s": time.monotonic() - wall}
    (out / "gems-rescore.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    phase = ap.add_mutually_exclusive_group()
    phase.add_argument("--profile-stride", default=1, type=int)
    phase.add_argument("--rescore", action="store_true")
    ap.add_argument("--threads", default=4, choices=range(1, 5), type=int)
    args = ap.parse_args()
    if args.profile_stride < 1:
        ap.error("--profile-stride must be positive")
    set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        rescore(args.out)
    else:
        run(args.out, args.profile_stride)


if __name__ == "__main__":
    main()
