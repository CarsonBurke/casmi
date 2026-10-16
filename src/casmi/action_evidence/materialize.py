"""CPU-only immutable observation cache; matching never occurs inside training epochs."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi.action_evidence.data import (
    load_groups,
    sha256,
    sparse_evidence,
    verify_spectrum_sources,
    write_json,
)
from casmi.chem import parse_adduct
from casmi.spectra import SpectrumStore

PEAK_CAP = 256
EDGE_DTYPE = np.dtype([("fragment", "<u2"), ("peak", "<u2"), ("ion", "u1"), ("error", "<f2")])


def retained_peaks(intensity, cap=PEAK_CAP):
    """Fixed intensity selection; ties retain original peak order."""
    return np.sort(np.argsort(-np.asarray(intensity), kind="stable")[:cap])


def observation_estimate(packet: Path, fragments: int) -> dict:
    queries, groups = load_groups(packet)
    acquisitions = sum(len(q["spectra"]) * len(groups[q["query_id"]]) for q in queries)
    spectra = len({spec for q in queries for spec in q["spectra"]})
    return {"candidate_acquisitions": acquisitions, "max_fragments": fragments,
            "evidence_bytes": acquisitions * fragments * 8 * 2,
            "candidate_offset_bytes": (sum(map(len, groups.values())) + 1) * 8,
            "edge_offset_bytes": (acquisitions + 1) * 8,
            "peak_node_and_original_index_bytes": spectra * PEAK_CAP * (4 * 4 + 1 + 4),
            "coo_edge_bytes_upper_bound": acquisitions * fragments * PEAK_CAP * EDGE_DTYPE.itemsize,
            "coo_planning_bytes_at_32_to_256_edges_per_pair": [acquisitions * e * EDGE_DTYPE.itemsize for e in (32, 256)],
            "array_files": 7, "whole_spectrum_in_summary": True, "bipartite_peak_cap": PEAK_CAP}


_WORKER = None


def _producer_binding():
    import numba

    from casmi import chem, spectra
    from casmi.action_evidence import data, runtime
    from casmi.forward import data as forward_data

    return {"modules": {name: sha256(Path(module.__file__)) for name, module in
                        (("data", data), ("runtime", runtime), ("chem", chem), ("spectra", spectra), ("forward_data", forward_data))},
            "materialize_sha256": sha256(Path(__file__)), "numpy": np.__version__,
            "numba": numba.__version__, "peak_cap": PEAK_CAP,
            "edge_dtype": EDGE_DTYPE.descr}


def _identity(value):
    import hashlib
    # JSON roundtrip also canonicalizes dtype tuples for persisted comparisons.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _checked_files(folder, files):
    for name, digest in files.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"observation checkpoint payload changed: {folder / name}")


def _checked_chunk(folder, result, acquisitions, fragments):
    if result["candidate_acquisitions"] != acquisitions or set(result["files"]) != {"evidence.npy", "edge_offsets.npy", "edges.bin"}:
        raise ValueError("observation chunk acquisition/file coverage differs")
    _checked_files(folder, result["files"])
    evidence = np.load(folder / "evidence.npy", mmap_mode="r")
    offsets = np.load(folder / "edge_offsets.npy", mmap_mode="r")
    if evidence.dtype != np.float16 or evidence.shape != (acquisitions, fragments, 8):
        raise ValueError("observation chunk evidence shape differs")
    if (offsets.dtype != np.int64 or offsets.shape != (acquisitions + 1,) or offsets[0] != 0
            or offsets[-1] != result["edge_count"] or (np.diff(offsets) < 0).any()
            or (folder / "edges.bin").stat().st_size != result["edge_count"] * EDGE_DTYPE.itemsize):
        raise ValueError("observation chunk edge coverage differs")


def _initialize_worker(packet, spectra_path, work, signature):
    from casmi.action_evidence.runtime import FrozenStore

    global _WORKER
    queries, _ = load_groups(packet)
    _WORKER = {"store": FrozenStore(packet), "spectra": SpectrumStore(spectra_path),
               "queries": {q["query_id"]: q for q in queries},
               "rows": pl.read_parquet(packet / "candidates.parquet").select("query_id", "smiles").rows(),
               "work": work, "signature": signature,
               "static": json.loads((work / "static/manifest.json").read_text()),
               "original_indices": np.load(work / "static/peak_original_index.npy", mmap_mode="r"),
               "valid": np.load(work / "static/peak_valid.npy", mmap_mode="r")}
    _WORKER["spec_index"] = {spec: i for i, spec in enumerate(_WORKER["static"]["spectrum_ids"])}


def _materialize_chunk(bounds):
    """One bounded row range; every completed range is independently recoverable."""
    import time

    started = time.monotonic()
    start, end = bounds
    ctx = _WORKER
    target = ctx["work"] / "chunks" / f"{start:09d}"
    if target.exists():
        result = json.loads((target / "manifest.json").read_text())
        if result["signature"] != ctx["signature"] or (result["start"], result["end"]) != bounds:
            raise ValueError("observation chunk belongs to different inputs/row range")
        count = sum(len(ctx["queries"][qid]["spectra"]) for qid, _ in ctx["rows"][start:end])
        _checked_chunk(target, result, count, ctx["store"].fragments)
        return result
    pending = target.with_suffix(".pending")
    pending.mkdir(parents=True, exist_ok=True)
    # Reopen only this producer's incomplete range; no published chunk is changed.
    rows = ctx["rows"][start:end]
    counts = [len(ctx["queries"][qid]["spectra"]) for qid, _ in rows]
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    values = np.lib.format.open_memmap(pending / "evidence.npy", mode="w+", dtype=np.float16,
                                       shape=(int(offsets[-1]), ctx["store"].fragments, 8))
    edge_offsets = np.zeros(int(offsets[-1]) + 1, np.int64)
    supported, coverage_sum = 0, 0.
    with (pending / "edges.bin").open("wb") as stream:
        for i, (qid, smiles) in enumerate(rows):
            molecule = ctx["store"].molecule(smiles, include_member=False, include_frozen=False)
            for a, spec in enumerate(ctx["queries"][qid]["spectra"]):
                flat = int(offsets[i] + a)
                edge_offsets[flat + 1] = edge_offsets[flat]
                if molecule is None or not ctx["static"]["source_valid"][str(spec)]:
                    continue
                spectra = ctx["spectra"]
                mz, intensity = spectra.peaks(spec)
                observed, edges = sparse_evidence(molecule["formulas"], molecule["masses"], mz, intensity,
                    spectra.meta["adduct"][spec], spectra.ce[spec], return_edges=True)
                values[flat, :len(observed)] = observed
                spec_row = ctx["spec_index"][spec]
                n = int(ctx["valid"][spec_row].sum())
                keep = ctx["original_indices"][spec_row, :n]
                inverse = np.full(len(mz), -1, np.int64)
                inverse[keep] = np.arange(n)
                retained = inverse[edges["peak"]] >= 0
                packed = np.empty(int(retained.sum()), EDGE_DTYPE)
                packed["fragment"] = edges["fragment"][retained]
                packed["peak"] = inverse[edges["peak"][retained]]
                packed["ion"] = edges["ion"][retained]
                packed["error"] = edges["error"][retained]
                stream.write(packed.tobytes())
                edge_offsets[flat + 1] += len(packed)
                coverage_sum += float(observed[:, 0].sum())
                supported += 1
        stream.flush()
        os.fsync(stream.fileno())
    values.flush()
    np.save(pending / "edge_offsets.npy", edge_offsets)
    result = {"signature": ctx["signature"], "start": start, "end": end,
              "candidate_acquisitions": int(offsets[-1]), "edge_count": int(edge_offsets[-1]),
              "supported": supported, "coverage_sum": coverage_sum,
              "elapsed_seconds": time.monotonic() - started,
              "files": {name: sha256(pending / name) for name in ("evidence.npy", "edge_offsets.npy", "edges.bin")}}
    write_json(pending / "manifest.json", result)
    os.rename(pending, target)
    return result


def _static_spectra(work, spectra, queries, signature):
    folder = work / "static"
    manifest = folder / "manifest.json"
    if manifest.exists():
        result = json.loads(manifest.read_text())
        if result["signature"] != signature:
            raise ValueError("observation spectrum checkpoint has different inputs")
        _checked_files(folder, result["files"])
        return result
    folder.mkdir(exist_ok=True)
    spec_ids = sorted({spec for q in queries for spec in q["spectra"]})
    nodes = np.lib.format.open_memmap(folder / "peaks.npy", mode="w+", dtype=np.float32,
                                     shape=(len(spec_ids), PEAK_CAP, 4))
    valid = np.lib.format.open_memmap(folder / "peak_valid.npy", mode="w+", dtype=bool,
                                     shape=(len(spec_ids), PEAK_CAP))
    indices = np.lib.format.open_memmap(folder / "peak_original_index.npy", mode="w+", dtype=np.int32,
                                       shape=(len(spec_ids), PEAK_CAP))
    source_valid, retained_intensity = {}, []
    for i, spec in enumerate(spec_ids):
        mz, intensity = spectra.peaks(spec)
        adduct = parse_adduct(spectra.meta["adduct"][spec])
        ok = (adduct is not None and adduct.n_mol == 1 and abs(adduct.charge) == 1
              and len(mz) > 0 and np.isfinite(mz).all() and np.isfinite(intensity).all()
              and np.all(intensity >= 0) and float(intensity.sum()) > 0
              and np.isfinite(spectra.precursor_mz[spec]) and spectra.precursor_mz[spec] > 0)
        source_valid[str(spec)] = bool(ok)
        if not ok:
            retained_intensity.append(0.)
            continue
        keep = retained_peaks(intensity)
        weights = np.sqrt(np.maximum(intensity, 0))
        weights /= max(float(weights.sum()), 1e-12)
        precursor = spectra.precursor_mz[spec]
        nodes[i, :len(keep)] = np.stack([mz[keep] / 1000, mz[keep] / max(precursor, 1),
                                        (precursor - mz[keep]) / 1000, weights[keep]], -1)
        valid[i, :len(keep)] = True
        indices[i, :len(keep)] = keep
        retained_intensity.append(float(weights[keep].sum()))
    for array in (nodes, valid, indices):
        array.flush()
    result = {"signature": signature, "spectrum_ids": spec_ids, "source_valid": source_valid,
              "retained_intensity_mean": float(np.mean(retained_intensity)) if spec_ids else 0.,
              "retained_intensity_min": float(np.min(retained_intensity)) if spec_ids else 0.,
              "files": {name: sha256(folder / name) for name in ("peaks.npy", "peak_valid.npy", "peak_original_index.npy")}}
    write_json(manifest, result)
    return result


def _lease_expired(started, seconds):
    import time

    return seconds is not None and time.monotonic() - started >= seconds


def materialize(packet: Path, spectra_path: Path, workers: int = 1, chunk_rows: int = 64,
                session_seconds: float | None = None):
    """Resume immutable row chunks inside a finite CPU lease, preserving all acquisitions.

    Returns ``status=resume`` only after publishing completed chunk checkpoints;
    another invocation with the same inputs continues. Workers use spawn so Polars
    threads or a caller's CUDA context are never inherited across fork.
    """
    import fcntl
    import multiprocessing as mp
    import shutil
    import time

    from casmi.action_evidence.runtime import FrozenStore

    if workers < 1 or chunk_rows < 1 or (session_seconds is not None and session_seconds <= 0):
        raise ValueError("positive workers, chunk rows and session duration required")
    started = time.monotonic()
    spectrum_sources = verify_spectrum_sources(packet, spectra_path)
    producer = json.loads(json.dumps(_producer_binding()))
    inputs = {"population_sha256": sha256(packet / "manifest.json"),
              "frozen_sha256": sha256(packet / "frozen/manifest.json"),
              "spectrum_sources": spectrum_sources, "producer": producer, "chunk_rows": chunk_rows}
    # Persisted bindings use JSON's canonical list representation for dtype tuples.
    inputs = json.loads(json.dumps(inputs))
    signature = _identity(inputs)
    folder, work = packet / "observations", packet / "observation_preparation"
    work.mkdir(exist_ok=True)
    with (work / "lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("observation preparation already has an active writer") from error
        queries, _ = load_groups(packet)
        store = FrozenStore(packet)
        store.verify()
        if folder.exists():
            existing = json.loads((folder / "manifest.json").read_text())
            if existing.get("preparation_inputs") != inputs:
                raise ValueError("completed observations belong to different inputs/producer")
            _checked_files(folder, existing["files"])
            return {"status": "complete", "manifest": existing}
        journal_path = work / "journal.json"
        if journal_path.exists():
            journal = json.loads(journal_path.read_text())
            if journal["inputs"] != inputs:
                raise ValueError("observation resume inputs/source binding changed")
        else:
            journal = {"inputs": inputs, "chunks": []}
            write_json(journal_path, journal)
        query_map = {q["query_id"]: q for q in queries}
        rows = pl.read_parquet(packet / "candidates.parquet")
        offsets = np.r_[0, np.cumsum([len(query_map[q]["spectra"]) for q in rows["query_id"]])].astype(np.int64)
        static = _static_spectra(work, SpectrumStore(spectra_path), queries, signature)
        bounds = [(a, min(a + chunk_rows, rows.height)) for a in range(0, rows.height, chunk_rows)]
        if len(journal["chunks"]) > len(bounds):
            raise ValueError("observation journal has excess chunks")
        for chunk, expected in zip(journal["chunks"], bounds, strict=False):
            if (chunk["start"], chunk["end"]) != expected or chunk["signature"] != signature:
                raise ValueError("observation journal row coverage differs")
            _checked_chunk(work / "chunks" / f"{chunk['start']:09d}", chunk,
                           int(offsets[chunk["end"]] - offsets[chunk["start"]]), store.fragments)
        remaining = bounds[len(journal["chunks"]):]
        if remaining and _lease_expired(started, session_seconds):
            return {"status": "resume", "completed_candidate_rows": bounds[len(journal["chunks"]) - 1][1] if journal["chunks"] else 0,
                    "total_candidate_rows": rows.height, "journal_sha256": sha256(journal_path)}
        with contextlib.ExitStack() as stack:
            if workers > 1 and remaining:
                pool = stack.enter_context(mp.get_context("spawn").Pool(workers, initializer=_initialize_worker,
                    initargs=(packet, spectra_path, work, signature)))
                results = pool.imap(_materialize_chunk, remaining, chunksize=1)
            else:
                _initialize_worker(packet, spectra_path, work, signature)
                results = map(_materialize_chunk, remaining)
            for chunk in results:
                journal["chunks"].append(chunk)
                write_json(journal_path, journal)
                if _lease_expired(started, session_seconds):
                    return {"status": "resume", "completed_candidate_rows": chunk["end"],
                            "total_candidate_rows": rows.height, "journal_sha256": sha256(journal_path)}
        # Publication verifies the actual consumed spectrum and frozen bytes again.
        if verify_spectrum_sources(packet, spectra_path) != spectrum_sources:
            raise ValueError("spectrum sources changed during materialization")
        load_groups(packet)
        store.verify()
        if (sha256(packet / "manifest.json") != inputs["population_sha256"]
                or sha256(packet / "frozen/manifest.json") != inputs["frozen_sha256"]
                or json.loads(json.dumps(_producer_binding())) != producer):
            raise ValueError("population/frozen/producer changed during materialization")
        stage = work / "final.pending"
        stage.mkdir(exist_ok=True)
        np.save(stage / "offsets.npy", offsets)
        values = np.lib.format.open_memmap(stage / "evidence.npy", mode="w+", dtype=np.float16,
                                          shape=(int(offsets[-1]), store.fragments, 8))
        edge_offsets = np.lib.format.open_memmap(stage / "edge_offsets.npy", mode="w+", dtype=np.int64,
                                               shape=(int(offsets[-1]) + 1,))
        position, edge_position = 0, 0
        with (stage / "edges.bin").open("wb") as stream:
            for chunk in journal["chunks"]:
                source = work / "chunks" / f"{chunk['start']:09d}"
                _checked_chunk(source, chunk, int(offsets[chunk["end"]] - offsets[chunk["start"]]), store.fragments)
                count = chunk["candidate_acquisitions"]
                values[position:position + count] = np.load(source / "evidence.npy", mmap_mode="r")
                edge_offsets[position:position + count + 1] = np.load(source / "edge_offsets.npy", mmap_mode="r") + edge_position
                with (source / "edges.bin").open("rb") as incoming:
                    shutil.copyfileobj(incoming, stream, length=8 << 20)
                _checked_files(source, chunk["files"])
                position += count
                edge_position += chunk["edge_count"]
            stream.flush()
            os.fsync(stream.fileno())
        if position != int(offsets[-1]):
            raise ValueError("observation final acquisition coverage differs")
        if not journal["chunks"]:
            edge_offsets[0] = 0
        values.flush()
        edge_offsets.flush()
        for name in static["files"]:
            shutil.copyfile(work / "static" / name, stage / name)
        _checked_files(stage, static["files"])
        supported = sum(c["supported"] for c in journal["chunks"])
        files = ("offsets.npy", "evidence.npy", "peaks.npy", "peak_valid.npy", "peak_original_index.npy",
                 "edge_offsets.npy", "edges.bin")
        manifest = {"schema": "sparse-fragment-observations-v1", "preparation_inputs": inputs,
            "population_sha256": inputs["population_sha256"], "frozen_sha256": inputs["frozen_sha256"],
            "spectrum_sources_verified_before_and_after": spectrum_sources,
            "files": {name: sha256(stage / name) for name in files}, "spectrum_ids": static["spectrum_ids"],
            "peak_cap": PEAK_CAP, "edge_count": edge_position, "edge_bytes": edge_position * EDGE_DTYPE.itemsize,
            "peak_retained_sqrt_intensity_mean": static["retained_intensity_mean"],
            "peak_retained_sqrt_intensity_min": static["retained_intensity_min"],
            "unsupported_or_invalid_source_acquisitions": [int(s) for s, valid in static["source_valid"].items() if not valid],
            "candidate_acquisitions": int(offsets[-1]), "supported_candidate_acquisitions": supported,
            "mean_retained_matched_intensity": sum(c["coverage_sum"] for c in journal["chunks"]) / max(supported, 1),
            "acquisition_valid": {q["query_id"]: [static["source_valid"][str(s)] for s in q["spectra"]] for q in queries},
            "estimate": observation_estimate(packet, store.fragments),
            "ambiguity": "each observed peak weight divided across distinct matching atom-fragment rows"}
        write_json(stage / "manifest.json", manifest)
        os.rename(stage, folder)
        return {"status": "complete", "manifest": manifest}


class ObservationStore:
    def __init__(self, packet: Path):
        self.folder = packet / "observations"
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        if self.manifest["population_sha256"] != sha256(packet / "manifest.json"):
            raise ValueError("observations belong to another population")
        if self.manifest["frozen_sha256"] != sha256(packet / "frozen/manifest.json"):
            raise ValueError("observations belong to another frozen chemistry cache")
        rows = pl.read_parquet(packet / "candidates.parquet")
        self.index = {(row["query_id"], row["smiles"]): i for i, row in enumerate(rows.iter_rows(named=True))}
        self.offsets = np.load(self.folder / "offsets.npy", mmap_mode="r")
        self.values = np.load(self.folder / "evidence.npy", mmap_mode="r")
        self.edge_offsets = np.load(self.folder / "edge_offsets.npy", mmap_mode="r")
        edge_count = self.manifest["edge_count"]
        self.edges = (np.memmap(self.folder / "edges.bin", mode="r", dtype=EDGE_DTYPE)
                      if edge_count else np.empty(0, EDGE_DTYPE))
        self.peaks = np.load(self.folder / "peaks.npy", mmap_mode="r")
        self.peak_valid = np.load(self.folder / "peak_valid.npy", mmap_mode="r")
        self.spectrum_index = {spec: i for i, spec in enumerate(self.manifest["spectrum_ids"])}
        queries, _ = load_groups(packet)
        self.positions = {q["query_id"]: {spec: j for j, spec in enumerate(q["spectra"])} for q in queries}

    def verify(self):
        for name, expected in self.manifest["files"].items():
            if sha256(self.folder / name) != expected:
                raise ValueError(f"observation cache changed: {name}")

    def get(self, query_id, smiles, specs):
        i = self.index[query_id, smiles]
        base = self.offsets[i]
        positions = [self.positions[query_id][spec] for spec in specs]
        return self.values[base + np.asarray(positions)]

    def valid(self, query_id, specs):
        all_valid = self.manifest["acquisition_valid"][query_id]
        return [all_valid[self.positions[query_id][spec]] for spec in specs]

    def assignments(self, query_id, smiles, spec):
        i = self.index[query_id, smiles]
        flat = self.offsets[i] + self.positions[query_id][spec]
        return self.edges[self.edge_offsets[flat]:self.edge_offsets[flat + 1]]
