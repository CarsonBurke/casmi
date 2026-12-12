"""Portable current-main forward scores and gate-free W1 peak export in one GPU pass.

Call this API inside a queued GPU job. Chemistry uses the shared content-bound cache; inference is
compiled in native BF16, or FP16 on GPUs without native BF16. No archived study paths are read.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numba
import numpy as np
import polars as pl
import pyarrow as pa
import torch
from rdkit import rdBase
from torch.utils.data import DataLoader

from casmi import _moved, receipt
from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
from casmi.device import amp_dtype
from casmi.forward.data import BatchShape, Collator, item_costs
from casmi.forward.rag import shape_from
from casmi.forward.score import candidate_store, load_model
from casmi.forward.train import TrainConfig, fit_batch_shape, make_collator
from casmi.forward.transfer import (
    PackedPeaks,
    PeakExport,
    gate_free_density,
    peak_descriptors,
    peak_positions,
)
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore

KEYS = ["qid", "ik14"]
PUBLIC = (
    "scores.parquet",
    "cands.parquet",
    "queries.parquet",
    "dens.npy",
    "desc.npy",
    "w.npy",
    "max_peaks.txt",
)
# A model with a per-peak noise model (`ForwardConfig.noise_gate` "peak") also exports each candidate peak's
# bounded noise logit (float32, aligned with dens.npy): one value per query peak, repeated for every candidate.
NOISE = "noise.npy"
SCHEMA_VERSION = 1
HOST_TABLES = ("cands.parquet", "queries.parquet", "desc.npy", "w.npy", "max_peaks.txt")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _table_hash(table: pl.DataFrame) -> str:
    arrow = table.to_arrow()
    digest = hashlib.sha256(arrow.schema.serialize())
    # Storage chunk boundaries are not execution inputs. Canonicalize only a small slice at a time.
    for start in range(0, table.height, 8192):
        for batch in arrow.slice(start, 8192).combine_chunks().to_batches():
            digest.update(batch.serialize())
    return digest.hexdigest()


def validate_inputs(cands: pl.DataFrame, query_spectra: dict[int, list[int]], spectra) -> list[int]:
    """Validate only caller-owned inputs, retaining arbitrary integer qids and their encounter order."""
    if not set([*KEYS, "smiles"]) <= set(cands.columns):
        raise ValueError("candidates require qid, ik14 and smiles")
    if (
        not cands.schema["qid"].is_integer()
        or cands.schema["ik14"] != pl.String
        or cands.schema["smiles"] != pl.String
    ):
        raise ValueError("candidate qid must be integer and ik14/smiles must be strings")
    if cands.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("candidate inputs contain nulls")
    if cands.select(KEYS).n_unique() != cands.height:
        raise ValueError("duplicate candidate (qid, ik14) keys")
    qids = cands["qid"].unique(maintain_order=True).to_list()
    for qid in qids:
        if qid not in query_spectra:
            raise ValueError(f"query {qid} has no spectrum mapping")
        ids = query_spectra[qid]
        if not ids:
            raise ValueError(f"query {qid} has an empty spectrum list")
        if len(set(ids)) != len(ids):
            raise ValueError(f"query {qid} repeats a spectrum id")
        for sid in ids:
            if isinstance(sid, bool) or not isinstance(sid, int | np.integer) or not 0 <= sid < len(spectra):
                raise ValueError(f"query {qid} has an invalid spectrum id: {sid}")
    return qids


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "forward/predict.py",
        "forward/score.py",
        "forward/transfer.py",
        "forward/model.py",
        "forward/data.py",
        "forward/train.py",
        "forward/local.py",
        "forward/reductions.py",
        "forward/fragset.py",
        "forward/pooling.py",
        "fragments.py",
        "data/domains.py",
        "device.py",
        "cuda_graph.py",
        "batchbuf.py",
        "transformer.py",
        "molstore.py",
        "cache.py",
        "molgraph.py",
        "chem.py",
        "config.py",
        "spectra.py",
    )
    return {name: _file_hash(_moved.package_file(name, root)) for name in names}


def _spectrum_hash(spectra, ids: list[int]) -> str:
    digest = hashlib.sha256()

    def add(array):
        array = np.ascontiguousarray(array)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.view(np.uint8))

    digest.update(json.dumps(spectra.adducts.names).encode())
    for name in ("charge", "carrier_mass"):
        add(getattr(spectra.adducts, name))
    for sid in sorted(set(ids)):
        digest.update(str(sid).encode() + b":")
        for array in spectra.peaks(sid):
            add(array)
        for name in ("precursor_mz", "adduct_id", "lib_id", "domain_id", "ce"):
            add(np.asarray(getattr(spectra, name)[sid]))
    return digest.hexdigest()


def _query_binding(qids, queries):
    return _json_hash([[int(q), [int(s) for s in queries[q]]] for q in qids])


def _host_binding(cands, qids, queries, spectra):
    return {
        "candidates": _table_hash(cands.select(*KEYS, "smiles")),
        "query_spectra": _query_binding(qids, queries),
        "spectra": _spectrum_hash(spectra, [s for q in qids for s in queries[q]]),
        "sources": _source_hashes(),
    }


def _bindings(ckpt, host, precision):
    return {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": _file_hash(ckpt),
        **host,
        "precision": str(precision),
        "runtime": {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "numba": numba.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
            "rdkit": rdBase.rdkitVersion,
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
        },
    }


def _reuse(path: Path, bindings: dict) -> pl.DataFrame | None:
    if not path.exists():
        return None
    receipt = path / "complete.json"
    if not receipt.is_file():
        raise ValueError("existing peak export is incomplete; refusing to overwrite")
    meta = json.loads(receipt.read_text())
    if (
        meta.get("complete") is not True
        or meta.get("bindings") != bindings
        or set(meta.get("outputs", {})) - {NOISE} != set(PUBLIC)
    ):
        raise ValueError("peak export belongs to different inputs, source, runtime or precision")
    for name, digest in meta["outputs"].items():
        if _file_hash(path / name) != digest:
            raise ValueError(f"completed peak export payload changed: {name}")
    return pl.read_parquet(path / "scores.parquet")


def acquisition_plan(cands, mol_rows, supported, query_spectra, lengths, max_peaks, spectra_per_mol):
    """Use precisely the current score_items candidate/unit order; offsets never sort the inputs."""
    counts = np.zeros(cands.height, np.int64)
    acquisitions = np.zeros(cands.height, np.int64)
    templates = {}
    units, bases, positions = [], [], []
    peak_start = acquisition_start = 0
    for i, (qid, mol, ok) in enumerate(zip(cands["qid"], mol_rows, supported, strict=True)):
        if not ok:
            continue
        if qid not in templates:
            specs = list(query_spectra[qid])
            kept = np.minimum(lengths[specs], max_peaks)
            relative = np.r_[0, kept.cumsum()[:-1]]
            slots = np.arange(len(specs))
            # Every candidate in this bag uses the same immutable scan chunks.
            chunks = [slice(a, a + spectra_per_mol) for a in range(0, len(specs), spectra_per_mol)]
            templates[qid] = (int(kept.sum()), len(specs), [(specs[s], relative[s], slots[s]) for s in chunks])
        n_peaks, n_scans, chunks = templates[qid]
        counts[i], acquisitions[i] = n_peaks, n_scans
        for scans, relative_peaks, relative_scans in chunks:
            units.append((i, int(mol), scans))
            bases.append(peak_start + relative_peaks)
            positions.append(acquisition_start + relative_scans)
        peak_start += n_peaks
        acquisition_start += n_scans
    offsets, acquisition_offsets = np.r_[0, counts.cumsum()], np.r_[0, acquisitions.cumsum()]
    return counts, offsets, acquisitions, acquisition_offsets, units, bases, positions


def _sum_acquisitions(values, offsets):
    counts = np.diff(offsets)
    result = np.zeros(len(counts), np.float64)
    valid = counts > 0
    if valid.any():
        result[valid] = np.add.reduceat(values, offsets[:-1][valid])
    return result


def _query_arrays(path, cands, qids, queries, spectra, collator):
    counts = np.array([sum(len(collator.peaks(s)[0]) for s in queries[q]) for q in qids], np.int64)
    offsets = np.r_[0, counts.cumsum()]
    desc = np.lib.format.open_memmap(
        path / "desc.npy", mode="w+", dtype=np.float32, shape=(int(offsets[-1]), 4)
    )
    weights = np.lib.format.open_memmap(
        path / "w.npy", mode="w+", dtype=np.float64, shape=(int(offsets[-1]),)
    )
    pos = 0
    for q in qids:
        for sid in queries[q]:
            mz, intensity = collator.peaks(sid)
            if not len(mz):
                continue
            weight = intensity.astype(np.float64) ** collator.power
            precursor = float(spectra.precursor_mz[sid])
            if (
                not np.isfinite(mz).all()
                or not np.isfinite(intensity).all()
                or (intensity < 0).any()
                or not np.isfinite(weight).all()
                or weight.sum() <= 0
                or not np.isfinite(precursor)
                or precursor <= 0
            ):
                raise ValueError(f"query {q} spectrum {sid} has invalid peaks or precursor")
            end = pos + len(mz)
            descriptors = peak_descriptors(mz, intensity, precursor, collator.tol_ppm, collator.tol_abs)
            if not np.isfinite(descriptors).all():
                raise ValueError(f"query {q} spectrum {sid} has nonfinite peak descriptors")
            desc[pos:end] = descriptors
            weights[pos:end] = weight / weight.sum()
            pos = end
    desc.flush()
    weights.flush()
    pl.DataFrame(
        {"qid": pl.Series(qids, dtype=cands.schema["qid"]), "peak_off": offsets[:-1], "n_peaks": counts}
    ).write_parquet(path / "queries.parquet")
    return counts


def host_recipe(cfg: TrainConfig) -> dict:
    fields = ("architecture", "max_peaks", "intensity_power", "spectra_per_mol", "pair_budget",
              "shape_quantile", "row_len", "chunk_len", "edges_per_peak")
    return {name: getattr(cfg, name) for name in fields} | {
        "noise_gate": cfg.model.noise_gate, "rag": vars(cfg.rag)}


@dataclass(frozen=True)
class PeakPlan:
    shape: BatchShape | None
    offsets: np.ndarray
    acquisitions: np.ndarray
    supported: np.ndarray
    query_acquisitions: dict
    parts: int = 0  # the loader's collation parts (blocks), before any lease selects some of them


def lease_parts(parts: int, lease: tuple[int, int]) -> range:
    """Lease k of n takes the k-th contiguous slice of the parts (in packing order)."""
    k, n = lease
    if not 0 <= k < n:
        raise ValueError(f"lease {k} of {n}")
    return range(k * parts // n, (k + 1) * parts // n)


def host_inputs(path, cands, qids, queries, spectra, cfg, records, workers, *, shuffle_seed=None, lease=None):
    """The scorer's exact host collation and checked physical layout, independent of checkpoint weights.

    `shuffle_seed` packs the collation units in a seeded random order rather than physical (query) order. The shape
    is fitted on the physical order first (`BatchShape.fit` draws its own permutation), so it is unchanged; only
    which units share a block moves. Physical order packs alike neighbours, so every dimension takes turns binding
    and blocks run part full: shuffled, the donor roster's 1,178 blocks become 768. Outputs are placed by each
    unit's base and spectrum position, so they do not depend on the order. `lease` (k, n) yields only the k-th of
    n contiguous slices of the parts (`lease_parts`)."""
    store, mol_rows = records
    if (mol_rows.shape != (len(cands),) or mol_rows.dtype.kind not in "iu"
            or (mol_rows < 0).any() or (mol_rows >= len(store)).any()):
        raise ValueError("forward molecule rows must address the bound candidate store in physical input order")
    supported = store.status[mol_rows] != 2
    lengths = np.diff(spectra.peak_off)
    counts, offsets, acquisitions, _, units, bases, positions = acquisition_plan(
        cands, mol_rows, supported, queries, lengths, cfg.max_peaks, cfg.spectra_per_mol,
    )
    shape = None
    if units:
        costs = item_costs(store, lengths, [(m, s) for _, m, s in units], cfg.max_peaks)
        shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
        collator = make_collator(spectra, shape, cfg)
        if shuffle_seed is not None:
            order = np.random.default_rng(shuffle_seed).permutation(len(units))
            units, bases, positions = ([x[i] for i in order] for x in (units, bases, positions))
            costs = costs[order]
    else:
        collator = Collator(spectra, None, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    _query_arrays(path, cands, qids, queries, spectra, collator)
    layout = cands.select(KEYS).with_columns(
        pl.Series("peak_off", offsets[:-1]), pl.Series("n_peaks", counts)
    )
    layout.with_columns(
        pl.when(pl.col("n_peaks") > 0).then(pl.col(c)).alias(c) for c in ("peak_off", "n_peaks")
    ).write_parquet(path / "cands.parquet")
    (path / "max_peaks.txt").write_text(str(cfg.max_peaks))
    query_acquisitions = {
        str(q): {"spectra": len(queries[q]), "nonempty_spectra": sum(len(collator.peaks(s)[0]) > 0 for s in queries[q])}
        for q in qids
    }
    if not units:
        return PeakPlan(shape, offsets, acquisitions, supported, query_acquisitions), ()
    dataset = PackedPeaks(store, collator, units, costs, bases, positions)
    parts = len(dataset.parts)
    if lease is not None:
        dataset.completed_groups = set(range(parts)) - set(lease_parts(parts, lease))
    kwargs = {"num_workers": workers, "pin_memory": False}
    if workers:
        kwargs["prefetch_factor"] = 1
    loader = DataLoader(dataset, batch_size=None, **kwargs)
    return PeakPlan(shape, offsets, acquisitions, supported, query_acquisitions, parts), loader


def _staged_header(root, cands, queries):
    header = json.loads((root / "manifest.json").read_text())
    qids = validate_inputs(cands, queries, range(header["spectrum_rows"]))
    host = header["host"]
    if (header["format"] != 1 or host["candidates"] != _table_hash(cands)
            or host["query_spectra"] != _query_binding(qids, queries)
            or host["sources"] != _source_hashes()):
        raise ValueError("staged forward inputs do not match the roster, bags or source")
    return header


def _staged_inputs(root, path, header, n_candidates, cfg):
    if header["recipe"] != host_recipe(cfg):
        raise ValueError("staged forward inputs do not match the checkpoint packing recipe")
    for name in (*HOST_TABLES, "plan.npz"):
        source = root / name
        if receipt.file_digest(source) != header["outputs"][name]:
            raise ValueError(f"staged forward layout changed: {name}")
        if name in HOST_TABLES:
            shutil.copyfile(source, path / name)
    with np.load(root / "plan.npz", allow_pickle=False) as stored:
        shape = shape_from(header["shape"]) if header["shape"] else None
        plan = PeakPlan(shape, stored["offsets"], stored["acquisitions"], stored["supported"],
                        header["query_acquisitions"], header.get("parts", len(header["blocks"])))
    if (len(plan.supported) != n_candidates or len(plan.acquisitions) != n_candidates
            or len(plan.offsets) != n_candidates + 1 or bool(header["blocks"]) != (shape is not None)):
        raise ValueError("staged forward layout has inconsistent physical row counts")

    def batches():
        for i, expected in enumerate(header["blocks"]):
            block = root / "blocks" / f"{i:06d}.pt"
            stat = block.stat()
            if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != (
                    expected["bytes"], expected["mtime_ns"], expected["ctime_ns"]):
                raise ValueError(f"staged native forward block {i} changed after signing")
            yield torch.load(block, weights_only=True, mmap=True)

    return plan, batches()


class _ScoreAndPeaks(PeakExport):
    """Explicit tensor-body admission retains main's host checks under fullgraph compilation."""

    def __init__(self, model):
        super().__init__(model)
        hook = getattr(model, "_static_forward", None)
        self.tensor_body, self.validate_model = hook() if hook else (model.forward, None)

    def _validate(self, batch, *, amp_dtype=None):
        precision = amp_dtype
        if precision is None and torch.is_autocast_enabled("cuda"):
            precision = torch.get_autocast_dtype("cuda")
        if batch["peak_spec"].device.type != "cuda" or precision not in (torch.bfloat16, torch.float16):
            raise RuntimeError("peak inference requires compiled CUDA BF16 or FP16 autocast")
        if getattr(self.model, "pair_lse_backend", "scatter") != "scatter":
            raise ValueError("portable peak export requires the current scatter backend")
        if self.validate_model is not None:
            self.validate_model(batch, amp_dtype=precision)
        return ("scatter", precision)

    def _tensor(self, batch):
        out = self.tensor_body(batch)
        result = {
            "spec_ll": out["spec_ll"],
            "explained": out["explained"],
            "peak_dens": gate_free_density(out, batch, self.model),
        }
        if "peak_log_noise" in out:
            result["peak_noise"] = out["noise_gate"]
        return result

    def _static_forward(self):
        return self._tensor, self._validate

    def forward(self, batch):
        self._validate(batch)
        return self._tensor(batch)


# What a `.partial` export holds beside its payload: removed before it is published.
_SCRATCH = ("started.json", "written.npy", "spec_ll.npy", "spec_explained.npy", "acquisition_written.npy")


def _fsync_directory(path: Path) -> None:
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _write_durably(path: Path, record: dict) -> None:
    """Replace a JSON record atomically: written and synced beside it, renamed over it, the directory synced."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(record, indent=2))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _durable_files(path: Path, names):
    for name in names:
        with (path / name).open("rb") as stream:
            os.fsync(stream.fileno())


@torch.no_grad()
def forward_scores_with_peaks(
    ckpt: Path,
    cands: pl.DataFrame,
    query_spectra: dict[int, list[int]],
    spectra: SpectrumStore | None,
    workers: int,
    *,
    peaks: Path,
    records: tuple[MolStore, np.ndarray] | None = None,
    staged: Path | None = None,
    shuffle_seed: int | None = None,
    loader_workers: int | None = None,
    lease: tuple[int, int] | None = None,
    expected: dict | None = None,
) -> pl.DataFrame | None:
    """Return input-ordered current-main scalar scores and publish a complete W1 peak cache.

    Unsupported molecules have null scores and null candidate offsets/counts. Zero-observed-peak
    queries retain the model's scalar scores but an empty query layout (their readout is null).
    Existing complete exports may be reused only with identical inputs/code/runtime and payloads.
    Incomplete `.partial` directories are deliberately refused, never silently replaced, and resumed only by the
    next lease of the export that left them.
    `records` can provide a pre-bound molecule store. `staged` instead consumes prepared native batches
    and layouts without opening the source spectrum or molecule stores.

    `shuffle_seed` packs units in a seeded order (`host_inputs`; for `staged`, the order the slice was packed in);
    `loader_workers` (live collation only) overrides the loader's default of min(workers, 2); `lease` (k, n) splits
    the export over n calls, each scoring the k-th slice of the parts, collated live or read from a staged pack of
    that slice alone (`stage_slice`). Lease 0 starts the `.partial` export, lease k > 0 resumes the one lease k - 1 left (same
    bindings, protocol and part count, leases in order), and only lease n - 1 validates and publishes; the others
    return None. Every lease marks itself running in `started.json` before anything else, so one that died part way
    is never mistaken for finished: only a retry of that same lease resumes it, clearing what it had written (each
    position records the lease that wrote it, `written.npy`) and keeping the earlier leases' slices. `expected`
    ({"parts", "recipe"}), if given, is the caller's expected packing, checked before any scoring.
    """
    started = time.monotonic()
    ckpt, peaks = Path(ckpt), Path(peaks)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    if staged is not None and loader_workers is not None:
        raise ValueError("loader workers apply to live collation only")
    if lease is not None:
        lease_parts(0, lease)  # validates (k, n)
    cands = cands.select(*KEYS, "smiles")
    if staged is None:
        if spectra is None:
            raise ValueError("live forward collation requires a spectrum store")
        qids = validate_inputs(cands, query_spectra, spectra)
        host = _host_binding(cands, qids, query_spectra, spectra)
    else:
        if records is not None:
            raise ValueError("staged forward input already binds its molecule records")
        header = _staged_header(staged, cands, query_spectra)
        host = header["host"]
        if header.get("lease") != (None if lease is None else list(lease)) or header.get("shuffle_seed") != shuffle_seed:
            raise ValueError("the staged pack holds another slice or packing order than this lease")
    if not torch.cuda.is_available():
        raise RuntimeError("peak export requires a queued CUDA job; no CPU model fallback")
    precision = amp_dtype()
    bindings = _bindings(ckpt, host, precision)
    partial = peaks.with_name(peaks.name + ".partial")
    if (partial / "complete.json").is_file() and not peaks.exists():
        # an export that died between its receipt and its rename: finish publishing it (reuse checks every hash)
        for name in _SCRATCH:
            (partial / name).unlink(missing_ok=True)
        partial.rename(peaks)
        _fsync_directory(peaks.parent)
    if (cached := _reuse(peaks, bindings)) is not None:
        return cached
    protocol = None if lease is None else {"leases": lease[1], "shuffle_seed": shuffle_seed}
    # a lease resumes the export lease k - 1 left, or (a retry) the one it left itself part way
    resuming = lease is not None and partial.exists()
    mark = 1 if lease is None else lease[0] + 1  # what `written.npy` records for this call's positions
    if resuming:
        started_record = json.loads((partial / "started.json").read_text())
        if (started_record["bindings"] != bindings or started_record.get("protocol") != protocol
                or started_record.get("done", []) != list(range(lease[0]))
                or started_record.get("running") not in (None, lease[0])):
            raise ValueError(f"lease {lease[0]} of {lease[1]} has no matching export left by lease {lease[0] - 1}")
        retry = started_record.get("running") == lease[0]
        # the last lease's slice is durable and only its validation or publishing died: it is not scored again
        scored = retry and started_record.get("scored") == lease[0]
        started_record |= {"running": lease[0], "retries": started_record.get("retries", 0) + retry}
        _write_durably(partial / "started.json", started_record)
    elif partial.exists():
        raise ValueError("incomplete peak export .partial exists; inspect it before using a new output path")
    elif lease is not None and lease[0] > 0:
        raise ValueError(f"lease {lease[0]} of {lease[1]} has no matching export left by lease {lease[0] - 1}")
    else:
        retry = scored = False
        peaks.parent.mkdir(parents=True, exist_ok=True)
        partial.mkdir()
        started_record = {"bindings": bindings, "protocol": protocol, "done": [], "leases": [],
                          "running": None if lease is None else lease[0]}
        _write_durably(partial / "started.json", started_record)
    if staged is None:
        records = candidate_store(cands["smiles"].to_list(), workers) if records is None else records
        store, mol_rows = records
        if (mol_rows.shape != (len(cands),) or mol_rows.dtype.kind not in "iu"
                or (mol_rows < 0).any() or (mol_rows >= len(store)).any()):
            raise ValueError("forward molecule rows must address the bound candidate store in physical input order")
        has_model_inputs = bool((store.status[mol_rows] != 2).any())
    else:
        has_model_inputs = bool(header["blocks"])
    if has_model_inputs:
        model, cfg = load_model(ckpt, torch.device("cuda"))
    else:
        # Configuration loading is not neural execution; all-unusable inputs need no GPU model.
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = TrainConfig()
        apply_overrides(cfg, state["config"], ignore_unknown=True)
        del state
    if staged is None:
        loader_workers = min(workers, 2) if loader_workers is None else loader_workers
        plan, loader = host_inputs(partial, cands, qids, query_spectra, spectra, cfg, records, loader_workers,
                                   shuffle_seed=shuffle_seed, lease=lease)
    else:
        loader_workers = 0
        plan, loader = _staged_inputs(staged, partial, header, len(cands), cfg)
    if expected is not None and (expected["parts"] != plan.parts or expected["recipe"] != host_recipe(cfg)):
        raise ValueError("the packing differs from the caller's plan")
    if lease is not None:
        if started_record.get("parts", plan.parts) != plan.parts:
            raise ValueError("the resumed export packs a different number of parts")
        if "parts" not in started_record:
            started_record |= {"parts": plan.parts}
            _write_durably(partial / "started.json", started_record)
    shape, offsets, acquisitions, supported = plan.shape, plan.offsets, plan.acquisitions, plan.supported
    aoff = np.r_[0, acquisitions.cumsum()]
    # the arrays exist once a lease got as far as scoring (a retry of lease 0 may find none)
    reopen = resuming and (partial / "acquisition_written.npy").is_file()
    mode = "r+" if reopen else "w+"

    def array(name, dtype, n):
        if reopen:
            out = np.lib.format.open_memmap(partial / name, mode="r+")
            if out.dtype != dtype or out.shape != (n,):
                raise ValueError(f"the resumed export's {name} has another layout")
            return out
        return np.lib.format.open_memmap(partial / name, mode=mode, dtype=dtype, shape=(n,))

    density = array("dens.npy", np.float16, int(offsets[-1]))
    written = array("written.npy", np.uint8, len(density))
    per_peak = cfg.architecture != "local" and cfg.model.noise_gate == "peak"
    outputs = PUBLIC + ((NOISE,) if per_peak else ())
    noise = array(NOISE, np.float32, len(density)) if per_peak else None
    ll = array("spec_ll.npy", np.float64, int(aoff[-1]))
    explained = array("spec_explained.npy", np.float64, len(ll))
    acquisition_written = array("acquisition_written.npy", np.uint8, len(ll))
    if not reopen:
        density[:] = np.nan
        ll[:] = explained[:] = np.nan
        written[:] = acquisition_written[:] = 0
    elif retry and not scored:
        for owner in (written, acquisition_written):  # the failed attempt's positions are scored again
            for a in range(0, len(owner), 1 << 24):
                chunk = owner[a : a + (1 << 24)]
                chunk[chunk == mark] = 0
    timing = {"blocks": 0, "loader_wait_s": 0.0, "compute_s": 0.0}
    if shape is not None and not scored:
        wrapper = _ScoreAndPeaks(model).eval()
        forward = GraphedForward(
            wrapper,
            compile_static(wrapper, cfg.compile_mode, fullgraph=True),
            StaticBatch(shape, torch.device("cuda")),
            precision,
        )
        batches = iter(loader)
        while True:
            waited = time.monotonic()
            batch = next(batches, None)
            computed = time.monotonic()
            timing["loader_wait_s"] += computed - waited
            if batch is None:
                break
            out = forward(batch["buf"])
            real, pos = peak_positions(shape.views(batch["buf"].numpy())["peak_spec"], batch["base"].numpy())
            apos = batch["spectrum_position"].numpy()
            if written[pos].any() or acquisition_written[apos].any():
                raise ValueError("packed export duplicated a peak or acquisition")
            density[pos] = out["peak_dens"].cpu().numpy()[real].astype(np.float16)
            if noise is not None:
                noise[pos] = out["peak_noise"].float().cpu().numpy()[real]
            written[pos] = mark
            n = batch["n_spectra"]
            ll[apos] = out["spec_ll"][:n].double().cpu().numpy()
            explained[apos] = out["explained"][:n].double().cpu().numpy()
            acquisition_written[apos] = mark
            timing["blocks"] += 1
            timing["compute_s"] += time.monotonic() - computed  # the copies back synchronise the device
    for stored in (density, written, ll, explained, acquisition_written, *(() if noise is None else (noise,))):
        stored.flush()
    timing["seconds"] = time.monotonic() - started
    if lease is not None and not scored:
        # the slice is durable before the record that says so. The last lease is done only once it publishes: till
        # then it stays running, its slice marked scored, so a retry goes straight to the validation
        _durable_files(partial, (*(n for n in outputs if n != "scores.parquet"), "written.npy",
                                 "acquisition_written.npy", "spec_ll.npy", "spec_explained.npy"))
        final = lease[0] == lease[1] - 1
        started_record |= ({"scored": lease[0]} if final else
                           {"running": None, "done": [*started_record["done"], lease[0]]})
        started_record |= {"leases": [*started_record["leases"], timing]}
        _write_durably(partial / "started.json", started_record)
        if not final:
            return None
    for a in range(0, len(density), 1 << 20):
        values = density[a : a + (1 << 20)]
        if not written[a : a + (1 << 20)].all() or np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError("incomplete or invalid peak density export")
    if not acquisition_written.all() or not np.isfinite(ll).all() or not np.isfinite(explained).all():
        raise ValueError("incomplete or nonfinite scalar export")
    total_ll = _sum_acquisitions(ll, aoff)
    mean_explained = np.divide(
        _sum_acquisitions(explained, aoff),
        acquisitions,
        out=np.full(cands.height, np.nan),
        where=acquisitions > 0,
    )
    total_ll[~supported] = np.nan
    scores = cands.select(KEYS).with_columns(
        pl.Series("fwd_ll", total_ll, nan_to_null=True),
        pl.Series("fwd_explained", mean_explained, nan_to_null=True),
    )
    scores.write_parquet(partial / "scores.parquet")
    final_host = (_host_binding(cands, qids, query_spectra, spectra) if staged is None else
                  _staged_header(staged, cands, query_spectra)["host"])
    if _bindings(ckpt, final_host, precision) != bindings:
        raise ValueError("execution inputs or source changed during peak export")
    if noise is not None:
        noise.flush()
        del noise
    _durable_files(partial, outputs)
    meta = {
        "complete": True,
        "bindings": bindings,
        "outputs": {n: _file_hash(partial / n) for n in outputs},
        "rows": cands.height,
        "supported_rows": int(supported.sum()),
        "peak_pairs": int(offsets[-1]),
        "shape": vars(shape) if shape else None,
        "loader_workers": loader_workers,
        "shuffle_seed": shuffle_seed,
        "timing": started_record["leases"] if lease is not None else [timing],
        "precision": str(precision),
        "compiled_fullgraph": shape is not None,
        "seconds": time.monotonic() - started,
        "query_acquisitions": plan.query_acquisitions,
        "query_weight_normalization": "each nonempty acquisition separately sums to 1 in Float64; empty acquisitions contribute no weights; repeated spectrum ids rejected",
        "semantics": "gate-free item log-density relative to uniform; F16; four W1 descriptors; F64 per-spectrum normalized weights",
    }
    receipt = partial / "complete.json"
    receipt.write_text(json.dumps(meta, indent=2))
    with receipt.open("rb") as stream:
        os.fsync(stream.fileno())
    del density, written, ll, explained, acquisition_written
    for name in _SCRATCH:
        (partial / name).unlink()
    _fsync_directory(partial)
    partial.rename(peaks)
    _fsync_directory(peaks.parent)
    return scores
