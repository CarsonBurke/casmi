"""Portable current-main forward scores and gate-free W1 peak export in one GPU pass.

Call this API inside a queued GPU job. Chemistry uses the shared content-bound cache; inference is
compiled in native BF16, or FP16 on GPUs without native BF16. No archived study paths are read.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import pyarrow as pa
import torch
from rdkit import rdBase
from torch.utils.data import DataLoader

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
from casmi.device import amp_dtype
from casmi.forward.data import Collator, item_costs
from casmi.forward.score import candidate_store, load_model
from casmi.forward.train import TrainConfig, fit_batch_shape, make_collator
from casmi.forward.transfer import (
    PackedPeaks,
    PeakExport,
    gate_free_density,
    peak_descriptors,
    peak_positions,
)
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
    root = Path(__file__).resolve().parents[1]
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
    return {name: _file_hash(root / name) for name in names}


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


def _bindings(ckpt, cands, qids, queries, spectra, precision):
    mapping = [[int(q), [int(s) for s in queries[q]]] for q in qids]
    return {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": _file_hash(ckpt),
        "candidates": _table_hash(cands.select(*KEYS, "smiles")),
        "query_spectra": _json_hash(mapping),
        "spectra": _spectrum_hash(spectra, [s for q in qids for s in queries[q]]),
        "sources": _source_hashes(),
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


def _durable_files(path: Path, names):
    for name in names:
        with (path / name).open("rb") as stream:
            os.fsync(stream.fileno())


@torch.no_grad()
def forward_scores_with_peaks(
    ckpt: Path,
    cands: pl.DataFrame,
    query_spectra: dict[int, list[int]],
    spectra: SpectrumStore,
    workers: int,
    *,
    peaks: Path,
) -> pl.DataFrame:
    """Return input-ordered current-main scalar scores and publish a complete W1 peak cache.

    Unsupported molecules have null scores and null candidate offsets/counts. Zero-observed-peak
    queries retain the model's scalar scores but an empty query layout (their readout is null).
    Existing complete exports may be reused only with identical inputs/code/runtime and payloads.
    Incomplete `.partial` directories are deliberately refused, never resumed or silently replaced.
    """
    started = time.monotonic()
    ckpt, peaks = Path(ckpt), Path(peaks)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    cands = cands.select(*KEYS, "smiles")
    qids = validate_inputs(cands, query_spectra, spectra)
    if not torch.cuda.is_available():
        raise RuntimeError("peak export requires a queued CUDA job; no CPU model fallback")
    precision = amp_dtype()
    bindings = _bindings(ckpt, cands, qids, query_spectra, spectra, precision)
    if (cached := _reuse(peaks, bindings)) is not None:
        return cached
    partial = peaks.with_name(peaks.name + ".partial")
    if partial.exists():
        raise ValueError("incomplete peak export .partial exists; inspect it before using a new output path")
    peaks.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir()
    (partial / "started.json").write_text(json.dumps({"bindings": bindings}, indent=2))
    store, mol_rows = candidate_store(cands["smiles"].to_list(), workers)
    supported = store.status[mol_rows] != 2
    if supported.any():
        model, cfg = load_model(ckpt, torch.device("cuda"))
    else:
        # Configuration loading is not neural execution; all-unusable inputs need no GPU model.
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = TrainConfig()
        apply_overrides(cfg, state["config"], ignore_unknown=True)
        del state
    counts, offsets, acquisitions, aoff, units, bases, positions = acquisition_plan(
        cands,
        mol_rows,
        supported,
        query_spectra,
        np.diff(spectra.peak_off),
        cfg.max_peaks,
        cfg.spectra_per_mol,
    )
    shape = None
    if units:
        costs = item_costs(store, np.diff(spectra.peak_off), [(m, s) for _, m, s in units], cfg.max_peaks)
        shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
        collator = make_collator(spectra, shape, cfg)
    else:
        collator = Collator(spectra, None, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    _query_arrays(partial, cands, qids, query_spectra, spectra, collator)
    density = np.lib.format.open_memmap(
        partial / "dens.npy", mode="w+", dtype=np.float16, shape=(int(offsets[-1]),)
    )
    written = np.lib.format.open_memmap(
        partial / "written.npy", mode="w+", dtype=np.bool_, shape=density.shape
    )
    per_peak = cfg.architecture != "local" and cfg.model.noise_gate == "peak"
    outputs = PUBLIC + ((NOISE,) if per_peak else ())
    noise = (np.lib.format.open_memmap(partial / NOISE, mode="w+", dtype=np.float32, shape=density.shape)
             if per_peak else None)
    ll = np.lib.format.open_memmap(
        partial / "spec_ll.npy", mode="w+", dtype=np.float64, shape=(int(aoff[-1]),)
    )
    explained = np.lib.format.open_memmap(
        partial / "spec_explained.npy", mode="w+", dtype=np.float64, shape=ll.shape
    )
    acquisition_written = np.lib.format.open_memmap(
        partial / "acquisition_written.npy", mode="w+", dtype=np.bool_, shape=ll.shape
    )
    density[:] = np.nan
    ll[:] = explained[:] = np.nan
    written[:] = acquisition_written[:] = False
    if units:
        dataset = PackedPeaks(store, collator, units, costs, bases, positions)
        loader_workers = min(workers, 2)
        kwargs = {"num_workers": loader_workers, "pin_memory": False}
        if loader_workers:
            kwargs["prefetch_factor"] = 1
        loader = DataLoader(dataset, batch_size=None, **kwargs)
        wrapper = _ScoreAndPeaks(model).eval()
        forward = GraphedForward(
            wrapper,
            compile_static(wrapper, cfg.compile_mode, fullgraph=True),
            StaticBatch(shape, torch.device("cuda")),
            precision,
        )
        for batch in loader:
            out = forward(batch["buf"])
            real, pos = peak_positions(shape.views(batch["buf"].numpy())["peak_spec"], batch["base"].numpy())
            apos = batch["spectrum_position"].numpy()
            if written[pos].any() or acquisition_written[apos].any():
                raise ValueError("packed export duplicated a peak or acquisition")
            density[pos] = out["peak_dens"].cpu().numpy()[real].astype(np.float16)
            if noise is not None:
                noise[pos] = out["peak_noise"].float().cpu().numpy()[real]
            written[pos] = True
            n = batch["n_spectra"]
            ll[apos] = out["spec_ll"][:n].double().cpu().numpy()
            explained[apos] = out["explained"][:n].double().cpu().numpy()
            acquisition_written[apos] = True
    for array in (density, written, ll, explained, acquisition_written):
        array.flush()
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
    layout = cands.select(KEYS).with_columns(
        pl.Series("peak_off", offsets[:-1]), pl.Series("n_peaks", counts)
    )
    layout.with_columns(
        pl.when(pl.col("n_peaks") > 0).then(pl.col(c)).alias(c) for c in ("peak_off", "n_peaks")
    ).write_parquet(partial / "cands.parquet")
    (partial / "max_peaks.txt").write_text(str(cfg.max_peaks))
    if _bindings(ckpt, cands, qids, query_spectra, spectra, precision) != bindings:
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
        "loader_workers": min(workers, 2),
        "precision": str(precision),
        "compiled_fullgraph": bool(units),
        "seconds": time.monotonic() - started,
        "query_acquisitions": {
            str(q): {
                "spectra": len(query_spectra[q]),
                "nonempty_spectra": sum(len(collator.peaks(s)[0]) > 0 for s in query_spectra[q]),
            }
            for q in qids
        },
        "query_weight_normalization": "each nonempty acquisition separately sums to 1 in Float64; empty acquisitions contribute no weights; repeated spectrum ids rejected",
        "semantics": "gate-free item log-density relative to uniform; F16; four W1 descriptors; F64 per-spectrum normalized weights",
    }
    receipt = partial / "complete.json"
    receipt.write_text(json.dumps(meta, indent=2))
    with receipt.open("rb") as stream:
        os.fsync(stream.fileno())
    del density, written, ll, explained, acquisition_written
    for name in (
        "started.json",
        "written.npy",
        "spec_ll.npy",
        "spec_explained.npy",
        "acquisition_written.npy",
    ):
        (partial / name).unlink()
    directory = os.open(partial, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    partial.rename(peaks)
    directory = os.open(peaks.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return scores
