"""Score signed fixed slates by packed Physics-v5 likelihood in bounded chunks.

The request binds slate (qid, metric_key, isomer_row), physical query spectra,
an exact-drawing bridge (isomer_row, metric_key, packed_row), registered
PackedStore and peak-feature sidecar, and native isotope counts for the
requested physical pairs. Input references carry path, sha256 and bytes.
Slates use strictly increasing (qid, metric_key) order. No graph or peak
store is written. The bridge intentionally cannot stand in for generated
drawings; their score provider needs a separately issued physical row.

An optional swap_qid uses the matched donor's raw physical acquisition
context. This explicit diagnostic is separate from the ranker's
recipient-precursor-conditioned permutation and emits no issuance ledger.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.specworld.data import check_unsealed

FORMAT = "casmi-union-physics-v5-request-v1"
SCORE_FORMAT = "casmi-union-physics-v5-scored-v1"
H1_PREPARED = "casmi-union-physics-v5-legacy-first-h1-v1"
H1_SCOPE = "stock_external_h1"
H1_ROOT = Path("tmp/ranker_union_20261128")
H1_NOMINATION = H1_ROOT / "h1-nomination/score"
H1_QUERY_ROOT = H1_ROOT / "formula-picker-panels/score"
H1_STOCK = Path("tmp/specworld_physics_v5_20261127")
KEY = ["qid", "metric_key"]
DRAWING = ["isomer_row", "metric_key"]
MAX_TERMS = 131_072
ARCHIVE_KEY_BYTES = 16 << 20


def _signed(root: Path, ref: dict) -> Path:
    return require_digest(check_unsealed(root / ref["path"]), {name: ref[name] for name in ("bytes", "sha256")})


def _ref(path: Path, target: Path | None = None) -> dict:
    return {"path": str(check_unsealed(target or path)), **receipt.file_digest(path)}


def _pinned(path: Path, sha256: str) -> Path:
    path = check_unsealed(path)
    if receipt.file_digest(path)["sha256"] != sha256:
        raise ValueError(f"registered artifact changed: {path}")
    return path


def _h1_sources(data: Path) -> dict:
    """Bind the original legacy-first slate and physical part of the archived H1 read."""
    rebind = check_unsealed(data / H1_ROOT / "physics-v5/device-rebind.json")
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(rebind))
    nomination = _pinned(data / H1_NOMINATION / "nomination.json",
                         "159fc700684622f70e300e6d3fb6d7f1ad55d154e3c3a7af451abd8f7bd78b0c")
    offers = json.loads(nomination.read_text())
    if (offers["limit"], offers["mask_queries"], offers["offers"]) != (512, 0, 38_814):
        raise ValueError("unexpected H1 legacy-first proposal scope")
    isomer_meta = check_unsealed(data / "e2s/isomers/meta.json")
    require_digest(isomer_meta, offers["inputs"][str(isomer_meta)])
    offer_tape = require_digest(check_unsealed(nomination.parent / "nominations.parquet"), offers["nominations"])
    query_manifest = _pinned(data / H1_QUERY_ROOT / "manifest.json",
                            "db0ca1451566ebff55b4de50a588442232125cb5dae781102bd206ea0b4b393e")
    query_record = json.loads(query_manifest.read_text())
    panel = query_record["panels"]["h1-k128"]
    queries = require_digest(check_unsealed(query_manifest.parent / "h1-k128/queries.parquet"),
                             panel["outputs"]["queries.parquet"])
    archive = _pinned(data / H1_STOCK / "held-scores/scores.json",
                      "cab5396c38ba227b4c807bbab7685ae46b84931a12e4fce0feddeb8cb8a10e06")
    archive_marker = require_digest(archive.parent / "h1-k128.json",
                                    json.loads(archive.read_text())["panels"]["h1-k128"])
    binding = json.loads(archive_marker.read_text())["binding"]
    peak_manifest = require_digest(check_unsealed(
        data / "tmp/forward_v3_20261126/held-peak-features/h1-k128/manifest.json"), binding["peaks"])
    checkpoint = require_digest(check_unsealed(data / H1_STOCK / "fit/ema_fixed.pt"), binding["checkpoint"])
    fit_proof = require_digest(check_unsealed(data / "tmp/path_ion_full_20261126/audit.json"), binding["guard"])
    peak = json.loads(peak_manifest.read_text())
    stage = _signed(data, peak["inputs"]["stage"])
    require_digest(stage, binding["stage"])
    old = json.loads(stage.read_text())
    bags = check_unsealed(stage.parent / "bags.parquet")
    _physical_stamps(bags.parent, {"bags.parquet": old["outputs"]["bags.parquet"]}, {"bags.parquet"})
    raw = check_unsealed(Path(panel["raw_store"]))
    if raw != check_unsealed(Path(peak["raw_path"])):
        raise ValueError("the H1 physical roster and peak sidecar use different raw scans")
    for name in ("intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy"):
        path = check_unsealed(raw / name)
        require_digest(path, query_record["inputs"][str(path)])
    _physical_stamps(raw, peak["raw"], {"intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy"})
    spectra = check_unsealed(Path(peak["packed_path"]))
    if spectra != check_unsealed(Path(old["spectra"])):
        raise ValueError("the H1 peak sidecar and archived scoring tape use different packed scans")
    _physical_stamps(spectra, old["spectra_stamps"], {p.name for p in spectra.glob("*.npy")})
    return {
        "offer_tape": offer_tape, "nomination": nomination, "query_manifest": query_manifest,
        "queries": queries, "archive": archive, "archive_marker": archive_marker,
        "peak_manifest": peak_manifest, "checkpoint": checkpoint, "fit_proof": fit_proof,
        "isomer_meta": isomer_meta, "bags": bags, "spectrum_stamps": old["spectra_stamps"],
        "rebind": rebind,
    }


@dataclass(frozen=True)
class CountedPairs:
    keys: np.ndarray
    counts: np.ndarray
    hits: int

    @classmethod
    def open(cls, root: Path, spec: dict, *, matching_law: str = "isotope"):
        """Map large count columns read-only; accept small existing native NPZ counts."""
        if spec.get("matching_law", "isotope") != matching_law:
            raise ValueError(f"expected {matching_law} native count layout")
        hits = spec["widest"]
        if "archive" in spec:
            path = _signed(root, spec["archive"])
            with np.load(path, allow_pickle=False) as archive:
                if archive.zip.getinfo("keys.npy").file_size > ARCHIVE_KEY_BYTES:
                    raise ValueError("large native count tables need mmap keys and edges .npy columns")
                keys, counts = archive["keys"], archive["edges"]
                if int(archive["widest"]) != hits:
                    raise ValueError("the native count archive disagrees with the hit capacity")
        else:
            keys, counts = (
                np.load(_signed(root, spec[col]), mmap_mode="r", allow_pickle=False) for col in ("keys", "edges")
            )
        if (keys.dtype != np.int64 or keys.ndim != 1 or not len(keys) or counts.shape != keys.shape
                or not np.issubdtype(counts.dtype, np.integer) or not 0 <= hits <= 32
                or hits == 0 and (matching_law == "isotope" or counts.any())):
            raise ValueError(f"invalid native {matching_law} count layout")
        for start in range(0, len(keys), 1 << 20):
            stop = min(start + (1 << 20), len(keys))
            block = keys[max(0, start - 1):stop]
            if block[0] < 0 or (block[1:] <= block[:-1]).any() or (counts[start:stop] < 0).any():
                raise ValueError("native count keys must be unique sorted physical pairs")
        return cls(keys, counts, max(1, hits))

    def lookup(self, mol: np.ndarray, scan: np.ndarray) -> np.ndarray:
        if ((mol < 0) | (mol >= 1 << 31) | (scan < 0) | (scan >= 1 << 32)).any():
            raise ValueError("invalid packed drawing or physical acquisition ordinal")
        key = (mol.astype(np.int64) << 32) | scan
        idx = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        if (self.keys[idx] != key).any():
            raise ValueError("the fixed slate requires native counts for new drawing/scan pairs")
        return self.counts[idx]


def query_views(queries: pl.DataFrame, ancestry: pl.DataFrame | None) -> pl.DataFrame:
    """Validate acquisition uniqueness and exclude fit families in both views."""
    fields = ["qid", "spectra", *(["group", "family"] if ancestry is not None else [])]
    paired = "swap_qid" in queries.columns
    if paired and ancestry is None:
        raise ValueError("the external H1 profile supports only signed right spectra")
    roles = queries.select(*fields, *(["swap_qid"] if paired else []))
    if any(roles.select(fields).null_count().row(0)) or roles["qid"].is_duplicated().any() or roles.is_empty():
        raise ValueError("each signed query needs distinct complete spectrum and ancestry roles")
    scans = roles["spectra"].explode(empty_as_null=False)
    if (not roles["spectra"].list.len().min() or scans.null_count() or scans.is_duplicated().any()
            or scans.min() < 0 or not scans.dtype.is_integer()):
        raise ValueError("physical spectra must be nonnegative and assigned once to a signed query")
    if ancestry is not None:
        for identity in ("group", "family"):
            if roles[identity].is_in(ancestry[identity].unique().implode()).any():
                raise ValueError(f"recipient or swap query {identity} was exposed to the Physics-v5 fit")
    right = roles.select("qid", pl.col("spectra").list.sort().alias("right"), *(
        ["swap_qid", "group", "family"] if paired else []
    ))
    if not paired:
        return right
    donors = right.select(
        swap_qid="qid", wrong="right", swap_group="group", swap_family="family",
    )
    joined = right.join(donors, on="swap_qid", validate="m:1", how="left")
    invalid = (pl.col("wrong").is_null() | (pl.col("qid") == pl.col("swap_qid"))
               | (pl.col("group") == pl.col("swap_group")) | (pl.col("family") == pl.col("swap_family")))
    if joined.filter(pl.col("swap_qid").is_not_null() & invalid).height:
        raise ValueError("paired physics input has a missing or non-independent swap owner")
    return joined.select("qid", "right", pl.col("wrong").fill_null(pl.lit([], dtype=right.schema["right"])))


def bounded_chunks(
    slate: Path, bridge: pl.DataFrame, views: pl.DataFrame, *, max_terms: int = MAX_TERMS,
):
    """Scan an ordered slate in bounded columns, with one exact physical drawing per key."""
    expected = bridge.select(*DRAWING, "packed_row").sort("isomer_row")
    if (max_terms < 1 or expected.is_empty() or any(expected.null_count().row(0))
            or expected["isomer_row"].is_duplicated().any()
            or not expected.schema["isomer_row"].is_integer() or not expected.schema["packed_row"].is_integer()
            or (expected["isomer_row"] < 0).any() or (expected["packed_row"] < 0).any()):
        raise ValueError("invalid exact drawing-ordinal bridge")
    names = [name for name in ("right", "wrong") if name in views.columns]
    views = views.sort("qid")
    query_ids = views["qid"].to_numpy()
    isomer_ids = expected["isomer_row"].to_numpy()
    previous = None
    reader = pq.ParquetFile(slate)
    for batch in reader.iter_batches(batch_size=8_192, columns=[*KEY, "isomer_row"], use_threads=False):
        rows = pl.from_arrow(batch)
        identity = rows.select(KEY)
        if (any(rows.null_count().row(0)) or identity.is_duplicated().any()
                or not identity.equals(identity.sort(KEY)) or (previous is not None and identity.row(0) <= previous)
                or not rows["metric_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
                or not rows.schema["isomer_row"].is_integer() or not rows.schema["qid"].is_integer()
                or (rows["isomer_row"] < 0).any()):
            raise ValueError("slate must be ordered, unique and use native catalogue drawing ordinals")
        previous = identity.row(-1)
        want_drawings, want_queries = (rows[col].to_numpy() for col in ("isomer_row", "qid"))
        drawing_at, query_at = np.searchsorted(isomer_ids, want_drawings), np.searchsorted(query_ids, want_queries)
        if ((drawing_at >= len(isomer_ids)).any() or (query_at >= len(query_ids)).any()
                or (isomer_ids[drawing_at] != want_drawings).any() or (query_ids[query_at] != want_queries).any()
                or not expected["metric_key"].gather(drawing_at).equals(rows["metric_key"])):
            raise ValueError("a union candidate or query lacks exact packed geometry or physical spectra")
        rows = rows.hstack([
            expected["packed_row"].gather(drawing_at),
            *(views[name].gather(query_at) for name in names),
        ])
        width = rows.select(pl.sum_horizontal(pl.col(name).list.len() for name in names)).to_series().to_numpy()
        if (width > max_terms).any() or not width.all():
            raise ValueError("a candidate exceeds the exact per-chunk physical-pair bound")
        off = np.r_[0, np.cumsum(width, dtype=np.int64)]
        start = 0
        while start < len(rows):
            stop = int(np.searchsorted(off, off[start] + max_terms, side="right") - 1)
            yield rows.slice(start, stop - start)
            start = stop


def pair_instances(rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interleave both views by drawing so they can share graph encodes in a tile."""
    names = [name for name in ("right", "wrong") if name in rows.columns]
    widths = rows.select(pl.col(name).list.len() for name in names).to_numpy().astype(np.int64, copy=False)
    total = widths.sum(axis=1)
    cell = np.repeat(np.arange(len(rows), dtype=np.int64), total)
    mol = rows["packed_row"].cast(pl.Int64).to_numpy()[cell]
    scan = rows.select(pl.concat_list(names).alias("physical"))["physical"].explode(
        empty_as_null=False,
    ).cast(pl.Int64).to_numpy()
    start = np.repeat(np.r_[0, np.cumsum(total[:-1])], total)
    null = np.arange(len(scan)) - start >= widths[:, 0][cell]
    return mol, scan, cell, null


def aggregate(rows: pl.DataFrame, ll: np.ndarray, cell: np.ndarray, wrong: np.ndarray, *,
              feature: str = "physics_v5") -> pl.DataFrame:
    """Recover native bag-summed likelihoods, preserving exact fixed-slate identity."""
    if not np.isfinite(ll).all() or len(ll) != len(cell):
        raise ValueError("invalid native packed pair scores")
    paired = "wrong" in rows.columns
    values = {}
    for view, mask in (("right", ~wrong), ("wrong", wrong)):
        if view == "wrong" and not paired:
            break
        counts = np.bincount(cell[mask], minlength=len(rows))
        if not np.array_equal(counts, rows[view].list.len().to_numpy()):
            raise ValueError("native scoring omitted a physical pair")
        sums = np.bincount(cell[mask], weights=ll[mask], minlength=len(rows))
        values[view] = pl.Series(f"{view}_{feature}", sums, dtype=pl.Float64).set(pl.Series(counts == 0), None)
    return rows.select(*KEY, "isomer_row").with_columns(*values.values())


def _physical_stamps(path: Path, stamps: dict, native: set[str]) -> None:
    if not native.issubset(stamps) or any(receipt.file_identity(check_unsealed(path / name)) != stamp
                                          for name, stamp in stamps.items()):
        raise ValueError("packed arrays differ from their signed physical geometry")


def _open_h1_peak_sidecar(path: Path, spectra_path: Path):
    from scripts.forward_v3 import peak_features as peak

    spec = json.loads(path.read_text())
    current_law = receipt.file_digest(peak.PEAK_LAW_SOURCE)
    if current_law == spec["peak_law"]:
        return peak.PeakFeatureSidecar.open(path.parent, spectra_path)
    # eef453b1 changed Collator code after the feature kernel. The complete
    # archived and current law digests pin this exact compatible pair.
    archived_sha = "bf6ef382a044f0cdab425aef267301ac7348ee15b1d6f6471b1982104e18d91a"
    current_sha = "5fe107ae0c2ec59a04f8a3a8876cd8789b296a7024ab589804fecc710f3324c8"
    if (spec["peak_law"]["sha256"] != archived_sha or current_law["sha256"] != current_sha
            or spec["source"] != receipt.file_digest(Path(peak.__file__))
            or spec["format"] != peak.FORMAT or spec["width"] != peak.N_PEAK_FEATURES
            or str(spectra_path) != spec["packed_path"]):
        raise ValueError("H1 archive does not use the pinned compatible peak feature law")
    _physical_stamps(spectra_path, spec["packed"], set(peak.PACKED_COLUMNS))
    _physical_stamps(check_unsealed(Path(spec["raw_path"])), spec["raw"], set(peak.RAW_COLUMNS))
    _physical_stamps(path.parent, spec["output_stamps"], set(peak.OUTPUTS))
    off, features = (np.load(require_digest(check_unsealed(path.parent / name), spec["outputs"][name]),
                             mmap_mode="r", allow_pickle=False) for name in peak.OUTPUTS)
    if (off.dtype != np.int64 or off.shape != (spec["physical_scans"] + 1,)
            or off[0] != 0 or off[-1] != spec["peaks"] or (off[1:] < off[:-1]).any()
            or features.dtype != np.float32 or features.shape != (off[-1], peak.N_PEAK_FEATURES)):
        raise ValueError("H1 archived sidecar contradicts its sealed layout")
    return peak.PeakFeatureSidecar(np.asarray(off), np.asarray(features), receipt.file_digest(path))


def _packed_store(root: Path, spec: dict, mol_source=None):
    from casmi.e2s.kpack import GatheredStore, PackedStore

    kind = spec.get("kind", "packed")
    if kind == "packed":
        path, stamps = check_unsealed(root / spec["path"]), spec["stamps"]
        native = {p.name for p in path.glob("*.npy")} | {p.name for p in path.glob("*.json")} | {"packed.json"}
        _physical_stamps(path, stamps, native)
        return PackedStore(path), stamps
    if kind != "cache_view":
        raise ValueError("expected a registered packed store or exact shared molstore view")
    from casmi.molstore import MolStore, mol_cache

    cache, store = mol_source if mol_source is not None else (mol_cache(), None)
    if cache.generation() != spec["generation"]:
        raise ValueError("shared molstore cache row numbering changed")
    rows_path = _signed(root, spec["rows"])
    rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    if store is None:
        store = MolStore(cache)
    if (store.computed or rows.ndim != 1 or rows.dtype != np.int64 or not len(rows)
            or rows[0] < 0 or rows[-1] >= len(store) or (rows[1:] <= rows[:-1]).any()):
        raise ValueError("cache view needs known sorted distinct rows with stored fragment records")
    return GatheredStore(store, rows), {"generation": spec["generation"], "rows": receipt.file_digest(rows_path)}


def h1_tables(offers: pl.DataFrame, queries: pl.DataFrame, bags: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    physical = queries.select("qid", "bag_id", pl.col("spectra").list.sort()).sort("qid")
    archived = bags.select(pl.col("qid", "bag_id").cast(pl.Int64), pl.col("spectra").list.sort()).sort("qid")
    if not physical.equals(archived) or physical["bag_id"].is_duplicated().any():
        raise ValueError("H1 physical query roster differs from the archived scoring acquisition")
    lanes = offers.select("qid", "bag_id", "formula").unique()
    if (offers["panel"].unique().to_list() != ["h1-k128"]
            or lanes["qid"].is_duplicated().any()
            or lanes.join(physical, on=["qid", "bag_id"], how="anti").height
            or any(lanes.null_count().row(0))):
        raise ValueError("expected one legacy-first formula and one acquisition per H1 query")
    slate = offers.select(*KEY, "isomer_row").sort(KEY)
    drawings = slate.select(DRAWING).unique().sort("isomer_row")
    if (slate.select(KEY).is_duplicated().any() or drawings["isomer_row"].is_duplicated().any()
            or any(slate.null_count().row(0))):
        raise ValueError("H1 slate has conflicting drawing ordinals or metric keys")
    return slate, drawings


def _h1_tables(paths: dict) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    queries = pl.read_parquet(paths["queries"], columns=["qid", "bag_id", "spectra"])
    bags = pl.read_parquet(paths["bags"], columns=["qid", "bag_id", "spectra"])
    offers = pl.read_parquet(paths["offer_tape"], columns=[*KEY, "isomer_row", "formula", "bag_id", "panel"])
    slate, drawings = h1_tables(offers, queries, bags)
    return slate, drawings, query_views(queries, None)


def _exact_drawing_map(drawings: pl.DataFrame, cached_rows: np.ndarray) -> tuple[pl.DataFrame, np.ndarray]:
    if cached_rows.shape != (len(drawings),) or np.any(cached_rows < 0):
        raise ValueError("each exact drawn SMILES must have one shared-cache row")
    rows, packed = np.unique(cached_rows, return_inverse=True)
    return drawings.with_columns(pl.Series("packed_row", packed)), rows.astype(np.int64, copy=False)


def prepare_h1(data: Path, out: Path) -> dict:
    from casmi.compile_cache import grant
    from casmi.e2s.isomers import IsomerStore
    from casmi.molstore import MolStore, mol_cache

    data, out = check_unsealed(data), check_unsealed(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "prepared"
        stage.mkdir()
        paths = _h1_sources(data)
        slate, drawings, views = _h1_tables(paths)
        if (len(slate), len(drawings), len(views), views["right"].list.len().sum()) != (38_814, 36_091, 154, 1_997):
            raise ValueError("unexpected original legacy-first H1 scope")
        cache = mol_cache()
        generation = cache.generation()
        iso = IsomerStore.open(paths["isomer_meta"].parent, unmasked=True)
        ordinals = drawings["isomer_row"].to_numpy()
        if ordinals.min() < 0 or ordinals.max() >= len(iso) or cache.computed:
            raise ValueError("H1 drawing ordinals or persistent fragment-cache layout are incompatible")
        smiles = pl.Series("smiles", iso.smiles(ordinals))
        del iso
        if smiles.n_unique() != len(drawings):
            raise ValueError("nomination rows are not distinct exact drawings")
        found = cache.found(smiles)
        missing = smiles.filter(~smiles.is_in(found["smiles"].implode()))
        drawn_hits = cache.graphs.found(missing).height
        if len(missing):
            filled = cache.rows(missing, workers=min(2, grant()), chunk=256, commit_rows=2_048)
            found = pl.concat([found, pl.DataFrame({"smiles": missing, "row": filled}, schema=found.schema)])
        aligned = smiles.to_frame().join(found, on="smiles", how="left", validate="1:1", maintain_order="left")
        if aligned["row"].null_count() or cache.generation() != generation:
            raise ValueError("the shared cache failed to resolve every H1 drawing in the same generation")
        bridge, rows = _exact_drawing_map(drawings, aligned["row"].to_numpy())
        if np.any(MolStore(cache).status[rows] == 2):
            raise ValueError("an H1 slate drawing has no usable native fragment record")
        np.save(stage / "rows.npy", rows, allow_pickle=False)
        slate.write_parquet(stage / "slate.parquet")
        bridge.write_parquet(stage / "drawing_map.parquet")
        refs = {name: _ref(path) for name, path in paths.items() if isinstance(path, Path)}
        spec = {
            "format": H1_PREPARED, "checkpoint_scope": H1_SCOPE, "inputs": refs,
            "spectrum_stamps": paths["spectrum_stamps"],
            "slate": _ref(stage / "slate.parquet", out / "slate.parquet"),
            "drawing_map": _ref(stage / "drawing_map.parquet", out / "drawing_map.parquet"),
            "packed_graph": {
                "kind": "cache_view", "generation": generation, "rows": _ref(stage / "rows.npy", out / "rows.npy"),
            },
            "counts": {"candidate_rows": len(slate), "drawings": len(rows), "missing_molstore_before": len(missing),
                       "missing_drawn_graph_before": len(missing) - drawn_hits,
                       "queries": len(views), "physical_scans": views["right"].list.len().sum()},
            "scope": scope.report(), "source": receipt.source_digests(),
        }
        receipt.write(stage / "manifest.json", spec)
        stage.rename(out)
    return spec


def h1_count_keys(slate: Path, bridge: pl.DataFrame, views: pl.DataFrame) -> np.ndarray:
    blocks = []
    for block in bounded_chunks(slate, bridge, views):
        mol, scan, _, _ = pair_instances(block)
        blocks.append((mol << 32) | scan)
    all_keys = np.concatenate(blocks)
    keys = np.unique(all_keys)
    if len(keys) != len(all_keys):
        raise ValueError("original H1 slate repeats a native exact drawing and physical scan")
    return keys


def h1_order(mol: np.ndarray, scan: np.ndarray) -> np.ndarray:
    """Make physical graph reads local while retaining the candidate-cell mapping."""
    return np.lexsort((scan, mol))


def _h1_score_shape(slate: Path, bridge: pl.DataFrame, views: pl.DataFrame, store, spectra, counts):
    from casmi.e2s.kpack import Costs, RaggedShape

    blocks = []
    for chunk in bounded_chunks(slate, bridge, views):
        mol, scan, _, _ = pair_instances(chunk)
        order = h1_order(mol, scan)
        blocks.append((mol[order], scan[order]))
    mol, scan = (np.concatenate(parts) for parts in zip(*blocks, strict=True))
    edges = counts.lookup(mol, scan)
    return RaggedShape.fit(Costs.of(store, spectra, mol, scan, edges=edges), pair_budget=375_000, quantile=.975)


def count_h1(data: Path, prepared: Path, out: Path) -> dict:
    import torch

    from casmi.compile_cache import grant
    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.e2s.kpack import Costs, PackedSpectra, RaggedShape
    from casmi.e2s.ktrain import KConfig, count_universe
    from casmi.omni.train import isotope_counter
    from scripts.specworld.train_physics_v5 import checked_v5_endpoint

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("Physics-v5 isotope counting needs mlq and gpuscope")
    data, prepared, out = (check_unsealed(p) for p in (data, prepared, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "counted"
        stage.mkdir()
        paths = _h1_sources(data)
        manifest = check_unsealed(prepared / "manifest.json")
        spec = json.loads(manifest.read_text())
        if (spec["format"] != H1_PREPARED or spec["checkpoint_scope"] != H1_SCOPE
                or spec["spectrum_stamps"] != paths["spectrum_stamps"]):
            raise ValueError("unexpected original H1 preparation")
        for name, path in paths.items():
            if isinstance(path, Path) and _signed(prepared, spec["inputs"][name]) != path:
                raise ValueError(f"original H1 preparation changed {name}")
        slate_path = _signed(prepared, spec["slate"])
        slate, drawings, views = _h1_tables(paths)
        bridge = pl.read_parquet(_signed(prepared, spec["drawing_map"]), columns=[*DRAWING, "packed_row"])
        if not slate.equals(pl.read_parquet(slate_path)) or not drawings.equals(bridge.select(DRAWING)):
            raise ValueError("H1 prepared slate and drawing map must preserve every original offer")
        store, graph_binding = _packed_store(prepared, spec["packed_graph"])
        keys = h1_count_keys(slate_path, bridge, views)
        if len(keys) != 576_125 or (keys[-1] >> 32) >= len(store):
            raise ValueError("unexpected original H1 drawing and physical scan count")
        spectra = PackedSpectra.load(check_unsealed(Path(json.loads(paths["peak_manifest"].read_text())["packed_path"])))
        saved, _ = checked_v5_endpoint(paths["checkpoint"].parent, paths["fit_proof"])
        vocab = tuple(saved["config"]["adducts"])
        del saved
        use_expandable_segments()
        use_blocking_sync()
        cfg = KConfig(count_pairs=1_000_000, count_hits=32, workers=min(2, grant()))
        count_path = stage / "edges.npz"
        stats = count_universe(store, spectra, keys, cfg, count_path, lambda msg: print(msg, flush=True),
                               rows=isotope_counter(torch.device("cuda"), vocab))
        with np.load(count_path, allow_pickle=False) as native:
            values = native["edges"]
        # Fit in the same candidate-first stream order consumed by the native likelihood.
        order = []
        for block in bounded_chunks(slate_path, bridge, views):
            mol, scan, _, _ = pair_instances(block)
            order.append(np.searchsorted(keys, (mol << 32) | scan))
        order = np.concatenate(order)
        ranked_keys = keys[order]
        costs = Costs.of(store, spectra, ranked_keys >> 32, ranked_keys & 0xFFFFFFFF,
                         edges=values[order])
        shape = RaggedShape.fit(costs, pair_budget=375_000, quantile=.9)
        request = {
            "format": FORMAT, "checkpoint_scope": H1_SCOPE, "prepared": _ref(manifest),
            "slate": spec["slate"], "drawing_map": spec["drawing_map"], "packed_graph": spec["packed_graph"],
            **{name: _ref(paths[name]) for name in ("queries", "checkpoint", "fit_proof", "peak_manifest")},
            "spectrum_stamps": paths["spectrum_stamps"], "shape": asdict(shape),
            "counts": {
                "archive": _ref(count_path, out / "edges.npz"), "widest": stats["widest"],
                "graph": graph_binding, "spectra": paths["spectrum_stamps"], "adducts": list(vocab),
            },
            "count_stats": stats, "scope": scope.report(),
            "vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "source": receipt.source_digests(),
        }
        receipt.write(stage / "request.json", request)
        stage.rename(out)
    return request


def _native_reader(model, shape, store, spectra, sidecar, counts, vocab, device, *, isotope_matching=True):
    reader = _native_kernel(model, shape, counts.hits, vocab, device, isotope_matching=isotope_matching)
    return reader(store, spectra, sidecar, counts)


class _NativeCollator:
    """Put native14 and packed graph data into the same preallocated host slot."""

    def __init__(self, shape, augmented, store, spectra, sidecar):
        from casmi.e2s.kpack import RaggedCollator

        self.base = RaggedCollator(store, spectra, shape)
        base_layout, self.base_bytes = shape.layout()
        layout, self.nbytes = augmented.layout()
        dtype, self.peak_shape, self.peak_start = layout.pop("p_feat")
        if layout != base_layout or self.peak_start < self.base_bytes or dtype != np.dtype(np.float32):
            raise ValueError("native14 must extend the packed likelihood buffer without moving its fields")
        self.peak_end = self.peak_start + int(np.prod(self.peak_shape)) * dtype.itemsize
        self.spectra, self.sidecar = spectra, sidecar

    def __call__(self, mol, scan, buf):
        self.base(mol, scan, out=buf[:self.base_bytes])
        ids = np.unique(scan)
        sizes = self.spectra.off[ids + 1] - self.spectra.off[ids]
        peaks = buf[self.peak_start:self.peak_end].view(np.float32).reshape(self.peak_shape)
        self.sidecar.copy(peaks, ids, sizes)


def _native_kernel(model, shape, hits, vocab, device, *, isotope_matching=True):
    import torch

    from casmi.batchring import BatchRing
    from casmi.compile_cache import grant
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
    from casmi.e2s.kpack import Costs, pack_instances
    from casmi.forward.data import N_PEAK_FEATURES
    from scripts.forward_v3.isotopes import IsotopeLikelihood
    from scripts.forward_v3.score import LikelihoodTile

    augmented = replace(shape, peak_feats=N_PEAK_FEATURES)
    batch = StaticBatch(augmented, device)
    isotope = IsotopeLikelihood(vocab).to(device).eval() if isotope_matching else None
    tile = LikelihoodTile(model, augmented, hits, isotope=isotope).eval()
    runner = GraphedForward(tile, compile_static(tile, variants=1, fullgraph=True), batch, torch.bfloat16)
    # Leave one cpuset core for uploads and the device consumer when available.
    workers = max(1, min(2, grant() - 1))

    @torch.inference_mode()
    def score(collate, store, spectra, counts, mol, scan, profile):
        started = time.perf_counter()
        if mol.max() >= len(store) or (store.status[mol] == 2).any():
            raise ValueError("a signed drawing is absent from the usable packed store")
        edges = counts.lookup(mol, scan)
        ends = pack_instances(Costs.of(store, spectra, mol, scan, edges=edges), shape)
        starts = np.r_[0, ends[:-1]]

        def fill(i, buf):
            a, b = starts[i], ends[i]
            collate(mol[a:b], scan[a:b], buf)

        def ahead(i):
            a, b = starts[i], ends[i]
            collate.base.read_ahead(mol[a:b], scan[a:b])

        planned = time.perf_counter()
        ring = BatchRing(np.full(len(ends), collate.nbytes, dtype=np.int64), fill, workers, device, ahead=ahead)
        output = torch.empty(len(mol), device=device, dtype=torch.float32)
        edge_total, edge_bad, hit_bad = (torch.zeros((), device=device, dtype=torch.int64) for _ in range(3))
        enqueue, cold = 0., 0.
        warm_samples = []
        before_ring = time.perf_counter()
        with closing(ring.uploads()) as tiles:
            ring_ready = time.perf_counter()
            for i, _, dev in tiles:
                tic = time.perf_counter()
                warm = runner.graph is not None
                sampled = warm and i % 32 == 0
                if sampled:
                    copy_start = torch.cuda.Event(enable_timing=True)
                    replay_start = torch.cuda.Event(enable_timing=True)
                    replay_end = torch.cuda.Event(enable_timing=True)
                    copy_start.record()
                batch.load(dev)
                if sampled:
                    replay_start.record()
                ll, _, total, edge_overflow, hit_overflow = runner(None)
                if sampled:
                    replay_end.record()
                    warm_samples.append((copy_start, replay_start, replay_end))
                start, stop = starts[i], ends[i]
                output[start:stop] = ll[:stop - start]
                edge_total.add_(total)
                edge_bad.add_(edge_overflow)
                hit_bad.add_(hit_overflow)
                submit = time.perf_counter() - tic
                enqueue += submit
                if not warm:
                    cold += submit
        ring_done = time.perf_counter()
        n, edge_overflow, hit_overflow = torch.stack((edge_total, edge_bad, hit_bad)).tolist()
        if n != int(edges.sum()) or edge_overflow or hit_overflow:
            raise ValueError("native edge counts or matching capacities changed in the streamed read")
        scores = output.cpu().numpy()
        measured = {
            "chunks": 1, "terms": len(mol), "tiles": len(ends), "host_to_device_bytes": collate.nbytes * len(ends),
            "shape_plan_s": planned - started, "ring_setup_s": ring_ready - before_ring,
            "ring_wall_s": ring_done - ring_ready, "ring_wait_for_host_s": ring.waited,
            "ring_worker_cpu_s": float(ring.timeline()["fill_cpu"].sum()), "launch_host_s": enqueue,
            "uncaptured_launch_host_s": cold, "result_read_s": time.perf_counter() - ring_done,
            "sampled_warm_tiles": len(warm_samples),
            "sampled_warm_static_copy_device_ms": sum(a.elapsed_time(b) for a, b, _ in warm_samples),
            "sampled_warm_replay_device_ms": sum(b.elapsed_time(c) for _, b, c in warm_samples),
        }
        for name, value in measured.items():
            profile[name] = profile.get(name, 0) + value
        print(json.dumps({"native_score_chunk": measured, "workers": workers}), flush=True)
        return scores, n, len(ends)

    def for_shard(store, spectra, sidecar, counts):
        collate = _NativeCollator(shape, augmented, store, spectra, sidecar)
        profile = {"workers": workers}

        def scored(mol, scan):
            return score(collate, store, spectra, counts, mol, scan, profile)

        scored.profile = profile
        return scored

    return for_shard


def run(data: Path, request: Path, out: Path) -> dict:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.e2s.kpack import PackedSpectra, RaggedShape
    from casmi.forward.model import ForwardConfig
    from casmi.specworld.packed_physics import PackedHybridFragPhysics
    from scripts.forward_v3.peak_features import PeakFeatureSidecar
    from scripts.specworld.physics_v5_fold import checked_fold_endpoint
    from scripts.specworld.train_physics_v5 import checked_v5_endpoint

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("Physics-v5 CUDA scoring needs mlq and gpuscope")
    request, data, out = (check_unsealed(path) for path in (request, data, out))
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(request.read_text())
    if spec["format"] != FORMAT:
        raise ValueError("unexpected union Physics-v5 request format")
    root = request.parent
    paths = {name: _signed(root, spec[name]) for name in
             ("slate", "queries", "drawing_map", "peak_manifest", "checkpoint", "fit_proof")}
    ckpt = paths["checkpoint"]
    if ckpt.name != "ema_fixed.pt":
        raise ValueError("expected a completed Physics-v5 endpoint")
    fit_scope = spec.get("checkpoint_scope", "fold")
    if fit_scope == H1_SCOPE:
        h1 = _h1_sources(data)
        manifest = _signed(root, spec["prepared"])
        prepared = json.loads(manifest.read_text())
        if (prepared["format"] != H1_PREPARED
                or any(paths[name] != h1[name] for name in ("queries", "peak_manifest", "checkpoint", "fit_proof"))
                or any(spec[name] != prepared[name] for name in ("slate", "drawing_map", "packed_graph"))
                or spec["spectrum_stamps"] != h1["spectrum_stamps"]):
            raise ValueError("stock Physics-v5 may score only the original sealed H1 profile")
        saved, finish = checked_v5_endpoint(ckpt.parent, paths["fit_proof"])
        original_slate, original_drawings, views = _h1_tables(h1)
        if not original_slate.equals(pl.read_parquet(paths["slate"])):
            raise ValueError("stock Physics-v5 requires every original signed H1 offer")
        ancestry_path = paths["fit_proof"]
        paired = False
    elif fit_scope == "fold":
        saved, finish = checked_fold_endpoint(ckpt.parent, paths["fit_proof"], data)
        query_schema = pq.read_schema(paths["queries"])
        queries = pl.read_parquet(paths["queries"], columns=[
            "qid", "spectra", "group", "family", *(["swap_qid"] if "swap_qid" in query_schema.names else []),
        ])
        paired = "swap_qid" in queries.columns
        if paired and spec.get("swap_context") != "raw_donor_diagnostic":
            raise ValueError("recipient-conditioned swap spectra need their own sealed physical count view")
        ancestry_path = check_unsealed(ckpt.parent / "ancestry.parquet")
        ancestry = pl.read_parquet(ancestry_path, columns=["group", "family"])
        views = query_views(queries, ancestry)
    else:
        raise ValueError("unexpected Physics-v5 endpoint scope")
    bridge = pl.read_parquet(paths["drawing_map"], columns=[*DRAWING, "packed_row"])
    if fit_scope == H1_SCOPE and not original_drawings.equals(bridge.select(DRAWING)):
        raise ValueError("stock Physics-v5 requires every original signed H1 drawing")
    store, graph_binding = _packed_store(root, spec["packed_graph"])
    peak = json.loads(paths["peak_manifest"].read_text())
    if paths["peak_manifest"].name != "manifest.json":
        raise ValueError("peak sidecar must name its registered manifest")
    spectra_path = check_unsealed(Path(peak["packed_path"]))
    check_unsealed(Path(peak["raw_path"]))
    spectrum_stamps = spec["spectrum_stamps"]
    _physical_stamps(spectra_path, spectrum_stamps, {p.name for p in spectra_path.glob("*.npy")})
    sidecar = (_open_h1_peak_sidecar(paths["peak_manifest"], spectra_path) if fit_scope == H1_SCOPE else
               PeakFeatureSidecar.open(paths["peak_manifest"].parent, spectra_path))
    spectra = PackedSpectra.load(spectra_path)
    vocab = tuple(saved["config"]["adducts"])
    if tuple(spec["counts"]["adducts"]) != vocab or spec["counts"]["spectra"] != spectrum_stamps:
        raise ValueError("isotope count vocabulary or physical acquisition generation changed")
    if spec["counts"]["graph"] != graph_binding:
        raise ValueError("isotope count drawing generation changed")
    counts = CountedPairs.open(root, spec["counts"])
    shape = (_h1_score_shape(paths["slate"], bridge, views, store, spectra, counts) if fit_scope == H1_SCOPE else
             RaggedShape(**spec["shape"]))
    if shape.peak_feats != 0:
        raise ValueError("native union layout must load the existing peak sidecar separately")

    use_expandable_segments()
    use_blocking_sync()
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 Physics-v5 inference is required")
    torch.set_float32_matmul_precision("high")
    model = PackedHybridFragPhysics(ForwardConfig(**saved["config"]["model"])).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    scorer = _native_reader(model, shape, store, spectra, sidecar, counts, vocab, device)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        stage = Path(scratch) / "score"
        stage.mkdir()
        candidates, pairs, edges, tiles = 0, 0, 0, 0
        writer = None
        try:
            for rows in bounded_chunks(paths["slate"], bridge, views):
                mol, scan, cell, null = pair_instances(rows)
                if fit_scope == H1_SCOPE:
                    order = h1_order(mol, scan)
                    mol, scan, cell, null = mol[order], scan[order], cell[order], null[order]
                ll, n_edges, n_tiles = scorer(mol, scan)
                result = aggregate(rows, ll, cell, null).to_arrow()
                if writer is None:
                    writer = pq.ParquetWriter(stage / "scores.parquet", result.schema, compression="zstd")
                writer.write_table(result)
                candidates += len(rows)
                pairs += len(scan)
                edges += n_edges
                tiles += n_tiles
        finally:
            if writer is not None:
                writer.close()
        if not candidates:
            raise ValueError("the signed union slate has no candidates")
        manifest = {
            "format": SCORE_FORMAT, "request": receipt.file_digest(request), "checkpoint": finish["checkpoint"],
            "checkpoint_scope": fit_scope,
            "matches": "native isotope rows, source bag-summed likelihood, BF16 packed inference",
            "candidates": candidates, "pairs": pairs, "edges": edges, "tiles": tiles,
            "shape": asdict(shape), "score_profile": scorer.profile,
            "pair_order": "cache drawing, physical scan within each bounded chunk" if fit_scope == H1_SCOPE else
                          "candidate order",
            "scope": scope.report(), "vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "swap_context": "raw_donor_diagnostic" if paired else None,
            "outputs": {"scores": receipt.file_digest(stage / "scores.parquet")},
            "ancestry": receipt.file_digest(ancestry_path), "source": receipt.source_digests(),
        }
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=Path)
    mode.add_argument("--prepare-h1", action="store_true")
    mode.add_argument("--count-h1", type=Path, metavar="PREPARED")
    parser.add_argument("--counts", type=Path, help="native count manifest for a paired request")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.prepare_h1:
        result = prepare_h1(args.data, args.out)
    elif args.count_h1:
        result = count_h1(args.data, args.count_h1, args.out)
    else:
        from scripts.specworld import score_union_forward_v4 as paired

        spec = json.loads(check_unsealed(args.request).read_text())
        if spec["format"] == paired.PAIRED_REQUEST:
            if spec.get("producer") != "physics-v5":
                parser.error("the Physics-v5 CLI requires its paired producer")
            result = paired.run(args.data, args.request, args.out, args.counts)
        else:
            if args.counts is not None:
                parser.error("--counts requires the paired native request format")
            result = run(args.data, args.request, args.out)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
