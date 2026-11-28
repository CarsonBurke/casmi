"""Project frozen generated candidates and signed native panels onto joint judge bags."""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from casmi import compile_cache, receipt, usage
from casmi.cache import generation_of
from casmi.chem import ELEMENTS, hill
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.e2s.kpack import PackedStore, pack_store
from casmi.forward.reference import molecule_formula
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.contracts import PhysicsOut, SpecAnalogState
from casmi.specworld.judge import ComplexJudge
from scripts.compset_align.read import _rhos
from scripts.specworld.judge_graphs import WLGraphFragments
from scripts.specworld.physics_data import (
    Caps,
    FitData,
    GraphFragments,
    Inputs,
    Panel,
    PhysicsInputs,
    open_panel,
    padded,
)
from scripts.specworld.train_judge import (
    FORMAT,
    PANELS,
    PERM,
    PERM_CAP,
    RHO_CAP,
    WITNESSES,
    JudgeBatch,
    Plan,
    Split,
    _read,
    _scores,
    _summarize,
    _unsealed,
    _witnesses,
    open_component,
    static_candidate_bag,
)
from scripts.specworld.train_physics import mark_geometry, prefetch

WRITER = Path("data/tmp/writer_analog_20261124")
W1_GENERATED = WRITER / "w1_active_v6_3eng"
NP_POOL = WRITER / "c3_autopsy_20261127/np500_k16_pool.parquet"
NP_PACK = Path("data/tmp/specworld_judge_20261127/np500-gen-packed")
NP_POOL_SHA = "fbd2457a4bf85f9a3ed08edefa958d82f856bad204be7fd4d6bf8154ae6f5fe1"
W1_PROOF_SHA = "11d225a93b28d9aa1973a79b318b61c0fdeb86f607ad18814fa061b0702d4426"
SCAN_TILE = 8
NATIVE = {"w1-disjoint": "w1", "np500-table": "np500-table",
          PERM: PERM, "h1-k128": "h1-k128"}


@dataclass(frozen=True)
class Generated:
    rows: pl.DataFrame
    store: PackedStore
    inputs: dict


class JointGraphs(WLGraphFragments):
    """Read native and generated graphs directly from their immutable packs."""

    def __init__(self, native: PackedStore, generated: PackedStore | None, *, max_cuts: int = 2):
        super().__init__(native, max_cuts=max_cuts)
        self.offset = len(native.atom_off) - 1
        self.gen = GraphFragments(generated, max_cuts=max_cuts) if generated is not None else None

    def store_row(self, row: int):
        if row < self.offset:
            return self.store, row
        if self.gen is None:
            raise ValueError("generated role has no packed source")
        return self.gen.store, row - self.offset

    def _record(self, row: int):
        if row < self.offset:
            return super()._record(row)
        if self.gen is None:
            raise ValueError("generated role has no packed source")
        return self.gen.record(row - self.offset)


def _gen_pack(frame: pl.DataFrame, path: Path) -> Generated:
    path = _unsealed(path)
    header = _read(path / "packed.json")
    cache = mol_cache()
    if (Path(header["source"]).resolve() != cache.root.resolve()
            or header["source_generation"] != generation_of(cache.root)):
        raise ValueError("generated drawings must bind the existing molecule cache generation")
    index = np.load(path / "source_rows.npy", mmap_mode="r", allow_pickle=False)
    roles = frame["row"].to_numpy()
    if np.any(roles < 0) or np.any(roles >= len(index)):
        raise ValueError("generated draw row lies outside its registered graph pack")
    drawings = cache.found(frame["smiles"]).rename({"row": "_cache"})
    bound = frame.join(drawings, on="smiles", how="left", validate="m:1", maintain_order="left")
    if bound["_cache"].null_count() or not np.array_equal(index[roles], bound["_cache"].to_numpy()):
        raise ValueError("generated candidate smiles do not address the recorded graph rows")
    return Generated(
        frame.drop("smiles"), PackedStore(path),
        {"packed_header": receipt.file_digest(path / "packed.json"),
         "source_rows": receipt.file_digest(path / "source_rows.npy"),
         "graph_files": {p.name: receipt.file_identity(p) for p in sorted(path.glob("*.npy"))}},
    )


def _pack_issued(frame: pl.DataFrame, path: Path) -> Generated:
    """Register the issued drawings once in the existing graph cache."""
    path = _unsealed(path)
    drawings = frame["smiles"].unique().sort()
    if not len(drawings):
        raise ValueError("no issued generator drawings to pack")
    if not path.exists():
        cache = mol_cache()
        rows = cache.rows(drawings, workers=min(compile_cache.grant(), 4))
        source = MolStore(cache)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".judge-gen-", dir=path.parent) as temporary:
            dest = Path(temporary) / "packed"
            pack_store([(source, int(row)) for row in rows], dest, threads=min(compile_cache.grant(), 4))
            with suppress(FileExistsError):
                dest.rename(path)
    index = pl.DataFrame({"smiles": drawings}).with_row_index("row")
    packed = _gen_pack(frame.join(index, on="smiles", how="left", validate="m:1", maintain_order="left"), path)
    store = packed.store
    if (len(store.atom_off) != len(drawings) + 1 or (np.diff(store.atom_off) <= 0).any()
            or (np.diff(store.frag_off) <= 0).any() or (np.diff(store.formula_off) <= 0).any()):
        raise ValueError("issued generator drawing lacks a packed graph or fragment formula")
    formulas = [
        hill(dict(zip(ELEMENTS, molecule_formula(store, i).tolist(), strict=True))) for i in range(len(drawings))
    ]
    registered = packed.rows["row"].to_numpy()
    if not np.array_equal(np.asarray(formulas)[registered], packed.rows["formula"].to_numpy()):
        raise ValueError("issued generator formula differs from its packed drawing")
    return packed


def joint_native(max_cuts: int):
    inputs = Inputs()
    return {name: open_panel(NATIVE[name], inputs, max_cuts=max_cuts) for name in PANELS}, inputs


def _w1_generated() -> Generated:
    pool_dir = W1_GENERATED / "pool"
    native_dir = W1_GENERATED / "native/w1"
    binding = receipt.file_digest(native_dir / "native.json")
    if binding["sha256"] != W1_PROOF_SHA:
        raise ValueError("registered W1 generation receipt changed")
    proof = _read(native_dir / "native.json")
    for path, expected in (
        (pool_dir / "pool.json", proof["inputs"]["pool_manifest"]),
        (pool_dir / "pool.parquet", proof["inputs"]["pool"]),
        (native_dir / "table.parquet", proof["outputs"]["table.parquet"]),
    ):
        if receipt.file_digest(path) != expected:
            raise ValueError(f"W1 generated pool receipt changed: {path}")
    pool = pl.read_parquet(pool_dir / "pool.parquet", columns=["qid", "ik14", "key", "smiles", "formula", "writer_rank"])
    index = pl.read_parquet(native_dir / "table.parquet", columns=["qid", "ik14", "row", "ok"])
    bound = pool.join(index, on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
    if bound["row"].null_count():
        raise ValueError("W1 archived generated rows do not bind packed structures")
    packed = _gen_pack(bound.filter("ok").drop("ok").rename({"writer_rank": "gen_rank"}), native_dir / "packed")
    return replace(packed, inputs=packed.inputs | {
        "pool": receipt.file_digest(pool_dir / "pool.parquet"),
        "binding": binding,
    })


def _np_generated() -> Generated:
    # Start with the original frozen proposal pool before PA/PP labelling;
    # prepare exact cached drawings without the transient PA/PP pack.
    pool_digest = receipt.file_digest(NP_POOL)
    if pool_digest["sha256"] != NP_POOL_SHA:
        raise ValueError("registered NP500 generated roster changed")
    pool = (
        pl.scan_parquet(NP_POOL).with_row_index("gen_rank")
        .select("qid", "key", "smiles", "gen_rank", ik14=pl.col("key")).collect()
    )
    cache = mol_cache()
    source = MolStore(cache)
    found = cache.found(pool["smiles"]).sort("row").unique("smiles", maintain_order=True)
    if found.height != pool["smiles"].n_unique():
        raise ValueError("frozen NP500 candidates are missing from the shared graph cache")
    refs = found["row"].to_list()
    gen_formulas = [
        hill(dict(zip(ELEMENTS, molecule_formula(source, row).tolist(), strict=True)))
        for row in refs
    ]
    if not NP_PACK.exists():
        NP_PACK.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".np500-gen-", dir=NP_PACK.parent) as temporary:
            staging = Path(temporary) / "packed"
            pack_store([(source, row) for row in refs], staging, threads=min(compile_cache.grant(), 2))
            with suppress(FileExistsError):
                staging.rename(NP_PACK)
    index = found.select("smiles").with_row_index("row").with_columns(formula=pl.Series("formula", gen_formulas))
    verified = _gen_pack(pool.join(index, on="smiles", how="left", validate="m:1"), NP_PACK)
    return replace(verified, inputs=verified.inputs | {"pool": pool_digest})


def _signed_queries(name: str, panel: Panel) -> pl.DataFrame:
    archived = "np500-table" if name == PERM else name
    family = pl.read_parquet(WITNESSES / f"{archived}-queries.parquet", columns=["qid", "family"])
    return (
        family.join(panel.bags.select("qid", "truth_key", "heavy", "spectra").cast({"qid": family.schema["qid"]}),
                    on="qid", validate="1:1", how="left")
        .sort("qid")
    )


def _roles(
    panel: Panel, queries: pl.DataFrame, generated: Generated | None, db_count: int, gen_count: int,
) -> pl.DataFrame:
    active = queries.select("qid", "truth_key")
    db = (
        panel.rows.select("qid", "ik14", "key", "formula", "row", "rank", "forward_v4")
        .cast({"qid": active.schema["qid"]}).join(active.select("qid"), on="qid", how="semi")
        .sort("qid", "rank", "ik14")
        .unique(["qid", "key"], keep="first", maintain_order=True)
        .filter(pl.col("qid").cum_count().over("qid") <= db_count)
        .with_columns(from_db=pl.lit(True), baseline=pl.col("forward_v4").cast(pl.Float32))
        .select("qid", "ik14", "key", "formula", "row", "from_db", "baseline")
    )
    if generated is not None:
        add = (
            generated.rows.cast({"qid": queries.schema["qid"]})
            .join(active.select("qid"), on="qid", how="semi")
            .join(db.select("qid", "key"), on=["qid", "key"], how="anti")
            .sort("qid", "gen_rank", "ik14")
            .unique(["qid", "key"], keep="first", maintain_order=True)
            .filter(pl.col("qid").cum_count().over("qid") <= gen_count)
            .with_columns(row=pl.col("row") + len(panel.graph.store.atom_off) - 1,
                          from_db=pl.lit(False), baseline=pl.lit(-float("inf"), dtype=pl.Float32))
            .select(*db.columns)
        )
        db = pl.concat((db, add), how="vertical_relaxed")
    return (
        db.join(active, on="qid", validate="m:1", maintain_order="left")
        .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False))
        .with_columns(slot=pl.col("qid").cum_count().over("qid") - 1)
        .drop("truth_key")
        .sort("qid", "slot")
    )


def _acquisition(panel: Panel, scans: np.ndarray, caps: Caps):
    """Gather all signed native scans with a contiguous peak sequence per scan."""
    return _acquisitions(panel.spectra, [scans], caps)


def _acquisitions(spectra, groups: list[np.ndarray], caps: Caps):
    """Pack native scans, retaining scan coordinates and aligned peak features."""
    if not groups or any(len(group) == 0 for group in groups):
        raise ValueError("every judge view needs a signed acquisition")
    scans = np.concatenate(groups)
    width = padded("peak", caps.peaks, spectra.peak_width(scans), 16)
    batch, delta, charge, ce, *features = spectra.batch(scans, width)
    scan_width = max(map(len, groups))
    offsets = np.r_[0, np.cumsum([len(group) for group in groups])]
    bounds = [slice(int(lo), int(hi)) for lo, hi in zip(offsets[:-1], offsets[1:], strict=True)]
    counts = [int(batch.peak_valid[span].sum()) for span in bounds]
    target = padded("combined peaks", 0, max(counts), 16)
    peak_valid = torch.arange(target) < torch.tensor(counts)[:, None]
    grid = torch.arange(scan_width, dtype=torch.int64)[:, None].expand(-1, width)
    masks = [batch.peak_valid[span].flatten() for span in bounds]

    def compact(values: torch.Tensor) -> torch.Tensor:
        rows = []
        for span, use, count in zip(bounds, masks, counts, strict=True):
            value = values[span].flatten(0, 1)[use]
            rows.append(torch.cat((value, value.new_zeros((target - count, *value.shape[1:])))))
        return torch.stack(rows)

    def by_scan(values: torch.Tensor, fill=0) -> torch.Tensor:
        rows = []
        for span in bounds:
            pad = values.new_full((scan_width - (span.stop - span.start), *values.shape[2:]), fill)
            rows.append(torch.cat((values[span, 0], pad)))
        return torch.stack(rows)

    scan_ids = torch.stack([
        F.pad(grid[:len(group)].flatten()[use], (0, target - count))
        for group, count, use in zip(groups, counts, masks, strict=True)
    ])
    domain = getattr(batch, "scan_domain", None)
    packed = replace(
        batch, peak_mz=compact(batch.peak_mz), peak_intensity=compact(batch.peak_intensity),
        peak_valid=peak_valid, peak_scan_id=scan_ids,
        scan_adduct=by_scan(batch.scan_adduct), scan_ce=by_scan(batch.scan_ce, float("nan")),
        scan_pmz=by_scan(batch.scan_pmz), scan_polarity=by_scan(batch.scan_polarity),
        **({"scan_domain": by_scan(domain)} if domain is not None else {}),
    )
    return packed, by_scan(delta), by_scan(charge), by_scan(ce, float("nan")), *(compact(x) for x in features)


def _merge_views(
    reads: list[tuple[SpecAnalogState, PhysicsOut]], scan_counts: list[int],
) -> tuple[SpecAnalogState, PhysicsOut]:
    """Pool contextual scan tiles while keeping each peak localized."""
    views, physics = zip(*reads, strict=True)
    first = views[0]
    peak_counts = torch.stack([spec.peak_valid.sum(dim=1) for spec in views])
    pooled = torch.stack([spec.h_query.float() for spec in views])
    query = (pooled * peak_counts.unsqueeze(-1)).sum(0) / peak_counts.sum(0).clamp_min(1).unsqueeze(-1)
    view = replace(first, h_query=query.to(first.h_query.dtype), **{
        name: torch.cat([getattr(spec, name) for spec in views], dim=1)
        for name in ("h_peak", "phi_query", "peak_shift_ev", "peak_valid", "peak_mz", "peak_intensity")
    })
    n_scans = sum(scan_counts)

    def average(name: str):
        return sum(getattr(out, name) * count for out, count in zip(physics, scan_counts, strict=True)) / n_scans

    out = PhysicsOut(
        average("ll_2cut"), average("ll_unexplained"), average("ll_total"),
        torch.cat([out.peak_hit_prob for out in physics], dim=-1),
        torch.cat([out.peak_residual for out in physics], dim=-1),
        average("atom_error"), average("missing_mass"),
    )
    return view, out


class Held:
    def __init__(self, panels, queries, roles, shapes, component, *, device="cuda", signed_slots=False):
        self.panels, self.queries, self.roles, self.shapes = panels, queries, roles, shapes
        self.emit = torch.compile(component, dynamic=True, fullgraph=True)
        self.encode = torch.compile(component.encode_molecules, dynamic=True, fullgraph=True) if signed_slots else None
        self.device, self.signed_slots = device, signed_slots

    def _physical(self, split: str):
        panel = self.panels[split]
        query, candidates = self.queries[split], self.roles[split]
        packed, budget, caps = self.shapes[split]
        slots = candidates.with_row_index("slot_row")
        by_query = slots.partition_by("qid", as_dict=True)
        empty = slots.head(0)
        for qid, scan in query.select("qid", "spectra").iter_rows():
            slate = by_query.get((qid,), empty)
            n = len(slate)
            rows = np.zeros((1, budget), dtype=np.int64)
            rows[0, :n] = slate["row"].to_numpy()
            valid = np.arange(budget)[None] < n
            formula = np.full_like(rows, -1)
            formula[0, :n] = np.unique(slate["formula"].to_numpy(), return_inverse=True)[1]
            mol, counts = packed.batch(rows, formula, valid, caps)
            scan_ids = np.asarray(scan, dtype=np.int64)
            chunks = [scan_ids[i:i + SCAN_TILE] for i in range(0, len(scan_ids), SCAN_TILE)]
            acquisitions = [_acquisition(panel, chunk, caps) for chunk in chunks]
            correct = torch.zeros((1, budget), dtype=torch.bool)
            from_db = torch.zeros_like(correct)
            correct[0, :n] = torch.from_numpy(slate["is_true"].to_numpy().copy())
            from_db[0, :n] = torch.from_numpy(slate["from_db"].to_numpy().copy())
            slot_rows = np.full((1, budget), -1, dtype=np.int64)
            slot_rows[0, :n] = slate["slot_row"].to_numpy()
            yield qid, mol, counts, acquisitions, [len(chunk) for chunk in chunks], correct, from_db, slot_rows

    def batches(self, split: str, epoch: int):
        for qid, mol, counts, views, scan_counts, correct, from_db, slots in prefetch(self._physical(split)):
            first = PhysicsInputs(mol, views[0][0], counts, *views[0][1:]).to(self.device)
            mark_geometry(first)
            if self.encode is None or len(views) == 1:
                state, spectrum, phys = self.emit(first)
                fragments = None
            else:
                state, fragments = self.encode(first)
                _, spectrum, phys = self.emit(first, state, fragments=fragments)
            if len(views) > 1:
                reads = [(spectrum, phys)]
                for spec, *scan_features in views[1:]:
                    raw = PhysicsInputs(first.mol, spec, first.frag_counts, *scan_features)
                    loaded = raw._replace(**raw.scan_to(self.device))
                    mark_geometry(loaded, shared_molecules=True)
                    _, spectrum, phys = self.emit(loaded, state, fragments=fragments)
                    reads.append((spectrum, phys))
                spectrum, phys = _merge_views(reads, scan_counts)
            static_candidate_bag(state)
            from_db = from_db.to(self.device)
            source = torch.zeros((*correct.shape, 3), device=self.device)
            if self.signed_slots:
                source[..., 0] = from_db
            yield np.array([qid]), JudgeBatch(
                state, spectrum, phys, correct.to(self.device), from_db, source, slot_rows=slots,
            )


def _slot_tile(queries: pl.DataFrame, rows: list[pl.DataFrame], width: int):
    shape = len(rows), width
    graph_rows = np.zeros(shape, dtype=np.int64)
    formula = np.full(shape, -1, dtype=np.int64)
    slots = np.full(shape, -1, dtype=np.int64)
    valid = np.zeros(shape, dtype=bool)
    exact, from_db, wrong_valid = np.zeros_like(valid), np.zeros_like(valid), np.zeros_like(valid)
    wrong_keys = queries["wrong_keys"].to_list() if "wrong_keys" in queries.columns else [None] * len(rows)
    for i, (slate, donor_keys) in enumerate(zip(rows, wrong_keys, strict=True)):
        n = len(slate)
        if n > width:
            raise ValueError("signed slate exceeds the model's joint candidate budget")
        graph_rows[i, :n] = slate["row"].to_numpy()
        formula[i, :n] = np.unique(slate["formula"].to_numpy(), return_inverse=True)[1]
        slots[i, :n] = slate["slot_row"].to_numpy()
        valid[i, :n] = True
        exact[i, :n] = slate["is_true"].to_numpy()
        from_db[i, :n] = slate["from_db"].to_numpy()
        if donor_keys is not None:
            wrong_valid[i, :n] = ~np.isin(slate["key"].to_numpy(), donor_keys)
    return graph_rows, formula, valid, slots, exact, from_db, wrong_valid


class JointJudgeData:
    """Read signed joint slates with the frozen physics v3 graph and scan encoders."""

    def __init__(self, held, graph, spectra, train_queries, train_roles, component, cfg, device):
        self.held, self.graph, self.spectra, self.device = held, graph, spectra, device
        self.train_queries = train_queries
        self.train_roles = {
            name: rows.with_row_index("slot_row").partition_by("qid", as_dict=True)
            for name, rows in train_roles.items()
        }
        self.encode = torch.compile(component.encode_molecules, dynamic=True, fullgraph=True)
        self.emit = torch.compile(component, dynamic=True, fullgraph=True)
        self.caps = Caps(wl_radii=cfg.wl_radii)
        self.width = cfg.top_k_db + cfg.top_k_gen

    def _view(self, scans, mol, counts):
        groups = [np.asarray(group, dtype=np.int64) for group in scans]
        spec, *scan_features = _acquisitions(self.spectra, groups, self.caps)
        return PhysicsInputs(mol, spec, counts, *scan_features)

    def _physical(self, split: str, epoch: int):
        queries = self.train_queries[split]
        if split == "fit":
            queries = queries[np.random.default_rng(epoch).permutation(len(queries))]
        for query in queries.iter_slices(4):
            qids = query["qid"].to_numpy()
            rows = [self.train_roles[split][(qid,)] for qid in qids]
            ids, formula, valid, slots, exact, from_db, wrong_valid = _slot_tile(query, rows, self.width)
            mol, counts = self.graph.batch(ids, formula, valid, self.caps)
            real = self._view(query["scans"], mol, counts)
            wrong = self._view(query["wrong_scans"], mol, counts) if split == "fit" else None
            yield qids, real, wrong, (slots, exact, from_db, wrong_valid)

    def batches(self, split: str, epoch: int):
        if split in PANELS:
            yield from self.held.batches(split, epoch)
            return
        for qids, real, wrong, (slots, exact, from_db, wrong_valid) in prefetch(self._physical(split, epoch)):
            real = real.to(self.device)
            mark_geometry(real, rows_vary=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if wrong is None:
                    state, spec, physics = self.emit(real)
                    wrong_spec = wrong_physics = wrong_mask = None
                else:
                    control = wrong._replace(mol=real.mol, frag_counts=real.frag_counts, **wrong.scan_to(self.device))
                    mark_geometry(control, shared_molecules=True, rows_vary=True)
                    state, fragments = self.encode(real)
                    _, spec, physics = self.emit(real, state, fragments=fragments)
                    _, wrong_spec, wrong_physics = self.emit(control, state, fragments=fragments)
                    wrong_mask = torch.from_numpy(wrong_valid).to(self.device)
            from_db = torch.from_numpy(from_db).to(self.device)
            source = torch.zeros((*from_db.shape, 3), device=self.device)
            source[..., 0] = from_db
            yield qids, JudgeBatch(
                state, spec, physics, torch.from_numpy(exact).to(self.device), from_db, source,
                wrong_spec, wrong_physics, wrong_mask, slots,
            )


def open_judge_data(plan: Plan, cfg, device) -> JointJudgeData:
    """Open only the signed physics release, selected queries and packed draws."""
    inputs = plan.upstream_inputs
    source = _read(inputs["physics_checkpoint"].with_name("fit.json"))
    if source.get("format") != "casmi-specworld-physics-v3":
        raise ValueError("signed joint judge requires HybridFragPhysics v3")
    fit = FitData(max_cuts=source["max_cuts"])
    physical_cfg, emit, _ = open_component(
        inputs["physics_checkpoint"], device, fit_binding=fit.binding, held_report=inputs["physics_held_report"],
    )
    if cfg != physical_cfg:
        raise ValueError("Judge and signed physics configuration differ")
    store = PackedStore(inputs["generated_pack_header"].parent)
    native, _ = joint_native(emit.max_cuts)
    queries = {name: pl.read_parquet(split.queries).sort("qid") for name, split in plan.splits.items()}
    roles = {name: pl.read_parquet(split.candidates).sort("qid", "slot") for name, split in plan.splits.items()}
    shapes = {
        name: (
            JointGraphs(panel.graph.store, None if name == "h1-k128" else store, max_cuts=emit.max_cuts),
            cfg.top_k_db + (0 if name == "h1-k128" else cfg.top_k_gen),
            Caps(wl_radii=cfg.wl_radii),
        )
        for name, panel in native.items()
    }
    held = Held(native, queries, roles, shapes, emit, device=device, signed_slots=True)
    graph = JointGraphs(fit.graph.store, store, max_cuts=emit.max_cuts)
    train_splits = ("fit", "source-calibration")
    return JointJudgeData(
        held, graph, fit.spectra, {name: queries[name] for name in train_splits},
        {name: roles[name] for name in train_splits}, emit, cfg, device,
    )


def held_inputs(args, cfg, max_cuts=2):
    inputs = Inputs()
    w1 = _w1_generated()
    np500 = _np_generated()
    generated = {"w1-disjoint": w1, "np500-table": np500, PERM: np500}
    panels, queries, roles, shapes, splits = {}, {}, {}, {}, {}
    args.out.mkdir(parents=True, exist_ok=False)
    native = {name: open_panel(NATIVE[name], inputs, max_cuts=max_cuts) for name in PANELS}
    query_rosters = {name: _signed_queries(name, panel) for name, panel in native.items()}
    # Deduplicate against either signed NP ensemble slate so generated roles
    # remain identical between the two acquisitions.
    np_db_keys = pl.concat([
        _roles(native[name], query_rosters[name], None, cfg.top_k_db, 0).select("qid", "key")
        for name in ("np500-table", PERM)
    ]).unique().cast({"qid": np500.rows.schema["qid"]})
    np500 = replace(np500, rows=np500.rows.join(np_db_keys, on=["qid", "key"], how="anti"))
    generated.update({"np500-table": np500, PERM: np500})
    for name, panel in native.items():
        query = query_rosters[name]
        if query["spectra"].null_count() or not query["spectra"].list.len().gt(0).all():
            raise ValueError(f"{name} lost a signed acquisition")
        gen = generated.get(name)
        candidates = _roles(panel, query, gen, cfg.top_k_db, args.gen_count)
        split = Split(args.out / f"{name}-roster.parquet", args.out / f"{name}-slots.parquet")
        query.write_parquet(split.queries)
        candidates.write_parquet(split.candidates)
        shapes[name] = (
            JointGraphs(panel.graph.store, gen.store if gen else None, max_cuts=max_cuts),
            cfg.top_k_db + (args.gen_count if gen else 0),
            Caps(wl_radii=cfg.wl_radii),
        )
        panels[name], queries[name], roles[name], splits[name] = panel, query, candidates, split
    plan = Plan(__name__, splits, {}, {}, {name: _witnesses(split, name) for name, split in splits.items()})
    return panels, queries, roles, shapes, generated, plan


def run(args) -> None:
    device = torch.device("cuda")
    with usage.Scope() as scope:
        start = time.monotonic()
        cfg, emit, physics = open_component(args.physics_checkpoint, device)
        checkpoint = _unsealed(args.checkpoint)
        judge_digest = receipt.file_digest(checkpoint)
        proof = _read(checkpoint.with_name("report.json"))
        if proof["checkpoint"] != judge_digest:
            raise ValueError("judge checkpoint differs from its locked component fit")
        ckpt = torch.load(checkpoint, weights_only=True, map_location=device)
        if (ckpt["format"] != FORMAT or ckpt["inputs"]["physics_checkpoint"] != physics
                or ckpt["inputs"] != proof["inputs"] or ckpt["config"] != vars(cfg)):
            raise ValueError("component checkpoint and signed physics inputs disagree")
        judge = ComplexJudge(cfg).to(device).eval()
        judge.load_state_dict(ckpt["state"])
        panels, queries, roles, shapes, generated, plan = held_inputs(args, cfg, emit.max_cuts)
        backend = Held(panels, queries, roles, shapes, emit)
        scorer = torch.compile(judge.with_stage_a, dynamic=True, fullgraph=True)
        summary, results = {}, {}
        for name in PANELS:
            print(json.dumps({"panel": name, "queries": len(queries[name]), "slots": len(roles[name])}), flush=True)
            rows, qs = _scores(scorer, backend, name, plan, args.out, with_stage_a=True)
            summary[name] = _summarize(rows, qs, plan.witnesses[name])
            summary[name]["generated_rows"] = rows.filter(~pl.col("from_db")).height
            results[name] = (rows, qs)
        right, rosters = results["np500-table"]
        perm, _ = results[PERM]
        rho = _rhos(right, perm, ("spec_logits", "stage_a"), rosters)[0]
        gates = {}
        for role, stats in rho.items():
            perm_mrr = summary[PERM]["all"][role]["mrr25"]
            median = stats["median_rho"]
            gates[role] = {"perm_mrr": perm_mrr, **stats,
                           "passed": perm_mrr <= PERM_CAP and median is not None and median <= RHO_CAP}
    receipt.write(args.out / "report.json", {
        "scope": "isolated signed V4 component; archived Gen projections on W1 and NP500; H1 native only",
        "phase": "component", "panels": summary, "usage": scope.report(), "wall_s": time.monotonic() - start,
        "checkpoint": judge_digest, "physics": physics,
        "generated": {name: item.inputs for name, item in generated.items() if name != PERM},
        "swap": gates,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--physics-checkpoint", type=Path)
    parser.add_argument("--inspect", action="store_true", help="verify and count held roles without computing scores")
    parser.add_argument("--gen-count", type=int, default=16, choices=range(1, 33))
    args = parser.parse_args()
    if args.inspect:
        from casmi.specworld.contracts import SpecWorldConfig

        with usage.Scope() as scope:
            _, queries, roles, _, generated, plan = held_inputs(args, SpecWorldConfig())
        receipt.write(args.out / "projection.json", {
            "panels": {name: {"queries": len(queries[name]), "rows": len(roles[name]),
                              "gen_rows": roles[name].filter(~pl.col("from_db")).height,
                              "witnesses": len(plan.witnesses[name])} for name in PANELS},
            "generated": {name: item.inputs for name, item in generated.items() if name != PERM},
            "usage": scope.report(),
        })
        return
    if args.checkpoint is None or args.physics_checkpoint is None:
        parser.error("scoring requires both locked checkpoints")
    if not os.environ.get("MLQ_JOB_ID"):
        parser.error("held evaluation requires an mlq GPU job wrapped by gpuscope")
    use_expandable_segments()
    use_blocking_sync()
    run(args)


if __name__ == "__main__":
    main()
