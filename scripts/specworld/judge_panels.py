"""Project frozen generated candidates and signed native panels onto joint judge bags."""

from __future__ import annotations

import argparse
import os
import time
from bisect import bisect_right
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
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.contracts import PhysicsOut, SpecAnalogState
from casmi.specworld.judge import ComplexJudge
from scripts.compset_align.read import _rhos
from scripts.specworld.judge_graphs import WLGraphFragments
from scripts.specworld.physics_data import (
    Caps,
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
NP_GENERATED = WRITER / "joint_verifier_20261127"
NP_POOL = WRITER / "c3_autopsy_20261127/np500_k16_pool.parquet"
SUPPLEMENT = Path("data/tmp/specworld_judge_20261127/np500-gen-supplement")
SCAN_TILE = 8
NATIVE = {"w1-disjoint": "w1", "np500-table": "np500-table",
          PERM: PERM, "h1-k128": "h1-k128"}


@dataclass(frozen=True)
class Generated:
    rows: pl.DataFrame
    stores: tuple[PackedStore, ...]
    inputs: dict


class JointGraphs(WLGraphFragments):
    """Read native and generated graphs directly from their immutable packs."""

    def __init__(self, native: PackedStore, generated: tuple[PackedStore, ...], *, max_cuts: int = 2):
        super().__init__(native, max_cuts=max_cuts)
        self.stores = (native, *generated)
        self.ends = np.cumsum([len(store.atom_off) - 1 for store in self.stores]).tolist()
        self.additional = tuple(GraphFragments(store, max_cuts=max_cuts) for store in generated)

    def _position(self, row: int) -> tuple[int, int]:
        index = bisect_right(self.ends, row)
        return index, row - (self.ends[index - 1] if index else 0)

    def store_row(self, row: int):
        index, local = self._position(row)
        return self.stores[index], local

    def _record(self, row: int):
        index, local = self._position(row)
        return self.additional[index - 1].record(local) if index else super()._record(local)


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
        frame.drop("smiles"), (PackedStore(path),),
        {"packed_header": receipt.file_digest(path / "packed.json"),
         "source_rows": receipt.file_digest(path / "source_rows.npy"),
         "graph_files": {p.name: receipt.file_identity(p) for p in sorted(path.glob("*.npy"))}},
    )


def _w1_generated() -> Generated:
    pool_dir = W1_GENERATED / "pool"
    native_dir = W1_GENERATED / "native/w1"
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
        "binding": receipt.file_digest(native_dir / "native.json"),
    })


def _cached_formula(store: MolStore, row: int) -> str:
    counts, masses = store.formula_table(row)
    if not len(masses):
        raise ValueError("generated drawing lacks its cached whole-molecule formula")
    return hill(dict(zip(ELEMENTS, counts[int(masses.argmax())].tolist(), strict=True)))


def _np_generated() -> Generated:
    # The original frozen candidate pool is the selection source. The later
    # PA/PP branch is label-conditioned; use its pack only for row lookup.
    pool = (
        pl.scan_parquet(NP_POOL).with_row_index("gen_rank")
        .select("qid", "key", "smiles", "gen_rank", ik14=pl.col("key")).collect()
    )
    lookup = pl.concat([
        pl.read_parquet(NP_GENERATED / f"prep/np500_{lane}_in.parquet", columns=["smiles", "row", "formula"])
        for lane in ("pa", "pp")
    ]).unique()
    covered = pool.join(lookup, on="smiles", how="inner", validate="m:1", maintain_order="left")
    packed = _gen_pack(covered, NP_GENERATED / "np500_pack/packed")
    uncovered = pool.join(lookup.select("smiles"), on="smiles", how="anti")
    if uncovered.is_empty():
        return replace(packed, inputs=packed.inputs | {"pool": receipt.file_digest(NP_POOL)})

    cache = mol_cache()
    source = MolStore(cache)
    found = cache.found(uncovered["smiles"]).sort("row").unique("smiles", maintain_order=True)
    if found.height != uncovered["smiles"].n_unique():
        raise ValueError("frozen NP500 candidates are missing from the shared graph cache")
    refs = found["row"].to_list()
    gen_formulas = [_cached_formula(source, row) for row in refs]
    if not SUPPLEMENT.exists():
        SUPPLEMENT.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".np500-supplement-", dir=SUPPLEMENT.parent) as temporary:
            staging = Path(temporary) / "packed"
            pack_store([(source, row) for row in refs], staging, threads=min(compile_cache.grant(), 2))
            with suppress(FileExistsError):
                staging.rename(SUPPLEMENT)
    supplement_rows = found.select("smiles").with_row_index("row").with_columns(formula=pl.Series("formula", gen_formulas))
    supplemental = _gen_pack(
        uncovered.join(supplement_rows, on="smiles", how="left", validate="m:1"), SUPPLEMENT,
    )
    offset = len(packed.stores[0].atom_off) - 1
    missing = supplemental.rows.with_columns(pl.col("row") + offset).select(*packed.rows.columns)
    return Generated(
        pl.concat((packed.rows, missing), how="vertical_relaxed"),
        (*packed.stores, *supplemental.stores),
        packed.inputs | {"pool": receipt.file_digest(NP_POOL), "supplement": supplemental.inputs},
    )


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
    width = padded("peak", caps.peaks, panel.spectra.peak_width(scans), 16)
    batch, delta, charge, ce, features = panel.spectra.batch(scans, width)
    keep = batch.peak_valid.flatten()
    n_peaks = int(keep.sum())
    target = padded("combined peaks", 0, n_peaks, 16)
    extra = target - n_peaks

    def compact(values: torch.Tensor) -> torch.Tensor:
        return F.pad(values.flatten()[keep], (0, extra)).unsqueeze(0)

    grid = torch.arange(len(scans), dtype=torch.int64).expand(width, -1).T
    packed = replace(
        batch, peak_mz=compact(batch.peak_mz), peak_intensity=compact(batch.peak_intensity),
        peak_valid=(torch.arange(target) < n_peaks)[None], peak_scan_id=compact(grid),
        scan_adduct=batch.scan_adduct.transpose(0, 1), scan_ce=batch.scan_ce.transpose(0, 1),
        scan_pmz=batch.scan_pmz.transpose(0, 1), scan_polarity=batch.scan_polarity.transpose(0, 1),
        scan_domain=None if batch.scan_domain is None else batch.scan_domain.transpose(0, 1),
    )
    features = F.pad(features.flatten(0, 1)[keep], (0, 0, 0, extra)).unsqueeze(0)
    return packed, delta.transpose(0, 1), charge.transpose(0, 1), ce.transpose(0, 1), features


def _merge_views(
    reads: list[tuple[SpecAnalogState, PhysicsOut]], scan_counts: list[int],
) -> tuple[SpecAnalogState, PhysicsOut]:
    """Pool contextual query tiles and retain the per-scan mean physics."""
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
    def __init__(self, panels, queries, roles, shapes, component):
        self.panels, self.queries, self.roles, self.shapes = panels, queries, roles, shapes
        self.emit = torch.compile(component, dynamic=True, fullgraph=True)

    def _physical(self, split: str):
        panel = self.panels[split]
        query, candidates = self.queries[split], self.roles[split]
        packed, budget, caps = self.shapes[split]
        by_query = candidates.partition_by("qid", as_dict=True)
        empty = candidates.head(0)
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
            yield qid, mol, counts, acquisitions, [len(chunk) for chunk in chunks], correct, from_db

    def batches(self, split: str, epoch: int):
        for qid, mol, counts, views, scan_counts, correct, from_db in prefetch(self._physical(split)):
            first = PhysicsInputs(mol, views[0][0], counts, *views[0][1:]).to("cuda")
            mark_geometry(first)
            state, spectrum, phys = self.emit(first)
            if len(views) > 1:
                reads = [(spectrum, phys)]
                for spec, *acquisition in views[1:]:
                    raw = PhysicsInputs(first.mol, spec, first.frag_counts, *acquisition)
                    loaded = raw._replace(**raw.scan_to("cuda"))
                    mark_geometry(loaded)
                    _, spectrum, phys = self.emit(loaded, state)
                    reads.append((spectrum, phys))
                spectrum, phys = _merge_views(reads, scan_counts)
            static_candidate_bag(state)
            source = torch.zeros((*correct.shape, 3), device="cuda")
            yield np.array([qid]), JudgeBatch(state, spectrum, phys, correct.to("cuda"), from_db.to("cuda"), source)


def held_inputs(args, cfg, max_cuts):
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
            JointGraphs(panel.graph.store, gen.stores if gen else (), max_cuts=max_cuts),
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
