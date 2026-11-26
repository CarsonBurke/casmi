"""Read signed sparse topology cohorts with the frozen Omni V4 emitter on CPU."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.batchbuf import views
from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.backbone import BackboneOut, extract_backbone, load_frozen_omni
from casmi.isoformer.data import build_peak_bag, precompute_peak_bag_cpu
from casmi.isoformer.eval import _pack_read_batches
from casmi.isoformer.library import LibraryEvidence
from casmi.isoformer.library_data import LibrarySidecar, LibraryWideTopologySidecar, project_library
from casmi.isoformer.model import PeakBag
from casmi.omni.data import QueryCells, QueryReadCollator, QueryReadSet, store_peak_counts
from casmi.omni.evaluate import count_basis
from casmi.omni.model import OmniModel
from scripts.iso_rag.topology_wide import INDEPENDENT, WideInputs, midpoint_bags
from scripts.iso_rag.v4_counted_plan import BACKBONE
from scripts.iso_rag.v4_preflight import read, verified

TOPOL_LANES = Path("tmp/iso_rag_20261125/e2e-topology-lanes")
LAYOUT = Path("tmp/iso_rag_20261125/v4-counted-donor-plan/layout.json")
HITS = 32

NativeDoseBatch = tuple[BackboneOut, PeakBag, LibraryEvidence, dict]


def load_dose_backbone(data: Path, checkpoint: Path | None = None) -> tuple[OmniModel, dict]:
    """Check the exact counted V4 checkpoint, allowing relocation with identical bytes."""
    path = data.parent / BACKBONE if checkpoint is None else checkpoint
    binding = read(data / LAYOUT)["inputs"]["backbone_checkpoint"]
    return load_frozen_omni(verified(path, binding), torch.device("cpu")), binding


def select_signed_site_cohort(
    bags: pl.DataFrame, candidate_keys: np.ndarray, site_keys: np.ndarray, groups: int,
) -> tuple[np.ndarray, np.ndarray, list[list[int]], int]:
    """Midpoint sample sorted acquisition representatives and keep only signed site rows.

    The population contains one lowest-ID site-bearing bag per physical scan tuple.
    Arrays return physical bag IDs and selected (compact query index, graph row) keys.
    """
    if groups <= 0:
        raise ValueError("the number of acquisition groups must be positive")
    keys = candidate_keys[np.unique(site_keys[:, 0])]
    eligible = set(map(int, keys[:, 0]))
    cohort: dict[tuple[int, ...], int] = {}
    for bag_id, scans in bags.sort("bag_id").select("bag_id", "spectra").iter_rows():
        if bag_id not in eligible:
            continue
        scans = tuple(sorted(scans))
        if not scans or len(set(scans)) != len(scans):
            raise ValueError("a topology-bearing bag has no acquisitions or repeats a scan")
        cohort.setdefault(scans, bag_id)
    if not cohort:
        raise ValueError("no signed topology-bearing acquisition groups")
    representatives = list(cohort.items())
    indices = midpoint_bags(len(representatives), groups)
    sample = [representatives[i] for i in indices]
    q_to_bag = np.asarray([bag for _, bag in sample], dtype=np.int64)
    found = np.isin(keys[:, 0], q_to_bag)
    kept = keys[found].copy()
    kept[:, 0] = np.searchsorted(q_to_bag, kept[:, 0])
    return q_to_bag, kept, [list(scans) for scans, _ in sample], len(cohort)


def _query_cells(keys: np.ndarray, acquisitions: list[list[int]]) -> QueryCells:
    spec_by_cell = [acquisitions[q] for q in keys[:, 0]]
    lengths = np.asarray([len(scans) for scans in spec_by_cell])
    return QueryCells.of_terms(
        np.repeat(np.arange(len(keys)), lengths), np.repeat(keys[:, 0], lengths), np.repeat(keys[:, 1], lengths),
        np.concatenate(spec_by_cell),
    )


def _native_counts(source: WideInputs, bags_dir: Path, packed: Path, graph: Path, adducts: tuple[str, ...]) -> Path:
    if source.lane == "fit":
        edge_json = source.checked(
            "native_edge_count", bags_dir / "edges.json", source.layout["config"]["s3_inputs"]["geometry"],
        )
        count = read(edge_json)
        if count["rows_id"] != rows_id(graph):
            raise ValueError("fit edge counts address another packed graph order")
        path = source.checked("native_edges", bags_dir / "edges.npz", count["output"])
    else:
        table = graph.parent
        path = table / "edges.npz"
        origin = path.resolve().parent
        if (
            not packed.samefile(origin / "spectra")
            or any(not (graph / name).samefile(origin / "packed" / name)
                   for name in ("formula_off.npy", "formula_mass.npy", "formulas.npy", "frag_off.npy"))
        ):
            raise ValueError("native edge count axes differ from the signed read table")
        count = source.read("native_edge_count", origin / "count.json")
        if count["basis"] != count_basis(origin, adducts):
            raise ValueError("native edge counts have another build, adduct vocabulary, or hit cap")
        path = source.checked("native_edges", path, count.get("output"))
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["hits"]) != HITS or int(archive["widest"]) != count["widest"] or count["widest"] > HITS:
            raise ValueError("native edge archive does not fit the registered match window")
    return path


def lane_batches(
    data: Path, lane: str, net: OmniModel, *, groups: int = 16, p_max: int = 160, s_max: int = 12,
    stage: Callable | None = None,
) -> tuple[dict, Iterator[NativeDoseBatch]]:
    """Prepare a label-free native read with every physical scan of each sampled bag."""
    if lane not in INDEPENDENT:
        raise ValueError(f"unregistered topology diagnostic lane {lane!r}")
    source = WideInputs(data, lane)
    sidecar_path = data / TOPOL_LANES / lane
    source.checked("dose_parent", sidecar_path / "manifest.json", source.inputs["base"])
    topology = source.read("dose_topology", sidecar_path / "topology/manifest.json")
    if topology["config"]["lane"] != lane or topology["purpose"] != ("fit" if lane == "fit" else "evaluation"):
        raise ValueError("topology companion has another lane or purpose")
    bags_dir = (source.origin / source.spec["tables"]["bags"]["path"]).parent
    packed = source.origin / source.spec["stores"]["packed"]["path"]
    graph = source.origin / source.spec["stores"]["graph"]["path"]
    sidecar = LibrarySidecar.open(
        sidecar_path, bags_dir, packed, graph, donor_readout=True, flash_analog=True,
        topology=True, topology_fit=lane == "fit",
    )
    if not isinstance(sidecar.topology, LibraryWideTopologySidecar):
        raise ValueError("expected a signed sparse topology companion")
    bags = pl.read_parquet(bags_dir / "bags.parquet", columns=["bag_id", "spectra"])
    q_to_bag, keys, acquisitions, population = select_signed_site_cohort(
        bags, sidecar.candidate_keys, sidecar.topology.site_keys, groups,
    )

    source_store = source.origin / source.spec["stores"]["query_store"]["path"]
    adducts = tuple(net.cfg.adducts)
    adduct_path = source.store("query_store", "adducts.txt")
    if tuple(adduct_path.read_text().splitlines()) != adducts:
        raise ValueError("signed acquisition adduct axes differ from the frozen V4 model")
    source.store("query_store", "peak_off.npy")
    edges = _native_counts(source, bags_dir, packed, graph, adducts)
    store, spectra = PackedStore(graph), PackedSpectra.load(packed)
    raw = store_peak_counts(spectra, source_store)
    cells = _query_cells(keys, acquisitions)
    cands = int(np.bincount(cells.query).max())
    rs = QueryReadSet(lane, store, spectra, cells, cands=cands)
    costs = CostTables(store, spectra, edges)
    inst_counts = costs.inst(rs.i_mol, rs.i_spec)[:, 4]
    shapes, buckets = _pack_read_batches(rs, costs, cands=cands, max_units=1, edge_counts=inst_counts)
    metadata = {
        "groups": len(q_to_bag), "eligible_groups": population, "bag_ids": q_to_bag.tolist(),
        "candidates": len(keys), "acquisitions": sum(map(len, acquisitions)), "instances": len(rs.i_mol),
        "native_counted_edges": int(inst_counts.sum()), "frag_scan_pairs": int(costs.frags[rs.i_mol].sum()),
        "p_max": p_max, "s_max": s_max, "hits": HITS, "inputs": source.inputs,
    }

    def batches() -> Iterator[NativeDoseBatch]:
        collators = [QueryReadCollator(store, spectra, shape, raw_peaks=raw) for shape in shapes]
        layouts = [shape.layout()[0] for shape in shapes]
        for batch, bk in enumerate(buckets):
            shape, layout = shapes[bk], layouts[bk]
            collated = collators[bk](rs, batch, include_physical_slots=True)
            buf = collated["buf"]
            pre = precompute_peak_bag_cpu(buf, shape, p_max=p_max, s_max=s_max, layout=layout)
            evidence = project_library(sidecar, rs, batch, q_to_bag, collated["slot_spec"], pre)
            v = views(buf, layout)
            lo, hi = rs.instances(batch)
            staged = stage(v, shape, pre, evidence, instance_edges=inst_counts[lo:hi]) if stage is not None else None
            with torch.no_grad():
                bb = extract_backbone(net, v, shape, HITS, read=True, fragment_routes=True)
                expected = int(inst_counts[lo:hi].sum())
                n_edges = int(bb.table.n)
                if int(bb.edge_overflow) or n_edges != expected:
                    raise ValueError(f"{lane} batch {batch}: emitted {n_edges} edges, expected {expected} guarded edges")
                bag, _ = build_peak_bag(v, bb, shape, p_max=p_max, s_max=s_max, pre=pre)
            a, e = rs.batch(batch)
            yield bb, bag, evidence, {
                "bag_ids": q_to_bag[rs.u_query[a:e]].tolist(), "instances": hi - lo, "native_edges": n_edges,
                "physical_scans": len(collated["slot_spec"]),
                **({"staged": staged} if stage is not None else {}),
            }

    return metadata, batches()
