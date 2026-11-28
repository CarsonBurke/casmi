"""Score the five frozen NeuralMS outer panels using graph and scan ordinals."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.cuda_graph import use_expandable_segments
from casmi.neuralms.data import (
    GRAPH_FILES,
    GraphStore,
    collate_graphs,
    collate_scans,
    graph_from_smiles,
    to_device,
)
from casmi.spectra import SpectrumStore
from scripts.forward_v3.report import within_query_spearman
from scripts.frag_physics.roster import Inputs, read
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.neuralms.train import FORMAT as FIT_FORMAT
from scripts.path_ion_fit.report import PHYSICAL, SLOT, exact_identity, score_k64

PANELS = ("w1", "np500-table", "np500-table_perm", "np500-k128", "h1-k128")
K64 = ("np500-table", "np500-table_perm")
STAGES = Path("tmp/path_ion_fit_20261126")
FORWARD = Path("tmp/codex_fwd_cascade_20261127/held-scores")
FORWARD_SHA = "408ea55f3472412005701eaac536f1af6484edd664cfcae3434b14019d4b2641"
FORWARD_CHECKPOINT = "f6bc19850481ab8b46c29cc65816e1f1a4742702b9f3343c1b8f93c66b15a7be"
FORWARD_COL = "forward_v3_ll"  # archived column name shared by the cascade scorer
FEATURES = Path("tmp/forward_v3_20261126/held-peak-features")
E2E = Path("tmp/e2e_v10_2_20261127/eval")
E2E_CHECKPOINT = {"sha256": "ec1d899a2f73d7b87c76b337c007c48dfac2b7e447c9ab0a5010732db42f6b73", "bytes": 65242863}
E2E_K64_SHA = {
    "np500-table": "180bb232129362a48ef7f6282d234e9b76f8fd81abc77e6288317b0964c0f3a5",
    "np500-table_perm": "c2207ea8cd5aa09cfc07f1c13f42a61136adc9cf305bde03f396e59b3b08d928",
}
ARMS = ("neuralms", "forward_v4")
FUSION_WEIGHT = 0.5


def require_stamps(path: Path, stamps: dict, *, witness: Path | None = None) -> None:
    original = receipt.file_identity(witness) if witness else None
    live = receipt.raw_file_identity(witness) if witness else None
    for name, stamp in stamps.items():
        current = receipt.file_identity(path / name)
        if current == stamp:
            continue
        # The registered rebind records this mount's device change. Inode,
        # size and both timestamps must still match each individual array.
        if (original is not None and live[1:] == original[1:] and current[1:] == stamp[1:]
                and current[0] == live[0] and stamp[0] == original[0]):
            continue
        raise ValueError(f"signed input changed: {path / name}")


@dataclass
class Panel:
    name: str
    bags: pl.DataFrame
    rows: pl.DataFrame
    graph: GraphStore
    spectra: SpectrumStore
    cell: np.ndarray
    mol: np.ndarray
    scan: np.ndarray
    physical: dict


def open_panel(data: Path, name: str, inputs: Inputs) -> Panel:
    """Open only graph arrays and the frozen physical row/scan ledgers."""
    if name not in PANELS:
        raise ValueError(f"unregistered NeuralMS panel: {name}")
    archive = data / FORWARD
    release = read(inputs.bind(archive / "scores.json", FORWARD_SHA))
    if release["binding"]["checkpoint"]["sha256"] != FORWARD_CHECKPOINT or set(release["panels"]) != set(PANELS):
        raise ValueError("unexpected Forward-v4.0 release")
    marker = read(inputs.bind(archive / f"{name}.json", release["panels"][name]))
    if (marker["binding"]["panel"] != name
            or any(marker["binding"][k] != v for k, v in release["binding"].items())):
        raise ValueError(f"{name}: Forward-v4.0 lane disagrees with the release")
    stage = data / STAGES / ("eval" if name == "w1" else "eval-bounded") / name
    layout = read(inputs.bind(stage / "manifest.json", marker["binding"]["stage"]))
    if layout["panel"] != name or layout["format"] != "path-ion-eval-input-v1":
        raise ValueError(f"{name}: unsupported physical ordinal ledger")
    needed = ("rows.parquet", "bags.parquet", "cell_index.npy", "i_mol.npy", "i_spec.npy")
    require_stamps(stage, {f: layout["outputs"][f] for f in needed})
    rows = pl.read_parquet(stage / "rows.parquet")
    bags = pl.read_parquet(stage / "bags.parquet")
    cell, mol, scan = (np.load(stage / f, mmap_mode="r", allow_pickle=False) for f in needed[2:])
    if (len(rows) != marker["rows"] or len(bags) != layout["counts"]["bags"]
            or not len(cell) == len(mol) == len(scan) == marker["instances"]
            or not np.array_equal(rows["cell_index"].to_numpy(), np.arange(len(rows)))
            or cell.min() < 0 or cell.max() >= len(rows) or not np.array_equal(rows["row"].to_numpy()[cell], mol)):
        raise ValueError(f"{name}: malformed signed physical ordinal ledger")

    bindings = layout["bindings"]
    graph_path, = (Path(p) for p in bindings if p.endswith("/packed/packed.json"))
    inputs.bind(graph_path, bindings[str(graph_path)])
    graph = GraphStore(graph_path.parent)
    if mol.min() < 0 or mol.max() >= len(graph) or (graph.atom_off[mol] == graph.atom_off[mol + 1]).any():
        raise ValueError(f"{name}: candidate without a graph")
    physical = {
        str((graph.path / f"{key}.npy").resolve()): receipt.file_identity(graph.path / f"{key}.npy")
        for key in GRAPH_FILES
    }
    evidence = next((Path(p) for p in bindings if p.endswith("/evidence.json")), None)
    if evidence is not None:
        source = read(inputs.bind(evidence, bindings[str(evidence)]))
        stamps = {f"{key}.npy": source["table_files"][f"packed/{key}.npy"] for key in GRAPH_FILES}
        require_stamps(graph.path, stamps, witness=Path(layout["spectra"]) / "ce.npy")

    sidecar = data / FEATURES / ("np500-table" if name == "np500-k128" else name) / "manifest.json"
    raw_link = read(inputs.bind(sidecar, marker["binding"]["peaks"]))
    raw_path = Path(raw_link["raw_path"])
    require_stamps(raw_path, raw_link["raw"])
    packed = Path(layout["spectra"])
    if Path(raw_link["packed_path"]).resolve() != packed.resolve():
        raise ValueError(f"{name}: raw peak manifest addresses a different scan space")
    require_stamps(packed, {key: layout["spectra_stamps"][key] for key in ("ce.npy", "adduct_id.npy")})
    spectra = SpectrumStore(raw_path)
    selected = np.unique(scan)
    if selected[0] < 0 or selected[-1] >= len(spectra):
        raise ValueError(f"{name}: invalid physical acquisition row")
    for key, current in (("ce", spectra.ce), ("adduct_id", spectra.adduct_id)):
        sealed = np.load(packed / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        if not np.array_equal(current[selected], sealed[selected], equal_nan=True):
            raise ValueError(f"{name}: raw {key} differs from registered acquisitions")
    if list(spectra.adducts.names) != layout["adducts"]:
        raise ValueError(f"{name}: raw adduct vocabulary differs from the registered one")
    for file in ("ce.npy", "adducts.txt"):
        inputs.bind(raw_path / file)
    if name not in K64:
        source = next(Path(p) for p in bindings if p.endswith(f"/eval/{name}/bags.parquet"))
        signed_bags = pl.read_parquet(inputs.bind(source, bindings[str(source)])).filter(variant="primary")
        exact_identity(bags, signed_bags, ("bag_id", "qid"), name)
        bags = signed_bags.select(
            "bag_id", "qid", "spectra", "mass", "truth_formula", "truth_smiles", "truth_key",
            *(("pool",) if name == "w1" else ()),
        )
    else:
        source = next(Path(p) for p in bindings if p.endswith("/np500-native/panel.parquet"))
        queries = next(Path(p) for p in bindings if p.endswith("/queries.parquet"))
        key_path = inputs.bind(source, bindings[str(source)])
        signed_bags = pl.read_parquet(inputs.bind(queries, bindings[str(queries)])).with_columns(bag_id=pl.col("qid"))
        exact_identity(bags, signed_bags, ("bag_id", "qid"), name)
        truth = pl.read_parquet(key_path, columns=["qid", "mkey", "is_true"]).filter("is_true")
        truth = truth.select("qid", pl.col("mkey").alias("truth_key")).unique()
        # Both K64 lanes share the K128 truth formula and mass. The permuted lane retains its own scans.
        k128 = data / STAGES / "eval-bounded/np500-k128/manifest.json"
        k128_mark = read(inputs.bind(archive / "np500-k128.json", release["panels"]["np500-k128"]))
        k128_layout = read(inputs.bind(k128, k128_mark["binding"]["stage"]))
        k128_labels = next(Path(p) for p in k128_layout["bindings"] if p.endswith("/eval/np500-k128/bags.parquet"))
        meta = pl.read_parquet(inputs.bind(k128_labels, k128_layout["bindings"][str(k128_labels)]))
        bags = (signed_bags.join(truth, on="qid", validate="1:1")
                .join(meta.filter(variant="primary").select("qid", "truth_key", "mass", "truth_formula", "truth_smiles"),
                      on=["qid", "truth_key"], how="left", validate="1:1")
                .select("bag_id", "qid", "spectra", "mass", "truth_formula", "truth_smiles", "truth_key"))
        if bags.height != signed_bags.height or bags["truth_formula"].null_count():
            raise ValueError(f"{name}: missing K64 truth labels")

    forward = pl.read_parquet(inputs.bind(archive / f"{name}.parquet", marker["output"]))
    forward = forward.select(*[pl.col(c).cast(rows.schema[c], strict=True) for c in PHYSICAL],
                             pl.col(FORWARD_COL).alias("forward_v4"), "scan_count")
    exact_identity(rows, forward, PHYSICAL, f"{name} Forward-v4.0")
    counts = np.bincount(cell, minlength=len(rows))
    rows = rows.join(forward, on=PHYSICAL, validate="1:1", maintain_order="left")
    if not np.array_equal(counts, rows["scan_count"].to_numpy()) or not rows["forward_v4"].is_finite().all():
        raise ValueError(f"{name}: Forward-v4.0 score coverage changed")
    return Panel(name, bags, rows, graph, spectra, cell, mol, scan, physical)


def truth_labels(panel: Panel, rows: pl.DataFrame) -> pl.DataFrame:
    rows = rows.join(panel.bags.select("bag_id", "qid", "truth_key"), on=["bag_id", "qid"],
                     validate="m:1", maintain_order="left")
    if rows["truth_key"].null_count():
        raise ValueError(f"{panel.name}: score row without a signed truth key")
    return rows.with_columns(is_true=pl.col("key") == pl.col("truth_key"))


def comparator(data: Path, panel: Panel, inputs: Inputs) -> pl.DataFrame:
    base = data / E2E
    name = panel.name
    if name in K64:
        path = inputs.bind(base / f"{name}-k64.parquet", E2E_K64_SHA[name])
        table = pl.read_parquet(path, columns=["qid", "ik14", "scored_by_iso", "score"])
        table = table.filter("scored_by_iso").with_columns(bag_id=pl.col("qid"))
    else:
        path = base / f"{name}.parquet"
        witness = read(inputs.bind(path.with_suffix(".receipt.json")))
        wide = data / f"tmp/iso_rag_20261125/wide-donors/{name}-input/input.json"
        seal = read(inputs.bind(wide))
        if (witness["inputs"]["checkpoint"] != E2E_CHECKPOINT or witness["config"]["library_ablated"]
                or any(witness["inputs"][field] != seal["tables"][field]["digest"]
                       for field in ("bags", "candidates"))):
            raise ValueError(f"{name}: different E2E v10.2 checkpoint, acquisitions or drawings")
        table = pl.read_parquet(inputs.bind(path, witness["output"]), columns=[*SLOT, "score"])
    table = table.select(*[pl.col(c).cast(panel.rows.schema[c], strict=True) for c in SLOT],
                         pl.col("score").alias("e2e_v10_2"))
    # The K128 E2E archive can contain auxiliary backgrounds in addition to primary bags.
    table = table.join(panel.bags.select("bag_id", "qid"), on=["bag_id", "qid"], how="semi")
    exact_identity(panel.rows, table.filter(pl.col("e2e_v10_2").is_finite()), SLOT, f"{name} E2E v10.2 finite rows")
    return table.filter(pl.col("e2e_v10_2").is_finite())


def cohort_flags(panel: Panel) -> pl.DataFrame:
    source = panel.spectra
    names = np.asarray(source.adducts.names)
    conditions = []
    scans_in_bag = panel.bags["spectra"].to_list()
    for scans in scans_in_bag:
        scans = np.asarray(scans, np.int64)
        adduct_id = source.adduct_id[scans]
        if (adduct_id < 0).any():
            raise ValueError(f"{panel.name}: acquisition outside the signed adduct vocabulary")
        adducts = names[adduct_id]
        ce = np.isfinite(source.ce[scans]).sum(axis=-1)
        conditions.append(("[M+Na]+" in adducts, "[M+Cl]-" in adducts, bool((ce >= 2).any()), len(scans) >= 2))
    heavy = pl.col("mass") >= 550.
    w1 = [((pl.col("pool") == "np") & heavy).alias("heavy_np")] if panel.name == "w1" else []
    flags = pl.DataFrame(conditions, schema=["sodium", "chloride", "ramped_ce", "multi_acquisition"], orient="row")
    return (panel.bags.hstack(flags)
            .with_columns(*w1, heavy=heavy, halogen=pl.col("truth_formula").str.contains(r"Br|Cl"))
            .drop("spectra", "truth_smiles"))


def summarize(query: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    def slice_metrics(subset):
        result = {
            "queries": subset.height,
            "reached_truth": int(subset["reached_truth"].sum()),
            "mrr_at_25_expected_ties": {arm: subset[arm].mean() for arm in arms},
        }
        if subset.height:
            delta = (subset["neuralms"] - subset["forward_v4"]).to_numpy()
            result["neuralms_minus_forward_formula_ci"] = paired(delta, subset["truth_formula"].to_numpy())
        return result

    cohorts = ("sodium", "chloride", "heavy", "halogen", "ramped_ce", "multi_acquisition")
    return {"all": slice_metrics(query)} | {
        cohort: slice_metrics(query.filter(cohort)) for cohort in (*cohorts, "heavy_np") if cohort in query.columns
    }


def measure(panel: Panel, scored: pl.DataFrame, e2e: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    rows = truth_labels(panel, scored.join(e2e, on=SLOT, validate="1:1", maintain_order="left"))

    def z(name):
        col = pl.col(name)
        return (col - col.mean().over("bag_id")) / col.std(ddof=0).over("bag_id").clip(lower_bound=1e-8)

    e = "e2e_v10_2"
    rows = rows.with_columns(
        (z("neuralms") + FUSION_WEIGHT * z(e)).alias("neuralms_plus_e2e"),
        (z("forward_v4") + FUSION_WEIGHT * z(e)).alias("forward_v4_plus_e2e"),
        (z(e) + FUSION_WEIGHT * z("neuralms")).alias("e2e_plus_neuralms"),
        (z(e) + FUSION_WEIGHT * z("forward_v4")).alias("e2e_plus_forward_v4"),
    )
    truth = rows.group_by("bag_id").agg(reached_truth=pl.col("is_true").any())
    bags = (cohort_flags(panel).join(truth, on="bag_id", how="left", validate="1:1")
            .with_columns(pl.col("reached_truth").fill_null(False)))
    arms = (*ARMS, e, "neuralms_plus_e2e", "forward_v4_plus_e2e", "e2e_plus_neuralms", "e2e_plus_forward_v4")
    query = expected_rr(bags, rows, arms)
    cohorts = {
        "E2E_HIT": query.filter(pl.col(e) == 1.),
        "E2E_MISS": query.filter(pl.col(e) < 1.),
        "E2E_MISS_reachable": query.filter((pl.col(e) < 1.) & pl.col("reached_truth")),
    }
    blend = {}
    for name, subset in cohorts.items():
        blend[name] = {"queries": len(subset), "e2e_mrr": subset[e].mean()}
        for arm in arms[-2:]:
            delta = subset[arm] - subset[e]
            blend[name][arm] = {
                "mrr": subset[arm].mean(), "delta": delta.mean(),
                "improved": int((delta > 0).sum()), "hurt": int((delta < 0).sum()),
            }
    return {"metrics": summarize(query, arms), "two_sided_blend": blend, "rows": len(rows)}, query


class PanelScorer:
    def __init__(self, model, graphs_per_batch, scans_per_batch):
        self.encode = torch.compile(model.encode, dynamic=True, fullgraph=True)
        self.emit = torch.compile(model.emit, dynamic=True, fullgraph=True)

        def score(ions, ion_rows, scans, scan_rows):
            return model.score(ions.take(ion_rows), *(tensor[scan_rows] for tensor in scans))

        self.score = torch.compile(score, dynamic=True, fullgraph=True)
        self.graphs_per_batch = graphs_per_batch
        self.scans_per_batch = scans_per_batch

    def scan_tensors(self, panel):
        """Collate each distinct scan once by peak extent and keep it on the device."""
        ids, inverse = np.unique(panel.scan, return_inverse=True)
        widths = panel.spectra.peak_off[ids + 1] - panel.spectra.peak_off[ids]
        bucket = np.searchsorted((16, 32, 64, 128, 256, 512), widths)
        scan_at = np.empty(len(ids), np.intp)
        condition_parts, tensors = [], {}
        for b in np.unique(bucket):
            ix = np.flatnonzero(bucket == b)
            scans = collate_scans(panel.spectra, ids[ix])
            scan_at[ix] = np.arange(len(ix))
            tensors[b] = to_device(scans[:4], "cuda")
            condition_parts.append((ix, np.column_stack(scans[4:])))
        conditions = np.empty((len(ids), condition_parts[0][1].shape[1]), np.int64)
        for ix, part in condition_parts:
            conditions[ix] = part
        unique, condition_at = np.unique(conditions, axis=0, return_inverse=True)
        acquisition = to_device((unique[:, 0], unique[:, 1].astype(np.int8), unique[:, 2:].astype(np.int8)), "cuda")
        return tensors, bucket[inverse], scan_at[inverse], condition_at[inverse], acquisition

    def plan(self, graph_at, condition, buckets, scan_at, nconditions, ngraphs):
        """Order each graph tile by peak width and repack all device indirections once."""
        block = graph_at // self.graphs_per_batch
        order = np.lexsort((graph_at, buckets, block))
        nblocks = (ngraphs + self.graphs_per_batch - 1) // self.graphs_per_batch
        offsets = np.searchsorted(block[order], np.arange(nblocks + 1))
        ion_at = np.empty(len(order), np.intp)
        batches, molecule, acq = [], [], []
        combo_start = 0
        for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            j = order[start:stop]
            keys = (graph_at[j] - i * self.graphs_per_batch) * nconditions + condition[j]
            combos, ion_at[start:stop] = np.unique(keys, return_inverse=True)
            molecule.append(combos // nconditions)
            acq.append(combos % nconditions)
            combo_end = combo_start + len(combos)
            b = buckets[j]
            groups = np.r_[0, np.flatnonzero(b[1:] != b[:-1]) + 1, len(b)]
            scan_tiles = [
                (b[a], start + a, start + z)
                for a, z in zip(groups[:-1], groups[1:], strict=True)
            ]
            batches.append((slice(combo_start, combo_end), scan_tiles))
            combo_start = combo_end
        tensors = to_device((np.concatenate(molecule), np.concatenate(acq), ion_at, scan_at[order]), "cuda")
        return order, batches, tensors

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def panel(self, panel):
        start = time.perf_counter()
        scans, buckets, scan_at, condition, acquisition = self.scan_tensors(panel)
        graph_ids, graph_at = np.unique(panel.mol, return_inverse=True)
        sizes = panel.graph.atom_off[graph_ids + 1] - panel.graph.atom_off[graph_ids]
        order = np.argsort(sizes, kind="stable")
        graph_ids = graph_ids[order]
        sorted_at = np.empty_like(order)
        sorted_at[order] = np.arange(len(order))
        graph_at = sorted_at[graph_at]
        instances, batches, (molecule, cond, ion_at, scan_at) = self.plan(
            graph_at, condition, buckets, scan_at, len(acquisition[0]), len(graph_ids),
        )
        acquisition = tuple(tensor[cond] for tensor in acquisition)
        scores = torch.empty(len(instances), device="cuda")

        def graph_batch(i):
            start = i * self.graphs_per_batch
            graphs = collate_graphs([panel.graph.graph(j) for j in graph_ids[start:start + self.graphs_per_batch]])
            return tuple(torch.as_tensor(a).pin_memory() for a in graphs)

        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(graph_batch, 0)
            for i, (combo, scan_tiles) in enumerate(batches):
                graph = pending.result()
                if i + 1 < len(batches):
                    pending = pool.submit(graph_batch, i + 1)
                state = self.encode(*to_device(graph, "cuda"))
                ions = self.emit(state.take(molecule[combo]), *(tensor[combo] for tensor in acquisition))
                for bucket, first, last in scan_tiles:
                    for j in range(first, last, self.scans_per_batch):
                        take = slice(j, min(j + self.scans_per_batch, last))
                        scores[take] = self.score(ions, ion_at[take], scans[bucket], scan_at[take])
                if i and i % 256 == 0:
                    print(f"[{panel.name}] {i * self.graphs_per_batch}/{len(graph_ids)} graphs", flush=True)
        per_scan = scores.cpu().numpy()
        seconds = time.perf_counter() - start
        if not np.isfinite(per_scan).all():
            raise ValueError(f"{panel.name}: nonfinite scan score")
        summed = np.bincount(panel.cell[instances], weights=per_scan, minlength=len(panel.rows))
        effort = {
            "wall_s_including_compile": seconds, "graphs": len(graph_ids), "graph_ms": seconds * 1000 / len(graph_ids),
            "candidate_scan_evaluations": len(per_scan),
        }
        return panel.rows.with_columns(pl.Series("neuralms", summed)), effort

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def raw_latency(self, panel):
        represented = truth_labels(panel, panel.rows).filter("is_true").select("bag_id").unique()
        eligible = (panel.bags.join(represented, on="bag_id", how="semi")
                    .filter(pl.col("truth_smiles").is_not_null() & (pl.col("spectra").list.len() > 0))
                    .sort("mass").unique(subset="truth_smiles", maintain_order=True))
        sample = eligible[np.linspace(0, len(eligible) - 1, 128, dtype=np.intp).tolist()]
        smiles, scans = sample["truth_smiles"].to_list(), np.asarray(sample["spectra"].list.first(), np.int64)
        acq = to_device(collate_scans(panel.spectra, scans), "cuda")
        at = torch.arange(len(smiles), device="cuda")

        def run(graph):
            encoded = self.encode(*to_device(graph, "cuda"))
            ions = self.emit(encoded, *acq[4:])
            return self.score(ions, at, acq[:4], at)

        start = time.perf_counter()
        graphs = collate_graphs([graph_from_smiles(s) for s in smiles])
        parse_seconds = time.perf_counter() - start
        scores = run(graphs)  # Warm this actual scoring shape before timing.
        if not torch.isfinite(scores).all().item():
            raise ValueError("nonfinite score on raw drawing benchmark")
        start = time.perf_counter()
        run(graphs)
        torch.cuda.synchronize()
        scoring_seconds = time.perf_counter() - start
        scale = 1000 / len(smiles)
        return {
            "molecules": len(smiles), "source": panel.name,
            "graph_only_ms_per_molecule": scoring_seconds * scale,
            "smiles_to_graph_ms_per_molecule": parse_seconds * scale,
            "raw_smiles_to_score_ms_per_molecule": (parse_seconds + scoring_seconds) * scale,
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--graphs-per-batch", type=int, default=128)
    p.add_argument("--scans-per-batch", type=int, default=128)
    args = p.parse_args()
    if min(args.graphs_per_batch, args.scans_per_batch) < 2:
        p.error("graph and scan batches must hold at least two rows")
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("NeuralMS evaluation requires a native BF16 GPU under mlq")
    from casmi.neuralms.model import NeuralMS

    data = Path("data")
    rebind = data / FORWARD.parent / "device-rebind.json"
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(rebind.resolve()))
    use_expandable_segments()
    checkpoint = receipt.file_digest(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    fit_path = args.checkpoint.with_name("fit.json")
    finish = read(fit_path)
    inputs = Inputs()
    release = read(inputs.bind(data / FORWARD / "scores.json", FORWARD_SHA))
    if (saved["format"] != FIT_FORMAT or saved["config"]["profile"]
            or not saved["steps"] == saved["config"]["steps"] == finish["steps"]
            or finish["checkpoint"] != checkpoint or finish["fit_binding"] != saved["binding"]
            or saved["binding"]["audit"] != release["binding"]["guard"]):
        raise ValueError("evaluation requires a completed NeuralMS-Direct fit on the signed V4 audit")
    model = NeuralMS().cuda().eval()
    model.load_state_dict(saved["model"], strict=True)
    del saved
    scorer = PanelScorer(model, args.graphs_per_batch, args.scans_per_batch)
    inputs.bind(Path(os.environ[receipt.IDENTITY_REBIND]))
    inputs.bind(fit_path)
    args.out.mkdir(parents=True, exist_ok=False)
    report, swaps, physical = {}, {}, {}
    with usage.Scope() as scope:
        for name in PANELS:
            panel = open_panel(data, name, inputs)
            e2e = comparator(data, panel, inputs)
            scored, effort = scorer.panel(panel)
            result, query = measure(panel, scored, e2e)
            result["throughput"] = effort
            if name in K64:
                tail = {}
                for arm in ARMS:
                    fixed, _ = score_k64(data, name, scored.with_columns(score=pl.col(arm), ll=pl.col(arm)), inputs)
                    tail[arm] = fixed["mrr_at_25"]["pathion_with_tail"]
                result["mrr_at_25_with_frozen_kin2_tail"] = tail
                swaps[name] = scored.select("qid", "ik14", *ARMS)
            if name == "w1":
                result["raw_smiles_latency"] = scorer.raw_latency(panel)
            result["compiled_graphs_total"] = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            scored.write_parquet(args.out / f"{name}.parquet")
            query.write_parquet(args.out / f"{name}-rr.parquet")
            physical[name] = panel.physical
            report[name] = result
            print(json.dumps({name: result}), flush=True)
    guards = {}
    for arm in ARMS:
        right, wrong = (swaps[name].select("qid", "ik14", pl.col(arm).alias(FORWARD_COL)) for name in K64)
        rho = within_query_spearman(right, wrong)
        perm = report["np500-table_perm"]
        mrr = perm["metrics"]["all"]["mrr_at_25_expected_ties"][arm]
        tail = perm["mrr_at_25_with_frozen_kin2_tail"][arm]
        guards[arm] = {"table_perm": mrr, "table_perm_with_kin2_tail": tail, **rho,
                       "pass": mrr <= .100 and rho["median_rho"] is not None and rho["median_rho"] <= .25}

    receipt.write(args.out / "report.json", {
        "format": "casmi-neuralms-native-eval-v1", "checkpoint": checkpoint, "swapguard": guards, "panels": report,
        "fusion_weight": FUSION_WEIGHT, "e2e_hit_definition": "E2E v10.2 expected RR equals 1 on the registered slate",
        "inputs": inputs.digests, "physical_graphs": physical, "usage": scope.report(),
        "graphs_per_batch": args.graphs_per_batch, "scans_per_batch": args.scans_per_batch,
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "source": receipt.source_digests(),
        "outputs": {p.name: receipt.file_digest(p) for p in args.out.glob("*.parquet")},
    })
    print(json.dumps({"swapguard": guards}), flush=True)


if __name__ == "__main__":
    main()
