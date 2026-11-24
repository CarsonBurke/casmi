"""Train one independent listwise Judge across bound synthetic and measured stages.

The config gives vocab, training stages (roster, fragment bank, Candidates store,
epochs), one eval stage, and explicit candidate/edge/list batch budgets. Candidate
store IDs are sealed row positions or stringified drawing_id values. Physics and other Judge channels
return hidden features and share a final listwise score.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.e2s.fragment_channel import FragmentChannel, PeakAxisChannel
from casmi.e2s.kpack import ranges
from casmi.receipt import file_digest
from scripts.physics.joint_judge import IndependentFragmentJudge, MoleculeFragmentChannel, NullFragmentChannel, molecule_summary

FRAGMENT_WIDTH = 32


def pack_lists(groups, edges, pair_budget, edge_budget, list_budget, *, cells=None, cell_budget=None):
    """Greedy bounded batching without splitting a complete candidate list."""
    pack, n_pairs, n_edges, n_cells = [], 0, 0, 0
    for group in groups:
        m, e = len(group), int(edges[group].sum())
        if m > pair_budget or e > edge_budget:
            raise ValueError(f"One list requires {m} pairs and {e} edges, above the priced batch budget")
        c = int(cells[group].sum()) if cells is not None else 0
        if cell_budget is not None and c > cell_budget:
            raise ValueError(f"One complete list requires {c} candidate-peak cells, above the priced batch budget")
        cell_overflow = cell_budget is not None and n_cells + c > cell_budget
        if pack and (len(pack) == list_budget or n_pairs + m > pair_budget or n_edges + e > edge_budget or cell_overflow):
            yield pack
            pack, n_pairs, n_edges, n_cells = [], 0, 0, 0
        pack.append(group)
        n_pairs += m
        n_edges += e
        n_cells += c
    if pack:
        yield pack


def pair_cost(channel):
    bank = channel.bank
    costs = np.r_[np.diff(bank.edge_off), 0]
    cumulative = np.r_[0, np.cumsum(costs[bank.pair_view])]
    out = np.diff(cumulative[bank.pair_off])
    return out if channel.pair_row is None else out[channel.pair_row]


def pair_cells(channel):
    bank = channel.bank
    peaks = np.r_[np.diff(bank.scan_off)[bank.view_scan], 0]
    cumulative = np.r_[0, np.cumsum(peaks[bank.pair_view])]
    out = np.diff(cumulative[bank.pair_off])
    return out if channel.pair_row is None else out[channel.pair_row]


def fragment_mode(config):
    mode = config.get("fragment_mode", "alignment_compare")
    if mode not in ("alignment_compare", "axial_compare", "peak_cap_compare", "molecule_compare", "full_peak_compare"):
        raise ValueError("Unknown paired comparison for the fragment channel")
    return mode


def pair_table(frame, path, device):
    # The independent Judge uses sequence identities, so no writer likelihood read is required.
    from casmi.aligned.head import PairTable
    from casmi.aligned.score import Candidates

    candidates = Candidates(path)
    if "candidate_row" in frame.columns:
        position = frame["candidate_row"].to_numpy()
        if frame["candidate_row"].null_count() or (position < 0).any() or (position >= len(candidates.ik14)).any():
            raise ValueError("A sealed candidate row is outside the declared spelling store")
    else:
        position = candidates.rows(frame["drawing_id"].cast(pl.String))
    spelling = candidates.sp[position]
    if (spelling < 0).any() or not candidates.canonical[position].all():
        raise ValueError("A list candidate has no frozen spelling in the declared vocabulary")
    extent, lengths = ranges(candidates.off, spelling)
    start = np.cumsum(lengths) - lengths
    target = candidates.tok[extent[~np.isin(np.arange(len(extent)), start)]].astype(np.int64)
    off = np.r_[0, np.cumsum(lengths - 1)]
    token = torch.from_numpy(target).to(device)
    terms = torch.zeros(1, 2, device=device).expand(len(token), 2)
    return PairTable(token, terms, torch.from_numpy(off).to(device)), candidates.vocab


def frame_of(stage, pretraining_lists=None):
    roster_path = Path(stage["roster"])
    roster = pl.scan_parquet(roster_path)
    columns = ["qid", "drawing_id", "is_true"]
    if "candidates" in stage:
        candidates = Path(stage["candidates"])
        if any((root / "RETIRED.json").exists() for root in (candidates.parent, candidates.parent.parent)):
            raise ValueError("The candidate side was retired by its publisher")
        literal = candidates / "literal.json"
        if literal.exists():
            receipt = json.loads(literal.read_text())
            if receipt["roster"] != file_digest(roster_path) or any(
                file_digest(candidates / name) != digest for name, digest in receipt["files"].items()
            ):
                raise ValueError("The exact spelling support or its source roster changed")
            roster = roster.join(pl.scan_parquet(candidates / "blocked_lists.parquet"), on="qid", how="anti")
    if "candidate_row" in roster.collect_schema():
        receipt = json.loads(roster_path.with_name("usage.json").read_text())
        if file_digest(roster_path) != receipt["outputs"]["roster"]:
            raise ValueError("The native roster changed after binding candidate rows")
        for name, digest in receipt["candidate_files"].items():
            if file_digest(candidates / name) != digest:
                raise ValueError("The declared spelling store differs from the bound candidate rows")
        columns.append("candidate_row")
    roster = roster.select(columns)
    if pretraining_lists is not None:
        q = roster.select("qid").unique().with_columns(order=pl.col("qid").hash(17)).sort("order", "qid")
        roster = roster.join(q.head(pretraining_lists).select("qid"), on="qid", how="semi")
    return roster.sort("qid", "drawing_id").collect()


def training_limit(config, k, stage):
    if k >= len(config["train"]):
        return None
    source = json.loads((Path(stage["bank"]) / "build.json").read_text())["spectra_source"]["kind"]
    return config.get("pretraining_lists") if source == "synth2" else None


def lists_of(p):
    qid = p["qid"].to_numpy()
    return np.split(np.arange(len(p)), np.flatnonzero(qid[1:] != qid[:-1]) + 1) if len(p) else []


def molecule_side(stages, frames, out):
    from casmi.cache import random_access
    from casmi.e2s.fragment_overflow import ExactFragmentStore
    from casmi.molstore import COMPUTED, mol_cache

    cache = mol_cache()
    store = ExactFragmentStore(cache)
    if store.columns is not None:  # the depth-three extension's; the base store's are advised by its read_ahead
        for name in COMPUTED:
            random_access(store.columns[name])
    row_maps = []
    for stage, frame in zip(stages, frames, strict=True):
        bank = json.loads((Path(stage["bank"]) / "build.json").read_text())
        if (bank["fragment_generation"], bank["overflow_generation"], bank["overflow_rows"]) != (
            cache.generation(), store.overflow.generation(), len(store.extra)
        ):
            raise ValueError("The molecule-side control requires the bank's registered fragments")
        roster = pl.read_parquet(stage["roster"], columns=["qid", "drawing_id", "row"])
        matched = frame.select("qid", "drawing_id").join(
            roster, on=["qid", "drawing_id"], how="left", validate="1:1", maintain_order="left")
        if matched["row"].null_count():
            raise ValueError("Missing physical fragment rows in the molecule-side control")
        row_maps.append(matched["row"].to_numpy())
    physical, inverse = np.unique(np.concatenate(row_maps), return_inverse=True)
    if not np.isin(store.status[physical], [0, 1]).all():
        raise ValueError("The molecule-side control requires registered fragment rows")
    features = []
    for k in range(0, len(physical), 4096):
        block = physical[k:k + 4096]
        store.read_ahead(block)
        features.extend(molecule_summary(store, row) for row in block)
    features = np.stack(features)
    np.savez(out / "molecule_summary.npz", row=physical, features=features)
    parts = np.split(inverse, np.cumsum([len(frame) for frame in frames[:-1]]))
    return [features[rows] for rows in parts]


def validate_training(stages):
    """Refuse to label an isomer-only or a score-leaking training run as the shared judge."""
    kinds = []
    for stage in stages:
        root = Path(stage["bank"])
        bank = json.loads((root / "build.json").read_text())
        roster = Path(stage["roster"])
        if bank["roster"] != file_digest(roster) or bank["profile_per_cell"]:
            raise ValueError("A training stage must bind the complete declared roster")
        kind = bank["spectra_source"]["kind"]
        if kind == "corpus":
            binding = json.loads(roster.with_name("usage.json").read_text())
            if binding["outputs"]["roster"] != bank["roster"]:
                raise ValueError("The measured stage needs a sealed hard-negative roster")
            if "primary" in binding:
                primary = pl.col("producer") == binding["primary"]
                columns = ["source", "producer"]
            else:
                manifest = json.loads((roster.parent.parent / "binding.json").read_text())
                if manifest["internal_role"] != "fit" or any(
                    file_digest(path) != manifest["outputs"][f"{path.parent.name}/{path.name}"]
                    for path in (roster, roster.with_name("usage.json"))
                ):
                    raise ValueError("The measured fit requires the signed adaptive selection")
                primary = (pl.col("channel") == "c2_own") & pl.col("producer").str.starts_with("c2:")
                columns = ["source", "producer", "channel"]
            sources = pl.read_parquet(roster, columns=columns)
            if not sources.filter(pl.col("source") == "own_write", primary).height:
                raise ValueError("The measured stage lacks c2 writes on their own spectra")
            if not sources.filter(pl.col("source") == "formula_isomer").height:
                raise ValueError("The measured stage lacks same-formula isomers")
            if not sources.filter(pl.col("source").is_in(["search_pool", "judge_search"])).height:
                raise ValueError("The measured stage lacks search-pool or judge-mined hard negatives")
        kinds.append(kind)
    if not kinds or kinds[0] != "synth2" or kinds[-1] != "corpus" or kinds != sorted(kinds, reverse=True):
        raise ValueError("Train first on the registered simulation source, then measured hard-negative stages")


def validate_control_split(config):
    if "controls" not in config:
        return
    controls = Path(config["controls"])
    seal = json.loads(controls.with_name("split.json").read_text())
    if file_digest(controls) != seal["outputs"][controls.stem]:
        raise ValueError("The protected controls no longer match the signed split")
    protected = pl.read_parquet(controls, columns=["bag_id", "formula", "spectra"])
    eval_bags = pl.read_parquet(config["eval"]["roster"], columns=["bag_id", "formula", "spectrum_rows"]).unique()
    bound = eval_bags.join(protected, on=["bag_id", "formula"], how="left", validate="m:1")
    if bound.filter(pl.col("spectra").is_null() | ~pl.col("spectrum_rows").eq_missing(pl.col("spectra"))).height:
        raise ValueError("The evaluation roster differs from the signed control bags or scan order")
    protected_scans = set(protected["spectra"].explode(empty_as_null=False).drop_nulls())
    for stage in config["train"]:
        roster = pl.read_parquet(stage["roster"], columns=["formula", "spectrum_rows"])
        if roster.select("formula").unique().join(protected, on="formula", how="semi").height:
            raise ValueError("Training and control formulas overlap")
        bank = json.loads((Path(stage["bank"]) / "build.json").read_text())
        if bank["spectra_source"]["kind"] == "corpus" and protected_scans.intersection(
            roster["spectrum_rows"].explode(empty_as_null=False).drop_nulls()
        ):
            raise ValueError("Measured training contains a protected corpus scan")


def stage_plans(groups, costs, budgets, epochs, rng, **axis_budget):
    if epochs < 1:
        raise ValueError("Training stage epochs must be positive")
    for _ in range(epochs):
        order = groups if rng is None else (groups[i] for i in rng.permutation(len(groups)))
        yield list(pack_lists(order, costs, *budgets, **axis_budget))


def axis_budget(config, channel):
    if fragment_mode(config) not in ("axial_compare", "full_peak_compare"):
        return {}
    budget = config.get("cell_budget", 65_536)
    if budget < 1:
        raise ValueError("The candidate-peak cell budget must be positive")
    return {"cells": pair_cells(channel), "cell_budget": budget}


def full_bank(stage):
    baseline = Path(stage["bank"])
    root = Path(stage.get("full_bank", stage["bank"]))
    receipt = json.loads((root / "build.json").read_text())
    source = receipt["spectra_source"]
    if receipt["roster"] != file_digest(Path(stage["roster"])) or receipt["profile_per_cell"]:
        raise ValueError("Full-peak arm requires the same complete physical roster")
    if source["kind"] == "synth2" and root != baseline:
        raise ValueError("Both peak arms require the same frozen synthetic bank")
    if source["kind"] == "corpus" and not (
        "peak_cap_before_precursor_exclusion" in source and source["peak_cap_before_precursor_exclusion"] is None
        and "relative_intensity_floor" in source and source["relative_intensity_floor"] is None
    ):
        raise ValueError("The expanded corpus bank must declare every stored peak and no intensity floor")
    if source["kind"] == "corpus":
        old = json.loads((baseline / "build.json").read_text())
        generations = ("fragment_generation", "overflow_generation", "overflow_rows")
        if source["stamps"] != old["spectra_source"]["stamps"] or any(receipt[k] != old[k] for k in generations):
            raise ValueError("The two peak arms must share physical spectra and fragment generations")
        if file_digest(baseline / "build.json") not in receipt.get("view_sources", [receipt.get("view_source")]):
            raise ValueError("The full-peak bank must reuse evidence from its paired capped bank")
    return root


def price(config):
    """Size the actual paired protocol without reading spectrum/fragment payloads or initializing CUDA."""
    budgets = [config[name] for name in ("pair_budget", "edge_budget", "list_budget")]
    if min(budgets) < 1:
        raise ValueError("All batch budgets must be positive")
    validate_training(config["train"])
    validate_control_split(config)
    mode = fragment_mode(config)
    axial = mode == "axial_compare"
    full = mode == "full_peak_compare"
    stages = [*config["train"], config["eval"]]
    rng = np.random.default_rng(0)
    result = []
    for k, stage in enumerate(stages):
        frame = frame_of(stage, training_limit(config, k, stage))
        channel = FragmentChannel.of(Path(stage["bank"]), frame, d=FRAGMENT_WIDTH)
        groups = lists_of(frame)
        costs = pair_cost(channel)
        axis = axis_budget(config, channel)
        if full:
            other = FragmentChannel.of(full_bank(stage), frame, d=FRAGMENT_WIDTH)
            other_cost, other_cells = pair_cost(other), pair_cells(other)
        else:
            other_cost, other_cells = costs, axis.get("cells")
        training = k < len(stages) - 1
        epochs = stage["epochs"] if training else 1
        edge_visits = batches = max_edges = max_pairs = max_listwise_slots = 0
        cell_visits = max_cells = 0
        for plan in stage_plans(groups, costs, budgets, epochs, rng if training else None, **axis):
            for part in plan:
                rows = np.concatenate(part)
                e = int(costs[rows].sum())
                batches += 1
                edge_visits += e
                max_edges = max(max_edges, e, int(other_cost[rows].sum()))
                max_pairs = max(max_pairs, len(rows))
                max_listwise_slots = max(max_listwise_slots, len(part) * max(map(len, part)) ** 2)
                if axial or full:
                    n = int(axis["cells"][rows].sum())
                    other_n = int(other_cells[rows].sum())
                    cell_visits += n + other_n
                    max_cells = max(max_cells, n, other_n)
        result.append({
            "stage": k, "epochs_per_arm": epochs, "batches_per_arm": batches,
            "pairs": len(frame), "lists": len(groups), "max_batch_pairs": max_pairs,
            "max_batch_edge_upper_bound": max_edges, "max_padded_listwise_attention_slots": max_listwise_slots,
            "both_arm_edge_visits_upper_bound": edge_visits + epochs * int(other_cost.sum()),
            "largest_float32_fragment_gather_upper_bytes": max_edges * channel.d * 4,
            "max_batch_candidate_peak_cells": max_cells,
            "both_arm_candidate_peak_visits": cell_visits,
            "largest_float32_candidate_peak_matrix_bytes": max_cells * channel.d * 4,
            "token_only_batches": batches if config.get("token_baseline") else 0,
        })
    return {"stages": result, "device_run": False}


def run(config, out, device_name="cuda"):
    from casmi.aligned.head import list_loss

    torch.manual_seed(0)
    device = torch.device(device_name)
    cuda = device.type == "cuda"
    torch.set_float32_matmul_precision("high" if cuda else "highest")
    if not cuda:
        torch.set_num_threads(2)
    budgets = [config[name] for name in ("pair_budget", "edge_budget", "list_budget")]
    if min(budgets) < 1:
        raise ValueError("All batch budgets must be positive")
    stages = [*config["train"], config["eval"]]
    if not config["train"]:
        raise ValueError("At least one declared training stage is required")
    validate_training(config["train"])
    validate_control_split(config)
    first = stages[0]
    mode = fragment_mode(config)
    axial, peak_cap = mode == "axial_compare", mode == "peak_cap_compare"
    full = mode == "full_peak_compare"
    molecule = mode == "molecule_compare"
    frames = [frame_of(stage, training_limit(config, k, stage)) for k, stage in enumerate(stages)]
    graph_features = molecule_side(stages, frames, out) if molecule else None
    channel_type = PeakAxisChannel if axial or full else FragmentChannel
    channel = channel_type.of(Path(first["bank"]), frames[0],
                              d=FRAGMENT_WIDTH, max_peaks=128 if peak_cap else None)
    options = {"across_candidates": True} if axial else {"shuffle_alignment": True}
    if peak_cap:
        options = {"max_peaks": 64}
    if full:
        options = {}
    control_channel = channel_type(channel.bank, d=FRAGMENT_WIDTH, **options)
    control_channel.pair_row = channel.pair_row
    control_channel.load_state_dict(channel.state_dict())
    names = ("independent_fragment_pooled", "independent_fragment_axial") if axial else (
        "independent_fragment", "independent_fragment_sham")
    if peak_cap:
        names = ("independent_fragment_peak128", "independent_fragment_peak64")
    if full:
        names = ("independent_fragment_pooled128", "independent_fragment_pooled_full")
    channels = dict(zip(names, (channel, control_channel), strict=True))
    if molecule:
        channels = {"independent_fragment_molecule": MoleculeFragmentChannel(channel.width)}
    if config.get("token_baseline"):
        channels["independent_token_only"] = NullFragmentChannel(channel.width)
    models = {}
    for arm, evidence in channels.items():
        # Same parameter initialization across arms. Both see the same host batch order.
        torch.manual_seed(0)
        model = IndependentFragmentJudge(config["vocab"], evidence).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", .001), fused=cuda)
        models[arm] = model, optimizer
    rng = np.random.default_rng(0)
    usage_stages = []
    token_order = None
    for k, stage in enumerate(stages):
        training = k < len(stages) - 1
        frame = frames[k]
        if k:
            channel.bind_source(str(k), Path(stage["bank"]), frame)
            channel.use_source(str(k))
            control_channel.use_bank(channel.bank, channel.pair_row)
        expanded_bank = full_bank(stage) if full else None
        if full and expanded_bank != Path(stage["bank"]):
            control_channel.bind_source(str(k), expanded_bank, frame)
            control_channel.use_source(str(k))
        if molecule:
            channels["independent_fragment_molecule"].use_features(graph_features[k])
        cap_read = {}
        if peak_cap:
            scans = np.diff(channel.bank.scan_off)
            if (scans > 128).any():
                raise ValueError("Peak cap comparison requires a bank of at most 128 peaks per scan")
            cap_read = {"scans": len(scans), "scans_over_64": int((scans > 64).sum()),
                        "peaks_removed_at_64": int(np.maximum(scans - 64, 0).sum())}
        table, vocab = pair_table(frame, Path(stage["candidates"]), device)
        if config["vocab"] != len(vocab) or (token_order is not None and vocab != token_order):
            raise ValueError("The Judge and training stages must share the exact vocabulary order")
        token_order = vocab
        truth = frame["is_true"].to_numpy()
        groups = lists_of(frame)
        if training and (not groups or any(len(g) < 2 or truth[g].sum() != 1 for g in groups)):
            raise ValueError("Each training bag needs one bound truth and at least one rival")
        costs = pair_cost(channel)
        plans = list(stage_plans(groups, costs, budgets, stage["epochs"] if training else 1,
                                 rng if training else None, **axis_budget(config, channel)))

        def batch(model, part):
            rows = np.concatenate(part)
            ids = torch.from_numpy(rows)
            group = torch.from_numpy(np.repeat(np.arange(len(part)), [len(x) for x in part])).to(device)
            z = model(*table.gather(ids.to(device)), pairs=len(rows), group=group, ids=ids)
            return rows, group, z

        for arm, (model, optimizer) in models.items():
            model.train(training)
            if cuda:
                torch.cuda.synchronize()
            start = time.monotonic()
            if training:
                for plan in plans:
                    for part in plan:
                        rows, group, z = batch(model, part)
                        loss = list_loss(z, group, torch.from_numpy(truth[rows]).to(device), len(part))
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
            else:
                scores = np.full(len(frame), np.nan, np.float32)
                with torch.no_grad():
                    for part in plans[0]:
                        rows, _, z = batch(model, part)
                        scores[rows] = z.float().cpu().numpy()
                arms = out / "arms"
                arms.mkdir(exist_ok=True)
                frame.select("qid", "drawing_id").with_columns(score=pl.Series(scores).fill_nan(None)).write_parquet(
                    arms / f"{arm}.parquet")
            if cuda:
                torch.cuda.synchronize()
            expanded = full and arm == "independent_fragment_pooled_full"
            bank_path = expanded_bank if expanded else Path(stage["bank"])
            arm_costs = pair_cost(control_channel) if expanded else costs
            usage_stages.append({"stage": k, "arm": arm, "pairs": len(frame), "lists": len(groups),
                                 "edges_upper_bound": int(arm_costs.sum()), "seconds": time.monotonic() - start,
                                 "bank": file_digest(bank_path / "build.json"),
                                 "roster": file_digest(Path(stage["roster"])), **cap_read})
        del table
    for arm, (model, _) in models.items():
        torch.save(model.state_dict(), out / f"{arm}.pt")
    return {"stages": usage_stages, "device": device.type,
            "device_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--price-only", action="store_true", help="Compute bound from actual lists without opening a CUDA device")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    config = json.loads(args.config.read_text())
    if "pretraining_lists" in config and (type(config["pretraining_lists"]) is not int or config["pretraining_lists"] < 1):
        parser.error("pretraining_lists must be a positive integer")
    with usage.Scope() as scope:
        result = price(config) if args.price_only else run(config, args.out, args.device)
    result.update(config=file_digest(args.config), scope=scope.report(), main=usage.process())
    (args.out / ("price.json" if args.price_only else "usage.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
