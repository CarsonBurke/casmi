"""Score blind held edits on CUDA, then issue and evaluate exact keys on CPU."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from functools import cache
from itertools import islice
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.generate.site_actions import apply_action, positive_actions
from casmi.generate.switch import to_smiles
from casmi.metric import MAX_RANK, expected_rr, place
from scripts.editproposer.supply import ROW_ID, SEARCH, signed

ARMS = ("spectral", "structure", "permuted")
LANES = ("db", "analog_any", "analog_delta", "writer")
SCOPES = ("all", "catalogue_analog")
SITE_TAIL = 2
FIELDS = ("atom_features", "bonds", "atom_valid", "peaks", "peak_valid", "delta")
PERMUTED = ("permuted_site", "permuted_peaks", "permuted_peak_valid")
ISSUED_SCHEMA = {"panel": pl.String, "qid": pl.Int64, "case": pl.UInt32,
                 "source": pl.String, "parent_rank": pl.Int64, "parent_mkey": pl.String,
                 "mkey": pl.String, "smiles": pl.String, "action": pl.Int64,
                 "action_score": pl.Float32, "rank": pl.UInt16}
Product = tuple[int, str, str, float]


def manifest(directory: Path, file: str) -> dict:
    return json.loads((directory / file).read_text())


def validate_menu(actions: np.ndarray, offsets: np.ndarray, n: int) -> None:
    if actions.ndim != 2 or actions.shape[1] != 5 or actions.dtype != np.int16:
        raise ValueError("held actions must be int16 [actions, 5]")
    if (offsets.shape != (n + 1,) or offsets.dtype.kind not in "iu" or n == 0
            or int(offsets[0]) != 0 or int(offsets[-1]) != len(actions) or (offsets[1:] <= offsets[:-1]).any()):
        raise ValueError("action offsets must bind every scored parent to a nonempty menu")


def batch_rows(length: int, size: int):
    """Fixed-size batches with a safe existing row in unused positions."""
    for start in range(0, length, size):
        stop = min(start + size, length)
        yield np.arange(start, start + size, dtype=np.int64).clip(max=stop - 1), stop - start


def chunks(offsets: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sizes = np.diff(offsets).astype(np.int64)
    count = (sizes + width - 1) // width
    parents = np.repeat(np.arange(len(sizes), dtype=np.int64), count)
    ordinal = np.arange(len(parents), dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
    starts = offsets[parents].astype(np.int64) + width * ordinal
    lengths = np.minimum(width, offsets[parents + 1] - starts)
    return parents, starts, lengths


def checkpoints(path: Path):
    report = manifest(path, "fit.json")
    options, files = {}, {}
    for arm, spectral in (("spectral", True), ("structure", False)):
        checkpoint = path / f"{arm}.pt"
        if receipt.file_digest(checkpoint) != report["arms"][arm]["checkpoint"]:
            raise ValueError(f"checkpoint differs from its fit receipt: {checkpoint}")
        files[arm] = checkpoint
        options[arm] = spectral
    return report, options, files


def score(args) -> None:
    import torch

    from casmi.cuda_graph import compiled
    from casmi.edit_proposer import EditProposer

    if not torch.cuda.is_available():
        raise ValueError("held scoring requires CUDA")
    h = manifest(args.pack, "held.json")
    pack = signed(args.pack, "held.npz", h)
    fit, options, files = checkpoints(args.fit)
    config = {"batch_size": args.batch_size, "action_chunk": args.action_chunk,
              "precision": "autocast-bfloat16", "arms": ARMS}
    binding = receipt.receipt({"held": args.pack / "held.json", "pack": pack,
                               "fit": args.fit / "fit.json", **files}, config)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    reports, results = {}, {}
    with usage.Scope() as scope, torch.inference_mode():
        with np.load(pack, allow_pickle=False) as z:
            actions, offsets = z["actions"], z["action_off"]
            features = tuple(torch.from_numpy(z[field]).to(device) for field in FIELDS)
            permuted = tuple(torch.from_numpy(z[field]).to(device) for field in PERMUTED)
        n = len(features[0])
        validate_menu(actions, offsets, n)
        if any(len(field) != n for field in (*features, *permuted)):
            raise ValueError("held input fields have different parent counts")
        parent, start, length = chunks(offsets, args.action_chunk)
        segment = tuple(torch.from_numpy(x).to(device) for x in (parent, start, length))
        encode_batches = [(torch.from_numpy(ids).to(device), live) for ids, live in batch_rows(n, args.batch_size)]
        action_batches = [(torch.from_numpy(ids).to(device), live)
                          for ids, live in batch_rows(len(parent), args.batch_size)]
        actions_dev = torch.from_numpy(actions).to(device)
        columns = torch.arange(args.action_chunk, device=device)[None, :]
        n_actions = len(actions)
        spill = n_actions + torch.arange(args.batch_size * args.action_chunk, device=device).reshape(args.batch_size, -1)
        sink = torch.empty((n_actions + spill.numel(),), dtype=torch.float32, device=device)
        del actions
        models = {}
        for arm, spectral in options.items():
            export = torch.load(files[arm], map_location="cpu", weights_only=True)
            model_config = fit["binding"]["config"]["model"] | {"spectral": spectral}
            if (export["binding"] != fit["binding"] or export["model_config"] != model_config
                    or export["structure_atom_zero_tail"] != (0 if spectral else SITE_TAIL)):
                raise ValueError(f"checkpoint settings differ from the held protocol: {arm}")
            model = EditProposer(**model_config)
            model.load_state_dict(export["model"], strict=True)
            model = model.to(device).eval()
            models[arm] = (
                compiled(model.encode, variants=1, fullgraph=True),
                compiled(model.score_actions, variants=1, fullgraph=True),
            )

        for arm in ARMS:
            encode, predict = models["structure" if arm == "structure" else "spectral"]
            enc, beg = [], time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for rows, live in encode_batches:
                    atom, bonds, atom_valid, peaks, peak_valid, delta = (x[rows] for x in features)
                    if arm == "structure":
                        atom[..., -SITE_TAIL:] = 0
                    elif arm == "permuted":
                        site, peaks, peak_valid = (x[rows] for x in permuted)
                        atom[..., -SITE_TAIL:] = site
                    enc.append(encode(atom, bonds, atom_valid, peaks, peak_valid, delta)[:live])
                encoded = torch.cat(enc)
                del enc
                for rows, live in action_batches:
                    cases, lo, size = (x[rows] for x in segment)
                    active = columns < size[:, None]
                    index = lo[:, None] + columns
                    menu = actions_dev[index.masked_fill(~active, 0)]
                    raw = predict(encoded[cases], features[1][cases], menu, active)
                    # Padded columns have disjoint throwaway slots. Every real
                    # action has exactly one destination, including the final batch.
                    sink[torch.where(active, index, spill)[:live]] = raw[:live]
            results[arm] = sink[:n_actions].cpu().numpy()
            if not np.isfinite(results[arm]).all():
                raise ValueError(f"{arm} produced nonfinite logits for legal actions")
            reports[arm] = {"wall_seconds": time.perf_counter() - beg,
                            "allocated_peak_bytes": torch.cuda.max_memory_allocated(device),
                            "reserved_peak_bytes": torch.cuda.max_memory_reserved(device)}
            print(json.dumps({arm: reports[arm]}), flush=True)
        with tempfile.TemporaryDirectory(dir=args.out, prefix=".edit-score-") as tmp:
            path = Path(tmp) / "logits.npz"
            np.savez(path, **results)
            os.replace(path, args.out / path.name)
    receipt.write(args.out / "score.json", {"binding": binding, "arms": reports, "cases": n,
                  "actions": n_actions, "action_chunks": len(parent), "usage": scope.report(),
                  "outputs": {"logits.npz": receipt.file_digest(args.out / "logits.npz")}})


class Menus:
    """Cache each score-ordered, exact-key-unique parent prefix as it is requested."""

    def __init__(self, parents, offsets, logits, drawing, lookup):
        self.logits, self.drawing, self.lookup = logits, drawing, lookup
        self.actions = [np.argsort(-logits[lo:hi], kind="stable") + lo
                        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True)]
        self.products: list[list[Product]] = [[] for _ in range(len(parents))]
        self.seen = [{key} for key in parents["mkey"]]
        self.next_action = np.zeros(len(parents), dtype=np.int64)

    def resolve(self, requests: set[tuple[int, int]]) -> dict[tuple[int, int], Product | None]:
        goal = {}
        for case, depth in requests:
            goal[case] = max(goal.get(case, 0), depth + 1)
        pending = sorted((case, need) for case, need in goal.items() if len(self.products[case]) < need)
        while pending:
            staged = []
            for case, need in pending:
                lo = self.next_action[case]
                hi = min(lo + need - len(self.products[case]), len(self.actions[case]))
                self.next_action[case] = hi
                for index in self.actions[case][lo:hi]:
                    i = int(index)
                    if (smiles := self.drawing(case, i)) is not None:
                        staged.append((case, i, smiles))
            keys = self.lookup([v[2] for v in staged]) if staged else []
            for (case, i, smiles), key in zip(staged, keys, strict=True):
                if key and key not in self.seen[case]:
                    self.seen[case].add(key)
                    self.products[case].append((i, key, smiles, float(self.logits[i])))
            pending = [(case, need) for case, need in pending
                       if len(self.products[case]) < need and self.next_action[case] < len(self.actions[case])]
        return {(case, depth): (self.products[case][depth] if depth < len(self.products[case]) else None)
                for case, depth in requests}


@dataclass
class Slate:
    scope: str
    queue: deque[tuple[int, int]]
    seen: set[str] = field(default_factory=set)


def issue(parents: pl.DataFrame, resolve, per_parent: int, limit: int) -> dict[str, pl.DataFrame]:
    """Cycle through blind parents by rank and lane in each scope, keying only visited products."""
    lane_order = dict(zip(LANES, range(len(LANES)), strict=True))
    ordered = parents.with_columns(lane=pl.col("source").replace_strict(lane_order)).sort("qid", "rank", "lane", "mkey")
    rows = {row["case"]: row for row in ordered.iter_rows(named=True)}
    slates = []
    for group in ordered.partition_by(["panel", "qid"], maintain_order=True):
        for scope in SCOPES:
            selected = group if scope == "all" else group.filter(pl.col("source") != "writer")
            if len(selected):
                slates.append(Slate(scope, deque((case, 0) for case in selected["case"])))
    issued: dict[str, list[tuple]] = {scope: [] for scope in SCOPES}
    while slates:
        frontiers = [list(islice(slate.queue, limit - len(slate.seen))) for slate in slates]
        products = resolve({request for block in frontiers for request in block})
        for slate, block in zip(slates, frontiers, strict=True):
            for case, depth in block:
                slate.queue.popleft()
                candidate = products[case, depth]
                if candidate is None:
                    continue
                if depth + 1 < per_parent:
                    slate.queue.append((case, depth + 1))
                action, key, smiles, score = candidate
                if key in slate.seen:
                    continue
                slate.seen.add(key)
                row = rows[case]
                issued[slate.scope].append((row["panel"], row["qid"], case, row["source"], row["rank"], row["mkey"],
                                           key, smiles, action, score, len(slate.seen)))
        slates = [slate for slate in slates if slate.queue and len(slate.seen) < limit]
    return {scope: pl.DataFrame(issued[scope], schema=ISSUED_SCHEMA, orient="row").sort("panel", "qid", "rank")
            for scope in SCOPES}


def score_issuance(candidates: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Keep missing queries. Issue ranks are ordinal policy scores, so there are no score ties."""
    match = candidates.join(truth.select("panel", "qid", "mkey"), on=["panel", "qid", "mkey"], how="semi")
    judged = truth.join(match.select("panel", "qid", "rank"), on=["panel", "qid"], how="left", validate="1:1",
                        maintain_order="left")
    rank = judged["rank"].fill_null(0).to_numpy().astype(np.int64)
    rr = np.where(rank > 0, expected_rr(np.maximum(0, rank - 1), np.zeros(len(rank), dtype=np.int64)), 0.)
    return judged.select("panel", "qid", "perm_exact_formula", "perm_from", "rank").with_columns(rr=pl.Series(rr))


def tie_hit(scores: np.ndarray, positive: np.ndarray, at: int) -> float:
    """Chance the top at positions include any exact witnessing action under tied scores."""
    best = scores[positive].max()
    higher, tie = place(scores, best)
    slots = at - int(higher.sum())
    if slots <= 0:
        return 0.
    tied, bad = int(tie.sum()), int((tie & ~positive).sum())
    if slots > bad:
        return 1.
    return 1. - math.comb(bad, slots) / math.comb(tied, slots)


def conditional_actions(parents: pl.DataFrame, offsets: np.ndarray, actions: np.ndarray, logits: dict,
                        graphs, witness: pl.DataFrame, truth: pl.DataFrame) -> list[dict]:
    eligible = (parents.join(witness.filter(pl.col("hits") > 0).select(*ROW_ID, "hits"), on=ROW_ID, validate="1:1")
                .join(truth.select("panel", "qid", target="smiles", target_key="mkey", exact="perm_exact_formula"),
                      on=["panel", "qid"], validate="m:1"))
    records = []
    for row in eligible.iter_rows(named=True):
        case = row["case"]
        lo, hi = offsets[case:case + 2]
        parent, target = graphs.open(row["smiles"]), graphs.open(row["target"])
        if parent is None or target is None:
            raise ValueError("a positive audited witness lost its graph after packing")
        hit = positive_actions(parent[0], target[0], row["target_key"], actions=actions[lo:hi])
        if int(hit.sum()) != row["hits"]:
            raise ValueError("held menu does not reproduce the witness audit's positive action count")
        for arm, values in logits.items():
            records.append({"arm": arm, "case": case, "panel": row["panel"], "qid": row["qid"],
                            "source": row["source"], "perm_exact_formula": row["exact"],
                            "action_hit1": tie_hit(values[lo:hi], hit, 1), "action_hit5": tie_hit(values[lo:hi], hit, 5)})
    return records


def summary(read: pl.DataFrame, limit: int) -> dict:
    metrics = read.select(queries=pl.len(), reach25=(pl.col("rank") <= MAX_RANK).fill_null(False).sum(),
                          reach64=(pl.col("rank") <= limit).fill_null(False).sum(), mrr25=pl.col("rr").mean())
    return metrics.with_columns(reach25_rate=pl.col("reach25") / pl.col("queries"),
                                reach64_rate=pl.col("reach64") / pl.col("queries")).row(0, named=True)


def paired(first: pl.DataFrame, second: pl.DataFrame, limit: int) -> dict:
    pair = first.join(second.select("panel", "qid", "rank", "rr"), on=["panel", "qid"], suffix="_control", validate="1:1")
    result = {}
    rng = np.random.default_rng(0)
    for name, subset in (("all", pair), ("exact_formula_swaps", pair.filter("perm_exact_formula"))):
        n = len(subset)
        if not n:
            result[name] = {"queries": 0}
            continue
        boot = rng.integers(n, size=(4000, n))
        diff = subset.select(
            mrr25=pl.col("rr") - pl.col("rr_control"),
            reach25=(pl.col("rank") <= MAX_RANK).fill_null(False).cast(pl.Int8)
            - (pl.col("rank_control") <= MAX_RANK).fill_null(False).cast(pl.Int8),
            reach64=(pl.col("rank") <= limit).fill_null(False).cast(pl.Int8)
            - (pl.col("rank_control") <= limit).fill_null(False).cast(pl.Int8),
        )
        result[name] = {"queries": n, **{col: {"delta": float(values.mean()),
                                              "ci95": np.quantile(values[boot].mean(1), [.025, .975]).tolist()}
                                         for col in diff.columns for values in (diff[col].to_numpy(),)}}
    return result


def read(args) -> None:
    from casmi.cache import CACHE
    from scripts.editproposer.features import Graphs

    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        raise ValueError("set CASMI_CACHE_ROOT to the shared data/cache")
    h = manifest(args.pack, "held.json")
    scores = manifest(args.scores, "score.json")
    sample = args.data / SEARCH / "inputs"
    blind = manifest(sample, "manifest.json")
    if receipt.file_digest(sample / "manifest.json") != h["binding"]["inputs"]["blind_manifest"]:
        raise ValueError("held pack has a different blind roster")
    truth_path = signed(sample, "truths.parquet", blind)
    if receipt.file_digest(args.truths) != receipt.file_digest(truth_path):
        raise ValueError("exact-key labels do not bind the blind roster")
    witness = manifest(args.witness.parent, args.witness.with_suffix(".json").name) if args.witness else None
    if witness and (witness["binding"]["inputs"]["true_roster"] != receipt.file_digest(truth_path)
                    or signed(args.witness.parent, args.witness.name, witness) != args.witness):
        raise ValueError("witness actions do not bind the held roster")
    pack = signed(args.pack, "held.npz", h)
    if (scores["binding"]["inputs"]["held"] != receipt.file_digest(args.pack / "held.json")
            or scores["binding"]["inputs"]["pack"] != h["outputs"][pack.name]):
        raise ValueError("scores are from a different held feature pack")
    paths = {"held": args.pack / "held.json", "scores": args.scores / "score.json", "truths": args.truths,
             "logits": signed(args.scores, "logits.npz", scores)}
    if args.witness:
        paths.update(witness=args.witness, witness_binding=args.witness.with_suffix(".json"))
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        q = pl.read_parquet(signed(args.pack, "queries.parquet", h)).sort("panel", "qid")
        parents = pl.read_parquet(signed(args.pack, "parents.parquet", h)).sort("case")
        with np.load(pack, allow_pickle=False) as z:
            offsets, actions = z["action_off"], z["actions"]
        validate_menu(actions, offsets, len(parents))
        if not np.array_equal(parents["case"].to_numpy(), np.arange(len(parents))):
            raise ValueError("parent case IDs do not match pack order")
        with np.load(paths["logits"], allow_pickle=False) as z:
            logits = {arm: z[arm] for arm in ARMS}
        if any(v.shape != (len(actions),) or not np.isfinite(v).all() for v in logits.values()):
            raise ValueError("raw scores do not cover every legal action")
        graph_store = Graphs(parents["smiles"].unique().sort(), CACHE, grant())
        opened = [graph_store.open(drawing) for drawing in parents["smiles"]]
        if any(g is None for g in opened):
            raise ValueError("a frozen usable parent graph is no longer available")
        base = [g[0] for g in opened]

        @cache
        def drawing(case: int, i: int) -> str | None:
            product = apply_action(base[case], actions[i])
            return to_smiles(product) if product is not None else None

        memo = {}

        def lookup(drawings):
            cold = [x for x in dict.fromkeys(drawings) if x not in memo]
            if cold:
                memo.update(zip(cold, metric_keys(cold, grant()).astype(str), strict=True))
            return [memo[x] for x in drawings]

        candidates = {}
        out = {}
        for arm, values in logits.items():
            menus = Menus(parents, offsets, values, drawing, lookup)
            for selector, ranked in issue(parents, menus.resolve, args.per_parent, args.limit).items():
                path = args.out / f"candidates-{arm}-{selector}.parquet"
                ranked.write_parquet(path)
                candidates[arm, selector], out[path.name] = ranked, receipt.file_digest(path)
        # Outcome-bearing tables are opened only after the candidate lists
        # are sealed independently of truth identity.
        truth = q.join(pl.read_parquet(truth_path).select("panel", "qid", "mkey", "smiles"),
                       on=["panel", "qid"], how="left", validate="1:1")
        if len(truth) != 204 or truth["mkey"].null_count():
            raise ValueError("held read must cover the full 204-query denominator")
        reads = {key: score_issuance(rows, truth) for key, rows in candidates.items()}
        report = {selector: {arm: summary(reads[arm, selector], args.limit) for arm in ARMS} for selector in SCOPES}
        contrasts = {selector: {arm: paired(reads["spectral", selector], reads[arm, selector], args.limit)
                                for arm in ARMS[1:]} for selector in SCOPES}
        rows = pl.concat([frame.with_columns(arm=pl.lit(arm), scope=pl.lit(selector))
                          for (arm, selector), frame in reads.items()]).sort("scope", "arm", "qid")
        per_query = args.out / "per-query.parquet"
        rows.write_parquet(per_query)
        out[per_query.name] = receipt.file_digest(per_query)
        localization = {}
        if witness:
            truth_graphs = Graphs(pl.concat([parents["smiles"], truth["smiles"]]).unique().sort(), CACHE, grant())
            records = conditional_actions(parents, offsets, actions, logits, truth_graphs,
                                          pl.read_parquet(args.witness), truth)
            if records:
                per_parent = pl.DataFrame(records).sort("arm", "qid", "case")
                path = args.out / "witness-site.parquet"
                per_parent.write_parquet(path)
                out[path.name] = receipt.file_digest(path)
                for selector in SCOPES:
                    site = per_parent if selector == "all" else per_parent.filter(pl.col("source") != "writer")
                    panes = {"all": site, "exact_formula_swaps": site.filter("perm_exact_formula")}
                    localization[selector] = {which: uv.group_by("arm").agg(
                        parents=pl.len(), queries=pl.col("qid").n_unique(),
                        action_hit1=pl.col("action_hit1").mean(), action_hit5=pl.col("action_hit5").mean(),
                    ).sort("arm").to_dicts() for which, uv in panes.items()}
    config = {"per_parent_unique": args.per_parent, "query_unique": args.limit, "parent_order": LANES,
              "issuance": "round-robin by blind parent rank, source lane and key", "ties": "canonical expected RR"}
    result = {"binding": receipt.receipt(paths, config), "metrics": report, "paired": contrasts,
              "conditional_action_recall": localization, "usage": scope.report(), "outputs": out}
    receipt.write(args.out / "read.json", result)
    print(json.dumps({"metrics": report, "conditional_action_recall": localization}, indent=2), flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    gpu, cpu = modes.add_parser("score"), modes.add_parser("read")
    for parser in (gpu, cpu):
        parser.add_argument("--pack", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
    gpu.add_argument("--fit", type=Path, required=True)
    gpu.add_argument("--batch-size", type=int, default=64)
    gpu.add_argument("--action-chunk", type=int, default=1024)
    cpu.add_argument("--scores", type=Path, required=True)
    cpu.add_argument("--data", type=Path, required=True)
    cpu.add_argument("--truths", type=Path, required=True)
    cpu.add_argument("--witness", type=Path)
    cpu.add_argument("--per-parent", type=int, default=16)
    cpu.add_argument("--limit", type=int, default=64)
    args = cli.parse_args()
    if args.mode == "score":
        if min(args.batch_size, args.action_chunk) <= 0:
            cli.error("action chunk and batch size must be positive")
        score(args)
    else:
        if not 1 <= args.per_parent <= args.limit <= 64:
            cli.error("use 1 <= per-parent <= limit <= 64")
        read(args)


if __name__ == "__main__":
    main()
