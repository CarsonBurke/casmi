"""Export measured-V4 one-pass generator offers and train shared judge confidence.

    python -m scripts.specworld.editor_rollouts export --plan ... --checkpoint ... --out ...
    python -m scripts.specworld.editor_rollouts fit-confidence --plan ... --rollouts ... --out ...
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from torch import nn

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.chem import metric_keys, morgan_cache, pack_morgan
from casmi.compile_cache import pool_size
from casmi.cuda_graph import use_expandable_segments
from casmi.device import cuda_autocast, inference_autocast_dtype
from casmi.forward.refit import signed
from casmi.specworld.contracts import EditProposal
from casmi.specworld.data import check_unsealed
from casmi.specworld.editor import score_proposals
from casmi.specworld.judge import complex_judge_loss, confidence_loss
from scripts.path_ion_full.audit import V4_CORPUS
from scripts.specworld import train_editor as driver

ROLLOUT_FORMAT = "casmi-specworld-v4-generator-rollouts-v1"
STRUCTURES = Path("data/corpus/structures.parquet")
OFFER_SCHEMA = {
    "qid": pl.Int64,
    "owner": pl.Int64,
    "offer": pl.Int64,
    "seed_index": pl.Int64,
    "smiles": pl.String,
    "key": pl.String,
    "log_prob": pl.Float32,
    "tanimoto": pl.Float32,
    "exact": pl.Boolean,
}


def truth_drawings(episodes) -> dict[int, str]:
    owners = {q.owner for q, _ in episodes}
    if None in owners:
        raise ValueError("V4 rollout export requires signed measured query owners")
    selected = pl.DataFrame({"mol_id": pl.Series(sorted(owners), dtype=pl.UInt32)})
    query = pl.scan_parquet(check_unsealed(STRUCTURES)).select("mol_id", "smiles")
    drawings = dict(query.join(selected.lazy(), on="mol_id", how="semi").collect().iter_rows())
    if drawings.keys() != owners or not all(drawings.values()):
        raise ValueError("signed measured query is missing its corpus drawing")
    return drawings


def embargo(binding: dict) -> set[str]:
    manifest = json.loads(signed(V4_CORPUS / "manifest.json", binding["corpus"]).read_text())
    path = signed(V4_CORPUS / "blocked-keys.parquet", manifest["outputs"]["blocked-keys.parquet"])
    return set(pl.read_parquet(path, columns=["metric_key"])["metric_key"])


def offer_labels(proposals, episodes, truth_by_owner, blocked, workers=1):
    """Label every admitted emitted candidate without using truth to preselect draws."""
    if len(proposals.smiles) != len(episodes):
        raise ValueError("offer batch and signed query rows disagree")
    valid = proposals.valid.cpu().numpy()
    seeds = proposals.seed_indices.cpu().numpy()
    logp = proposals.log_probs.detach().float().cpu().numpy()
    records, references = [], []
    for (i, j) in np.argwhere(valid):
        query, truth = episodes[i]
        smiles = proposals.smiles[i][j]
        if (query.panel != "fit" or query.owner is None or not smiles
                or not 0 <= seeds[i, j] < len(query.seed_owners) or not np.isfinite(logp[i, j])):
            raise ValueError("offer violates the signed fit query or output contract")
        records.append((query.qid, query.owner, j, seeds[i, j], smiles, logp[i, j], truth))
        references.append(truth_by_owner[query.owner])
    if not records:
        return pl.DataFrame(schema=OFFER_SCHEMA), 0
    drawings = list(dict.fromkeys([r[4] for r in records] + references))
    keys = dict(zip(drawings, metric_keys(drawings, workers=workers).astype(str), strict=True))
    accepted, vetoed, seen = [], 0, set()
    for row, ref in zip(records, references, strict=True):
        qid, owner, offer, seed, smiles, log_prob, truth = row
        key = keys[smiles]
        if keys[ref] != truth or not key or (qid, key) in seen:
            raise ValueError("offer is repeated, unkeyed, or paired with another signed truth drawing")
        seen.add((qid, key))
        if key in blocked:
            vetoed += 1
            continue
        accepted.append((qid, owner, offer, seed, smiles, key, log_prob, truth, ref))
    if not accepted:
        return pl.DataFrame(schema=OFFER_SCHEMA), vetoed
    drawings = list(dict.fromkeys(s for row in accepted for s in (row[4], row[-1])))
    cache = morgan_cache()
    rows = cache.rows(pl.Series(drawings), workers=workers)
    bit_ids, _, offsets = cache.arrays()
    bits = pack_morgan(bit_ids, offsets, rows)
    index = {smiles: i for i, smiles in enumerate(drawings)}
    left = bits[[index[row[4]] for row in accepted]]
    right = bits[[index[row[-1]] for row in accepted]]
    if not (left.any(-1) & right.any(-1)).all():
        raise ValueError("a signed reference or generated offer is missing a Morgan fingerprint")
    inter = np.bitwise_count(left & right).sum(axis=-1)
    union = np.bitwise_count(left | right).sum(axis=-1)
    table = [(*row[:7], float(sim), row[5] == row[7]) for row, sim in zip(accepted, inter / union, strict=True)]
    return pl.DataFrame(table, schema=OFFER_SCHEMA, orient="row"), vetoed


def export(args, plan, device, scope) -> None:
    checkpoint = check_unsealed(args.checkpoint)
    episodes, binding = driver.open_fit(plan)
    if args.max_queries is not None:
        if not 0 < args.max_queries <= len(episodes):
            raise ValueError("export query limit exceeds the signed fit population")
        selected = np.sort(np.random.default_rng(args.seed).choice(len(episodes), args.max_queries, replace=False))
        episodes = [episodes[i] for i in selected]
    model = driver.load_trained_generator(checkpoint, plan, device).eval()
    backend = driver.open_backend(plan, device)
    references = truth_drawings(episodes)
    blocked = embargo(binding)
    workers = pool_size(args.workers)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    dtype = inference_autocast_dtype(device, fp32=False)
    out = check_unsealed(args.out)
    out.mkdir(parents=True, exist_ok=False)
    table_path = out / "offers.parquet"
    rows = exact = vetoed = covered = 0
    schema = pl.DataFrame(schema=OFFER_SCHEMA).to_arrow().schema
    with pq.ParquetWriter(table_path, schema, compression="zstd") as writer:
        for offset in range(0, len(episodes), args.batch_size):
            group = episodes[offset:offset + args.batch_size]
            queries = [q for q, _ in group]
            with torch.inference_mode(), cuda_autocast(device, dtype):
                inp = backend.encode(queries)
                if inp.qids != tuple(q.qid for q in queries):
                    raise ValueError("provider reordered V4 export queries")
                proposal = model(
                    inp.spec, inp.seed, inp.physics, driver.target_tensor(queries, device), actions=inp.actions,
                    seed_analog_index=inp.seed_analog_index, analog_atom_index=inp.analog_atom_index, generator=rng,
                )
            table, rejected = offer_labels(proposal, group, references, blocked, workers)
            if table.height:
                writer.write_table(table.to_arrow(), row_group_size=table.height)
            rows += table.height
            exact += table["exact"].sum()
            vetoed += rejected
            covered += table["qid"].n_unique()
    config = {"format": ROLLOUT_FORMAT, "v4": binding, "cap": plan.config.top_k_gen, "seed": args.seed,
              "queries": len(episodes), "covered_queries": covered, "offers": rows, "exact": exact,
              "blocked_offers": vetoed, "scope": scope.report()}
    inputs = plan.inputs | {"generator": checkpoint, "corpus_drawings": STRUCTURES}
    signature = receipt.receipt(inputs, config)
    signature["offers"] = receipt.file_digest(table_path)
    receipt.write(out / "manifest.json", signature)
    print(json.dumps(config, default=str), flush=True)


def _restore_offers(table: pl.DataFrame, signed_queries: dict, blocked: set[str], device):
    """Rebuild a detached padded proposal and its pairwise targets from one signed row group."""
    if table.is_empty() or table.schema != OFFER_SCHEMA or any(table.null_count().row(0)):
        raise ValueError("missing or invalid signed offer payload")
    grouped = defaultdict(list)
    for r in table.iter_rows(named=True):
        if r["key"] in blocked or not 0 <= r["tanimoto"] <= 1 or not np.isfinite(r["log_prob"]):
            raise ValueError("inadmissible generated offer")
        entry = signed_queries.get(r["qid"])
        if entry is None or r["owner"] != entry[0].owner or r["exact"] != (r["key"] == entry[1]):
            raise ValueError("signed offer disagrees with V4 owner or exact key")
        grouped[r["qid"]].append(r)
    queries, truth = zip(*(signed_queries[q] for q in grouped), strict=True)
    width = max(r["offer"] for group in grouped.values() for r in group) + 1
    if not 0 < width <= 24:
        raise ValueError("offer slots exceed the serving cap")
    shape = (len(grouped), width)
    smiles, keys = [[""] * width for _ in grouped], [[""] * width for _ in grouped]
    valid = np.zeros(shape, np.bool_)
    seed = np.full(shape, -1, np.int64)
    logp = np.full(shape, -np.inf, np.float32)
    sim = np.zeros(shape, np.float32)
    exact = np.zeros(shape, np.bool_)
    for i, group in enumerate(grouped.values()):
        for r in group:
            j = r["offer"]
            if (j < 0 or not 0 <= r["seed_index"] < len(queries[i].seed_owners) or valid[i, j]
                    or r["key"] in keys[i] or len(r["key"]) != 14 or not r["smiles"]):
                raise ValueError("invalid or repeated offer slot")
            smiles[i][j], keys[i][j] = r["smiles"], r["key"]
            valid[i, j] = True
            seed[i, j], logp[i, j], sim[i, j], exact[i, j] = r["seed_index"], r["log_prob"], r["tanimoto"], r["exact"]

    def tensor(x):
        return torch.as_tensor(x, device=device)

    proposal = EditProposal(smiles, tensor(seed), tensor(logp), tensor(valid))
    return queries, truth, proposal, keys, tensor(sim), tensor(exact)


def confidence_batch(model, inp, queries: Sequence, truth, proposal: EditProposal, keys, similarity, exact):
    frontier = inp.frontier
    if frontier is None:
        raise ValueError("confidence training requires the measured V4 DB frontier")
    # A generated exact hit remains an independent confidence target when also
    # present in the DB. Remove the duplicate incumbent before unified ranking.
    generated = [set(row) - {""} for row in keys]
    db_available = frontier.batch.cand_valid
    unique_db = torch.as_tensor(
        [[key not in generated[i] for key in row] for i, row in enumerate(frontier.keys)],
        dtype=torch.bool, device=db_available.device,
    ) & db_available
    db = replace(frontier.batch, cand_valid=unique_db)
    db_state = replace(frontier.state, cand_valid=unique_db)
    joint = score_proposals(
        inp.spec, proposal, [q.formulas for q in queries], db, db_state, frontier.chemistry,
        mol_trunk=model.mol_trunk, physics=model.physics, judge=model.judge,
    )
    out = joint.judge
    # Supervise every admitted generated output. Keep DB rows in the score
    # normalizer and the comparative ranking objective.
    pad = db_available.shape[1]
    true_tan = nn.functional.pad(similarity, (pad, 0))
    true_exact = nn.functional.pad(exact, (pad, 0))
    generated_valid = nn.functional.pad(proposal.valid, (pad, 0)) & joint.batch.cand_valid
    # The export measures raw Morgan Tanimoto. A zero centrality baseline
    # makes this the native head's residual target for this fit.
    fit_confidence = confidence_loss(out, true_tan, true_exact, supervised=generated_valid)
    db_exact = torch.as_tensor(
        [[key == truth[i] for key in row] for i, row in enumerate(frontier.keys)],
        dtype=torch.bool, device=db_available.device,
    ) & unique_db
    correct = torch.cat((db_exact, exact & proposal.valid), dim=-1)
    rank_loss = complex_judge_loss(out, correct, confidence_weight=0., confidence_swap_weight=0.)
    return rank_loss, fit_confidence


def fit_confidence(args, plan, device, scope) -> None:
    if "joint" not in plan.inputs:
        raise ValueError("confidence fit requires a unified SpecWorld checkpoint")
    root = check_unsealed(args.rollouts)
    table_path = check_unsealed(root / "offers.parquet")
    manifest_path = check_unsealed(root / "manifest.json")
    manifest = json.loads(manifest_path.read_text())
    episodes, binding = driver.open_fit(plan)
    expected = receipt.receipt(plan.inputs, {})["inputs"]
    if (manifest["config"]["format"] != ROLLOUT_FORMAT or binding != manifest["config"]["v4"]
            or any(manifest["inputs"].get(k) != v for k, v in expected.items())
            or manifest["offers"] != receipt.file_digest(table_path)):
        raise ValueError("confidence training does not match the signed measured V4 rollout export")
    known = {q.qid: (q, truth) for q, truth in episodes}
    blocked = embargo(binding)
    backend = driver.open_backend(plan, device)
    model = backend.model
    model.eval().requires_grad_(False)
    model.enable_judge_confidence()
    model.judge.train().requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True)
    table = pq.ParquetFile(table_path)
    if not table.num_row_groups:
        raise ValueError("no V4 generated offers to supervise")
    rng = np.random.default_rng(args.seed)
    groups = rng.permutation(table.num_row_groups)
    score = torch.zeros(2, device=device)
    dtype = inference_autocast_dtype(device, fp32=False)
    for step in range(args.steps):
        group = pl.from_arrow(table.read_row_group(int(groups[step % len(groups)])))
        queries, truth, proposal, keys, sim, exact = _restore_offers(group, known, blocked, device)
        with torch.no_grad(), cuda_autocast(device, dtype):
            inp = backend.encode_with_frontier(queries)
            if inp.qids != tuple(q.qid for q in queries):
                raise ValueError("provider reordered V4 confidence queries")
        opt.zero_grad(set_to_none=True)
        with cuda_autocast(device, dtype):
            losses = confidence_batch(model, inp, queries, truth, proposal, keys, sim, exact)
            loss = sum(losses)
        torch._assert_async(torch.isfinite(loss), "nonfinite supervised confidence loss")
        loss.backward()
        opt.step()
        score += torch.stack([v.detach() for v in losses])
        if step == 0 or (step + 1) % 32 == 0 or step + 1 == args.steps:
            print(json.dumps({"step": step + 1, "steps": args.steps}), flush=True)
    out = check_unsealed(args.out)
    out.mkdir(parents=True, exist_ok=False)
    metrics = dict(zip(("joint_rank", "confidence_morgan_mse_plus_exact_brier"),
                       (score / args.steps).tolist(), strict=True))
    checkpoint = out / "confidence.pt"
    config = {"format": "casmi-specworld-confidence-v1", "steps": args.steps, "lr": args.lr, "seed": args.seed,
              "v4": binding, "morgan_baseline": "zero", "training_losses": metrics, "scope": scope.report()}
    signature = receipt.receipt(plan.inputs | {"rollout_manifest": manifest_path, "offers": table_path}, config)
    base = torch.load(plan.inputs["joint"], map_location="cpu", weights_only=True)
    save_atomic(base | {"model": to_cpu(model.state_dict()), "confidence_run": signature}, checkpoint)
    signature["checkpoint"] = receipt.file_digest(checkpoint)
    receipt.write(out / "manifest.json", signature)
    print(json.dumps(metrics), flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("export", "fit-confidence"):
        sub = modes.add_parser(mode)
        sub.add_argument("--plan", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=2603)
    gen = modes.choices["export"]
    gen.add_argument("--checkpoint", type=Path, required=True)
    gen.add_argument("--batch-size", type=int, default=4)
    gen.add_argument("--max-queries", type=int)
    gen.add_argument("--workers", type=int, default=1)
    fit = modes.choices["fit-confidence"]
    fit.add_argument("--rollouts", type=Path, required=True)
    fit.add_argument("--steps", type=int, required=True)
    fit.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args(argv)
    if args.mode == "export" and min(args.batch_size, args.workers) < 1:
        parser.error("batch size and worker count must be positive")
    if args.mode == "fit-confidence" and (args.steps < 1 or not 0 < args.lr < float("inf")):
        parser.error("steps and learning rate must be positive")
    if "MLQ_JOB_ID" not in os.environ or not torch.cuda.is_available():
        parser.error("rollout export and confidence fit require an admitted mlq GPU job")
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    plan = driver.load_plan(args.plan)
    use_expandable_segments()
    torch.manual_seed(args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as stage:
        args.out = Path(stage) / "result"
        fn = export if args.mode == "export" else fit_confidence
        fn(args, plan, torch.device("cuda"), scope)
        args.out.rename(out)


if __name__ == "__main__":
    main()
