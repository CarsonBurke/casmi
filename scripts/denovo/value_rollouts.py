"""Record writer A's visited prefixes on the signed value-head training subset."""

import argparse
import json
import subprocess
from hashlib import blake2b
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import A_HASH, ALIGNED_REV, CHUNK, DRAWS, HOLDOUT_HASH, digest, draw


def occupancy(paths, prefix, truth_token, rival_token):
    matching = (paths[:, :len(prefix)] == np.frombuffer(prefix, dtype=np.uint8)).all(1)
    following = paths[matching, len(prefix)]
    return int(matching.sum()), int((following == truth_token).sum()), int((following == rival_token).sum())


def sample(model, pack, rows):
    import torch
    from casmi.aligned.wdata import evidence_rows

    from casmi.denovo.fast_decode import DecodeWorkspace
    from casmi.device import amp_dtype
    from casmi.inverse.annotate import formula_counts

    device = next(model.parameters()).device
    shape = (len(rows), DRAWS, model.config.max_len)
    tokens = np.empty(shape, dtype=np.uint8)
    logp = np.empty(shape[:2], dtype=np.float32)
    counts = torch.as_tensor(formula_counts(rows["formula"].to_list()), device=device)
    heavy = model.heavy(counts)
    encode = torch.compile(model.encode, fullgraph=True)
    workspace = None
    positions = 0
    with torch.inference_mode():
        for lo in range(0, len(rows), 32):
            block = rows.slice(lo, 32)
            views = evidence_rows(pack, model.config, block["pack_own"].to_list())
            with torch.autocast("cuda", dtype=amp_dtype(device)):
                memory, mask = encode(counts[lo:lo + len(block)], **{
                    k: torch.as_tensor(v, device=device) for k, v in views.items()
                })
            memory, mask = memory.clone(), mask.clone()
            for j, bag in enumerate(block["bag_id"]):
                i = lo + j
                remains = heavy[i:i + 1]
                if workspace is None:
                    workspace = DecodeWorkspace(model, pack.vocab, memory[j:j + 1], mask[j:j + 1],
                                                model.token_atoms, DRAWS, model.config.max_len,
                                                "sample", graph_chunk=CHUNK)
                    workspace.capture(remains)
                else:
                    workspace.update_memory(memory[j:j + 1], mask[j:j + 1])
                seed = int.from_bytes(blake2b(f"value-own:{bag}".encode(), digest_size=8).digest(), "little")
                tokens[i], logp[i], steps, _ = draw(workspace, None, remains, None, seed)
                positions += steps * DRAWS
            print(json.dumps({"bags": lo + len(block), "positions": positions}), flush=True)
    return tokens, logp, positions


def run(data, checkpoint, d12, out):
    import torch
    from casmi.aligned import score
    from casmi.aligned.pack import WriterPack

    d12_receipt = json.loads((d12 / "result.json").read_text())
    if d12_receipt["summary"]["all"]["surplus"] < .25:
        raise ValueError("The approved same-view CUDA confirmation missed its gate")
    plan = json.loads((out / "teacher_plan.json").read_text())
    pair_path, branch_path = (out / n for n in ("teacher_pairs.parquet", "branches.parquet"))
    if digest(pair_path) != plan["outputs"]["pairs"] or digest(branch_path) != plan["branches_sha256"]:
        raise ValueError("Changed native training bindings")
    source = Path(score.__file__).resolve().parent
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != ALIGNED_REV or digest(checkpoint / "best.pt") != A_HASH:
        raise ValueError("Wrong writer runtime")
    checked = pl.read_parquet(branch_path).filter("fit_eligible")
    formulas = checked.select("bag_id", "formula").unique()
    pairs = pl.read_parquet(pair_path).sort("bag_id", "slot")
    rows = pairs.group_by("bag_id").agg("pack_own").join(formulas, on="bag_id", validate="1:1").sort("bag_id")
    if len(rows) != plan["supported_bags"]:
        raise ValueError("Missing prepared training bags")
    pack = WriterPack(data / "aligned/wpack2")
    torch.set_float32_matmul_precision("high")
    model, state = score.load(checkpoint, torch.device("cuda"))
    if state["step"] != 15000 or state["holdout"] != HOLDOUT_HASH or tuple(state["vocab"]) != pack.vocab.tokens:
        raise ValueError("Wrong model state")
    del state
    begin = perf_counter()
    tokens, logp, positions = sample(model, pack, rows)
    wall = perf_counter() - begin
    np.save(out / "rollout_tokens.npy", tokens)
    np.save(out / "rollout_logp.npy", logp)
    rows.write_parquet(out / "rollout_bags.parquet")
    indices = {bag: i for i, bag in enumerate(rows["bag_id"])}
    coverage = []
    for row in checked.iter_rows(named=True):
        if row["bag_id"] in indices:
            paths = tokens[indices[row["bag_id"]]]
            hit = occupancy(paths, row["prefix"], row["truth_action"], row["rival_action"])
            coverage.append((row["bag_id"], row["rival_key"], *hit))
    counts = pl.DataFrame(coverage, orient="row", schema=["bag_id", "rival_key", "visited", "truth_action", "rival_action"])
    counts.write_parquet(out / "rollout_occupancy.parquet")
    return {"bags": len(rows), "draws": len(rows) * DRAWS, "positions": positions, "generation_wall_s": wall,
            "branches": len(counts), "observed_prefix": counts.filter(pl.col("visited") > 0).height,
            "observed_both_actions": counts.filter((pl.col("truth_action") > 0) & (pl.col("rival_action") > 0)).height,
            "device_peak_gib": torch.cuda.max_memory_allocated() / 2**30, "aligned_rev": revision,
            "checkpoint_sha256": A_HASH, "teacher_plan_sha256": digest(out / "teacher_plan.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "checkpoint", "d12", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.1, whole=True) as scope:
        result = run(args.data, args.checkpoint, args.d12, args.out)
    result.update(scope=scope.report(), process=process())
    (args.out / "rollout.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
