"""Replay the largest T-D same-path discrepancy with production CUDA shapes."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.decoder_law import allowed_tokens, decode
from scripts.denovo.td_decode import (
    A_HASH,
    ALIGNED_REV,
    ARMS,
    CHUNK,
    DRAWS,
    HOLDOUT_HASH,
    STEMS,
    digest,
    install_prefix,
    make_prefix_cache,
)

QID = 172005
ARM = "f"
DRAW = 6
BATCH = 32


def replay(model, pack, plan, tokens, *, fp32=False):
    import torch

    from casmi.aligned.wdata import evidence_rows
    from casmi.denovo.fast_decode import DecodeWorkspace
    from casmi.device import amp_dtype

    dev = next(model.parameters()).device
    if fp32:
        from casmi.device import require_fp32_matmul

        require_fp32_matmul(dev)
    dtype = None if fp32 else amp_dtype(dev)
    idx = plan["qid"].to_list().index(QID)
    first = idx // BATCH * BATCH
    block = plan.slice(first, BATCH)
    at = idx - first
    obs = {k: torch.as_tensor(v, device=dev) for k, v in
           evidence_rows(pack, model.config, block["spectra"].to_list()).items()}
    counts = torch.as_tensor(pack.m_formula[block["mol"].to_numpy()], device=dev)
    heavy = model.heavy(counts[at:at + 1])
    length = model.config.max_len
    small_stems = torch.as_tensor(plan[f"{ARM}_prefixes"][idx].to_list(), dtype=torch.long, device=dev)
    prefix_len = small_stems.shape[1]
    lane = DRAW // (DRAWS // STEMS)
    tokens = np.asarray(tokens[idx, ARMS.index(ARM), DRAW])
    eos = np.flatnonzero(tokens == pack.vocab.eos)[0]
    tokens = torch.as_tensor(tokens[:eos + 1].copy(), device=dev, dtype=torch.int64)
    if not torch.equal(tokens[1:prefix_len + 1], small_stems[lane]):
        raise ValueError("The archived draw is not descended from that prefix lane")

    timings = {}
    started = perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        encode = torch.compile(model.encode, fullgraph=True)
        memory, mask = encode(counts, **obs)
        memory, mask = memory[at:at + 1].clone(), mask[at:at + 1].clone()
        torch.cuda.synchronize()
        timings["encode_s"] = perf_counter() - started
        started = perf_counter()
        full_input = tokens[None, :-1]
        remaining = heavy[:, None] - model.token_atoms[full_input].cumsum(1)
        valid = allowed_tokens(remaining, model.token_atoms, pack.vocab)
        cross = [layer.project_cached_memory(memory) for layer in model.decoder]
        logits = decode(model, full_input, remaining, torch.zeros(1, device=dev, dtype=torch.long), cross, mask)
        dense = logits.float().masked_fill(~valid, -torch.inf).log_softmax(-1)[0]
        dense = dense.gather(1, tokens[1:, None]).squeeze(1)
        torch.cuda.synchronize()
        timings["dense_s"] = perf_counter() - started
        started = perf_counter()
        precision = {"fp32": True} if fp32 else {}
        workspace = DecodeWorkspace(model, pack.vocab, memory, mask, model.token_atoms, DRAWS,
                                    length, "sample", graph_chunk=CHUNK, **precision)
        small = make_prefix_cache(workspace, STEMS)
        workspace.reset(heavy)
        install_prefix(workspace, small, heavy, small_stems)
        prefix = workspace.score[DRAW].clone()
        torch.cuda.synchronize()
        timings["prefill_s"] = perf_counter() - started
        started = perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None, cache_enabled=False):
        steps = []
        for forced in tokens[prefix_len + 1:]:
            logits = workspace.forward(workspace.token, workspace.remaining, workspace.cache)
            logp, _ = workspace.probabilities(logits)
            chosen = logp.index_select(1, forced.reshape(1))[:, 0]
            token = torch.where(chosen.isfinite(), forced, logp.argmax(1))
            steps.append(chosen[DRAW])
            workspace.finish_sample(logp, token)
        torch.cuda.synchronize()
        timings["suffix_s"] = perf_counter() - started
    suffix = torch.stack(steps)
    if not torch.isfinite(torch.cat([prefix[None], suffix, dense])).all():
        raise ValueError("The bound target path contains a forbidden or unread token")
    return {
        "qid": QID, "arm": ARM, "draw": DRAW, "prefix_tokens": prefix_len, "scored_tokens": len(dense),
        "dense_prefix": dense[:prefix_len].sum().item(), "incremental_prefix": prefix.item(),
        "dense_suffix_tokens": dense[prefix_len:].tolist(), "incremental_suffix_tokens": suffix.tolist(),
        "dense_total": dense.sum().item(), "incremental_total": workspace.score[DRAW].item(),
        "device_peak_gib": torch.cuda.max_memory_allocated() / 2**30, **timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, default=Path("runs/aligned/ab/novel-z"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from casmi.aligned import score
    from casmi.aligned.pack import WriterPack

    with Scope(interval=.1) as usage:
        torch.set_float32_matmul_precision("high")
        pack = WriterPack(args.data / "aligned/wpack2")
        if digest(args.run / "best.pt") != A_HASH:
            raise ValueError("Checkpoint differs from T-D")
        source = Path(score.__file__).resolve().parent
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != ALIGNED_REV:
            raise ValueError("Writer runtime differs from T-D")
        model, state = score.load(args.run, torch.device("cuda"))
        if tuple(state["vocab"]) != pack.vocab.tokens or state["holdout"] != HOLDOUT_HASH or state["step"] != 15000:
            raise ValueError("Writer vocabulary, holdout or training step differs")
        del state
        td = args.data / "tmp/td_20261119"
        binding = json.loads((args.data / "tmp/denovo_mass_20261119/prepare.json").read_text())
        if digest(td / "tokens.npy") != binding["tape_sha256"]["tokens.npy"]:
            raise ValueError("Raw token tape changed")
        archived = json.loads((td / "decode.json").read_text())
        if digest(td / "plan.parquet") != archived["plan_sha256"]:
            raise ValueError("Acquisition and prefix plan changed")
        plan = pl.read_parquet(td / "plan.parquet").sort("qid")
        tape = np.load(td / "tokens.npy", mmap_mode="r")
        result = replay(model, pack, plan, tape)
        hits = pl.read_parquet(td / "hit_paths.parquet")
        result["archived"] = hits.filter((pl.col("qid") == QID) & (pl.col("draw") == DRAW)
                                         & (pl.col("arm") == ARM)).row(0, named=True)
        result.update(aligned_revision=revision, checkpoint_sha256=A_HASH)
    result.update(scope=usage.report(), process=process())
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
