"""Decode the frozen restart, A-prefix and F-prefix experiment."""

import argparse
import json
import subprocess
from hashlib import blake2b, file_digest
from pathlib import Path
from time import perf_counter

from casmi.usage import Scope, process
from scripts.denovo.decoder_law import allowed_tokens
from scripts.denovo.td_plan import CHUNK, STEMS

ARMS = ("restart", "a", "f")
DRAWS = 512
ALIGNED_REV = "d20266eccaf319ca8a2da9926d04befead55332f"
HOLDOUT_HASH = "0dd228c5a627d31e4a41eba951837e7188504938d6cd03b67b58c9f9d3d1f0c6"
A_HASH = "48095c873b539b66db0ac370c10590684bdf1315fb9c353c28c71f21a4891f9a"


def make_prefix_cache(workspace, width):
    from casmi.denovo.model import DecodeCache

    cache = workspace.cache
    return DecodeCache(
        [k.new_zeros((width, *k.shape[1:])) for k in cache.keys],
        [v.new_zeros((width, *v.shape[1:])) for v in cache.values],
        [(k[:width], v[:width]) for k, v in cache.cross],
        cache.mask[:width], cache.position.new_zeros(()),
    )


def prefix_prefill(step, small, heavy, prefixes, atoms, vocab):
    """Consume BOS through the penultimate stem token and score forced decisions."""
    import torch

    n = prefixes.shape[0]
    small.position.zero_()
    current = prefixes.new_full((n,), vocab.bos)
    remaining = heavy.expand(n, -1).clone()
    logp = torch.zeros(n, device=prefixes.device, dtype=torch.float32)
    for forced in prefixes.T.contiguous().unbind(0):
        logits = step(current, remaining, small).float()
        mask = allowed_tokens(remaining, atoms, vocab)
        dist = logits.masked_fill(~mask, -torch.inf).log_softmax(-1)
        logp += dist.gather(1, forced[:, None])[:, 0]
        remaining -= atoms[forced]
        current = forced
    return current, remaining, logp


def install_prefix(workspace, small, heavy, prefixes):
    """Share a completed prefix cache across the draw lanes assigned to that stem."""
    import torch

    stems, length = prefixes.shape
    if length == 0 or length % workspace.graph_chunk or length >= workspace.length - 1:
        raise ValueError("Prefix must fill complete chunks and leave a continuation")
    if workspace.width % stems:
        raise ValueError("Draw count must be divisible by the number of stems")
    lanes = workspace.width // stems
    if workspace.dtype is None:
        from casmi.device import require_fp32_matmul

        require_fp32_matmul(prefixes.device)
    with torch.autocast(prefixes.device.type, dtype=workspace.dtype,
                        enabled=prefixes.device.type == "cuda" and workspace.dtype is not None, cache_enabled=False):
        current, remaining, logp = prefix_prefill(
            workspace.forward, small, heavy, prefixes, workspace.atoms, workspace.vocab
        )
    if not logp.isfinite().all():
        raise ValueError("A forced prefix violates the original formula sampling law")

    for a, b in ((workspace.cache.keys, small.keys), (workspace.cache.values, small.values)):
        for dst, src in zip(a, b, strict=True):
            dst.view(stems, lanes, *dst.shape[1:])[:, :, :, :length].copy_(src[:, None, :, :length])
    workspace.cache.position.copy_(small.position)
    workspace.token.view(stems, lanes).copy_(current[:, None])
    workspace.remaining.view(stems, lanes, -1).copy_(remaining[:, None])
    workspace.score.view(stems, lanes).copy_(logp[:, None])
    workspace.ids.view(stems, lanes, workspace.length)[:, :, 1:length + 1].copy_(prefixes[:, None])


def draw(workspace, small, heavy, prefixes, seed):
    import torch

    workspace.reset(heavy)
    workspace.rng.manual_seed(seed)
    offset = workspace.rng.get_offset()
    prefix_len = prefixes.shape[1] if prefixes is not None else 0
    if prefixes is not None:
        install_prefix(workspace, small, heavy, prefixes)
    complete_chunks, remainder = divmod(workspace.length - 1 - prefix_len, workspace.graph_chunk)
    steps = prefix_len
    ended = False
    for _ in range(complete_chunks):
        workspace.graph.replay()
        steps += workspace.graph_chunk
        ended = bool(workspace.done.all())
        if ended:
            break
    if remainder and not ended:
        if workspace.remainder_graph is None:
            raise ValueError("Missing aligned remainder graph")
        workspace.remainder_graph.replay()
        steps += remainder
    if workspace.rng.get_offset() <= offset:
        raise ValueError("Captured draws did not advance the CUDA generator")
    return (workspace.ids.to(torch.uint8).cpu().numpy(), workspace.score.cpu().numpy(),
            steps - prefix_len, prefix_len)


def read(model, pack, rows, out):
    import numpy as np
    import torch

    from casmi.aligned.wdata import evidence_rows
    from casmi.denovo.fast_decode import DecodeWorkspace
    from casmi.device import amp_dtype

    device = next(model.parameters()).device
    length = model.config.max_len
    out_ids = np.lib.format.open_memmap(
        out / "tokens.partial.npy", mode="w+", dtype=np.uint8, shape=(len(rows), len(ARMS), DRAWS, length)
    )
    out_scores = np.lib.format.open_memmap(
        out / "logp.partial.npy", mode="w+", dtype=np.float32, shape=out_ids.shape[:-1]
    )
    counts = torch.from_numpy(pack.m_formula[rows["mol"].to_numpy()]).to(device)
    heavy = model.heavy(counts)
    encode = torch.compile(model.encode, fullgraph=True)
    workspace = None
    costs = {arm: {"live": 0, "graph_lane_steps": 0, "prefix_lane_steps": 0, "wall_s": 0.0} for arm in ARMS}
    setup = None
    with torch.inference_mode():
        for lo in range(0, len(rows), 32):
            block = rows.slice(lo, 32)
            obs = evidence_rows(pack, model.config, block["spectra"].to_list())
            with torch.autocast("cuda", dtype=amp_dtype(device)):
                memory, mask = encode(counts[lo:lo + len(block)],
                                      **{k: torch.as_tensor(v, device=device) for k, v in obs.items()})
            memory, mask = memory.clone(), mask.clone()
            for j, row in enumerate(block.iter_rows(named=True)):
                h = heavy[lo + j:lo + j + 1]
                if workspace is None:
                    started = perf_counter()
                    workspace = DecodeWorkspace(model, pack.vocab, memory[j:j + 1], mask[j:j + 1],
                                                model.token_atoms, DRAWS, length, "sample", graph_chunk=CHUNK)
                    workspace.capture(h)
                    small = make_prefix_cache(workspace, STEMS)
                    setup = perf_counter() - started
                else:
                    workspace.update_memory(memory[j:j + 1], mask[j:j + 1])
                seed = int.from_bytes(blake2b(f"td-v1-fresh:{row['qid']}".encode(), digest_size=8).digest(), "little")
                for a, arm in enumerate(ARMS):
                    started = perf_counter()
                    prefixes = None
                    if arm != "restart" and row["prefix_length"]:
                        prefixes = torch.as_tensor(row[f"{arm}_prefixes"], dtype=torch.long, device=device)
                    ids, scores, steps, stem = draw(workspace, small, h, prefixes, seed)
                    out_ids[lo + j, a] = ids
                    out_scores[lo + j, a] = scores
                    eos = ids == pack.vocab.eos
                    ended = eos.any(1)
                    costs[arm]["live"] += int(np.where(ended, eos.argmax(1), steps + stem).sum())
                    costs[arm]["graph_lane_steps"] += steps * DRAWS
                    costs[arm]["prefix_lane_steps"] += stem * STEMS
                    costs[arm]["wall_s"] += perf_counter() - started
            if (lo + len(block)) % 32 == 0:
                print(json.dumps({"complete_queries": lo + len(block), "cost": costs}), flush=True)
    out_ids.flush()
    out_scores.flush()
    del out_ids, out_scores
    for name in ("tokens", "logp"):
        (out / f"{name}.partial.npy").replace(out / f"{name}.npy")
    return {"cost": costs, "workspace_setup_s": setup, "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    import polars as pl
    import torch

    from casmi.aligned import score
    from casmi.aligned.pack import WriterPack

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    source = Path(score.__file__).resolve().parent
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != ALIGNED_REV:
        raise ValueError("T-D requires the registered graph-RNG aligned revision")
    with Scope(0.1, whole=True) as scope:
        plan_path = args.out / "plan.parquet"
        plan = pl.read_parquet(plan_path).sort("qid")
        pack = WriterPack(args.data / "aligned/wpack2")
        checkpoint = digest(args.run / "best.pt")
        if checkpoint != A_HASH:
            raise ValueError("Checkpoint differs from the archived A writer")
        # Forecast and stage timings include the actual checkpoint, acquisitions and prefix lengths.
        torch.set_float32_matmul_precision("high")
        model, state = score.load(args.run, torch.device("cuda"))
        if state["holdout"] != HOLDOUT_HASH or state["step"] != 15000 or tuple(state["vocab"]) != pack.vocab.tokens:
            raise ValueError("Wrong training holdout, step or vocabulary")
        del state
        report = read(model, pack, plan, args.out)
    report.update(scope=scope.report(), process=process(), arms=ARMS, draws=DRAWS,
                  checkpoint_sha256=checkpoint, plan_sha256=digest(plan_path), aligned_rev=revision)
    (args.out / "decode.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
