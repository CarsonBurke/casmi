"""Compare masked step and teacher scores on the archived T-D path."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.decoder_law import allowed_tokens, decode
from scripts.denovo.precision_replay import ARM, DRAW, QID
from scripts.denovo.td_decode import A_HASH, ARMS, digest


def path_logits(model, ids, heavy, atom_counts, memory, mask, *, fp32):
    """Run independent dense and cached paths on the same BOS-through-EOS tokens.

    FP32 is the common-decoder reference. It widens the shared encoded memory
    and projects fresh KV inside the precision guard, even under ambient AMP.
    This does not change the distribution of existing BF16 decoder draws.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from casmi.denovo.model import DecodeCache

    inputs = ids[:, :-1]
    remaining = heavy[:, None] - atom_counts[inputs].cumsum(1)
    if fp32 and ids.is_cuda and torch.get_float32_matmul_precision() != "highest":
        raise ValueError("FP32 reference requires highest matmul precision on CUDA")
    with torch.autocast(ids.device.type, enabled=not fp32, dtype=torch.bfloat16), sdpa_kernel(SDPBackend.MATH):
        if fp32:
            memory = memory.float()
        cross = [layer.project_cached_memory(memory) for layer in model.decoder]
        owners = torch.arange(len(ids), device=ids.device)
        dense = decode(model, inputs, remaining, owners, cross, mask)
        cfg = model.config
        shape = (len(ids), cfg.heads, cfg.max_len, cfg.d // cfg.heads)
        cache = DecodeCache([k.new_zeros(shape) for k, _ in cross], [v.new_zeros(shape) for _, v in cross],
                            cross, mask, torch.zeros((), device=ids.device, dtype=torch.long))
        step = torch.stack([model.step(inputs[:, j], remaining[:, j], cache) for j in range(inputs.shape[1])], 1)
    return dense, step, remaining


def position_rows(dense, step, targets, remaining, atom_counts, vocab, precision):
    import torch

    from casmi.denovo.fast_decode import DecodeWorkspace

    valid = allowed_tokens(remaining, atom_counts, vocab)
    masked = [x.float().masked_fill(~valid, -float("inf")) for x in (dense, step)]
    index = targets[:, None]
    dense_lse, step_lse = [x.logsumexp(-1) for x in masked]
    dense_logit, step_logit = [x.float().gather(1, index)[:, 0] for x in (dense, step)]
    dense_logp = masked[0].log_softmax(-1).gather(1, index)[:, 0]
    sampler = SimpleNamespace(
        remaining=remaining, atoms=atom_counts, vocab=vocab,
        done=torch.zeros(len(targets), dtype=torch.bool, device=step.device),
        score=torch.zeros(len(targets), dtype=torch.float32, device=step.device),
        method="sample", temperature=1.,
    )
    sample_logp, _ = DecodeWorkspace._probabilities(sampler, step)
    step_logp = sample_logp.gather(1, index)[:, 0]
    if step_logp.dtype != torch.float32:
        raise ValueError("The production sampler did not return FP32 probabilities")
    gap = (step.float() - dense.float()).abs()
    columns = [
        gap.max(-1).values, gap.masked_fill(~valid, 0).max(-1).values, dense_logit, step_logit,
        dense_lse, step_lse, dense_logp, step_logp, step_logp - dense_logp,
    ]
    return [(precision, j, vocab.tokens[token], *stats) for j, (token, stats) in
            enumerate(zip(targets.tolist(), zip(*(x.tolist() for x in columns), strict=True), strict=True), 1)]


def run(data, checkpoint, device_type="cpu"):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from casmi.aligned.pack import WriterPack
    from casmi.aligned.wdata import evidence_rows
    from casmi.aligned.writer import Writer, config_of

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(device_type)
    pack = WriterPack(data / "aligned/wpack2")
    td = data / "tmp/td_20261119"
    plan = pl.read_parquet(td / "plan.parquet").sort("qid")
    at = plan["qid"].to_list().index(QID)
    row = plan.row(at, named=True)
    path = np.load(td / "tokens.npy", mmap_mode="r")[at, ARMS.index(ARM), DRAW]
    path = path[:np.flatnonzero(path == pack.vocab.eos)[0] + 1]
    case = pl.read_parquet(td / "hit_paths.parquet").filter(
        (pl.col("qid") == QID) & (pl.col("arm") == ARM) & (pl.col("draw") == DRAW),
    ).row(0, named=True)
    spelling = case["d1_spelling_row"]
    if not np.array_equal(path, pack.sp_tok[pack.sp_off[spelling]:pack.sp_off[spelling + 1]]):
        raise ValueError("T-D and D1 paths differ")
    ids = torch.tensor(path, dtype=torch.long, device=device)[None]
    form = torch.as_tensor(pack.m_formula[[row["mol"]]], device=device)
    if digest(checkpoint) != A_HASH:
        raise ValueError("Wrong A checkpoint")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    model = Writer(config_of(state["config"]), pack.vocab).eval()
    model.load_state_dict(state["model"])
    del state
    model.to(device)
    obs = {k: torch.as_tensor(v, device=device) for k, v in evidence_rows(pack, model.config, [row["spectra"]]).items()}
    rows = []
    device_receipt = {}
    if device_type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        with torch.autocast(device_type, dtype=torch.bfloat16):
            memory, mask = model.encode(form, **obs)
        heavy = model.heavy(form)
        for fp32 in (False, True):
            dense, step, remaining = path_logits(model, ids, heavy, model.token_atoms, memory, mask, fp32=fp32)
            rows.extend(position_rows(
                dense[0], step[0], ids[0, 1:], remaining[0], model.token_atoms, pack.vocab, "fp32" if fp32 else "bf16",
            ))
    if device_type == "cuda":
        end.record()
        end.synchronize()
        device_receipt = {"cuda_event_elapsed_s": start.elapsed_time(end) / 1000,
                          "device_peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    return pl.DataFrame(rows, orient="row", schema=[
        "mode", "pos", "token", "max_logit_gap", "max_legal_gap", "dense_logit", "inc_logit",
        "dense_lse", "inc_lse", "dense_logp", "inc_logp", "logp_gap",
    ]), device_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with Scope(interval=.1) as usage:
        frame, device_receipt = run(args.data, args.checkpoint, args.device)
        stem = "positions" if args.device == "cpu" else "cuda_positions"
        frame.write_csv(args.out / f"{stem}.tsv", separator="\t")
        totals = frame.group_by("mode").agg(
            pl.col("logp_gap").sum(), max_token_gap=pl.col("logp_gap").abs().max(),
            first_logit_position=pl.col("pos").filter(pl.col("max_logit_gap") > 0).min(),
            first_chosen_logp_position=pl.col("pos").filter(pl.col("logp_gap") != 0).min(),
        ).sort("mode").to_dicts()
    fp32 = next(row for row in totals if row["mode"] == "fp32")
    passed = abs(fp32["logp_gap"]) < 1e-4 and fp32["max_token_gap"] < 1e-4
    result = dict(device=args.device, scores=totals, fp32_gate=passed, scope=usage.report(), process=process(),
                  **device_receipt)
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if not passed:
        raise ValueError("The common FP32 decoder missed the fixed-path parity gate")


if __name__ == "__main__":
    main()
