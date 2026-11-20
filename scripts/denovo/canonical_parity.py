"""Replay the same canonical token path in the archived sampler and D1 reader."""

import argparse
import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.decoder_law import ALIGNED_REVISION, allowed_tokens, decode
from scripts.denovo.td_decode import A_HASH, HOLDOUT_HASH, digest


def cohort(data, pack):
    gaps = pl.read_parquet(data / "tmp/toys_20261119/astra/challenge_decoder_mass/per_query.parquet").filter(
        pl.col("same_canonical") & ((pl.col("archive_logp") - pl.col("cached_logp")) > 1)
    )
    d1 = pl.scan_parquet(data / "tmp/denovo_20261119/spelling_scores.parquet").filter(
        pl.col("canonical") & pl.col("qid").is_in(gaps["qid"].implode())
    ).select("qid", "spelling_row", "sample", "unmasked").collect()
    base = gaps.join(d1, on="qid", validate="1:1").sort("qid")
    if len(base) != 18 or base.filter(pl.col("first") != pl.col("spelling_row")).height:
        raise ValueError("Archive gap cohort changed")
    paths = [np.array(pack.sp_tok[pack.sp_off[s]:pack.sp_off[s + 1]]) for s in base["spelling_row"]]
    if any(pack.vocab.decode(path) != line for path, line in zip(paths, base["cached_smiles"], strict=True)):
        raise ValueError("Canonical path mismatch")
    return base, paths


def read_precision(model, pack, bag, formula, tokens, bf16):
    import torch
    from casmi.aligned.wdata import evidence_rows
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from casmi.denovo.fast_decode import DecodeWorkspace
    from casmi.denovo.model import DecodeCache

    vocab = pack.vocab
    evidence = {k: torch.from_numpy(x) for k, x in evidence_rows(pack, model.config, bag).items()}
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    chosen = targets[..., None]
    owner = torch.arange(len(tokens))
    dtype = torch.autocast("cpu", dtype=torch.bfloat16) if bf16 else nullcontext()
    with torch.inference_mode(), dtype, sdpa_kernel(SDPBackend.MATH):
        heavy = model.heavy(formula)
        remaining = heavy[:, None] - model.token_atoms[inputs].cumsum(1)
        memory, mask = model.encode(formula, **evidence)
        cross = [layer.project_cached_memory(memory) for layer in model.decoder]
        d1_logits = decode(model, inputs, remaining, owner, cross, mask).float()
        q_logits = model.decode(inputs, remaining, memory, mask).float()
        valid = allowed_tokens(remaining, model.token_atoms, vocab)
        teacher = d1_logits.masked_fill(~valid, -torch.inf).log_softmax(-1).gather(-1, chosen).squeeze(-1)
        native = q_logits.log_softmax(-1).gather(-1, chosen).squeeze(-1)
        unmasked = d1_logits.log_softmax(-1).gather(-1, chosen).squeeze(-1)
        cache_shape = (len(tokens), model.config.heads, inputs.shape[1], model.config.d // model.config.heads)
        cache = DecodeCache([k.new_zeros(cache_shape) for k, _ in cross],
                            [v.new_zeros(cache_shape) for _, v in cross], cross, mask, torch.zeros((), dtype=torch.long))
        workspace = SimpleNamespace(
            remaining=heavy.clone(), atoms=model.token_atoms, vocab=vocab,
            done=torch.zeros(len(tokens), dtype=torch.bool), score=torch.zeros(len(tokens)),
            method="sample", temperature=1.0,
        )
        inc = []
        for t in range(inputs.shape[1]):
            x = inputs[:, t].masked_fill(workspace.done, vocab.eos)
            y = targets[:, t].masked_fill(workspace.done, vocab.eos)
            next_logits = model.step(x, workspace.remaining, cache)
            logp, _ = DecodeWorkspace._probabilities(workspace, next_logits)
            step = logp.gather(1, y[:, None]).squeeze(1)
            inc.append(step)
            workspace.score += step
            workspace.remaining -= workspace.atoms[y]
            workspace.done |= y == vocab.eos
    active = targets != vocab.pad
    return torch.stack([x.masked_fill(~active, 0) for x in (
        torch.stack(inc, 1), teacher, unmasked, native,
    )]).numpy()


def run(data, checkpoint):
    import torch
    from casmi.aligned import score
    from casmi.aligned.holdout import queries
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.writer import Writer, config_of

    from casmi.inverse.annotate import formula_counts

    code = Path(score.__file__).resolve().parent
    if subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip() != ALIGNED_REVISION:
        raise ValueError("Expected the archive and D1 revision")
    if digest(checkpoint) != A_HASH:
        raise ValueError("Expected archived A checkpoint")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    pack = WriterPack(data / "aligned/wpack2")
    base, paths = cohort(data, pack)
    original = queries(pack, data / "aligned/holdouts/novel_z.parquet").select("qid", "mol", "spectra")
    panel = base.join(original, on="qid", validate="1:1").sort("qid")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if state["holdout"] != HOLDOUT_HASH or state["step"] != 15000 or tuple(state["vocab"]) != pack.vocab.tokens:
        raise ValueError("Wrong training step, set or vocabulary")
    model = Writer(config_of(state["config"]), pack.vocab).eval()
    model.load_state_dict(state["model"])
    del state
    counts = pack.m_formula[panel["mol"].to_numpy()]
    if not np.array_equal(counts, formula_counts(panel["formula"].to_list())):
        raise ValueError("Archive and D1 use different formula counts")
    lengths = np.array([len(p) for p in paths])
    tapes = np.full((len(paths), lengths.max()), pack.vocab.pad, dtype=np.int64)
    for i, p in enumerate(paths):
        tapes[i, :len(p)] = p
    rows, positions = [], []
    for mode in ("fp32", "bf16"):
        values = read_precision(model, pack, panel["spectra"].to_list(), torch.from_numpy(counts),
                                torch.from_numpy(tapes), mode == "bf16")
        if not np.isfinite(values).all():
            raise ValueError("Found a nonfinite score on a known canonical trajectory")
        for i, qid in enumerate(panel["qid"]):
            inc, teacher, unmasked, native = values[:, i, :lengths[i] - 1]
            rows.append((qid, mode, lengths[i] - 1, float(inc.sum()), float(teacher.sum()),
                         float(unmasked.sum()), float(native.sum()), float(np.max(np.abs(inc - teacher))),
                         float(inc[-1] - teacher[-1])))
            positions.extend((qid, mode, j, int(token), *map(float, items))
                             for j, (token, items) in enumerate(zip(tapes[i, 1:lengths[i]],
                                                                   zip(inc, teacher, unmasked, native, strict=True),
                                                                   strict=True), 1))
    totals = pl.DataFrame(rows, schema=["qid", "precision", "n_tokens", "incremental", "d1_teacher", "d1_unmasked",
                                        "native_q", "max_abs_position_delta", "eos_delta"], orient="row").join(
        base.select("qid", "pool", "archive_logp", "cached_logp", "sample", "unmasked"), on="qid", validate="m:1",
    ).with_columns(
        same_path_gap=pl.col("incremental") - pl.col("d1_teacher"),
        formula_mask_gain=pl.col("d1_teacher") - pl.col("d1_unmasked"),
        native_unmasked_gap=pl.col("native_q") - pl.col("d1_unmasked"),
        cpu_d1_vs_cuda=pl.col("d1_teacher") + pl.col("sample"),
    )
    details = pl.DataFrame(positions, schema=["qid", "precision", "position", "token", "incremental",
                                              "d1_teacher", "d1_unmasked", "native_q"], orient="row")
    stats = totals.group_by("precision").agg(
        *(pl.col(name).abs().max().alias(f"max_abs_{name}") for name in (
            "same_path_gap", "max_abs_position_delta", "eos_delta", "native_unmasked_gap", "cpu_d1_vs_cuda",
        )),
        paths=pl.len(), active_targets=pl.col("n_tokens").sum(),
        mask_median=pl.col("formula_mask_gain").median(), mask_max=pl.col("formula_mask_gain").max(),
    ).sort("precision")
    return totals, details, {
        "checkpoint_sha256": A_HASH, "code_revision": ALIGNED_REVISION, "stats": stats.to_dicts(),
        "padded_targets_per_implementation": int(len(tapes) * (tapes.shape[1] - 1)), "gpu_s": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "checkpoint", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    with Scope(.1, whole=True) as scope:
        totals, details, result = run(args.data, args.checkpoint)
        totals.write_parquet(args.out / "paths.parquet")
        details.write_parquet(args.out / "positions.parquet")
    result.update(scope=scope.report(), process=process())
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
