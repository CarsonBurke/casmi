"""Reconcile incremental and teacher probabilities on exactly the same T-D paths."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.decoder_law import allowed_tokens, decode
from scripts.denovo.td_decode import A_HASH, ALIGNED_REV, ARMS, DRAWS, HOLDOUT_HASH, digest

PATH_SCHEMA = {
    "qid": pl.Int64,
    "tokens": pl.Binary,
    "length": pl.UInt16,
    "finished": pl.Boolean,
    "draws": pl.UInt16,
    "incremental": pl.Float64,
    "repeat_gap": pl.Float64,
    "d1_row": pl.Int64,
    "d1_canonical": pl.Boolean,
}


def collect_paths(qid, tapes, scores, cached, vocab):
    paths = {}
    rejected = 0
    for tape, score in zip(tapes, scores, strict=True):
        if not np.isfinite(score):
            rejected += 1
            continue
        eos = np.flatnonzero(tape == vocab.eos)
        path = tape[:eos[0] + 1] if len(eos) else tape
        if path[0] != vocab.bos or (path[1:] <= vocab.bos).any():
            raise ValueError(f"Unexpected active token on query {qid}")
        key = path.tobytes()
        if key not in paths:
            paths[key] = [0, float(score), float(score), None, False]
        state = paths[key]
        state[0] += 1
        state[1] = min(state[1], float(score))
        state[2] = max(state[2], float(score))
    for key, row, canonical in cached:
        if key not in paths:
            paths[key] = [0, None, None, None, False]
        paths[key][3:] = row, canonical
    rows = [
        (qid, key, len(key), key[-1] == vocab.eos, draws, lo, hi - lo if draws else None, d1, first)
        for key, (draws, lo, hi, d1, first) in paths.items()
    ]
    return rows, rejected


def prepare(data, td, out):
    from casmi.denovo.tokens import Vocab

    plan_path = td / "plan.parquet"
    receipt = json.loads((td / "decode.json").read_text())
    if (receipt["plan_sha256"] != digest(plan_path) or tuple(receipt["arms"]) != ARMS
            or receipt["draws"] != DRAWS or receipt["checkpoint_sha256"] != A_HASH
            or receipt["aligned_rev"] != ALIGNED_REV):
        raise ValueError("T-D receipt mismatch")
    plan = pl.read_parquet(plan_path).sort("qid")
    vocab = Vocab(tuple(json.loads((td / "plan.json").read_text())["vocab"]))
    paths = np.load(td / "tokens.npy", mmap_mode="r")
    scores = np.load(td / "logp.npy", mmap_mode="r")
    if paths.shape != (len(plan), len(ARMS), DRAWS, 162) or paths.dtype != np.uint8:
        raise ValueError("Unexpected T-D token tape")
    if scores.shape != paths.shape[:-1]:
        raise ValueError("Wrong T-D score tape")
    pack = data / "aligned/wpack2"
    if vocab.tokens != tuple(json.loads((pack / "vocab.json").read_text())["tokens"]):
        raise ValueError("Tape and wpack2 vocabularies differ")
    molecule_spelling = np.load(pack / "m_sp.npy", mmap_mode="r")
    offsets = np.load(pack / "sp_off.npy", mmap_mode="r")
    spellings = np.load(pack / "sp_tok.npy", mmap_mode="r")
    known = (
        pl.scan_parquet(data / "tmp/denovo_20261119/spelling_scores.parquet")
        .filter(pl.col("qid").is_in(plan["qid"].implode()))
        .select("qid", "spelling_row", "canonical")
        .collect().partition_by("qid", as_dict=True)
    )
    rows, counts = [], []
    restart = ARMS.index("restart")
    for i, (qid, molecule) in enumerate(plan.select("qid", "mol").iter_rows()):
        cached = []
        lo, hi = molecule_spelling[molecule:molecule + 2]
        for j, canonical in known[(qid,)].select("spelling_row", "canonical").iter_rows():
            if not lo <= j < hi:
                raise ValueError(f"Cached spelling belongs to a different molecule for {qid}")
            path = spellings[offsets[j]:offsets[j + 1]]
            if not 2 < len(path) <= paths.shape[-1] or path[0] != vocab.bos or path[-1] != vocab.eos:
                raise ValueError(f"Invalid cached spelling for {qid}")
            cached.append((path.astype(np.uint8).tobytes(), j, canonical))
        sub, rejected = collect_paths(qid, paths[i, restart], scores[i, restart], cached, vocab)
        rows.extend(sub)
        counts.append((qid, rejected))
    t = pl.DataFrame(rows, schema=PATH_SCHEMA, orient="row").with_row_index("path_id")
    out_paths = out / "paths.parquet"
    t.write_parquet(out_paths)
    nll = pl.col("length").cast(pl.Int64) - 1
    report = t.select(
        pl.len().alias("unique_union"),
        (pl.col("draws") > 0).sum().alias("unique_sampled"),
        pl.col("draws").sum().alias("finite_draws"),
        pl.col("draws").filter(~pl.col("finished")).sum().alias("finite_unfinished_draws"),
        nll.sum().alias("actual_tokens"),
        (((nll + 7) // 8) * 8).sum().alias("bucket_tokens"),
        pl.col("repeat_gap").max(),
    ).row(0, named=True)
    pl.DataFrame(counts, schema={"qid": pl.Int64, "nonfinite_draws": pl.UInt16}, orient="row").write_parquet(
        out / "nonfinite.parquet"
    )
    return {**report, "queries": len(plan), "paths_sha256": digest(out_paths), "plan_sha256": digest(plan_path),
            "tape_sha256": {name: digest(td / name) for name in ("tokens.npy", "logp.npy")}}


def score_paths(pack, model, plan, paths):
    import torch
    from casmi.aligned.wdata import evidence_rows

    from casmi.device import amp_dtype

    device = next(model.parameters()).device
    lookup = paths.partition_by("qid", as_dict=True)
    teacher = np.full(len(paths), np.nan, dtype=np.float32)
    elapsed = perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype(device)):
        for start in range(0, len(plan), 32):
            block = plan.slice(start, 32)
            obs = evidence_rows(pack, model.config, block["spectra"].to_list())
            formula = torch.as_tensor(pack.m_formula[block["mol"].to_numpy()], device=device)
            memory, mask = model.encode(formula, **{k: torch.as_tensor(v, device=device) for k, v in obs.items()})
            cross = [layer.project_cached_memory(memory) for layer in model.decoder]
            heavy = model.heavy(formula)
            buckets = {}
            for owner, qid in enumerate(block["qid"]):
                for path_id, path in lookup[(qid,)].select("path_id", "tokens").iter_rows():
                    rounded = ((len(path) - 2) // 8 + 1) * 8
                    buckets.setdefault(rounded, []).append((path_id, owner, path))
            ids, scores = [], []
            for width, bag in sorted(buckets.items()):
                # Position indices must stay within the trained max_len on the final partial bucket.
                width = min(width, model.config.max_len - 1)
                batch_size = min(256, 12500 // width)
                for offset in range(0, len(bag), batch_size):
                    batch = bag[offset:offset + batch_size]
                    idx, owners, strings = zip(*batch, strict=True)
                    tokens = np.full((len(batch), width + 1), pack.vocab.pad, dtype=np.uint8)
                    for row, path in enumerate(strings):
                        tokens[row, :len(path)] = np.frombuffer(path, dtype=np.uint8)
                    owner = torch.as_tensor(owners, device=device)
                    tokens = torch.as_tensor(tokens, device=device, dtype=torch.long)
                    inputs, targets = tokens[:, :-1], tokens[:, 1:]
                    remaining = heavy[owner, None] - model.token_atoms[inputs].cumsum(1)
                    allowed = allowed_tokens(remaining, model.token_atoms, pack.vocab)
                    logits = decode(model, inputs, remaining, owner, cross, mask)
                    logp = logits.float().masked_fill(~allowed, -torch.inf).log_softmax(-1)
                    selected = logp.gather(-1, targets[..., None]).squeeze(-1)
                    scores.append(selected.masked_fill(targets == pack.vocab.pad, 0).sum(1))
                    ids.extend(idx)
            teacher[ids] = torch.cat(scores).cpu().numpy()
            print(json.dumps({"scored_queries": start + len(block), "wall_s": perf_counter() - elapsed}), flush=True)
    if np.isnan(teacher).any():
        raise ValueError("Teacher left a path unread or produced NaN")
    return teacher, perf_counter() - elapsed


def run_teacher(data, td, out, run):
    import torch
    from casmi.aligned import score
    from casmi.aligned.pack import WriterPack

    source = Path(score.__file__).resolve().parent
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    preflight = json.loads((out / "prepare.json").read_text())
    pathfile, planfile = out / "paths.parquet", td / "plan.parquet"
    if (revision != ALIGNED_REV or digest(run / "best.pt") != A_HASH
            or digest(pathfile) != preflight["paths_sha256"] or digest(planfile) != preflight["plan_sha256"]):
        raise ValueError("Teacher replay diverges from the frozen bindings")
    pack = WriterPack(data / "aligned/wpack2")
    torch.set_float32_matmul_precision("high")
    model, state = score.load(run, torch.device("cuda"))
    if state["holdout"] != HOLDOUT_HASH or state["step"] != 15000 or tuple(state["vocab"]) != pack.vocab.tokens:
        raise ValueError("Wrong training holdout, step or vocabulary")
    del state
    plan = pl.read_parquet(planfile).sort("qid")
    paths = pl.read_parquet(pathfile).select("path_id", "qid", "tokens")
    teacher, elapsed = score_paths(pack, model, plan, paths)
    pl.DataFrame({"path_id": paths["path_id"], "teacher": teacher}).write_parquet(out / "teacher.parquet")
    return {"aligned_rev": revision, "checkpoint_sha256": A_HASH, "read_wall_s": elapsed,
            "device_peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "teacher"))
    for flag in ("data", "td", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    with Scope(.1, whole=True) as scope:
        if args.stage == "prepare":
            report = prepare(args.data, args.td, args.out)
        else:
            report = run_teacher(args.data, args.td, args.out, args.run)
    report.update(scope=scope.report(), process=process())
    (args.out / f"{args.stage}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
