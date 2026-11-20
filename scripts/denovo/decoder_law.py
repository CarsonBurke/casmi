"""Measure cached truth-spelling support under the A writer's sampling law.

The aligned writer dependency is provided by the pinned novel-read checkout.
"""

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from casmi.usage import Scope, process

ALIGNED_REVISION = "1275dbe85ed48b5acbbd5b1a358cad84c9e4aa08"
ARMS = ("unmasked", "sample", "cool", "warm", "prior_floor", "evidence_temperature")


def allowed_tokens(remaining, atom_counts, vocab):
    allowed = (atom_counts <= remaining[..., None, :]).all(-1)
    allowed[..., vocab.bos] = False
    allowed[..., vocab.pad] = False
    allowed[..., vocab.eos] = (remaining == 0).all(-1)
    return allowed


def token_nll(logits, prior, allowed, targets):
    import torch

    def logp(scores):
        return scores.masked_fill(~allowed, -torch.inf).log_softmax(-1)

    logits, prior = logits.float(), prior.float()
    conditional = logp(logits)
    formula = logp(prior)
    background = torch.logaddexp(
        formula + math.log(.95), math.log(.05) - allowed.sum(-1, keepdim=True).float().log()
    )
    log_ratio = conditional.masked_fill(~allowed, 0) - formula.masked_fill(~allowed, 0)
    kl = (conditional.exp() * log_ratio).sum(-1, keepdim=True)
    temperature = 1 + .25 * (-kl).exp()
    laws = (
        logits.log_softmax(-1),
        conditional,
        logp(logits / .85),
        logp(logits / 1.15),
        logp(logits - .15 * background),
        logp(logits / temperature),
    )
    return torch.stack([-law.gather(-1, targets[..., None]).squeeze(-1) for law in laws], -1)


def graph_log_mass(path_log_probabilities, dim):
    """Log probability of a graph over distinct complete spellings.

    An unavailable path may be padded with negative infinity. Training uses
    the negative of this value with one term per measured graph.
    """
    return path_log_probabilities.logsumexp(dim=dim)


def spellings(pack, molecules, limit, max_len):
    import numpy as np

    for q, mol in enumerate(molecules):
        start, end = pack.m_sp[mol : mol + 2]
        seen = set()
        paths = []
        for j in range(start, end):
            left, right = pack.sp_off[j : j + 2]
            ids = np.asarray(pack.sp_tok[left:right])
            identity = ids.tobytes()
            if len(ids) > max_len or identity in seen:
                continue
            seen.add(identity)
            paths.append((q, j, j == start, ids))
            if len(paths) == limit:
                break
        yield paths


def plan(data, max_len, limit):
    import polars as pl
    from casmi.aligned.holdout import queries
    from casmi.aligned.pack import WriterPack

    holdout = data / "aligned/holdouts/novel_z.parquet"
    pack = WriterPack(data / "aligned/wpack2")
    z = pl.scan_parquet(
        data / "tmp/toys_20261119/astra/challenge_writer_pair/queries.parquet"
    ).select("qid", "formula", "found").collect()
    q = z.join(queries(pack, holdout).select("qid", "pool", "mol", "spectra"),
               on="qid", validate="1:1")
    if len(q) != len(z) or len(z) != 688 or q["pool"].value_counts().height != 2:
        raise ValueError("Clean-z panel does not reconcile to the frozen holdout")
    molecules = q["mol"].to_numpy()
    if not pack.molecules["canonical"].to_numpy()[molecules].all():
        raise ValueError("The frozen panel needs one canonical spelling per query")
    paths = list(spellings(pack, molecules, limit, max_len))
    if not all(bag and bag[0][2] for bag in paths):
        raise ValueError("Missing canonical spellings in the frozen panel")
    return pack, q, paths, holdout


def footprint(q, paths):
    n = sum(map(len, paths))
    return {
        "queries": len(q),
        "paths": n,
        "target_tokens": sum(len(ids) - 1 for bag in paths for _, _, _, ids in bag),
        "canonical_tokens": sum(len(ids) - 1 for bag in paths for _, _, first, ids in bag if first),
        "spectra": sum(q["spectra"].list.len()),
        "max_cached_paths": max(map(len, paths)),
    }


def decode(model, inputs, remaining, owners, projected, mask):
    import torch
    from casmi.denovo.model import count_features

    positions = torch.arange(inputs.shape[1], device=inputs.device)
    x = model.token(inputs) + model.position(positions) + model.remaining(count_features(remaining))
    mask = mask[owners]
    for block, (key, value) in zip(model.decoder, projected, strict=True):
        x = block(x, (key[owners], value[owners]), mask)
    return model.output(model.decoder_norm(x))


def read(pack, q, paths, model, device, emit):
    import numpy as np
    import torch
    from casmi.aligned.wdata import evidence_rows
    from casmi.device import amp_dtype

    model_vocab = pack.vocab
    dtype = amp_dtype(device)
    start = perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for lo in range(0, len(q), 64):
            block = q.slice(lo, 64)
            obs = evidence_rows(pack, model.config, block["spectra"].to_list())
            formula = torch.from_numpy(pack.m_formula[block["mol"].to_numpy()]).to(device)
            memory, mask = model.encode(formula, **{k: torch.as_tensor(a, device=device) for k, a in obs.items()})
            prior, prior_mask = model.encode_formula(formula)
            cross = [layer.project_cached_memory(memory) for layer in model.decoder]
            null_cross = [layer.project_cached_memory(prior) for layer in model.decoder]
            heavy = model.heavy(formula)
            by_length = defaultdict(list)
            for bag in paths[lo : lo + len(block)]:
                for owner, row, first, ids in bag:
                    by_length[len(ids)].append((owner, row, first, ids))
            results = []
            for group in by_length.values():
                for head in range(0, len(group), 128):
                    batch = group[head : head + 128]
                    owners, rows, canonical, ids = zip(*batch, strict=True)
                    owners_in_block = torch.tensor(np.asarray(owners) - lo, device=device)
                    tokens = torch.from_numpy(np.stack(ids)).to(device=device, dtype=torch.long)
                    inputs, targets = tokens[:, :-1], tokens[:, 1:]
                    remaining = heavy[owners_in_block, None] - model.token_atoms[inputs].cumsum(1)
                    allowed = allowed_tokens(remaining, model.token_atoms, model_vocab)
                    scores = decode(model, inputs, remaining, owners_in_block, cross, mask)
                    null = decode(model, inputs, remaining, owners_in_block, null_cross, prior_mask)
                    nll = token_nll(scores, null, allowed, targets)
                    totals = nll.sum(1)
                    canon_top3 = nll[..., :2].topk(min(3, targets.shape[1]), dim=1).values.sum(1)
                    results.append((owners, rows, canonical, totals, canon_top3))
            stat = torch.cat([torch.cat([nll, top3], -1) for *_, nll, top3 in results]).cpu().numpy()
            keys = [(q["qid"][own], row, first) for owners, rows, canon, *_ in results
                    for own, row, first in zip(owners, rows, canon, strict=True)]
            emit(keys, stat)
    return perf_counter() - start


def miss_log_probability(probability):
    import numpy as np

    if probability.max() > 1 + 1e-5:
        raise ValueError("Distinct cached spellings exceed probability one")
    with np.errstate(divide="ignore"):
        return np.log1p(-np.clip(probability, 0, 1))


def draws_to_half(log_miss):
    import numpy as np

    with np.errstate(divide="ignore"):
        return np.maximum(1, np.ceil(np.log(.5) / log_miss))


def summary(t):
    import numpy as np
    import polars as pl
    import torch

    results = {}
    groups = {"all": t, **{p[0]: g for p, g in t.partition_by("pool", as_dict=True).items()}}
    for name, group in groups.items():
        canon = group.filter("canonical")
        if canon.height != group["qid"].n_unique():
            raise ValueError("A clean-z target lacks its canonical spelling")
        arms = {}
        ordered = group.sort("qid")
        by_key = ordered.group_by("qid", maintain_order=True).agg(pl.len(), pl.col("found").first())
        counts = by_key["len"].to_numpy().astype(np.int64)
        rows = np.repeat(np.arange(len(counts)), counts)
        slots = np.arange(len(ordered)) - np.repeat(counts.cumsum() - counts, counts)
        logp = np.full((len(counts), counts.max(), len(ARMS) - 1), -np.inf)
        logp[rows, slots] = -ordered.select(*ARMS[1:]).to_numpy()
        graph_mass = graph_log_mass(torch.from_numpy(logp), 1).exp().numpy()
        old_miss = ~by_key["found"].to_numpy()
        for arm, p in zip(ARMS[1:], graph_mass.T, strict=True):
            log_miss = miss_log_probability(p)
            hit = -np.expm1(512 * log_miss)
            draws50 = draws_to_half(log_miss)
            median_draws50 = float(np.median(draws50[old_miss]))
            arms[arm] = {"known_path_p512": float(hit.mean()),
                         "known_path_p512_on_old_misses": float(hit[old_miss].mean()),
                         "median_draws50_on_old_misses": median_draws50 if np.isfinite(median_draws50) else None,
                         "median_nll": canon[arm].median()}
        base = np.exp(-canon["sample"].to_numpy().astype(np.float64))
        with np.errstate(divide="ignore"):
            canon_hit = -np.expm1(512 * np.log1p(-base))
        results[name] = {"n": canon.height, "archived_reach": canon["found"].mean(),
                         "canonical_p512": float(canon_hit.mean()),
                         "unmasked_nll": canon["unmasked"].median(),
                         "top3_unmasked": canon["top3_unmasked"].median(),
                         "top3_sample": canon["top3_sample"].median(), "arms": arms}
    return results


def main():
    import numpy as np
    import polars as pl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--max-len", default=162, type=int)
    parser.add_argument("--spellings", default=9, type=int)
    args = parser.parse_args()

    with Scope(0.1, whole=True) as scope:
        pack, q, paths, holdout = plan(args.data, args.max_len, args.spellings)
        report = footprint(q, paths)
        if not args.plan:
            import torch
            from casmi.aligned.holdout import digest
            from casmi.aligned import score

            source = Path(score.__file__).resolve().parent
            rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
            if rev != ALIGNED_REVISION:
                raise ValueError(f"Aligned source revision {rev} differs from the frozen experiment")
            with (args.run / "best.pt").open("rb") as ckpt:
                report["checkpoint_sha256"] = hashlib.file_digest(ckpt, "sha256").hexdigest()
            report.update(aligned_source=rev, spellings_per_key=args.spellings, max_len=args.max_len)
            torch.set_float32_matmul_precision("high")
            device = torch.device("cuda")
            model, state = score.load(args.run, device)
            if len(state["vocab"]) != len(pack.vocab.tokens) or tuple(state["vocab"]) != pack.vocab.tokens:
                raise ValueError("Checkpoint and pack have different token distributions")
            if state["holdout"] != digest(holdout) or state["step"] != 15000 or model.config.max_len != args.max_len:
                raise ValueError("Checkpoint outside the preregistered binding")
            report["holdout_sha256"] = state["holdout"]
            del state
            keys, values = [], []

            def emit(records, stat):
                keys.extend(records)
                values.append(stat)

            report["read_wall_s"] = read(pack, q, paths, model, device, emit)
            arr = np.concatenate(values)
            t = pl.DataFrame(keys, schema={"qid": pl.Int64, "spelling_row": pl.Int64, "canonical": pl.Boolean}, orient="row")
            t = t.with_columns(
                *(pl.Series(name, col) for name, col in zip(
                    (*ARMS, "top3_unmasked", "top3_sample"), arr.T, strict=True
                ))
            ).join(q.select("qid", "pool", "found", "formula"), on="qid", validate="m:1").sort("qid")
            if not np.isfinite(arr).all():
                raise ValueError("A cached truth spelling violates the sampling law")
            report["cells"] = summary(t)
            report["device_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            t.write_parquet(args.out / "spelling_scores.parquet")
    report.update(scope=scope.report(), process=process())
    name = "decoder_plan.json" if args.plan else "decoder_law.json"
    (args.out / name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
