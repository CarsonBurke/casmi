"""Profile or fit unique-key GRPO on the original, admitted analog V5 cohort."""

from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from casmi.aligned.specrefine.admission import (
    ANALOG,
    CHECKPOINT,
    COHORT,
    FIT_STATE,
    PACK,
    admit,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--profile", action="store_true", help="measure 20 representative updates after warmup")
    parser.add_argument("--reward", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.beta is None:
        args.beta = 0.05 if args.reward != "v1" else 0.03
    if args.lr is None:
        args.lr = 2.5e-6 if args.reward != "v1" else 1e-5
    if args.reward != "v1" and args.beta != 0.05:
        parser.error("v2 and v3 fix the reverse-KL weight at 0.05")
    if (args.steps < 1 or args.workers < 1 or args.temperature <= 0 or not 0 < args.top_p <= 1
            or not 0.02 <= args.beta <= 0.05 or args.lr <= 0):
        parser.error("invalid profile or optimizer parameters")
    train(args)


def train(args):
    import numpy as np
    import torch

    from casmi import receipt, usage
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.specrefine.objective import advantages, legal_reverse_kl, policy_loss
    from casmi.aligned.specrefine.rewards import RewardPool
    from casmi.aligned.specrefine.rollout import Rollout, decoder_only, encode, sampled_prefix, score
    from casmi.aligned.wdata import Batches, Bucket
    from casmi.aligned.writer import Writer, config_of
    from casmi.compile_cache import grant
    from casmi.cuda_graph import compiled, use_blocking_sync, use_expandable_segments
    from casmi.denovo.tokens import Vocab

    base = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    c, vocab = config_of(base["config"]), Vocab(tuple(base["vocab"]))
    fit = torch.load(FIT_STATE, map_location="cpu", weights_only=False, mmap=True)
    recipe = fit["recipe"]
    pack = WriterPack(PACK)
    clearance, sources = admit(pack)
    if (
        any(base[key] != fit[key] for key in ("step", "config", "vocab", "holdout", "seed"))
        or base["step"] != 24000 or base["holdout"] != COHORT or pack.guard["cohort_sha256"] != COHORT
        or vocab.tokens != pack.vocab.tokens or not c.formula_head or not c.lossless or not c.context_v2
        or not recipe["heavy_synth_buckets"] or recipe["init"] or recipe["branch"] or recipe["holdout"]
        or Path(recipe["analog_store"]) != ANALOG
    ):
        raise ValueError("checkpoint and pack do not match the guarded V5 recipe")

    use_expandable_segments()
    use_blocking_sync()
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native bf16 CUDA is required")
    del fit
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = Writer(c, vocab).to(device).eval()
    model.load_state_dict(base["model"])
    reference = copy.deepcopy(model).requires_grad_(False)
    params = decoder_only(model)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, fused=True)
    encode_compiled = compiled(encode, variants=8, fullgraph=True)
    score_compiled = compiled(score, variants=8, fullgraph=True)
    prefix_compiled = compiled(sampled_prefix, variants=8, fullgraph=True)
    loss_compiled = compiled(policy_loss, variants=8, fullgraph=True)
    width, prompts, passes, clip = 16, 4, 2, 0.2
    bounded_kl = args.reward != "v1"
    kl_cap = 0.04 if bounded_kl else None
    kl_audit = compiled(legal_reverse_kl, variants=8, fullgraph=True) if bounded_kl else None

    buckets = tuple(Bucket(length, prompts, 0) for length in (56, 88, c.max_len))
    data = Batches(
        PACK, c, buckets, seed=recipe["seed"], analog_store=ANALOG, all_measured_context=True,
        ce_drop_p=recipe["ce_drop_p"], min_bucket2_p=recipe["min_bucket2_p"],
        single_scan_p=recipe["single_scan_p"], aug_rate=recipe["aug_rate"],
    )
    settings = {
        "steps": args.steps, "profile": args.profile, "temperature": args.temperature, "top_p": args.top_p,
        "reward": args.reward, "kl_cap": kl_cap, "beta": args.beta, "lr": args.lr, "width": width, "prompts": prompts, "passes": passes, "clip": clip,
    }
    run = receipt.receipt(sources, settings | {"fit": clearance})
    receipt.require(args.out / "run.json", run)
    rewards = RewardPool(min(args.workers, max(1, grant() - 1)), vocab, reward=args.reward)
    workspaces = {}
    owner = torch.arange(prompts, device=device).repeat_interleave(width)
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)  # noqa: E731

    def update(batch, *, audit=False):
        update_start = time.monotonic()
        b, buf = batch
        with torch.no_grad(), amp():
            v = data.shapes[b].views(buf.to(device))
            host = data.shapes[b].views(buf)
            formula = v["formula"]
            evidence = encode_compiled(model, formula, v)
            heavy = model.heavy(formula)
            if b not in workspaces:
                workspace = workspaces[b] = Rollout(
                    model, vocab, *evidence, width=width, length=buckets[b].length,
                    temperature=args.temperature, top_p=args.top_p,
                )
                workspace.rng.manual_seed(recipe["seed"] + b)
            else:
                workspace = workspaces[b]
                mem, mk, ctx, cm = evidence
                workspace.update_memory(mem, mk, ctx_mem=ctx, ctx_mask=cm)
            ids, done = workspace.draw(heavy)
            rollout_end = time.monotonic()
            if not audit:
                reward = rewards.submit(
                    ids.to(torch.uint8).cpu().numpy().reshape(prompts, width, -1),
                    done.cpu().numpy().reshape(prompts, width),
                    host["tokens"].numpy(), host["formula"].numpy(),
                )
            inputs, targets, remaining, active, allowed, nucleus = prefix_compiled(
                model, vocab, ids, heavy, owner, workspace.nucleus,
            )
            logits = score_compiled(reference, inputs, remaining, *evidence).float()
            ref = logits.masked_fill(~allowed, -torch.inf).log_softmax(-1).masked_fill(~allowed, 0.0)

            if audit:
                logits = score_compiled(model, inputs, remaining, *evidence)
                return kl_audit(logits, ref, allowed, active)

        values, stats = reward.result()
        reward_end = time.monotonic()
        adv = advantages(torch.as_tensor(values, device=device)).flatten()
        for inner in range(passes):
            opt.zero_grad(set_to_none=True)
            with amp():
                logits = score_compiled(model, inputs, remaining, *evidence)
            if inner == 0:
                with torch.no_grad():
                    logp = (logits.float() / args.temperature).masked_fill(~nucleus, -torch.inf).log_softmax(-1)
                    chosen = logp.gather(-1, targets[..., None]).squeeze(-1)
                    shift = (chosen - workspace.behavior_logp).masked_fill(~active, 0.0)
                    first_pass_drift = shift.abs().sum() / active.sum().clamp_min(1)
                    first_pass_clipped = ((shift.exp() - 1).abs() > clip).sum() / active.sum().clamp_min(1)
            loss, surrogate, kl = loss_compiled(
                logits, ref, allowed, nucleus, targets, active, workspace.behavior_logp, adv,
                temperature=args.temperature, beta=args.beta, clip=clip,
            )
            loss.backward()
            opt.step()
        phases = rollout_end - update_start, reward_end - rollout_end
        return torch.stack((surrogate, kl, first_pass_drift, first_pass_clipped)), stats, phases

    try:
        with ThreadPoolExecutor(1) as prefetch, usage.Scope() as scope:
            cursor = 0
            item = prefetch.submit(data.batch, cursor)

            def next_batch():
                nonlocal item, cursor
                batch = item.result()
                cursor += 1
                item = prefetch.submit(data.batch, cursor)
                return batch

            if args.profile:
                while len(workspaces) < len(buckets):
                    batch = next_batch()
                    if batch[0] not in workspaces:
                        update(batch)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            stats, updates, timings = [], [], []
            start = time.monotonic()
            steps = 20 if args.profile else args.steps
            kl_windows = []
            final_kl = None
            for step in range(1, steps + 1):
                metrics, chemistry, phases = update(next_batch())
                stats.append(chemistry)
                timings.append(phases)
                updates.append(metrics)
                if step % 20 == 0 or step == steps:
                    surrogate, kl, drift, clipped = torch.stack(updates).mean(0).tolist()
                    decode_ms, reward_ref_ms = (1000 * np.asarray(timings).mean(0)).tolist()
                    valid_formula, unique, exact = np.concatenate(stats).mean(0).tolist()
                    print(json.dumps({
                        "step": step, "ms_per_step": (time.monotonic() - start) * 1000 / step,
                        "formula_valid_rate": valid_formula, "unique_keys_per_16": unique, "pass_at_16": exact,
                        "surrogate": surrogate, "reverse_kl": kl, "scope": scope.report(),
                        "first_pass_mean_abs_logp_diff": drift, "first_pass_clipped_fraction": clipped,
                        "rollout_ms": decode_ms, "reward_and_ref_ms": reward_ref_ms,
                        "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
                    }), flush=True)
                    if bounded_kl and step % 20 == 0:
                        kl_windows.append(kl)
                        if len(kl_windows) >= 5:
                            rolling = sum(kl_windows[-5:]) / 5
                            if not np.isfinite(rolling) or rolling > kl_cap:
                                raise RuntimeError(f"{args.reward} 100-update sampled reverse KL {rolling:.5f} exceeded {kl_cap}")
                    stats.clear()
                    updates.clear()
                    timings.clear()
            if bounded_kl:
                model.requires_grad_(False)
                final_kl = torch.stack([update(next_batch(), audit=True) for _ in range(20)]).mean().item()
                print(json.dumps({"post_update_reverse_kl": final_kl, "audit_batches": 20, "kl_cap": kl_cap}), flush=True)
                if not np.isfinite(final_kl) or final_kl > kl_cap:
                    raise RuntimeError(f"{args.reward} post-update sampled reverse KL {final_kl:.5f} exceeded {kl_cap}")
        if not args.profile:
            saved = args.out / "best.pt"
            staging = saved.with_suffix(".tmp")
            torch.save({
                **base, "model": model.state_dict(), "spec_refine_step": step, "spec_refine_settings": settings,
                "spec_refine_clearance": clearance, "spec_refine_post_update_kl": final_kl,
            }, staging)
            staging.replace(saved)
            rewards.flush()
    finally:
        rewards.close()


if __name__ == "__main__":
    main()
