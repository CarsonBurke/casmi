"""Train the aligned writer on a signed offline verifier cohort."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from casmi import receipt, usage
from casmi.aligned import writer
from casmi.aligned.preference import (
    BatchPlan,
    CanonicalReader,
    PreferencePack,
    QueryEncoder,
    dpo_loss,
    rwr_loss,
    sequence_score,
    shuffled_reward,
)
from casmi.cache import locked
from casmi.cuda_graph import compile_static, use_blocking_sync, use_expandable_segments

DECODER_PREFIXES = ("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "ctx_attn.")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True, help="certified fit pack directory")
    parser.add_argument("--release", type=Path, required=True, help="frozen writer release receipt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--objective", required=True, choices=("rwr", "dpo"))
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--until", type=int, help="stop and checkpoint here for this slice")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--batch-queries", type=int, default=16)
    parser.add_argument("--batch-candidates", type=int, default=128)
    parser.add_argument("--reference", type=Path, help="reuse an already bound reference.npz from a matched arm")
    parser.add_argument("--score", choices=("sum", "mean"), default="sum")
    parser.add_argument("--tune", choices=("decoder", "all"), default="decoder")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=1.0, help="RWR reward temperature")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO reference scale")
    parser.add_argument("--min-margin", type=float, default=0.0, help="DPO skips reward differences at or below this value")
    parser.add_argument("--shuffle-reward", action="store_true", help="deterministic within-query reward permutation")
    parser.add_argument("--check", action="store_true", help="CPU-only certification and tensor contract check")
    parser.add_argument("--profile", action="store_true", help="measure CUDA busy time in the first 50-update slice")
    args = parser.parse_args()
    positive = (args.steps, args.batch_queries, args.batch_candidates, args.save_every,
                args.lr, args.temperature, args.beta)
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        parser.error("step counts, batch sizes, learning rate, temperature and beta must be positive")
    if args.until is not None and not 0 < args.until <= args.steps:
        parser.error("--until must be within the registered training steps")
    if args.profile and args.until != 50:
        parser.error("--profile requires the first --until 50 slice")
    if not np.isfinite(args.min_margin) or args.min_margin < 0:
        parser.error("--min-margin must be finite and nonnegative")
    return args


def atomic_output(path: Path, write) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as target:
        temporary = Path(target.name)
        try:
            write(target)
            target.flush()
            os.fsync(target.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def runtime_config(saved: dict) -> writer.WriterConfig:
    if saved.get("context") and not hasattr(writer.Writer, "encode_context"):
        raise ValueError("the certified checkpoint requires the native analog-context Writer runtime")
    return writer.config_of(saved)


@torch.no_grad()
def cache_queries(encoder: QueryEncoder, pack: PreferencePack, formula: torch.Tensor,
                  query_block: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    stored = None
    for start in range(0, len(formula), query_block):
        stop = min(start + query_block, len(formula))
        inp = {k: torch.from_numpy(v[start:stop]).to(device) for k, v in pack.evidence.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            part = encoder(formula[start:stop], inp)
        if stored is None:
            stored = tuple(block.new_empty((len(formula), *block.shape[1:])) for block in part)
        for dest, block in zip(stored, part, strict=True):
            dest[start:stop].copy_(block)
    return stored


class Resident:
    def __init__(self, pack: PreferencePack, plan: BatchPlan, model: writer.Writer,
                 *, device: torch.device, cached: bool, query_block: int):
        self.formula = torch.from_numpy(pack.formula).to(device)
        self.tokens = torch.from_numpy(pack.tokens).to(device)
        self.reward = torch.from_numpy(pack.reward).to(device)
        self.query = torch.from_numpy(plan.queries).to(device)
        self.rows = torch.from_numpy(plan.rows).to(device)
        self.owners = torch.from_numpy(plan.owners).to(device)
        self.valid = torch.from_numpy(plan.valid).to(device)
        self.cached = cached
        if cached:
            self.evidence = cache_queries(QueryEncoder(model), pack, self.formula, query_block, device)
        else:
            self.evidence = {k: torch.from_numpy(v).to(device) for k, v in pack.evidence.items()}

    def batch(self, index: int):
        q, rows = self.query[index], self.rows[index]
        if self.cached:
            evidence = tuple(x[q] for x in self.evidence)
        else:
            evidence = {name: x[q] for name, x in self.evidence.items()}
        return self.tokens[rows], self.owners[index], self.formula[q], evidence


def reference_scores(path: Path, bind: dict, n: int, pad: int, tokens: np.ndarray, *,
                     compute, external: bool) -> tuple[np.ndarray, dict]:
    info = path.with_suffix(".json")
    if not info.exists():
        if external:
            raise ValueError(f"no certified reference sidecar at {info}")
        values = compute()
        atomic_output(path, lambda f: np.savez(f, logp=values[:, 0], targets=values[:, 1]))
        receipt.write(info, {"binding": bind, "file": receipt.file_digest(path)})
    manifest = json.loads(info.read_text())
    if manifest["binding"] != bind or manifest["file"] != receipt.file_digest(path):
        raise ValueError("frozen reference scores bind different inputs, runtime, or a different decoder read")
    with np.load(path, allow_pickle=False) as frozen:
        logp, targets = frozen["logp"], frozen["targets"]
    if logp.shape != (n,) or targets.shape != (n,) or not np.isfinite(logp).all() or (logp > 0).any():
        raise ValueError("frozen reference scores must be finite canonical log probabilities")
    if not np.array_equal(targets, (tokens[:, 1:] != pad).sum(1)):
        raise ValueError("frozen reference used a different canonical token denominator")
    return np.column_stack((logp, targets)), manifest


@torch.no_grad()
def read_reference(scorer, resident: Resident, plan: BatchPlan, rows: int) -> np.ndarray:
    device = resident.tokens.device
    scores = torch.empty((rows, 2), device=device)
    for b, real in enumerate(plan.valid.sum(axis=1).tolist()):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            values = scorer(*resident.batch(b))
        scores[resident.rows[b, :real]] = values[:real]
    return scores.cpu().numpy()


def checkpoint(path: Path, state: dict) -> None:
    atomic_output(path, lambda f: torch.save(state, f))


def run(args: argparse.Namespace, scope: usage.Scope) -> dict:
    from casmi.aligned.feedback_contract import verify_preference_pack

    proof = verify_preference_pack(args.pack, args.release)
    base_path = proof["checkpoint"]
    base = torch.load(base_path, map_location="cpu", weights_only=False, mmap=True)
    config, vocab = runtime_config(base["config"]), writer.Vocab(tuple(base["vocab"]))
    pack = PreferencePack.read(proof["pack"], config, vocab)
    if args.shuffle_reward:
        development_rows = pack.fit_dev[pack.owner]
        permuted = shuffled_reward(pack.reward, pack.owner)
        pack = replace(pack, reward=np.where(development_rows, pack.reward, permuted))
    plan = BatchPlan.pack(pack, args.batch_queries, args.batch_candidates, args.min_margin)
    informative = plan.informative if args.objective == "dpo" else np.full(len(plan.rows), True)
    active = np.flatnonzero(informative & ~plan.development)
    dev_batches = np.flatnonzero(informative & plan.development)
    if not len(active):
        raise ValueError("No training query has a usable reward and the declared fit role")
    counts = {"queries": len(pack.formula), "candidates": len(pack.tokens), "batches": len(plan.rows),
              "active": len(active), "dev_queries": int(pack.fit_dev.sum()),
              "dev_batches": len(dev_batches), "minibatch_candidate_fill": float(plan.valid[active].mean())}
    if args.check:
        return counts

    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("training requires the project GPU queue and gpuscope")
    use_expandable_segments()
    use_blocking_sync()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("a CUDA device supporting BF16 is required")
    torch.set_float32_matmul_precision("high")
    # Stable group order and eval-mode deterministic teacher scoring make a
    # resume consume the same terms and optimizer steps as an uninterrupted fit.
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    last = args.out / "last.pt"
    local_reference = args.out / "reference.npz"
    reader_binding = receipt.receipt(
        {"writer_release": args.release, "fit_pack": args.pack / "pack.json", "initializer": base_path},
        {"batch_queries": args.batch_queries, "batch_candidates": args.batch_candidates,
         "score": args.score, "tune": args.tune, "device": torch.cuda.get_device_name(device),
         "precision": "bf16 teacher, fp32 NLL", "canonical": "BOS-input, EOS-target, suffix PAD ignored"},
    )
    with locked(args.out / ".fit.lock"):
        model = writer.Writer(config, vocab).to(device).eval()
        model.load_state_dict(base["model"], strict=True)
        if args.tune == "decoder":
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name.startswith(DECODER_PREFIXES))
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True)
        resident = Resident(pack, plan, model, device=device, cached=args.tune == "decoder",
                            query_block=args.batch_queries)
        scorer = compile_static(CanonicalReader(model, encoded=resident.cached))
        path = args.reference or local_reference
        if last.exists() and not path.with_suffix(".json").exists():
            raise ValueError("resume requires the originally frozen writer reference")
        raw_ref, reference_manifest = reference_scores(
            path, reader_binding, len(pack.tokens), vocab.pad, pack.tokens,
            compute=lambda: read_reference(scorer, resident, plan, len(pack.tokens)), external=args.reference is not None,
        )
        ref = torch.from_numpy(raw_ref).to(device)
        reference = sequence_score(ref[:, 0], ref[:, 1], args.score)
        fit_binding = {
            "reader": reader_binding, "reference": reference_manifest["file"], "objective": args.objective,
            "steps": args.steps, "optimizer": {"class": "fused AdamW", "lr": args.lr},
            "temperature": args.temperature, "beta": args.beta, "min_margin": args.min_margin,
            "reward": "within-query permutation, PCG64 seed 0" if args.shuffle_reward else "signed verifier",
        }
        receipt.require(args.out / "fit.json", fit_binding)
        finished = 0
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
            if state["preference"] != fit_binding:
                raise ValueError("resume checkpoint does not bind this preference fit")
            finished = int(state["step"])
            if not 0 <= finished <= args.steps:
                raise ValueError("resume step is outside the registered fit")
            if args.profile:
                profile = state.get("profile")
                if finished != 50 or profile is None or profile["steps"] != 40:
                    raise ValueError("the resumable CUDA profile does not cover the declared first slice")
                return counts | {"step": finished, "objective": args.objective,
                                 "profile": profile, "checkpoint": receipt.file_digest(last)}
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            del state

        stop = args.until if args.until is not None else args.steps
        stop = max(finished, stop)
        base_header = {key: base[key] for key in ("config", "vocab", "holdout") if key in base}
        del base
        profile, profile_result = None, {}
        if args.profile:
            from torch.profiler import ProfilerActivity
            from torch.profiler import profile as cuda_profile

            from scripts.bench.inverse_score_profile import device_times

            profile = cuda_profile(activities=[ProfilerActivity.CUDA])
        train_started = monotonic()
        trace = torch.zeros(2, device=device)
        epoch, order = -1, None
        print(json.dumps({"fit": counts, "resume": finished, "stop": stop}), flush=True)
        for step in range(finished, stop):
            if profile is not None and step == 10:
                torch.cuda.synchronize()
                profile.start()
                profile_started = monotonic()
            next_epoch, pos = divmod(step, len(active))
            if next_epoch != epoch:
                epoch = next_epoch
                order = np.random.default_rng(epoch).permutation(active)
            b = int(order[pos])
            rows = resident.rows[b]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                terms = scorer(*resident.batch(b))
            scores = sequence_score(terms[:, 0], terms[:, 1], args.score)
            owner, valid = resident.owners[b], resident.valid[b]
            reward, ref_scores = resident.reward[rows], reference[rows]
            if args.objective == "rwr":
                loss = rwr_loss(scores, reward, owner, valid, args.batch_queries, args.temperature)
            else:
                loss = dpo_loss(scores, ref_scores, reward, owner, valid, args.batch_queries, args.beta, args.min_margin)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                drift = ((scores - ref_scores).masked_fill(~valid, 0)).sum() / valid.sum()
                trace += torch.stack((loss.detach(), drift))
            index = step + 1
            if profile is not None and index == stop:
                torch.cuda.synchronize()
                wall = monotonic() - profile_started
                profile.stop()
                times = device_times(profile)
                profile_result = {"profile": times | {
                    "steps": stop - 10, "wall_seconds": wall, "busy_share": times["busy_seconds"] / wall,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                }}
            if index % args.save_every == 0 or index == stop:
                elapsed = index - max(finished, ((index - 1) // args.save_every) * args.save_every)
                values = (trace / elapsed).cpu().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError("non-finite training objective or canonical score drift")
                print(json.dumps({"step": index, "loss": float(values[0]), "mean_logp_change": float(values[1])}), flush=True)
                trace.zero_()
                checkpoint(last, base_header | {"model": model.state_dict(), "step": index, "preference": fit_binding,
                                                "optimizer": optimizer.state_dict(), **profile_result})
        development = {}
        if stop == args.steps and len(dev_batches):
            diag = torch.zeros(2, device=device)
            dev_q, dev_rows = 0, 0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for i in dev_batches:
                    at = resident.rows[i]
                    terms = scorer(*resident.batch(i))
                    scores = sequence_score(terms[:, 0], terms[:, 1], args.score)
                    owner, valid = resident.owners[i], resident.valid[i]
                    loss = dpo_loss(scores, reference[at], resident.reward[at], owner, valid, args.batch_queries,
                                    args.beta, 0.0)
                    drift = (scores - reference[at]).masked_fill(~valid, 0).sum()
                    available = plan.valid[i]
                    queries = int(plan.owners[i, available].max()) + 1
                    dev_q += queries
                    dev_rows += int(available.sum())
                    diag += torch.stack((loss * queries, drift))
            a, b = (diag / diag.new_tensor([dev_q, dev_rows])).cpu().tolist()
            development = {"dev_preference_loss": a, "dev_mean_logp_change": b}
        if stop == args.steps:
            checkpoint(args.out / "best.pt", base_header | {"model": model.state_dict(), "step": stop,
                                                             "preference": fit_binding})
        return counts | {
            "step": stop, "objective": args.objective, "trained_parameters": sum(p.numel() for p in params),
            "train_wall_s": monotonic() - train_started, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "usage": scope.report(),
            "checkpoint": receipt.file_digest(last), **development, **profile_result,
        }


def main() -> None:
    args = arguments()
    with usage.Scope() as scope:
        report = run(args, scope)
    if not args.check:
        receipt.write(args.out / "run.json", report | {"usage": scope.report()})
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
