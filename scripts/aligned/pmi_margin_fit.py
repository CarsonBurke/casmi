"""Fit or profile the guarded truth-supervised frozen-null writer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned import writer
from casmi.aligned.holdout import Holdout
from casmi.aligned.pack import key_ids
from casmi.aligned.pmi_margin import losses, swapped_excess
from casmi.aligned.preference import CONTEXT_FIELDS, CanonicalReader, QueryEncoder
from casmi.cache import locked
from casmi.cuda_graph import capture, compile_static, eager, use_blocking_sync, use_expandable_segments
from casmi.forward.refit import signed
from scripts.aligned.pmi_margin_batches import CANDIDATES, NP_SWITCH_WIDTH, QUERIES
from scripts.aligned.pmi_margin_pack import PACK, V4, WITNESS, WRITER
from scripts.editsearch.c3_preference import DECODER_PREFIXES, checkpoint

WARM = 10
PROFILE = 18
SCALE = .20
OBJECTIVES = {
    "v1": {"pmi_listwise": 1., "acquisition": .5, "truth_ce": 1.},
    "v2": {"pmi_listwise": 1., "acquisition": 1., "truth_ce": 6., "swapped_excess": .5},
}


def checked_pack(bundle: Path, manifest: Path, parent: Path, objective: str = "v1") -> tuple[dict, dict]:
    """Require the exact signed CPU bundle and its bound writer initialization."""
    seal = json.loads(manifest.read_text())
    if not seal["config"].get("bundle"):
        raise ValueError("an admission census cannot be used as a fit bundle")
    signed(bundle, seal["inputs"]["bundle"])
    signed(parent, seal["inputs"]["bundle_sources"][0])
    base = torch.load(parent, map_location="cpu", mmap=True, weights_only=False)
    cfg = writer.config_of(base["config"])
    fields = (*writer.evidence_fields(cfg), *CONTEXT_FIELDS)
    with np.load(bundle, allow_pickle=False) as stream:
        pack = {k: stream[k] for k in ("tokens", "formula", "keys", "dev", *fields)}
        if objective == "v2" and seal["config"]["bundle"].get("cohort") != "np-switch":
            raise ValueError("v2 requires the audited NP-matched switch cohort")
    tokens, formula, keys, dev = (pack[name] for name in ("tokens", "formula", "keys", "dev"))
    width = NP_SWITCH_WIDTH if objective == "v2" else CANDIDATES
    if (tokens.ndim != 4 or tokens.shape[1:3] != (QUERIES, width) or tokens.shape[-1] != cfg.max_len
            or formula.shape != (*tokens.shape[:2], writer.N_ELEMENTS) or keys.shape != tokens.shape[:3]
            or dev.shape != tokens.shape[:1] or dev.dtype != np.bool_ or not dev.any() or not (~dev).any()
            or any(pack[k].shape[:2] != tokens.shape[:2] for k in fields)):
        raise ValueError("the wire tensors disagree with the registered fit layout")
    if objective == "v2":
        ordered = np.sort(keys, axis=-1)
        if ((keys == b"").any() or (pack["c_tok"] != cfg.pad).any()
                or (ordered[..., 1:] == ordered[..., :-1]).any()):
            raise ValueError("the NP cohort must be blind with distinct filled rival roles")
        if np.intersect1d(keys[~dev], keys[dev]).size:
            raise ValueError("a development drawing entered the fit under another formula")
    if not (keys[:, ::2, 0] == keys[:, 1::2, 1]).all() or not (keys[:, 1::2, 0] == keys[:, ::2, 1]).all():
        raise ValueError("a mutual same-drawing contrast is missing")
    if not (tokens[:, ::2, 0] == tokens[:, 1::2, 1]).all() or not (tokens[:, 1::2, 0] == tokens[:, ::2, 1]).all():
        raise ValueError("paired contrast must address byte-identical drawings")
    if not (formula[:, ::2] == formula[:, 1::2]).all():
        raise ValueError("paired acquisitions have unequal formulas")
    # Whole formula families are excluded from development's new fit exposure.
    fit_formulas = {tuple(row) for row in formula[~dev].reshape(-1, writer.N_ELEMENTS)}
    dev_formulas = {tuple(row) for row in formula[dev].reshape(-1, writer.N_ELEMENTS)}
    if fit_formulas & dev_formulas:
        raise ValueError("a development formula entered the fit")
    return base, pack



def embargo_keys() -> np.ndarray:
    """Combine the parent writer and outer canonical-key embargoes."""
    guard = json.loads((PACK / "fit_guard.json").read_text())["inputs"]
    witness = json.loads(WITNESS.read_text())
    outer_path = signed(V4 / "corpus/blocked-keys.parquet", witness["inputs"]["blocked_keys"])

    def parent_input(role: str) -> Path:
        stamp = guard[role]
        return signed(Path(stamp["path"]), {"bytes": stamp["bytes"], "sha256": stamp["sha256"]})

    parent = Holdout.read(parent_input("holdout"))
    extra = pl.read_parquet(parent_input("guard_keys"), columns=["mkey"])["mkey"].drop_nulls().unique()
    return np.unique(np.r_[key_ids(pl.read_parquet(outer_path)["metric_key"]), key_ids(extra), parent.synth])


def audit_keys(bundle: Path, keys: np.ndarray) -> dict:
    """Independently count realized fit owners and normalized embargo overlaps."""
    selected = key_ids(pl.Series(np.unique(keys[keys != b""]).astype(str)))
    overlap = int(np.isin(selected, embargo_keys()).sum())
    if overlap:
        raise ValueError(f"{overlap} realized fit identities appear under a parent or outer writer guard")
    owner_e180 = pl.read_parquet(PACK / "molecules.parquet", columns=["e180"])["e180"].to_numpy()
    with np.load(bundle, allow_pickle=False) as source:
        non_e180 = ~owner_e180[source["mols"]]
        counts = {
            "overlap": overlap,
            "distinct_candidate_metric_keys": len(selected),
            "train_non_e180_share": float(non_e180[~source["dev"]].mean()),
            "development_non_e180_share": float(non_e180[source["dev"]].mean()),
        }
    return counts


def exact_null_rows(tokens: np.ndarray, formula: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate formula-only reads on the exact EOS-inclusive token and formula bytes."""
    _, q, c, length = tokens.shape
    rows = tokens.reshape(-1, length)
    counts = np.broadcast_to(formula[:, :, None, :], (*tokens.shape[:3], formula.shape[-1])).reshape(len(rows), -1)
    combined = np.concatenate([rows, counts.view(np.uint8).reshape(len(rows), -1)], axis=1)
    encoded = combined.view(np.dtype(f"V{combined.shape[1]}")).ravel()
    _, unique, inverse = np.unique(encoded, return_index=True, return_inverse=True)
    return unique, inverse


@torch.no_grad()
def null_pass(model: writer.Writer, tokens: torch.Tensor, formula: torch.Tensor,
              unique: np.ndarray, inverse: np.ndarray) -> torch.Tensor:
    width = tokens.shape[2]
    span = tokens.shape[1] * width
    device = tokens.device
    rows = torch.as_tensor(unique, device=device)
    vectors = formula.flatten(0, 1)
    spellings = tokens.flatten(0, 2)
    result = torch.empty(len(rows), device=device)
    arange = torch.arange(span, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for start in range(0, len(rows), span):
            take = rows[start:start + span]
            f = vectors[take // width]
            memory, mask = model.encode_formula(f)
            nll = model.read(spellings[take].long(), arange[:len(take)], f, memory, mask)[:, 0]
            result[start:start + len(take)] = -nll
    return result[torch.as_tensor(inverse, device=device)].reshape(tokens.shape[:3])


def context_order(tokens: np.ndarray, pad: int) -> np.ndarray:
    """Move masked analog tokens out of the decoder's dense K/V axis."""
    present = tokens != pad
    native_mask = np.concatenate([present.any(-1, keepdims=True), present], axis=-1)
    flat = native_mask.reshape(*tokens.shape[:2], -1)
    width = max(1, int(flat.sum(-1).max()))
    return np.argsort(~flat, axis=-1, kind="stable")[..., :width].copy()


@torch.no_grad()
def encode_once(model: writer.Writer, formula: torch.Tensor,
                pack: dict[str, np.ndarray]) -> list[tuple[torch.Tensor, ...]]:
    encode = QueryEncoder(model)
    fields = (*writer.evidence_fields(model.config), *CONTEXT_FIELDS)
    device = formula.device
    take = torch.from_numpy(context_order(pack["c_tok"], model.config.pad)).to(device)
    q = torch.arange(formula.shape[1], device=device)[:, None]
    all_memory = []
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for i, f in enumerate(formula):
            evidence = {k: torch.from_numpy(pack[k][i]).to(device) for k in fields}
            spectrum, peaks, context, mask = encode(f, evidence)
            positions = take[i]
            all_memory.append((spectrum, peaks, context[q, positions], mask[q, positions]))
    return all_memory


def run(args: argparse.Namespace, out: Path, scope: usage.Scope) -> dict:
    from torch.profiler import ProfilerActivity, profile
    from scripts.bench.inverse_score_profile import device_times

    started = monotonic()
    base, pack = checked_pack(args.bundle, args.manifest, args.parent, args.objective)
    cfg, vocab = writer.config_of(base["config"]), writer.Vocab(tuple(base["vocab"]))
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("writer fit requires the project GPU queue")
    device = torch.device("cuda")
    use_expandable_segments()
    use_blocking_sync()
    torch.set_float32_matmul_precision("high")
    model = writer.Writer(cfg, vocab).to(device).eval()
    model.load_state_dict(base["model"], strict=True)
    model.requires_grad_(False)
    unique, inverse = exact_null_rows(pack["tokens"], pack["formula"])
    tokens = torch.from_numpy(pack["tokens"]).to(device)
    formula = torch.from_numpy(pack["formula"]).to(device)
    null = null_pass(model, tokens, formula, unique, inverse)
    evidence = encode_once(model, formula, pack)
    valid = torch.ones(tokens.shape[:3], dtype=torch.bool, device=device)
    train = np.flatnonzero(~pack["dev"])
    dev = np.flatnonzero(pack["dev"])
    del pack
    print(json.dumps({"encode_and_null_s": monotonic() - started, "unique_null_rows": len(unique)}), flush=True)

    b, q, c, length = tokens.shape
    owner = torch.arange(q, device=device).repeat_interleave(c)
    partner = torch.arange(q, device=device) ^ 1
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(DECODER_PREFIXES))
    params = [p for p in model.parameters() if p.requires_grad]
    graph_step = args.objective == "v2"
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True, capturable=graph_step)
    reader = CanonicalReader(model, encoded=True)
    compiled = compile_static(reader)
    weights_by_objective = OBJECTIVES[args.objective]
    loss_names = tuple(weights_by_objective)
    loss_weights = torch.tensor(tuple(weights_by_objective.values()), device=device)
    binding = receipt.receipt({"manifest": args.manifest}, {
        "updates": args.updates, "learning_rate": args.lr, "pmi_scale": SCALE, "objective": args.objective,
        "loss_weights": weights_by_objective, "tune": DECODER_PREFIXES, "precision": "bf16 reader, fp32 objective",
        "graph_step": graph_step,
    })
    receipt.require(out / "fit.json", binding)
    last = out / "last.pt"
    start = 0

    def batch_inputs(i: int) -> tuple:
        return tokens[i], formula[i], null[i], valid[i], evidence[i]

    def score_rows(scorer, inputs: tuple) -> torch.Tensor:
        x, f, _, _, memory = inputs
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return scorer(x.reshape(q * c, length), owner, f, memory).reshape(q, c, 2)

    def terms(score: torch.Tensor, inputs: tuple) -> torch.Tensor:
        _, _, prior, use, _ = inputs
        logp = score[..., 0]
        parts = losses(logp, prior, score[..., 1], use, partner, SCALE)
        if args.objective == "v2":
            parts += (swapped_excess(logp, prior, use, partner, SCALE),)
        return torch.stack(parts)

    @torch.no_grad()
    def development() -> dict:
        def keys(i: int) -> torch.Tensor:
            inputs = batch_inputs(i)
            score = score_rows(reader, inputs)
            logp = score[..., 0]
            pmi = logp - null[i]
            ranks = [(1 + ((v[:, 1:] > v[:, :1]) & valid[i, :, 1:]).sum(1)).float().reciprocal().mean() for v in (logp, pmi)]
            right, wrong = logp[:, 0], logp[partner, 1]
            measures = torch.stack([*ranks, (right - wrong).mean(), right.mean(), wrong.mean(), null[i, :, 0].mean()])
            return torch.cat((terms(score, inputs), measures))

        names = (*loss_names, "canon_mrr", "frozen_pmi_mrr", "right_minus_wrong_nats", "right_logp",
                 "wrong_logp", "formula_null_logp")
        return dict(zip(names, torch.stack([keys(int(i)) for i in dev]).mean(0).tolist(), strict=True))

    profile_path = out / "profile.json"
    if args.profile:
        if last.exists():
            raise ValueError("the first profiling slice already has a checkpoint")
        stop = WARM + PROFILE
        parent_dev = development()
        trace = profile(activities=[ProfilerActivity.CUDA])
        peak = {}
    else:
        report = json.loads(profile_path.read_text())
        if report["busy_share"] < .75 or report["peak_reserved_gib"] >= 14:
            raise ValueError("the warm fit profile missed its resource gate")
        if receipt.file_digest(last) != report["trained_prefix"]:
            raise ValueError("the stored first slice differs from the profiled prefix")
        state = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
        if state["fit_binding"] != binding or state["step"] != WARM + PROFILE:
            raise ValueError("checkpoint does not bind this treatment and step layout")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start, stop = state["step"], args.updates
        trace = None
        parent_dev = report["parent_development"]
        peak = {}
    order = None
    trace_sum = torch.zeros(len(loss_names), device=device)
    def update(inputs: tuple) -> None:
        values = terms(score_rows(compiled, inputs), inputs)
        torch.dot(values, loss_weights).backward()
        optimizer.step()
        trace_sum.add_(values.detach())

    if graph_step:
        first = batch_inputs(int(train[0]))
        active = (*[torch.empty_like(t) for t in first[:-1]], tuple(torch.empty_like(t) for t in first[-1]))
        input_buffers = (*active[:-1], *active[-1])
        side = torch.cuda.Stream()
        graph = None

    for step in range(start, stop):
        epoch, offset = divmod(step, len(train))
        if order is None or offset == 0:
            order = np.random.default_rng(epoch).permutation(train)
        if trace is not None and step == WARM:
            torch.cuda.synchronize()
            trace.start()
            warm = monotonic()
        inputs = batch_inputs(int(order[offset]))
        if graph_step:
            for buffer, value in zip(input_buffers, (*inputs[:-1], *inputs[-1]), strict=True):
                buffer.copy_(value, non_blocking=True)
            if graph is None:
                # Capture backward with empty grad slots so each replay
                # writes fresh gradients into the graph's private buffers.
                optimizer.zero_grad(set_to_none=True)
                if step < start + 2:
                    eager(lambda: update(active), side)
                    continue
                graph = capture(lambda: update(active))
            graph.replay()
        else:
            optimizer.zero_grad(set_to_none=True)
            update(inputs)
    if trace is not None:
        torch.cuda.synchronize()
        warm_seconds = monotonic() - warm
        trace.stop()
        peak = device_times(trace) | {
            "profile_updates": PROFILE, "warm_seconds": warm_seconds,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        peak["busy_share"] = peak["busy_seconds"] / warm_seconds
    mean = (trace_sum / (stop - start)).tolist()
    if not np.isfinite(mean).all():
        raise FloatingPointError("the writer objective became nonfinite")
    optimizer_step = int(optimizer.state[params[0]]["step"].item())
    if optimizer_step != stop:
        raise RuntimeError(f"optimizer applied {optimizer_step} updates, expected {stop}")
    header = {name: base[name] for name in ("config", "vocab", "holdout")}
    weights = header | {"step": stop, "model": model.state_dict(), "fit_binding": binding}
    if args.profile:
        checkpoint(last, weights | {"optimizer": optimizer.state_dict()})
        peak["trained_prefix"] = receipt.file_digest(last)
    else:
        checkpoint(out / "best.pt", weights)
    return {
        "step": stop, "batches": b, "losses": loss_names,
        "train_mean": mean, "parent_development": parent_dev, "development": development(),
        "unique_frozen_nulls": len(unique), "context_width": evidence[0][2].shape[1],
        "wall_seconds": monotonic() - started, "usage": scope.report(), **peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--parent", type=Path, default=WRITER / "runs/analog_v4_24k/best.pt")
    parser.add_argument("--objective", default="v1", choices=tuple(OBJECTIVES))
    parser.add_argument("--updates", type=int, default=640)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.updates <= WARM + PROFILE or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("need a positive learning rate and updates beyond the first profile slice")
    if args.check:
        _, pack = checked_pack(args.bundle, args.manifest, args.parent, args.objective)
        unique, _ = exact_null_rows(pack["tokens"], pack["formula"])
        print(json.dumps({"shape": pack["tokens"].shape, "development_batches": int(pack["dev"].sum()),
                          "unique_null_rows": len(unique), **audit_keys(args.bundle, pack["keys"])}), flush=True)
        return
    if args.out is None:
        parser.error("--out is required to profile or fit")
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out / ".fit.lock"), usage.Scope() as scope:
        report = run(args, args.out, scope)
        receipt.write(args.out / ("profile.json" if args.profile else "report.json"), report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
