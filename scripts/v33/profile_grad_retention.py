"""Paired Forward checkpointing profile on pinned pretraining bags only.

The same live model scores immutable host inputs with zero or 1 GiB of
activation retention. Per-question warmups count replayed modules. The
timed ABBA calls have no hooks, optimizer, or gradient update.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from casmi.usage import process  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402

ALLOWANCE = {"A": 0, "B": 1024 << 20}
CPU_ROWS = {26: "d15c49017d8b0144db0e94ab56c804c08152a6415ab9f14506591100b918fd0b"}
CUDA_ROWS = {
    0: "677316bba3f5dd6f396e746d3bd44f0111da34000f71abd7ab8affbba3785ae4",
    2: "9e903df5d7dde0c70965e37a52efc2bc1db6e92564e22aa7826fc48d6ddac03e",
    4: "97a4fbac29790bf964496a236744adceb086804fc77979b32c96af54cb369a84",
    5: "5807c3f5466ca602d6afbd1cc81aef4082892c93644f0edb563f31a13e29fb37",
    8: "ce97b9f5570e6688be0bac86f4dda6f20834af046333b682654250e263e6823f",
}


def _hashes():
    # profile_live._hashes also checks a development shard. This profile
    # intentionally has no dependency on any evaluation artifact.
    inputs = {
        p.FWD: "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee",
        p._shard(True): "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d",
    }
    for path, digest in inputs.items():
        if p._sha256(path) != digest:
            raise ValueError(f"Registered training input changed: {path}")
    code = [
        Path(__file__).resolve(),
        Path(p.__file__),
        ROOT / p.MODULE,
        ROOT / "src/casmi/models/v33/grad_budget.py",
        ROOT / "src/casmi/models/v33/bilateral_pairformer.py",
        ROOT / "src/casmi/models/v33/async_pack.py",
        ROOT / "src/casmi/models/v33/instance_packing.py",
        ROOT / "src/casmi/models/forward/physics_v5.py",
    ]
    return {str(f.relative_to(p.SHARED)): h for f, h in inputs.items()} | {
        str(f.relative_to(ROOT)): p._sha256(f) for f in code
    }


def _phases():
    return {
        phase: {"cascade_slots": [], "energy_pairs": []}
        for phase in ("discovery", "selected", "aux", "replay")
    }


@contextmanager
def _diagnostics(model):
    """Count actual padded rows at the beginning of each module, including backward replay."""
    counts = _phases()
    current = counts["replay"]
    score = p.live.score_bag_candidates_differentiable

    def observe(*args, **kwargs):
        nonlocal current
        phase = (
            "discovery"
            if not torch.is_grad_enabled()
            else "aux"
            if kwargs.get("likelihood_only")
            else "selected"
        )
        current = counts[phase]
        budget = kwargs.get("grad_budget")
        before = budget.remaining if budget is not None else 0
        try:
            return score(*args, **kwargs)
        finally:
            spent = before - budget.remaining if budget is not None else 0
            current["charged_bytes"] = current.get("charged_bytes", 0) + spent
            current = counts["replay"]

    def visit(name):
        def pre_hook(module, args):
            current[name].append(int(args[0].shape[0]))

        return pre_hook

    with ExitStack() as hooks:
        fwd = model.forward_model
        for block in fwd.frag_set:
            hooks.enter_context(block.register_forward_pre_hook(visit("cascade_slots")))
        hooks.enter_context(fwd.item_hidden_pre[0].register_forward_pre_hook(visit("energy_pairs")))
        hooks.enter_context(patch.object(p.live, "score_bag_candidates_differentiable", observe))
        yield counts


def _replay_delta(a, b):
    """An elapsed-time change is uninterpretable if discovery or the gradient pass changed."""
    for name in ("discovery", "selected", "aux"):
        for key in ("cascade_slots", "energy_pairs"):
            if a[name][key] != b[name][key] or (name != "aux" and not a[name][key]):
                raise ValueError(f"Unexpected {name} {key}")
    for counts, allowance in ((a, ALLOWANCE["A"]), (b, ALLOWANCE["B"])):
        charged = sum(v.get("charged_bytes", 0) for v in counts.values())
        if not 0 <= charged <= allowance or counts["discovery"].get("charged_bytes", 0):
            raise ValueError("Invalid gradient activation charge")
    removed = {}
    for key in ("cascade_slots", "energy_pairs"):
        orig, kept = Counter(a["replay"][key]), Counter(b["replay"][key])
        if kept - orig:
            raise ValueError("Additional backward work on an unexpected padded shape")
        removed[key] = sorted((orig - kept).elements())
    return removed


class _Clock:
    """Record stream boundaries without an extra synchronization between stages."""

    def __init__(self, device):
        self.device = device
        self.events = []
        if device.type == "cuda":
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            for event in self.events:
                event.record()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.marks = []
        self.mark()

    def mark(self):
        if self.events:
            self.events[len(self.marks)].record()
        self.marks.append(time.perf_counter())

    def stop(self):
        self.mark()
        if self.events:
            torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - self.marks[0]
            times = [self.events[i].elapsed_time(self.events[i + 1]) for i in range(3)]
            peak = torch.cuda.max_memory_allocated(self.device) / 2**30
            reserved = torch.cuda.max_memory_reserved(self.device) / 2**30
        else:
            elapsed = self.marks[-1] - self.marks[0]
            times = [(self.marks[i + 1] - self.marks[i]) * 1e3 for i in range(3)]
            peak = reserved = None
        return dict(
            wall_ms=elapsed * 1e3,
            forward_ms=times[0],
            loss_ms=times[1],
            backward_ms=times[2],
            allocated_gib=peak,
            reserved_gib=reserved,
        )


def _run(model, case, pack, device, *, timed):
    _, spectra, bags, _ = case
    cuda = device.type == "cuda"
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3407)
    generator = torch.Generator().manual_seed(999)
    clock = _Clock(device) if timed else None
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
        outputs = model(bags, pack.store, spectra, generator=generator, return_debug=True, prepacked_all=pack)
        if clock:
            clock.mark()
        loss, _ = p.live.joint_v33_loss(outputs)
    if clock:
        clock.mark()
    loss.backward()
    cost = clock.stop() if clock else None
    if not timed:
        model.zero_grad(set_to_none=True)
        return None, None
    fields = {k: v.detach().cpu() for k, v in outputs.items()}
    fields["loss"] = loss.detach().cpu()
    fields["selector_rng"] = generator.get_state()
    fields["cpu_rng"] = torch.get_rng_state()
    if cuda:
        fields["cuda_rng"] = torch.cuda.get_rng_state(device)
    fields.update(
        {f"gradient.{k}": v.grad.detach().cpu() for k, v in model.named_parameters() if v.grad is not None}
    )
    model.zero_grad(set_to_none=True)
    return cost, fields


def _compare(reference, fields, *, exact):
    delta = p._compare(reference, fields)
    if exact:
        for k, v in fields.items():
            if not torch.equal(reference[k], v):
                raise ValueError(f"Changed CPU field {k}")
    if delta["gradient_cosine"] is None:
        raise ValueError("Vacuous gradient comparison")
    delta["passed"] = delta["gradient_cosine"] > 0.99999 and all(
        not r["top1_changed"] and r["top25_overlap"] == 1.0 for r in delta["ranks"].values()
    )
    return delta


def _profile_case(model, case, device):
    index, spectra, bags, pack = case
    cfg = model.joint_cfg
    pack.validate(bags, pack.store, spectra, cfg, model.pairformer.cfg, True)
    if cfg.grad_reuse_bytes or pack.frozen_hit is not None:
        raise ValueError("Expected a live baseline with no activation retention")
    # Only the graph's activation allowance changes. Keep the exact same
    # packed host storage, template order, coordinates and truncation draws.
    packs = {"A": pack, "B": replace(pack, joint_cfg=replace(cfg, grad_reuse_bytes=ALLOWANCE["B"]))}

    def versions():
        return {name: (id(t), t._version) for name, t in model.named_parameters()}

    original = versions()
    diagnostics = {}
    costs = {"A": [], "B": []}
    reference = None
    passed = True
    try:
        for arm, prepared in packs.items():
            model.joint_cfg = prepared.joint_cfg
            with _diagnostics(model) as ledger:
                _run(model, case, prepared, device, timed=False)
            diagnostics[arm] = ledger
        removed = _replay_delta(diagnostics["A"], diagnostics["B"])
        p._emit("work", index=index, diagnostics=diagnostics, avoided_replay=removed)
        for arm in "ABBA":
            model.joint_cfg = packs[arm].joint_cfg
            cost, fields = _run(model, case, packs[arm], device, timed=True)
            if versions() != original:
                raise ValueError("Model weights changed during a comparison")
            costs[arm].append(cost["wall_ms"])
            comparison = None
            if reference is None:
                reference = fields
            else:
                comparison = _compare(reference, fields, exact=device.type == "cpu")
                passed &= comparison["passed"]
            p._emit(
                "measurement",
                index=index,
                arm=arm,
                **cost,
                difference_from_first_a=comparison,
                gradients=sum(k.startswith("gradient.") for k in fields),
            )
            del fields
    finally:
        model.joint_cfg = cfg
        model.zero_grad(set_to_none=True)
    means = {arm: statistics.mean(samples) for arm, samples in costs.items()}
    row = dict(
        index=index,
        mean_ms=means,
        ratio=means["A"] / means["B"],
        passed=passed,
        avoided_calls=sum(map(len, removed.values())),
    )
    p._emit("paired", **row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    small = device.type == "cpu"
    rows = CPU_ROWS if small else CUDA_ROWS
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    p._emit(
        "setup",
        device=args.device,
        sha256=_hashes(),
        allowance=ALLOWANCE,
        stage_clock="wall" if small else "cuda_events",
        torch_version=torch.__version__,
    )
    pc = p.live.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = p.live.JointForwardPairformerConfig(k_total=4 if small else 128, k_grad=2 if small else 32)
    fwd = p.load_forward_checkpoint(p.FWD, device)
    if not (fwd.cfg.checkpoint_energies and fwd.cfg.checkpoint_cascade and fwd.cfg.energy_before_hidden):
        raise ValueError("Expected original foldA/s1 checkpointing and energy layout")
    model = p.live.JointForwardPairformerV33(fwd, pc, jc).to(device)
    # Both residual heads would otherwise be zero at initialization.
    torch.nn.init.normal_(model.pairformer.head_out.weight, std=0.1)
    torch.nn.init.normal_(model.pairformer.stream_b.ctx_fc2.weight, std=0.1)
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    cases = p._cases(pc, jc, ms, training=True, small=small)
    results = []
    for (expected, digest), case in zip(rows.items(), islice(cases, len(rows)), strict=True):
        info = p._describe(case[0], case[-1])
        if case[0] != expected or info["rows_sha256"] != digest or info["n_candidates"] != jc.k_total:
            raise ValueError(f"Changed training input at {expected}")
        p._emit("case", **info, k_grad=jc.k_grad)
        results.append(_profile_case(model, case, device))
    totals = {arm: sum(2 * r["mean_ms"][arm] for r in results) for arm in ALLOWANCE}
    avoided = sum(r["avoided_calls"] for r in results)
    passed = all(r["passed"] for r in results) and avoided > 0
    p._emit(
        "aggregate",
        n=len(results),
        wall_ms=totals,
        ratio=totals["A"] / totals["B"],
        median_ratio=statistics.median(r["ratio"] for r in results),
        faster=sum(r["ratio"] > 1 for r in results),
        avoided_calls=avoided,
        passed=passed,
        usage=process(),
    )
    if not passed:
        raise ValueError("Retention did not reduce replay or failed parity")


if __name__ == "__main__":
    main()
