"""Measure work under real v33 weights and compare exact CPU gradients to 540e8c770.

The optional CUDA ABBA uses synchronized timing instead of dispatcher interception.
Both arms see the same initialized state. No optimizer, fitting, or validation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from casmi.usage import process  # noqa: E402
from casmi.v33 import bilateral_pairformer as pf  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402

BASE = "540e8c770e6daaeb89f833d6286c206c2df69b6d"


def reference():
    """Load the pinned scorer and its two changed dependencies without editing a checkout."""
    mods = {}
    with ExitStack() as imports:
        for name in ("ion_index", "bilateral_pairformer", "joint_forward_pairformer"):
            filename = f"src/casmi/models/v33/{name}.py"
            src = subprocess.check_output(["git", "show", f"{BASE}:{filename}"], cwd=ROOT)
            mod = ModuleType(f"baseline_v33_{name}")
            sys.modules[mod.__name__] = mod
            exec(compile(src, f"{BASE}:{filename}", "exec"), mod.__dict__)
            mods[name] = mod
            imports.enter_context(patch.dict(sys.modules, {f"casmi.v33.{name}": mod}))
    return mods["joint_forward_pairformer"], mods["bilateral_pairformer"]


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = defaultdict(Counter)
        self.phase = "other"

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[self.phase][func._schema.name] += 1
        return func(*args, **(kwargs or {}))

    def report(self):
        report = {}
        for phase, ops in self.ops.items():
            report[phase] = {
                "dispatch": ops.total(),
                "scalar": ops["aten::_local_scalar_dense"],
                "nonzero": ops["aten::nonzero"],
                "top": ops.most_common(6),
            }
        return report


@contextmanager
def trace(model, fields, sizes):
    """Observe the judge input boundary, intermediate activations and sampled grid."""

    def capture(module, args, kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                fields[f"judge.{k}"] = v.detach()

    def hidden(module, args, out):
        fields["layer0"] = out.detach()

    scatter = model._scatter_subset_to_grid

    def watch(*args, **kwargs):
        grid = scatter(*args, **kwargs)
        if any(t.requires_grad for t in grid.values()):
            sizes.append(sum(t.nbytes for t in grid.values()))
        return grid

    with (
        model.pairformer.register_forward_pre_hook(capture, with_kwargs=True),
        model.pairformer.layers[0].register_forward_hook(hidden),
        patch.object(model, "_scatter_subset_to_grid", watch),
    ):
        yield


def _score(case, arm, engine, ms, device, *, count):
    joint, bilateral, model = engine
    _, sp, bags, packed = case
    cuda = device.type == "cuda"
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3407)
    gen = torch.Generator().manual_seed(999)
    counter, fields, sizes = Count(), {}, []
    with counter if count else nullcontext():
        counter.phase = "anchor_init"
        anchor = joint.ForwardL2SPAnchor(model.forward_model)
        if count:
            ema = bilateral.ModelEMA(model)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with (
            trace(model, fields, sizes) if count else nullcontext(),
            torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda),
        ):
            counter.phase = "forward"
            out = model(bags, ms, sp, generator=gen, return_debug=True, prepacked_all=packed)
            counter.phase = "loss"
            loss, metrics = joint.joint_v33_loss(out, l2sp_anchor=anchor if arm == "A" else None)
        counter.phase = "backward"
        loss.backward()
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
        if arm == "B":
            counter.phase = "once_per_log"
            with torch.no_grad():
                metrics["l_l2sp"] = anchor.loss().item()
        if count:
            # Both are identities at the exact reference point. No fitting or
            # optimizer step. Test nonzero updates separately on fixtures.
            counter.phase = "ema"
            ema.update(model)
            counter.phase = "decay"
            anchor.decoupled_step(w_l2sp=2.0, lr_gnn=1e-5, lr_head=3e-5)
            counter.phase = "drift"
            assert not any(anchor.relative_drift().values())
    fields.update({k: t.detach().cpu() for k, t in out.items()})
    fields["loss"] = loss.detach().cpu()
    fields["selector_rng"] = gen.get_state()
    fields["model_rng"] = torch.cuda.get_rng_state() if cuda else torch.get_rng_state()
    fields.update(
        {
            f"gradient.{name}": v.grad.detach().cpu()
            for name, v in model.named_parameters()
            if v.grad is not None
        }
    )
    model.zero_grad(set_to_none=True)
    if count:
        p._emit("work", arm=arm, phases=counter.report(), sampled_bytes=sizes, params=len(anchor.params))
    return elapsed, peak, fields, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    cpu = args.device == "cpu"
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    assert p._sha256(p.FWD) == "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
    assert p._sha256(p._shard(True)) == "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d"
    old, old_pf = reference()
    pc = pf.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = p.live.JointForwardPairformerConfig(k_total=4 if cpu else 128, k_grad=2 if cpu else 32)
    fwd = p.load_forward_checkpoint(p.FWD, device)
    a = old.JointForwardPairformerV33(fwd, pc, jc).to(device)
    b = p.live.JointForwardPairformerV33(fwd, pc, jc).to(device)
    torch.nn.init.normal_(a.pairformer.head_out.weight, std=0.1)
    torch.nn.init.normal_(a.pairformer.stream_b.ctx_fc2.weight, std=0.1)
    b.load_state_dict(a.state_dict())
    engines = {"A": (old, old_pf, a), "B": (p.live, pf, b)}
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    totals = Counter()
    for n, case in enumerate(p._cases(pc, jc, ms, training=True, small=cpu)):
        index, _, _, pack = case
        p._emit("input", baseline=BASE, **p._describe(index, pack))
        if not cpu and not n:
            for arm, engine in engines.items():
                _score(case, arm, engine, ms, device, count=False)
        baseline = None
        for arm in "AB" if cpu else "ABBA":
            elapsed, peak, fields, metrics = _score(case, arm, engines[arm], ms, device, count=cpu)
            totals[arm] += elapsed
            if baseline is None:
                baseline, reference_metrics = fields, metrics
            cmp = p._compare(baseline, fields)
            if cpu:
                if reference_metrics != metrics:
                    raise ValueError("Changed metrics")
                for k, v in fields.items():
                    if not torch.equal(v, baseline[k]):
                        raise ValueError(f"CPU mismatch on {k}")
            p._emit(
                "check",
                arm=arm,
                n_fields=len(fields),
                gradients=sum(k.startswith("gradient.") for k in fields),
                seconds=None if cpu else elapsed,
                peak=peak,
                **cmp,
            )
        if cpu:
            break
    p._emit("result", usage=process(), wall=None if cpu else dict(totals))


if __name__ == "__main__":
    main()
