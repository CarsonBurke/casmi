"""Separate repeated backward noise from noise in a new physical scoring pass.

Training-shard diagnostic only. The compact gradient layout is unchanged.
N = native, D = order discovery sums, S = order all joint scorer sums,
R = S plus 1 GiB activation retention. No optimizer, fitting or timings.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch._functorch import config as functorch_config

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from casmi.usage import process  # noqa: E402
from scripts.v33 import profile_grad_retention as retention  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402


@contextmanager
def _order(mode, challenge):
    """Process-local audit. Select only the accumulator on the same operands."""
    if mode not in ("N", "D", "S", "R"):
        raise ValueError(mode)
    original = p.live._sum_rows
    checks = []

    def observe(values, index, size, stable, *, presorted=False):
        if stable:
            raise ValueError("Expected compact gradient replay with original sums")
        discovery = not torch.is_grad_enabled()
        ordered = mode in ("S", "R") or (mode == "D" and discovery)
        output = original(values, index, size, ordered, presorted=presorted)
        if challenge and values.numel():
            # Identical tensors and coordinates, one changed kernel. Keep the
            # original result and autograd graph independent of this probe.
            with torch.no_grad():
                native = original(values, index, size, False, presorted=presorted)
                fixed = original(values, index, size, True, presorted=presorted)
                again = original(values, index, size, True, presorted=presorted)
                delta = (native - output).abs()
                frame = sys._getframe(1)
                source = f"{frame.f_code.co_name}@{frame.f_lineno}"
                del frame
                checks.append(
                    (
                        source,
                        "discovery" if discovery else "gradient",
                        list(values.shape),
                        torch.stack(
                            (
                                delta.amax(),
                                (delta != 0).sum(),
                                (fixed - again).abs().amax(),
                                (native - fixed).abs().amax(),
                            )
                        ),
                    )
                )
        return output

    if challenge and mode != "N":
        raise ValueError("Repeated native operand check requires the native output")
    with patch.object(p.live, "_sum_rows", observe):
        yield checks


def _reductions(checks):
    if not checks:
        raise ValueError("No row sums encountered")
    stats = torch.stack([entry[-1] for entry in checks]).tolist()
    return [
        dict(
            site=site,
            phase=phase,
            shape=shape,
            native_max=delta,
            changed=int(changed),
            ordered_max=stable,
            cross_max=cross,
        )
        for (site, phase, shape, _), (delta, changed, stable, cross) in zip(checks, stats, strict=True)
    ]


def _gradients(model):
    return {f"gradient.{k}": v.grad.detach().cpu() for k, v in model.named_parameters() if v.grad is not None}


def _directions(a, b):
    if a.keys() != b.keys():
        raise ValueError("Changed derivative coverage")
    accum = {}
    for key in a:
        if key.startswith("gradient."):
            group = key.split(".", 2)[1]
            products = p._products(a[key], b[key])
            for label in ("all", group):
                accum.setdefault(label, np.zeros(3))[:] += products
    return {name: p._cosine(sums) for name, sums in accum.items()}


def _run(model, case, device, mode, *, challenge=False):
    _, spectra, bags, pack = case
    cfg = model.joint_cfg
    pack.validate(bags, pack.store, spectra, cfg, model.pairformer.cfg, True)
    if cfg.matched_k_grad_replay or cfg.grad_reuse_bytes or pack.frozen_hit is not None:
        raise ValueError("Expected live compact gradients without activation retention")
    if mode == "R":
        pack = replace(pack, joint_cfg=replace(cfg, grad_reuse_bytes=retention.ALLOWANCE["B"]))
    captured = {}
    cuda = device.type == "cuda"

    def projection(module, args, result):
        captured["input"] = args[0].detach()
        captured["cast"] = args[0].detach().to(result.dtype)
        captured["linear"] = result.detach()

    def block(module, args, result):
        captured["layer0"] = result.detach()

    try:
        model.joint_cfg = pack.joint_cfg
        model.train()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(3407)
        selector = torch.Generator().manual_seed(999)
        duplicate = None
        with (
            _order(mode, challenge) as checks,
            model.pairformer.in_proj[0].register_forward_hook(projection),
            model.pairformer.layers[0].register_forward_hook(block),
        ):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                out = model(
                    bags, pack.store, spectra, generator=selector, prepacked_all=pack, return_debug=True
                )
                loss, _ = p.live.joint_v33_loss(out)
            loss.backward(retain_graph=challenge)
            fields = _gradients(model)
            fields.update({k: v.detach().cpu() for k, v in (out | captured).items()})
            fields.update(
                loss=loss.detach().cpu(), selector_rng=selector.get_state(), cpu_rng=torch.get_rng_state()
            )
            if cuda:
                fields["cuda_rng"] = torch.cuda.get_rng_state(device)
            if challenge:
                # Same score tensor, saved activations, masks and loss. The
                # checkpointed layers still rematerialize on each backward.
                model.zero_grad(set_to_none=True)
                loss.backward()
                second = _gradients(model)
                first = {k: v for k, v in fields.items() if k.startswith("gradient.")}
                if not torch.equal(fields["cpu_rng"], torch.get_rng_state()) or (
                    cuda and not torch.equal(fields["cuda_rng"], torch.cuda.get_rng_state(device))
                ):
                    raise ValueError("Same-graph backward consumed random draws")
                duplicate = dict(
                    cosine=_directions(first, second),
                    max_abs=max((v - second[k]).abs().max().item() for k, v in first.items()),
                    reductions=_reductions(checks),
                )
        return fields, duplicate
    finally:
        model.zero_grad(set_to_none=True)
        model.joint_cfg = cfg


def _read(ref, observed, *, exact):
    cmp = retention._compare(ref, observed, exact=exact)
    keys = (
        "ll_fwd",
        "peak_ll",
        "p_pred",
        "attrib",
        "frag_post",
        "input",
        "cast",
        "linear",
        "layer0",
        "ll_phys",
        "ll_total",
        "loss",
    )
    changed = {k: int((ref[k] != observed[k]).sum()) for k in keys}
    return dict(
        passed=cmp["passed"],
        cosine=_directions(ref, observed),
        max_grad=cmp["max_grad_abs_delta"],
        max_abs={k: cmp["max_abs_delta"][k] for k in keys},
        changed=changed,
        ranks=cmp["ranks"],
    )


# AOTAutograd can otherwise donate saved tensors to the first CUDA
# backward. Select this policy before any arm compiles or runs.
@functorch_config.patch(donated_buffer=False)
def profile(model, case, device):
    index = case[0]
    cpu = device.type == "cpu"
    original = {name: (id(v), v._version) for name, v in model.named_parameters()}
    anchor, same = _run(model, case, device, "N", challenge=True)
    if cpu and same["max_abs"] != 0:
        raise ValueError("CPU repeated backward mismatch")
    p._emit("duplicate", index=index, gradients=sum(k.startswith("gradient.") for k in anchor), **same)
    passed = all(row["ordered_max"] == 0 for row in same["reductions"])
    passed &= (same["cosine"]["all"] or 0) > 0.99999
    reference = anchor
    previous = "N"
    for mode in "NSRS" if cpu else "NDDSRRS":
        current, _ = _run(model, case, device, mode)
        if original != {name: (id(v), v._version) for name, v in model.named_parameters()}:
            raise ValueError("Changed model weights")
        # Within-policy repeats are the parity controls. Cross-order
        # differences also include the changed roundoff of the new sum.
        if mode in ("D", "S") and previous != mode:
            ref, pair = anchor, mode + "/N"
            reference, previous = current, mode
        else:
            ref, pair = reference, mode + "/" + previous
        result = _read(ref, current, exact=cpu)
        p._emit("compare", index=index, pair=pair, **result)
        if pair in ("S/S", "R/S"):
            passed &= result["passed"]
        del current
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    device = torch.device(parser.parse_args().device)
    cpu = device.type == "cpu"
    rows = retention.CPU_ROWS if cpu else {k: retention.CUDA_ROWS[k] for k in (2, 4, 8)}
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    p._emit(
        "setup",
        device=device.type,
        script=p._sha256(Path(__file__)),
        hashes=retention._hashes(),
        rows=rows,
        mode="NNSRS" if cpu else "NNDDSRRS",
    )
    pc = p.live.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = p.live.JointForwardPairformerConfig(k_total=4 if cpu else 128, k_grad=2 if cpu else 32)
    fwd = p.load_forward_checkpoint(p.FWD, device)
    model = p.live.JointForwardPairformerV33(fwd, pc, jc).to(device)
    torch.nn.init.normal_(model.pairformer.head_out.weight, std=0.1)
    torch.nn.init.normal_(model.pairformer.stream_b.ctx_fc2.weight, std=0.1)
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    done = {}
    for case in p._cases(pc, jc, ms, training=True, small=cpu):
        index = case[0]
        if index not in rows:
            continue
        info = p._describe(index, case[-1])
        if info["rows_sha256"] != rows[index] or info["n_candidates"] != jc.k_total:
            raise ValueError(f"Unexpected training rows at {index}")
        p._emit("case", **info)
        done[index] = profile(model, case, device)
        if len(done) == len(rows):
            break
    p._emit("result", passed=done, usage=process())
    if rows.keys() != done.keys() or not all(done.values()):
        raise ValueError("Missing case, unstable ordered reductions or failed gradient parity")


if __name__ == "__main__":
    main()
