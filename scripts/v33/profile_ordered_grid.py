"""Measure native compact scoring, ordered sums, and ordered sums with retention.

Use the training inputs, physical shapes, timer and parity criteria of 36497.
No ranking evaluation, optimizer step or weights change.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import replace
from itertools import islice
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from casmi.usage import process  # noqa: E402
from scripts.v33 import profile_grad_retention as retention  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402

ORDER = "NORRON"


def profile(model, case, device):
    index, spectra, bags, pack = case
    cfg = model.joint_cfg
    pack.validate(bags, pack.store, spectra, cfg, model.pairformer.cfg, True)
    if cfg.uses_ordered_grid or cfg.grad_reuse_bytes or cfg.freeze_forward or pack.frozen_hit is not None:
        raise ValueError("Expected a live native baseline")
    ordered = replace(cfg, ordered_grid_reductions=True)
    packs = {
        "N": pack,
        "O": replace(pack, joint_cfg=ordered),
        "R": replace(pack, joint_cfg=replace(ordered, grad_reuse_bytes=retention.ALLOWANCE["B"])),
    }

    def versions():
        return {name: (id(v), v._version) for name, v in model.named_parameters()}

    before = versions()
    diagnostics = {}
    refs = {}
    timings = {arm: [] for arm in packs}
    passed = True
    try:
        for arm, prepared in packs.items():
            model.joint_cfg = prepared.joint_cfg
            with retention._diagnostics(model) as trace:
                retention._run(model, case, prepared, device, timed=False)
            diagnostics[arm] = trace
        if diagnostics["N"] != diagnostics["O"]:
            raise ValueError("Ordering changed the padded Forward work")
        removed = retention._replay_delta(diagnostics["O"], diagnostics["R"])
        p._emit("work", index=index, diagnostics=diagnostics, avoided_replay=removed)
        for arm in ORDER:
            model.joint_cfg = packs[arm].joint_cfg
            cost, fields = retention._run(model, case, packs[arm], device, timed=True)
            if versions() != before:
                raise ValueError("Model weights changed during comparison")
            timings[arm].append(cost["wall_ms"])
            reference = "O" if arm != "N" and "O" in refs else "N"
            pair = arm + "/" + reference if refs else None
            delta = None
            if pair:
                delta = retention._compare(refs[reference], fields, exact=device.type == "cpu")
                # N/N and O/N expose the natural native drift and roundoff
                # shift. Only same-arithmetic ordered comparisons test retention.
                if reference == "O":
                    passed &= delta["passed"]
            if arm != "R":
                refs.setdefault(arm, fields)
            p._emit(
                "measurement",
                index=index,
                arm=arm,
                pair=pair,
                **cost,
                difference=delta,
                gradients=sum(k.startswith("gradient.") for k in fields),
            )
            del fields
    finally:
        model.zero_grad(set_to_none=True)
        model.joint_cfg = cfg
    means = {arm: statistics.mean(values) for arm, values in timings.items()}
    result = dict(index=index, mean_ms=means, passed=passed, avoided_calls=sum(map(len, removed.values())))
    p._emit("paired", **result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    device = torch.device(parser.parse_args().device)
    small = device.type == "cpu"
    rows = retention.CPU_ROWS if small else retention.CUDA_ROWS
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    p._emit(
        "setup",
        device=device.type,
        script=p._sha256(Path(__file__)),
        hashes=retention._hashes(),
        order=ORDER,
        retention_bytes=retention.ALLOWANCE["B"],
        torch_version=torch.__version__,
    )
    pc = p.live.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = p.live.JointForwardPairformerConfig(k_total=4 if small else 128, k_grad=2 if small else 32)
    fwd = p.load_forward_checkpoint(p.FWD, device)
    if not (fwd.cfg.checkpoint_energies and fwd.cfg.checkpoint_cascade and fwd.cfg.energy_before_hidden):
        raise ValueError("Unexpected Forward energy or checkpointing layout")
    model = p.live.JointForwardPairformerV33(fwd, pc, jc).to(device)
    torch.nn.init.normal_(model.pairformer.head_out.weight, std=0.1)
    torch.nn.init.normal_(model.pairformer.stream_b.ctx_fc2.weight, std=0.1)
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    cases = p._cases(pc, jc, ms, training=True, small=small)
    results = []
    for (expected, digest), case in zip(rows.items(), islice(cases, len(rows)), strict=True):
        info = p._describe(case[0], case[-1])
        if case[0] != expected or info["rows_sha256"] != digest or info["n_candidates"] != jc.k_total:
            raise ValueError(f"Changed registered training input {expected}")
        p._emit("case", **info, k_grad=jc.k_grad)
        results.append(profile(model, case, device))
    totals = {arm: sum(r["mean_ms"][arm] * 2 for r in results) for arm in "NOR"}
    saved = sum(r["avoided_calls"] for r in results)
    passed = all(r["passed"] for r in results) and saved > 0
    p._emit(
        "aggregate",
        wall_ms=totals,
        passed=passed,
        avoided_calls=saved,
        usage=process(),
        ordered_over_native=totals["O"] / totals["N"],
        retained_over_ordered=totals["R"] / totals["O"],
        retained_over_native=totals["R"] / totals["N"],
    )
    if not passed:
        raise ValueError("Ordered comparison missed gradient/rank parity or saved no backward work")


if __name__ == "__main__":
    main()
