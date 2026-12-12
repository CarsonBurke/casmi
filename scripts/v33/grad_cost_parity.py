"""Check live autograd retention on 36084's first fold-1 training prefix.

Counts include both discovery and replays. CPU diagnostic hooks measure
unique autograd saves outside checkpoint boundaries, not throughput.
"""

from __future__ import annotations

import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.v33 import profile_live as p  # noqa: E402


def _check(model, ms, spectra, bags, packed):
    saved = {}
    calls = Counter()
    static = {x.untyped_storage().data_ptr() for x in (*model.parameters(), *model.buffers())}

    def pack(t):
        storage = t.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in static:
            saved[ptr] = storage.nbytes()
        return t.detach()

    def count(name):
        def visit(module, args):
            calls[name] += 1

        return visit

    with ExitStack() as stack:
        fwd = model.forward_model
        for block in fwd.frag_set:
            stack.enter_context(block.register_forward_pre_hook(count("cascade")))
        stack.enter_context(fwd.item_hidden_pre[0].register_forward_pre_hook(count("energy")))
        stack.enter_context(torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t))
        _, _, result = p._score(model, bags, spectra, ms, packed, True, torch.device("cpu"))
    p._emit("saves", calls=calls, saved_bytes=sum(saved.values()), allowance=model.joint_cfg.grad_reuse_bytes)
    return result


def main():
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    pc = p.live.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = p.live.JointForwardPairformerConfig(k_total=4, k_grad=2)
    p._emit("setup", hashes=p._hashes())
    forward = p.load_forward_checkpoint(p.FWD, torch.device("cpu"))
    if not forward.cfg.checkpoint_cascade or not forward.cfg.checkpoint_energies:
        raise ValueError("Expected the original foldA checkpoint settings")
    model = p.live.JointForwardPairformerV33(forward, pc, jc)
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    index, spectra, bags, packed = next(p._cases(pc, jc, ms, training=True, small=True))
    if index != 26:
        raise ValueError("Unexpected training case")
    p._emit("case", **p._describe(index, packed))
    first = _check(model, ms, spectra, bags, packed)
    # The non-Flex reference charges all padded slots for dense attention.
    model.joint_cfg = replace(jc, grad_reuse_bytes=8192 << 20)
    second_pack = p.prepack_joint_batch_host(
        bags, ms, spectra, model.joint_cfg, pc, training=True, batch_seed=110
    )
    if p._describe(index, packed) != p._describe(index, second_pack):
        raise ValueError("Changed input layout")
    second = _check(model, ms, spectra, bags, second_pack)
    result = p._compare(first, second)
    p._emit("delta", gradients=sum(k.startswith("gradient.") for k in first), **result)
    for key in first:
        if not torch.equal(first[key], second[key]):
            raise ValueError(f"CPU mismatch on {key}")


if __name__ == "__main__":
    main()
