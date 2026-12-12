"""Optional V5 teacher read with one memory projection per encoded condition.

Pass a single owner/formula group and its blocks, as yielded by the density or
matched traversal plans. Projected tensors are local to this call and disappear
before another owner group or condition is read.
"""

from __future__ import annotations

import torch

from casmi.aligned.writer import Writer, teacher_sums
from casmi.denovo.model import count_features


def _packed(pair):
    # The value tensor is a view of both linear outputs. Packing frees the raw
    # pre-normalization keys, retaining normalized keys at their original dtype.
    return tuple(t.contiguous() for t in pair)


def _select(pair, owners):
    return tuple(t.index_select(0, owners) for t in pair)


@torch.inference_mode()
def projected_reads(
    model: Writer,
    formula: torch.Tensor,
    encoded: tuple[torch.Tensor, ...],
    blocks: list[tuple[torch.Tensor, torch.Tensor]],
) -> list[torch.Tensor]:
    """Return Writer.read outputs in the original (tokens, local_owner) block order."""
    if model.training or len(encoded) not in (2, 4):
        raise ValueError("expected an evaluation Writer and one encoded memory")
    memory, mask, *context = encoded
    if len(formula) != len(memory) or mask.shape != memory.shape[:2]:
        raise ValueError("unmatched memory rows")
    if not blocks:
        return []
    if memory.shape[1] == 1 and not context:
        # Formula-only memory has no long axis over which to amortize the gathers.
        return [model.read(tokens, owners, formula, *encoded) for tokens, owners in blocks]

    if context:
        ctx, ctx_mask = context
        if not model.ctx_layer_map or len(ctx) != len(memory) or ctx_mask.shape != ctx.shape[:2]:
            raise ValueError("unmatched analog rows")
        some = ctx_mask.any(1)
        safe = ctx_mask | ~some[:, None]
        analogs = [_packed(layer.project_context(ctx)) for layer in model.ctx_attn]
    cross = [_packed(layer.project_memory(memory)) for layer in model.decoder]
    heavy = model.heavy(formula)
    positions = torch.arange(model.config.max_len, device=memory.device)
    outputs = []
    for tokens, owners in blocks:
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        if len(tokens) != len(owners) or inputs.shape[1] > len(positions):
            raise ValueError("unmatched traversal rows")
        remaining = heavy.index_select(0, owners)[:, None] - model.token_atoms[inputs].cumsum(1)
        x = model.token(inputs) + model.position(positions[: inputs.shape[1]])
        x = x + model.remaining(count_features(remaining))
        active = mask.index_select(0, owners)
        if context:
            selected = safe.index_select(0, owners), some.index_select(0, owners)
        for i, block in enumerate(model.decoder):
            x = block(x, _select(cross[i], owners), active)
            if context and i in model.ctx_layer_map:
                j = model.ctx_layer_map[i]
                update = model.ctx_attn[j].step(x, _select(analogs[j], owners), *selected)
                x = x + update.to(x.dtype)
        logits = model.output(model.decoder_norm(x))
        outputs.append(teacher_sums(logits, targets, model.config.pad))
    return outputs
