"""Conditional V5 sampling with whole-owner decoder compaction.

Use PackedWorkspace in the paired decoder's workspace cache. Model calls
shrink at the existing EOS checks. The sampler always sees 32 × 32 lanes,
including the final slab's padded owners. This is an eager implementation.
"""

from __future__ import annotations

import torch

from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.device import cuda_autocast
from scripts.aligned.stage1_guided_decode import CHUNK
from scripts.discovery.free_draw import BATCH, WIDTH, PairedWorkspace
from scripts.discovery.packed_cache import compact

BIN = 128 // WIDTH
ALL = tuple(range(BATCH))


def retained(owners: tuple[int, ...], finished: list[bool]) -> tuple[int, ...]:
    """Select old packed offsets, retaining the first retired owners as bin fillers."""
    live = sum(not finished[q] for q in owners)
    padding = -live % BIN
    keep = []
    for i, q in enumerate(owners):
        if not finished[q]:
            keep.append(i)
        elif padding:
            keep.append(i)
            padding -= 1
    return tuple(keep)


def lane_indices(owners: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Map packed rows to the original owner-major multinomial and output slots."""
    owner = torch.tensor(owners, dtype=torch.long).to(device, non_blocking=True)
    return (owner[:, None] * WIDTH + torch.arange(WIDTH, device=device)).flatten()


class _PackedGuided(GuidedDecodeWorkspace):
    def __init__(self, model, vocab, memory, mask, context, context_mask, trace):
        super().__init__(
            model,
            vocab,
            memory,
            mask,
            None,
            None,
            model.token_atoms,
            width=WIDTH,
            length=model.config.max_len,
            graph_chunk=CHUNK,
            ctx_mem=context,
            ctx_mask=context_mask,
            use_prior=False,
            compact_cross=True,
            grouped_cross=True,
        )
        self.trace = trace

    @torch.inference_mode()
    def sample_rounds(self, heavy, rounds, *, hydrogens=None):
        if rounds != 1 or hydrogens is not None or heavy.shape != (BATCH, self.remaining.shape[1]):
            raise ValueError("expected one conditional round and one heavy count vector per owner")
        self.reset(heavy)
        cache, owners = self.cond_cache, ALL
        lanes = logits = None
        steps = self.length - 1
        for start in range(0, steps, self.graph_chunk):
            if start:
                # One synchronization at the usual graph boundary. A hidden
                # final-slab duplicate can still extend the entire round.
                finished = self.done.view(BATCH, WIDTH).all(1).tolist()
                keep = retained(owners, finished)
                if not keep:
                    break
                if len(keep) < len(owners):
                    cache = compact(cache, keep, start)
                    owners = tuple(owners[i] for i in keep)
                    lanes = lane_indices(owners, self.token.device)
            self.trace.append(owners)
            count = min(self.graph_chunk, steps - start)
            if lanes is None:
                for _ in range(count):
                    self._body()
                continue
            with cuda_autocast(self.token.device, self.dtype, cache_enabled=False):
                for _ in range(count):
                    packed = self.forward_cond(
                        self.token.index_select(0, lanes), self.remaining.index_select(0, lanes), cache
                    )
                    if logits is None:
                        logits = packed.new_zeros((self.total, packed.shape[1]))
                    # Every omitted row is already done. cond_probs forces
                    # EOS and a zero score increment there on every step.
                    logits.index_copy_(0, lanes, packed)
                    cond, prior, probs = self.cond_probs(logits)
                    self.finish_sample(cond, prior, self._sample_tokens(probs))

        # The paired outer loop resets in place before concatenating rounds.
        # Each output must own its bytes, including when the model is on CPU.
        shape = (BATCH, WIDTH)
        ids = self.ids.view(*shape, self.length).to(device="cpu", dtype=torch.uint8)
        scores = self.score_cond.view(shape).to(device="cpu", copy=True)
        done = self.done.view(shape).to(device="cpu", copy=True)
        return ids, scores, torch.zeros_like(scores), done


class PackedWorkspace(PairedWorkspace):
    """Use the frozen per-round reseeding and output concatenation unchanged."""

    def __init__(self, model, vocab):
        super().__init__(model, vocab)
        self.trace: list[tuple[int, ...]] = []

    @torch.inference_mode()
    def update_memory(self, memory, mask, prior, prior_mask, context, context_mask):
        if prior is not None or prior_mask is not None or context is None or context_mask is None:
            raise ValueError("expected conditional V5 memory with context")
        if len(memory) != BATCH or len(context) != BATCH:
            raise ValueError("expected a full logical slab including padded owners")
        if self.inner is None:
            self.inner = _PackedGuided(
                self.model, self.vocab, memory, mask, context, context_mask, self.trace
            )
        else:
            self.inner.update_memory(memory, mask, None, None, context, context_mask)
