"""Append measured-window V5 formula routes to a LiveWriter's native schedule.

Supply an already authenticated LiveWriter and a reusable FormulaIndex. This
adapter never reads weights, answer tables or cached proposals. The caller
allocates separate draws for extras and preserves the native route budgets.
"""

from __future__ import annotations

from functools import cached_property
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from casmi.aligned.writer import FORMULA_COUNT_CAP as CAP
from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.device import cuda_autocast, inference_autocast_dtype
from casmi.v33 import live_writer as live
from scripts.discovery.open_formulas import FormulaIndex


class Menu(NamedTuple):
    measured: float
    routes: np.ndarray
    n_native: int
    in_bank: np.ndarray
    extra_scored: int


def _counts(rows):
    x = np.asarray(rows)
    if (
        x.ndim != 2
        or x.shape[1] != len(ELEMENTS)
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or (x >= CAP).any()
    ):
        raise ValueError("formula counts outside the head vocabulary")
    return np.ascontiguousarray(x, dtype=np.int16)


def _finite(values):
    result = values.cpu().numpy()
    if not np.isfinite(result).all() or (result > 0).any():
        raise ValueError("invalid formula log probabilities")
    return result


class JointScore:
    """One query inside the caller's inference and V5 autocast contexts.

    Native routes use the original full head and FP32 reduction. Additional
    routes use a fixed P(C,H) table plus conditional log probabilities for
    the remaining elements. Both extra-route searches use the same score.
    """

    def __init__(self, writer: live.LiveWriter, source):
        self.writer = writer
        self.device = writer.device
        self.head = writer.model.formula_head
        if self.head is None or writer.model.training or ELEMENTS[:2] != ("C", "H"):
            raise ValueError("expected a V5 FormulaHead in evaluation mode")
        self.donors = live._donors(source, writer.bank)
        ev, ctx, self.mass = writer._evidence(source, self.donors)
        self.evidence = ev | ctx
        self.measured = self.mass.item()
        self.extra_scored = 0

    @cached_property
    def memory(self):
        dummy = torch.zeros((1, len(ELEMENTS)), dtype=torch.long, device=self.device)
        return self.writer.model.encode_blind_for_formula(dummy, self.evidence, blind_mass=self.mass)

    def joint_lp(self, rows):
        """Native FP32 scoring for a full bank block. No target clipping."""
        counts = torch.as_tensor(_counts(rows), device=self.device)
        n = len(counts)
        if not n:
            return np.empty(0, np.float32)
        mem, mask = self.memory
        logits = self.head(counts, mem.expand(n, -1, -1), mask.expand(n, -1))
        losses = F.cross_entropy(logits.float().flatten(0, 1), counts.long().flatten(), reduction="none")
        return _finite(-losses.view(n, -1).sum(-1))

    def native(self):
        """Retain original bank indices for ties and repeat the last available route."""
        bank = self.writer.bank
        ids = live._window(bank.formula_mass, self.measured)
        counts = _counts(bank.formula_counts[ids])
        if not len(ids):
            return counts
        width = len(live._DRAWS)
        order = np.lexsort((ids, -self.joint_lp(counts))) if len(ids) > 1 else [0]
        menu = {}
        for i in order:
            menu[counts[i].tobytes()] = i
            if len(menu) == width:
                break
        chosen = list(menu.values())
        return counts[chosen + [chosen[-1]] * (width - len(chosen))]

    @cached_property
    def _projected(self):
        # The evidence is the same for every candidate. Project once per
        # layer before broadcasting over candidates, including later blocks.
        memory, mask = self.memory
        mem = self.head.mem_proj(memory[:, mask[0]])
        pairs = []
        for block in self.head.blocks:
            kv = block.cross_kv(mem).view(1, mem.shape[1], 2, block.heads, block.hd)
            k, v = kv.permute(2, 0, 3, 1, 4)
            pairs.append((F.rms_norm(k, (block.hd,)).to(v.dtype), v))
        return pairs

    def _logits(self, counts, begin):
        """FormulaBlock with preprojected cross-attention and a selected output suffix."""
        n, length = counts.shape
        bos = counts.new_full((n, 1), CAP)
        inp = torch.cat((bos, counts[:, :-1]), dim=1)
        x = self.head.count_emb(inp) + self.head.elem_pos(torch.arange(length, device=self.device))
        for block, (mk, mv) in zip(self.head.blocks, self._projected, strict=True):
            shape = (n, length, block.heads, block.hd)
            qkv = block.qkv(block.ln1(x)).view(n, length, 3, block.heads, block.hd)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            q, k = (F.rms_norm(z, (block.hd,)).to(v.dtype) for z in (q, k))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + block.out(a.transpose(1, 2).reshape_as(x))
            qc = block.cross_q(block.ln_cross(x)).view(shape).transpose(1, 2)
            qc = F.rms_norm(qc, (block.hd,)).to(mv.dtype)
            ac = F.scaled_dot_product_attention(qc, mk.expand(n, -1, -1, -1), mv.expand(n, -1, -1, -1))
            x = x + block.cross_out(ac.transpose(1, 2).reshape_as(x))
            x = x + block.ffn(block.ln2(x))
        return self.head.output(self.head.norm(x[:, begin:])).float()

    @cached_property
    def prefix_lp(self):
        """Full table of log P(C,H) from two causal positions per carbon value."""
        counts = torch.zeros((CAP, 2), dtype=torch.long, device=self.device)
        counts[:, 0] = torch.arange(CAP, device=self.device)
        lp = self._logits(counts, 0).log_softmax(-1).double()
        result = _finite(lp[0, 0, :, None] + lp[:, 1])
        result.flags.writeable = False
        return result

    def tail_lp(self, rows):
        return self._tail_lp(_counts(rows))

    def _tail_lp(self, rows):
        counts = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        if not len(counts):
            return np.empty(0, np.float64)
        logits = self._logits(counts, 2)
        losses = F.cross_entropy(logits.flatten(0, 1), counts[:, 2:].flatten(), reduction="none")
        self.extra_scored += len(counts)
        return _finite(-losses.view(len(counts), -1).sum(-1, dtype=torch.float64))

    def __call__(self, rows):
        x = _counts(rows)
        return self.prefix_lp[x[:, 0], x[:, 1]] + self._tail_lp(x)


def _in_bank(bank, counts):
    # The loader validates mass agreement to 1e-7 Da. The mass index
    # narrows the lookup only. Equality always uses every count.
    mass = counts @ ELEMENT_MASSES
    lo = bank.formula_mass.searchsorted(mass - 1e-6)
    hi = bank.formula_mass.searchsorted(mass + 1e-6, side="right")
    return np.array(
        [(bank.formula_counts[a:b] == x).all(1).any() for a, b, x in zip(lo, hi, counts, strict=True)],
        dtype=bool,
    )


def plans(writer: live.LiveWriter, rows, index: FormulaIndex | None, *, extra, score_batch, bounded):
    """Share the acquisition and donor search with an optional token sampler."""
    if type(extra) is not int or extra < 0 or type(score_batch) is not int or score_batch <= 0:
        raise ValueError("expected a nonnegative extra count and positive score batch")
    if extra and not isinstance(index, FormulaIndex):
        raise ValueError("a FormulaIndex is required for extra routes")
    if type(bounded) is not bool or (extra and index.max_count >= CAP):
        raise ValueError("invalid search mode or formula bounds outside the head vocabulary")
    dtype = inference_autocast_dtype(writer.device, fp32=writer.device.type == "cpu")
    for uid, scans in live._groups(rows, writer.adducts, writer.cfg.spectra):
        with torch.inference_mode(), cuda_autocast(writer.device, dtype):
            source = live._acquire(scans, writer.adducts, writer.vocab, writer.cfg.peaks)
            score = JointScore(writer, source)
            native = score.native()
            if not extra or not len(native):
                routes = native
            elif bounded:
                routes = index.augment_bounded(
                    score.measured,
                    native,
                    extra=extra,
                    prefix_lp=score.prefix_lp,
                    tail_lp=score.tail_lp,
                    score_batch=score_batch,
                )
            else:
                routes = index.augment(
                    score.measured, native, extra=extra, score=score, chunk_size=score_batch
                )
            present = np.ones(len(routes), dtype=bool)
            if len(routes) > len(native):
                present[len(native) :] = _in_bank(writer.bank, routes[len(native) :])
            routes.flags.writeable = present.flags.writeable = False
            menu = Menu(score.measured, routes, len(native), present, score.extra_scored)
            donors = score.donors
            del score
        yield uid, source, donors, menu


def score_stream(
    writer: live.LiveWriter, rows, index: FormulaIndex, *, extra, score_batch=128, bounded=False
):
    """Yield (molecule_id, Menu) in raw acquisition order. No token sampling."""
    for uid, _, _, menu in plans(writer, rows, index, extra=extra, score_batch=score_batch, bounded=bounded):
        yield uid, menu
