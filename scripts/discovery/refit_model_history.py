"""Matched Spec2FP-v4 Stage A on the clean refit trunk, without historical inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import refit
from casmi.retrieval.spec2fp_window import Spec2FPv4Retriever
from scripts.discovery.refit_model_data import require

ARMS = ("v4_m2", "joint_m2", "v4_wide")
M2 = 2048
SAME = 48
CROSS = 16


class StageA(nn.Module):
    """Use the native v4 query heads, calibration and molecule projection.

    Only the pooled input width changes. Keep the original rank temperature,
    logit clamp and trainable mixture. There is no decoder or MACCS branch.
    """

    # These parameter-free methods operate on the selected native members below.
    tau_joint = Spec2FPv4Retriever.tau_joint
    alpha_nb = Spec2FPv4Retriever.alpha_nb
    nb_scale = Spec2FPv4Retriever.nb_scale
    encode_mol_fp = Spec2FPv4Retriever.encode_mol_fp
    project = refit.Inverse.project

    def __init__(self, bits, *, width=refit.WIDTH, hidden=refit.HIDDEN, middle=1024):
        super().__init__()
        trunk = refit.Inverse("bits", width=width, bits=bits, hidden=hidden)
        self.mass, self.encoder = trunk.mass, trunk.encoder
        self.fp_bits = bits
        # Construct just enough of the native retriever to instantiate both
        # readouts with head_in == hidden. Retain only the trained modules.
        template = Spec2FPv4Retriever(
            dict(
                d_model=hidden // 2,
                n_pool_queries=1,
                n_heads=1,
                n_layers=0,
                d_head_hidden=middle,
                d_joint_hidden=middle,
                d_joint=hidden,
                fp_bits=bits,
            )
        )
        self.head, self.spec_proj = template.head, template.spec_proj
        self.log_rank_scale = template.log_rank_scale
        self.log_tau_joint, self.raw_alpha_nb = template.log_tau_joint, template.raw_alpha_nb
        self.mol_m2_weight, self.mol_bias = template.mol_m2_weight, template.mol_bias
        # The deployed template initializes to zero for checkpoint loading.
        # c2c909d6c used N(0,1/64) for a fresh molecular projection.
        nn.init.normal_(self.mol_m2_weight, std=1 / 8)

    def spectrum(self, ids, weights):
        pooled = self.encoder(self.project(ids, F.dropout(weights, 0.12, self.training)))
        with torch.autocast(ids.device.type, enabled=False):
            logits = self.head(pooled.float())
            spec = F.normalize(self.spec_proj(pooled.float()), eps=1e-6)
        return logits, spec

    def score(self, logits, spec, bits):
        """Shared bank factorization of v4 score_candidates_fp_u8_components."""
        with torch.autocast(bits.device.type, enabled=False):
            if bits.dtype == torch.bfloat16:
                # Match the training path in c2c909d6c, including the bias
                # outside the reduced-precision product.
                u = F.linear(bits, self.mol_m2_weight.bfloat16()).float() + self.mol_bias
                mol = F.normalize(u, eps=1e-6)
            else:
                mol = self.encode_mol_fp(bits)
            raw = logits.clamp(-9.21, 9.21).to(bits.dtype)
            nb = self.nb_scale() * (raw @ bits.T).float()
            return self.tau_joint() * (spec @ mol.T) + self.alpha_nb() * nb


def build(arm):
    require(arm in ARMS, "unknown arm")
    if arm == "joint_m2":
        return refit.Inverse("joint", bits=M2)
    return StageA(M2 if arm == "v4_m2" else refit.BITS)


def losses(model, ids, weights, packed, shifts, valid, columns, swap):
    """Historical Stage-A supervision, with repeated candidates encoded once."""
    logits, spec = model.spectrum(ids, weights)
    bits = refit.unpack(packed, shifts).to(weights.dtype)
    scores = model.score(logits, spec, bits)
    present = columns >= 0
    ix = columns.long().clamp_min(0)
    true = ix[:, 0]
    bce = F.binary_cross_entropy_with_logits(logits, bits[true].float(), reduction="none").mean(1)
    rank = scores.gather(1, ix).masked_fill(~present, -1e9)
    cross = -rank.log_softmax(1)[:, 0]
    active = valid & present[:, 1:].any(1)

    # Permute queries, never the slate or the denominator. For padding the
    # first column is always valid and finite, with zero final weight.
    unrelated = scores[swap[:, None], ix].masked_fill(~present, -1e9)
    k = present.sum(1).float()
    flat = unrelated.log_softmax(1).masked_fill(~present, 0)
    kl = (-flat.sum(1) / k - k.log()).clamp_min(0)
    distinct = active & (packed[true] != packed[true[swap]]).any(1)

    def mean(value, live):
        return (value * live).sum() / live.sum().clamp_min(1)

    bce, cross, kl = mean(bce, valid), mean(cross, active), mean(kl, distinct)
    return torch.stack((64 * bce + 1.5 * cross + 0.15 * kl, bce, cross, kl))


class Neighborhood:
    """Fit-only formula and neutral-mass windows in one sorted index."""

    def __init__(self, group, mass):
        require(
            group.shape == mass.shape and group.ndim == 1 and np.isfinite(mass).all() and (mass > 0).all(),
            "invalid fit compounds",
        )
        self.order = np.lexsort((group, mass))
        m = mass[self.order]
        g = group[self.order]
        start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        size = np.diff(np.r_[start, len(group)])
        require(
            len(start) == len(np.unique(group)) and np.array_equal(m, np.repeat(m[start], size)),
            "formula mass mismatch",
        )
        self.own = np.argsort(self.order)
        self.first = np.repeat(start, size)[self.own]
        self.after = np.repeat(start + size, size)[self.own]
        width = np.maximum(mass * 20e-6, 0.005)
        sparse = m.searchsorted(mass + width, "right") - m.searchsorted(mass - width) < CROSS
        width[sparse] = np.maximum(mass[sparse] * 100e-6, 0.05)
        self.low = m.searchsorted(mass - width)
        self.high = m.searchsorted(mass + width, "right")
        self.high[mass <= 20] = self.after[mass <= 20]
        self.low[mass <= 20] = self.first[mass <= 20]

    def draw(self, rows, rng):
        """Cycle a random starting point through each interval, skipping one forbidden range."""

        def ring(lo, hi, skip, after, k):
            size = hi - lo - (after - skip)
            first = (rng.random(len(rows)) * size).astype(int)
            step = np.arange(k)
            pos = lo[:, None] + (first[:, None] + step) % np.maximum(size[:, None], 1)
            pos += (pos >= skip[:, None]) * (after - skip)[:, None]
            live = step < size[:, None]
            return np.where(live, self.order[np.where(live, pos, 0)], -1)

        own = self.own[rows]
        first, after = self.first[rows], self.after[rows]
        same = ring(first, after, own, own + 1, SAME)
        cross = ring(self.low[rows], self.high[rows], first, after, CROSS)
        return np.column_stack((rows, same, cross))


@dataclass(frozen=True)
class Schedule:
    pool: np.ndarray
    columns: np.ndarray
    swap: np.ndarray
    stats: dict


def schedule(group, mass, rows, live):
    """Deduplicate every minibatch's queried molecules before accelerator transfer."""
    index = Neighborhood(group, mass)
    rng = np.random.default_rng(37883)
    codes = np.empty((*rows.shape, 1 + SAME + CROSS), np.int16)
    swap = np.empty(rows.shape, np.int64)
    remap = np.empty(len(group) + 1, np.int32)
    used = np.empty(len(group) + 1, bool)
    batches = []
    for epoch, order in enumerate(rows):
        for j, (batch, mask) in enumerate(zip(order, live, strict=True)):
            shuffled = rng.permutation(np.flatnonzero(mask))
            swap[epoch, j] = np.arange(len(mask))
            swap[epoch, j, shuffled] = np.roll(shuffled, 1)
            slate = index.draw(batch, rng)
            slate[~mask, 1:] = -1
            used.fill(False)
            used[slate] = True
            pool = np.flatnonzero(used[:-1]).astype(np.int32)
            require(len(pool) < 32768, "invalid compact address")
            batches.append(pool)
            remap[-1] = -1
            remap[pool] = np.arange(len(pool))
            codes[epoch, j] = remap[slate]
    size = np.array(list(map(len, batches)))
    stride = int((size.max() + 63) // 64 * 64)
    table = np.zeros((len(batches), stride), dtype=np.int32)
    for dest, values in zip(table, batches, strict=True):
        dest[: len(values)] = values
    stats = dict(
        mean_pool=float(size.mean()),
        max_pool=int(size.max()),
        stride=stride,
        same=int(np.count_nonzero(codes[..., 1 : 1 + SAME] >= 0)),
        cross=int(np.count_nonzero(codes[..., 1 + SAME :] >= 0)),
    )
    return Schedule(table.reshape(*rows.shape[:2], stride), codes, swap, stats)
