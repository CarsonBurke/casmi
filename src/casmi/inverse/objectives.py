"""Static supervised inverse objectives and the shared SIGReg primitive.

The legacy unweighted SIGReg path deliberately retains its operation/RNG order.
Supervised SIGReg is a soft sketched regularizer, not a full-rank guarantee: the
current linear projection heads and finite owned groups impose rank ceilings.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

SUPERVISED_STATS = [
    "iso_loss",
    "iso_acc",
    "csls_coverage",
    "sigreg_spec",
    "sigreg_mol",
    "sigreg_residual",
    "iso_coverage",
    "residual_groups",
    "total_loss",
]


class SIGReg(nn.Module):
    """Epps-Pulley sketches; unweighted pretraining or masked supervised features."""

    def __init__(self, slices: int, knots: int = 17):
        super().__init__()
        if slices < 1 or knots < 2:
            raise ValueError("SIGReg needs positive slices and at least two knots")
        self.slices = slices
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("w", w * phi)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Keep these operations exactly aligned with historical pretraining.
        a = torch.randn(z.shape[-1], self.slices, device=z.device)
        a = a / a.norm(dim=0)
        x = (z @ a)[..., None] * self.t
        err = (x.cos().mean(0) - self.phi).square() + x.sin().mean(0).square()
        return (err @ self.w * z.shape[0]).mean()

    def weighted(
        self, z: torch.Tensor, weights: torch.Tensor, directions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Standardize with weighted moments, then use weighted ECF means.

        Weights are nonnegative data masks, not learned gates. Effective sample
        count is W²/sum(w²); binary masks recover the valid slot count. Constant
        valid features remain observations with positive discrepancy, rather than
        being dropped. Exactly collapsed features can still be stationary points.
        """
        with torch.autocast(z.device.type, enabled=False):
            features = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
            return self._weighted(features, weights, directions)

    def _weighted(self, z, weights, directions):
        if z.ndim != 2 or weights.shape != z.shape[:1]:
            raise ValueError("SIGReg expects (N,D) features and (N,) weights")
        x, safe, w, total = weighted_standardize(z, weights)
        a = directions
        if a is None:
            a = torch.randn(z.shape[-1], self.slices, device=z.device)
            a = a / a.norm(dim=0)
        elif a.shape != (z.shape[-1], self.slices):
            raise ValueError("SIGReg direction shape disagrees with features/slices")
        phase = (x @ a.to(x.dtype))[..., None] * self.t
        cosine = (phase.cos() * w[:, None, None]).sum(0) / total
        sine = (phase.sin() * w[:, None, None]).sum(0) / total
        err = (cosine - self.phi).square() + sine.square()
        sumsq = w.square().sum()
        neff = w.sum().square() / torch.where(sumsq > 0, sumsq, torch.ones_like(sumsq))
        loss = (err @ self.w.to(err.dtype) * neff).mean()
        return torch.where((w > 0).sum() >= 2, loss, safe.sum() * 0)


def weighted_standardize(z: torch.Tensor, weights: torch.Tensor):
    """Static masked standardization; invalid NaNs never enter arithmetic."""
    w = weights.to(dtype=z.dtype)
    valid = w > 0
    safe = torch.where(valid[:, None], z, torch.zeros_like(z))
    mass = w.sum()
    total = torch.where(mass > 0, mass, torch.ones_like(mass))
    mean = (safe * w[:, None]).sum(0) / total
    centered = torch.where(valid[:, None], safe - mean, torch.zeros_like(safe))
    variance = (centered.square() * w[:, None]).sum(0) / total
    standardized = centered * variance.clamp_min(1e-4).rsqrt()
    return standardized, safe, w, total


def retrieval_masks(batch: dict[str, torch.Tensor], B: int, M: int):
    if B < 1 or M < 2 or (M - 1) % B:
        raise ValueError("inverse layout must be M=B*C+1")
    C = (M - 1) // B
    target = torch.arange(B, device=batch["mol_valid"].device) * C
    positive = torch.arange(M, device=target.device)[None, :] == target[:, None]
    valid = batch["mol_valid"]
    counted = batch["spec_valid"] & valid[target]
    eligible = valid[None, :] & ((batch["mol_hash"][None, :] != batch["target_hash"][:, None]) | positive)
    return C, target, positive, counted, eligible


def adjusted_logits(logits: torch.Tensor, batch: dict[str, torch.Tensor], alpha: float = 0.0, topk: int = 0):
    """Differentiable column correction before exclusions, with whole-row fallback.

    Reference rows exclude the owning anchor for every role, invalid pairs and
    metric equivalents. At alpha=1 nonempty hubs cancel arbitrary column shifts
    in both value and gradient. Raw-fallback rows are explicitly outside that
    invariance claim. Dummy columns do not participate in row admission.
    """
    B, M = logits.shape
    C, _, _, counted, eligible = retrieval_masks(batch, B, M)
    if topk < 0:
        raise ValueError("csls_topk must be nonnegative")
    if alpha == 0:
        return logits, torch.zeros_like(counted), torch.zeros(M, device=logits.device, dtype=torch.long)
    owner = torch.arange(M, device=logits.device) // C
    references = (
        counted[:, None]
        & batch["mol_valid"][None, :]
        & (torch.arange(B, device=logits.device)[:, None] != owner[None, :])
        & (batch["target_hash"][:, None] != batch["mol_hash"][None, :])
        & logits.isfinite()
    )
    count = references.sum(0)
    if topk:
        selected = logits.masked_fill(~references, -torch.inf).topk(min(topk, B), dim=0).values
        finite = selected.isfinite()
        hub = torch.where(finite, selected, torch.zeros_like(selected)).sum(0) / finite.sum(0).clamp_min(1)
    else:
        hub = torch.where(references, logits, torch.zeros_like(logits)).sum(0) / count.clamp_min(1)
    corrected_rows = counted & ~(eligible & (count[None, :] == 0)).any(1)
    corrected = torch.where(corrected_rows[:, None], logits - alpha * hub, logits)
    return corrected, corrected_rows, count


def owned_formula_mask(batch: dict[str, torch.Tensor], B: int, C: int) -> torch.Tensor:
    """Owned same-formula metric identities, one representative per identity."""
    formula = batch["mol_formula"][: B * C].view(B, C, -1)
    hashes = batch["mol_hash"][: B * C].view(B, C)
    slots = torch.arange(C, device=hashes.device)
    eligible = (
        batch["mol_valid"][: B * C].view(B, C)
        & (formula == formula[:, :1]).all(-1)
        & formula[:, :1].ne(0).any(-1)
        & ((hashes != batch["target_hash"][:, None]) | (slots[None, :] == 0))
    )
    earlier = slots[None, :] < slots[:, None]
    duplicate = ((hashes[:, :, None] == hashes[:, None, :]) & earlier[None, :, :] & eligible[:, None, :]).any(
        -1
    )
    return eligible & ~duplicate


def _classification(logits, eligible, target, counted):
    masked = logits.masked_fill(~eligible, -torch.inf)
    safe = torch.where(counted[:, None], masked, torch.zeros_like(masked))
    ce = F.cross_entropy(safe, target, reduction="none")
    w = counted.to(logits.dtype) / counted.sum().clamp_min(1)
    return (w * ce).sum(), (w * (safe.argmax(1) == target)).sum()


def owned_residuals(raw: torch.Tensor, mask: torch.Tensor):
    B, C = mask.shape
    values = raw[: B * C].view(B, C, -1)
    safe = torch.where(mask[:, :, None], values, torch.zeros_like(values))
    count = mask.sum(1)
    mean = safe.sum(1) / count[:, None].clamp_min(1)
    eligible = mask & (count[:, None] >= 2)
    residual = torch.where(eligible[:, :, None], safe - mean[:, None, :], torch.zeros_like(safe))
    return residual.flatten(0, 1), eligible.flatten(), (count >= 2).sum()


def supervised_contrastive_loss(
    out,
    scale,
    batch,
    cross_weight,
    *,
    iso_infonce_weight=0.0,
    csls_alpha=0.0,
    csls_topk=0,
    sigreg_weight=0.0,
    sigreg=None,
):
    B, M = out["spec"].shape[0], out["mol"].shape[0]
    C, target, positive, counted, eligible = retrieval_masks(batch, B, M)
    with torch.autocast("cuda", enabled=False):
        spec = torch.where(counted[:, None], out["spec"].float(), torch.zeros_like(out["spec"].float()))
        mol = torch.where(
            batch["mol_valid"][:, None], out["mol"].float(), torch.zeros_like(out["mol"].float())
        )
        logits = scale * spec @ mol.T
    logits, corrected, _ = adjusted_logits(logits, batch, csls_alpha, csls_topk)
    # Positive is admitted even for a dropped row; that row is made finite before CE.
    bi, acc = _classification(logits, eligible | positive, target, counted)
    stats, loss = [bi, acc], bi
    if "cross" in out:
        own = batch["mol_valid"][: B * C].view(B, C)
        zero = torch.zeros(B, device=logits.device, dtype=torch.long)
        cross_mask = own | (torch.arange(C, device=logits.device)[None, :] == 0)
        cross_ce, cross_acc = _classification(out["cross"].float(), cross_mask, zero, counted)
        stats += [cross_ce, cross_acc]
        loss = loss + cross_weight * cross_ce
    zero = logits.sum() * 0
    iso_loss, iso_acc = zero, zero
    mask = None
    iso_counted = torch.zeros_like(counted)
    if iso_infonce_weight or sigreg_weight:
        mask = owned_formula_mask(batch, B, C)
        # A dropped anchor spectrum cannot supply a residual group either.
        mask = mask & counted[:, None]
    if iso_infonce_weight:
        own_idx = target[:, None] + torch.arange(C, device=target.device)[None, :]
        own_logits = logits.gather(1, own_idx)
        iso_counted = counted & mask[:, 0] & (mask.sum(1) >= 2)
        iso_loss, iso_acc = _classification(own_logits, mask, torch.zeros_like(target), iso_counted)
        loss = loss + iso_infonce_weight * iso_loss
    sig_spec, sig_mol, sig_resid, groups = zero, zero, zero, zero
    if sigreg_weight:
        if sigreg is None:
            raise ValueError("enabled SIGReg needs a shared SIGReg instance")
        residuals, residual_mask, group_count = owned_residuals(out["mol_raw"].float(), mask)
        sig_spec = sigreg.weighted(out["spec_raw"].float(), counted.float())
        paired_mols = (
            torch.cat([counted[:, None].expand(B, C).reshape(-1), counted.new_zeros(1)]) & batch["mol_valid"]
        )
        sig_mol = sigreg.weighted(out["mol_raw"].float(), paired_mols.float())
        sig_resid = sigreg.weighted(residuals, residual_mask.float())
        groups = group_count.to(logits.dtype)
        # Three fixed, candidate-slot-weighted, N_eff-scaled components; no silent retuning.
        loss = loss + sigreg_weight * (sig_spec + sig_mol + sig_resid) / 3
    coverage = corrected.sum().to(logits.dtype) / counted.sum().clamp_min(1)
    iso_coverage = iso_counted.sum().to(logits.dtype) / counted.sum().clamp_min(1)
    return loss, torch.stack(
        stats + [iso_loss, iso_acc, coverage, sig_spec, sig_mol, sig_resid, iso_coverage, groups, loss]
    )


def negative_probability_mass(logits, batch):
    """Parent-CE logit-gradient mass, not parameter-gradient/capacity attribution."""
    B, M = logits.shape
    C, target, positive, counted, eligible = retrieval_masks(batch, B, M)
    safe = torch.where(
        counted[:, None], logits.masked_fill(~(eligible | positive), -torch.inf), torch.zeros_like(logits)
    )
    probability = safe.softmax(1)
    formula = batch["mol_formula"]
    same = (formula[None, :, :] == formula[target, None, :]).all(-1)
    owned = (
        torch.arange(M, device=logits.device)[None, :] // C == torch.arange(B, device=logits.device)[:, None]
    )
    negative = eligible & ~positive
    weights = counted.to(logits.dtype) / counted.sum().clamp_min(1)
    masks = {
        "positive": positive,
        "owned_same_formula": negative & owned & same,
        "other_owner_same_formula": negative & ~owned & same,
        "different_formula": negative & ~same,
        "negative_total": negative,
    }
    return {name: (weights * (probability * mask).sum(1)).sum() for name, mask in masks.items()}


def singular_participation(z, weights):
    """Requested normalized singular participation, not covariance PR or entropy."""
    z = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
    _, safe, w, total = weighted_standardize(z, weights)
    centered = torch.where((w > 0)[:, None], safe - (safe * w[:, None]).sum(0) / total, 0)
    singular = torch.linalg.svdvals(centered * w.sqrt()[:, None])
    return singular.sum().square() / (z.shape[1] * singular.square().sum().clamp_min(1e-20))


def bit_frequencies(packed: torch.Tensor, chunk: int = 1 << 14) -> torch.Tensor:
    """Each bit's frequency over the rows of a packed little-endian bit table, unpacked a chunk of rows at a time
    (a quarter million rows unpacked whole are 2 GB of float32)."""
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    total = torch.zeros(packed.shape[1] * 8, dtype=torch.float64, device=packed.device)
    for i in range(0, len(packed), chunk):
        total += ((packed[i : i + chunk, :, None] >> shifts) & 1).flatten(-2).sum(0, dtype=torch.float64)
    return (total / max(len(packed), 1)).float()


class BitHead(nn.Module):
    """An auxiliary head on the spectrum embedding: the switch fingerprint (`casmi.generate.switch.fingerprint`,
    `bits` x 8 bits, packed little-endian as numpy's `packbits(..., bitorder="little")`) of each spectrum's structure,
    looked up by the structure's metric-key hash (`target_hash`) in a table held on the device, so the step stays one
    static graph. The probe of the encoder yardstick (`scripts/inverse2/yardstick`) reads the same embedding with this
    architecture; here the loss reaches the encoder. Output weights start at zero and the bias at the table's bit
    frequencies, so the head starts at the frequency prior and the encoder's first gradients are the prior's.

    `hashes`: (n,) int64, ascending and distinct; `packed`: (n, bits / 8) uint8."""

    def __init__(self, hashes: torch.Tensor, packed: torch.Tensor, d_embed: int, hidden: int = 1024):
        super().__init__()
        if hashes.ndim != 1 or packed.shape[0] != len(hashes) or not bool((hashes[1:] > hashes[:-1]).all()):
            raise ValueError("bit head: hashes ascending and distinct, one packed row each")
        self.register_buffer("hashes", hashes.long(), persistent=False)
        self.register_buffer("packed", packed.to(torch.uint8), persistent=False)
        self.register_buffer("shifts", torch.arange(8, dtype=torch.uint8), persistent=False)
        n_bits = packed.shape[1] * 8
        self.net = nn.Sequential(nn.Linear(d_embed, hidden), nn.GELU(), nn.Linear(hidden, n_bits))
        with torch.no_grad():
            p = bit_frequencies(packed).clamp(1e-4, 1 - 1e-4)
            self.net[-1].weight.zero_()
            self.net[-1].bias.copy_(torch.log(p / (1 - p)))

    def unpack(self, packed: torch.Tensor) -> torch.Tensor:
        """(rows, bits) 0/1 uint8 of packed rows: bit b at byte b // 8, bit b % 8."""
        return ((packed[..., None] >> self.shifts) & 1).flatten(-2)

    def targets(self, target_hash: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(bits per spectrum as float, whether its structure is in the table)."""
        at = torch.searchsorted(self.hashes, target_hash).clamp(max=len(self.hashes) - 1)
        return self.unpack(self.packed[at]).float(), self.hashes[at] == target_hash

    def covers(self, hashes: torch.Tensor) -> float:
        """The share of `hashes` the table has bits for."""
        return float(self.targets(hashes)[1].float().mean()) if len(hashes) else 0.0

    def forward(self, spec: torch.Tensor, target_hash: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
        """The mean binary cross-entropy over bits and over the counted spectra whose structure has bits (0 if none)."""
        y, found = self.targets(target_hash)
        with torch.autocast(spec.device.type, enabled=False):
            bce = F.binary_cross_entropy_with_logits(self.net(spec.float()), y, reduction="none").mean(1)
        w = (counted & found).float()
        return (w * bce).sum() / w.sum().clamp(min=1)
