"""Acquisition-conditioned fragment contributions before a shared formula row."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.forward.kinetics import ADDUCT_CLASSES, INVALID, SpectrumTerms, adduct_tables
from casmi.kernels.gather import gather, segment_pool
from casmi.omni.contracts import OmniShape, QueryOut, StructureOut


def _log_weight(h: torch.Tensor, film: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    scale, shift = film.float().chunk(2, -1)
    h = h.float()
    changed = F.silu(h * (1 + .5 * scale) + shift) - F.silu(h)
    return 1.5 * ((changed * value.float()).sum(-1) / 1.5).tanh()


class FragmentPathways(nn.Module):
    """Low-rank nonlinear FiLM of each cleavage fragment by CE and adduct class.

    Each physical formula/acquisition pair receives the log-mean-exp of its fragments'
    scores. A mean avoids giving multiplicity an independent prior. That scalar moves the
    entire formula row before the kinetic normalizers. Carrier and isotope ratios within
    the row retain their learned native model. No query embedding, observed peak, library
    or domain enters this correction. Fragment states and matching geometry are fixed.
    """

    def __init__(self, d_model: int, adducts: tuple[str, ...], before_pooling: bool, width: int = 8):
        super().__init__()
        self.before_pooling = before_pooling
        self.fragment = nn.Linear(d_model, width)
        self.adduct = nn.Embedding(len(ADDUCT_CLASSES), 2 * width)
        self.energy = nn.Linear(3, 2 * width, bias=False)
        self.value = nn.Parameter(torch.zeros(width))
        self.register_buffer("adduct_class", torch.as_tensor(adduct_tables(adducts)["cls"], dtype=torch.long),
                             persistent=False)

    def _film(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        ce = b["u_ce"].float()
        known = torch.isfinite(ce)
        count = known.sum(1)
        mean = torch.where(known, ce, 0.).sum(1) / count.clamp_min(1)
        high = torch.where(known, ce, -torch.inf).amax(1)
        low = torch.where(known, ce, torch.inf).amin(1)
        span = torch.where(count > 0, high - low, 0.)
        energy = torch.stack([(mean / 50).clamp(0., 4.), (span / 50).clamp(0., 4.), (count > 0).float()], 1)
        cls = self.adduct_class[b["u_adduct"].long()]
        return self.energy(energy) + self.adduct(cls).to(energy.dtype)

    def forward(self, s: StructureOut, _q: QueryOut | None, b: dict[str, torch.Tensor],
                _v: dict[str, torch.Tensor], _shape: OmniShape) -> dict[str, torch.Tensor]:
        fragments = self.fragment(s.frag.detach())
        films = gather(self._film(b), b["inst_spec"].long())
        row_spec = b["row_spec"].long()
        valid_rows = b["spec_valid"][row_spec]
        if self.before_pooling:
            row = b["pair_row"].long()
            valid = valid_rows[row]
            h = gather(fragments, b["pair_frag"].long())
            log_weight = _log_weight(h, gather(films, row_spec[row], presorted=True).float().tanh(), self.value)
            values = torch.stack([torch.where(valid, log_weight.exp(), 0.), valid.float()], 1)
            pooled = segment_pool(values, row, row_spec.numel(), presorted=True)
            z, n = pooled.unbind(1)
            log_price = z.clamp_min(1e-20).log() - n.clamp_min(1).log()
            log_price = torch.where(n > 0, log_price, 0.)
        else:
            formula = b["slot_formula"].long()
            n_formula = b["formula_vec"].shape[0]
            live = formula < n_formula
            summed = segment_pool(torch.cat((fragments.float(), live[:, None].float()), 1), formula, n_formula)
            mean = summed[:, :-1] / summed[:, -1:].clamp_min(1)
            h = gather(mean, b["row_formula"].long())
            log_price = _log_weight(h, gather(films, row_spec, presorted=True).float().tanh(), self.value)
        return {"row_price": torch.where(valid_rows, log_price, 0.)[:, None]}


class FragmentEnergyPathways(nn.Module):
    """Trainable fragment FiLM at each native energy node, before formula log-mean-exp.

    The kinetic row keeps V4's item and isotope terms at initialization. Its learned correction marginalizes
    competing fragments at each energy before that node's item normalizer. Resolved and unknown energies both use
    the acquisition model and Q's live offsets. Gradients reach the fragment encoder, acquisition and Q.
    """

    def __init__(self, d_model: int, adducts: tuple[str, ...], width: int = 8):
        super().__init__()
        self.fragment = nn.Linear(d_model, width)
        self.adduct = nn.Embedding(len(ADDUCT_CLASSES), 2 * width)
        self.energy = nn.Linear(2, 2 * width, bias=False)
        self.value = nn.Parameter(torch.zeros(width))
        self.register_buffer("adduct_class", torch.as_tensor(adduct_tables(adducts)["cls"], dtype=torch.long),
                             persistent=False)

    def forward(self, frag: torch.Tensor, b: dict[str, torch.Tensor], spec: SpectrumTerms) -> torch.Tensor:
        # These axes already follow the same physical energy quadrature as the native emissions.
        axes = torch.stack((spec.u1, spec.u2), -1).asinh()
        films = self.energy(axes) + self.adduct(self.adduct_class[b["u_adduct"].long()])[:, None, :]
        inst = b["inst_spec"].long()
        row_spec = b["row_spec"].long()
        row = b["pair_row"].long()  # native expand sorts these pairs by formula row
        f = self.fragment(frag)
        h = gather(f, b["pair_frag"].long())
        at_instance = gather(films.float().tanh().to(f.dtype), inst)
        at_fragment = gather(at_instance, row_spec[row], presorted=True)
        weight = _log_weight(h[:, None, :], at_fragment, self.value)
        live = b["spec_valid"][row_spec[row]][:, None]
        values = torch.cat([torch.where(live, weight.exp(), 0.), live.float()], 1)
        z, n = segment_pool(values, row, row_spec.numel(), presorted=True).split([weight.shape[1], 1], dim=1)
        log_weight = z.clamp_min(1e-20).log() - n.clamp_min(1.).log()
        active = (n > 0) & (spec.log_pi[inst[row_spec]] > INVALID)
        return torch.where(active, log_weight, 0.)
