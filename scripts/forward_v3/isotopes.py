"""Split Forward-v3 ion logits over the native M, M+1, and M+2 matching rows."""

import torch
from torch import nn

from casmi.e2s.gpumatch import COL_CARRIER, columns
from casmi.forward.kinetics import INVALID, Emission, _Permute
from casmi.kernels.match_lik import match_likelihood


class IsotopeLikelihood(nn.Module):
    def __init__(self, adducts: tuple[str, ...]):
        super().__init__()
        self.emission = Emission(adducts)

    def isotope_logits(self, batch, logits):
        """Return native matching rows and their logits in mass order."""
        with torch.no_grad(), torch.autocast(logits.device.type, enabled=False):
            rows = self.emission.rows(batch)
            row_spec = batch["row_spec"].long()
            row_formula = batch["row_formula"].long()
            log_transmission = logits.new_zeros(row_spec.shape, dtype=torch.float32)
            log_share = self.emission.isotope_shares(batch, row_spec, row_formula, log_transmission, log_transmission)
            # Native geometry keeps the actual carrier's centroid when it splits
            # from the proton column. Condition each ion on the orders represented
            # for it so the chemical support change preserves its learned mass.
            carrier_only = rows["row_cols"][rows["iso_inv"]].reshape(-1, len(row_spec)).T == COL_CARRIER
            proton = columns(logits.device)[2] == 0
            # INVALID has exactly zero mass in float32 and keeps the matcher's
            # synthetic padding item finite when it selects a suppressed column.
            log_share = log_share.masked_fill(carrier_only[:, None, :] & proton[None, :, None], INVALID)
            log_share = log_share - log_share.logsumexp(-1, keepdim=True)
        values = (logits.float()[..., None] + log_share).permute(2, 0, 1).reshape(-1, logits.shape[1])
        return rows, _Permute.apply(values, rows["iso_perm"], rows["iso_inv"]).contiguous()

    def forward(self, batch, logits, gate, offset_ppm, log_sigma_ppm, log_sigma_abs, *, edges, hits, per_peak):
        rows, logits = self.isotope_logits(batch, logits)
        return match_likelihood(batch | rows, logits, gate, offset_ppm, log_sigma_ppm, log_sigma_abs,
                                edges=edges, hits=hits, per_peak=per_peak)
