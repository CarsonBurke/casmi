"""Fresh PathIon law and donor-centred slate relative density scorer."""

from __future__ import annotations

import math

import torch
from torch import nn

from casmi.data.domains import DOMAINS
from casmi.e2s import gpumatch
from casmi.forward.model import INDEX_FIELDS, ConditionEncoder, ForwardConfig
from casmi.forward.path_ion import PathIonEmission
from casmi.forward.readout import Readout, peak_features
from casmi.kernels.match_lik import match_likelihood
from casmi.omni import objective
from casmi.omni.contracts import Scores, cell_sum, units
from casmi.omni.structure import FragmentEncoder


def peak_marks(mz, weight, precursor, base, count):
    """Four physical descriptors at a peak, with sqrt-intensity likelihood weights."""
    return torch.stack((
        mz / precursor.clamp_min(1),
        (precursor - mz) / 100,
        (weight / base.clamp_min(1e-20)).square(),
        count.float().log1p() / math.log(129),
    ), -1).float()


class PathIonScorer(nn.Module):
    def __init__(self, n_adducts):
        super().__init__()
        cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, ffn_mult=2,
                            n_adducts=n_adducts, library=False)
        self.structure = FragmentEncoder(cfg)
        self.condition = ConditionEncoder(cfg)
        self.path_ion = PathIonEmission(64, 64, 5, 32)
        h, loss, carrier = gpumatch.columns("cpu", dtype=torch.float32)
        self.register_buffer("transition", torch.stack((h / 3, h.abs() / 3, loss / 2,
                                                        carrier, carrier * h / 3), -1))
        self.offset_ppm = nn.Parameter(torch.zeros(len(DOMAINS), 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((len(DOMAINS),), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(5e-4)))
        self.readout = Readout(hidden=32)
        nn.init.zeros_(self.readout.h[-1].weight)
        nn.init.zeros_(self.readout.h[-1].bias)
        nn.init.zeros_(self.readout.a)
        nn.init.zeros_(self.path_ion.noise.weight)
        nn.init.constant_(self.path_ion.noise.bias, -1.2)

    def correction(self, density, best, reach, descriptors, weight):
        features = peak_features(density, best, reach, descriptors)
        return self.readout.h(features).squeeze(-1).float() * weight

    def emit(self, v, shape, hits, ce_mask=None):
        batch, x = gpumatch.expand(v, shape)
        batch = {k: a.long() if k in INDEX_FIELDS else a for k, a in batch.items()}
        frag, _ = self.structure(batch)
        ce = x["u_ce"] if ce_mask is None else x["u_ce"].masked_fill(ce_mask[:, None], torch.nan)
        with torch.autocast(frag.device.type, enabled=False):
            condition = self.condition(x["u_adduct"], x["u_lib"], x["u_domain"],
                                       (x["u_charge"] > 0).long(), ce, x["u_pmz"].float())
        scan = x["inst_spec"][batch["row_spec"]]
        row_logits = self.path_ion.packed_rates(
            frag, condition, self.transition, batch["pair_frag"], batch["pair_row"], scan,
        )
        noise = self.path_ion.noise(condition).float().squeeze(-1)
        gate = 6 * torch.tanh(noise[x["inst_spec"]] / 6)
        out = match_likelihood(
            batch | x, row_logits, gate, self.offset_ppm, self.log_sigma_ppm,
            self.log_sigma_abs, edges=shape.edges, hits=hits, peak_signal=True,
        )
        return out, batch, x

    def scan_readout(self, v, shape, out, batch, x):
        inst, peak = batch["peak_spec"], x["peak_u"]
        cells = v["i_cell"][inst]
        active = (cells < shape.cells) & batch["spec_valid"][inst]
        density = out["peak_signal"] + batch["log_range"][inst]
        # Packed distinct peaks are indexed by (owner query, physical scan,
        # peak ordinal). NLL-only scans and padding do not enter slate context.
        sentinel = torch.arange(len(peak), device=peak.device) % 256 + shape.upeaks
        group = torch.where(active, peak, sentinel)
        n = shape.upeaks + 256
        best = density.new_full((n,), -torch.inf).scatter_reduce(0, group, density, reduce="amax")
        reached = density.new_zeros(n).index_add(0, group, density.isfinite().float())
        count = density.new_zeros(n).index_add(0, group, active.float())
        up_spec = x["up_spec"].clamp(max=shape.uspectra - 1)
        w = x["up_w"]
        base = w.new_zeros(shape.uspectra).scatter_reduce(0, up_spec, w, reduce="amax")
        mark = peak_marks(x["up_mz"].float(), w, x["u_pmz"][up_spec].float(),
                          base[up_spec], x["u_peaks"][up_spec])
        term = self.correction(density, best[group], reached[group] / count[group].clamp_min(1),
                               mark[peak], torch.where(active, batch["peak_w"], 0.))
        return torch.zeros_like(out["spec_ll"]).index_add(0, inst, term)


class PathIonStep(nn.Module):
    """Use the signed V4 unit, positive-scan and crossed donor grids unchanged."""

    def __init__(self, model, shape, hits):
        super().__init__()
        self.net, self.shape, self.hits = model, shape, hits

    def forward(self, v, ce_missing):
        out, batch, x = self.net.emit(v, self.shape, self.hits, ce_missing)
        ll = out["spec_ll"]
        change = self.net.scan_readout(v, self.shape, out, batch, x)
        sh = self.shape
        unit = units(v, sh)
        cell = v["i_cell"].long()
        member = (cell // sh.cands).clamp(max=sh.units * sh.members - 1)
        truth = (cell < sh.cells) & (cell % sh.cands == unit.truth.flatten()[member])
        positive = batch["spec_valid"] & (v["i_nll"].bool() | truth)
        nll = objective.nll(ll, positive) / positive.sum().clamp_min(1)
        dims = (sh.units, sh.members, sh.cands)

        def grid(values):
            return cell_sum(values, cell, sh.cells).view(dims)

        scores = Scores(grid(self.net.readout.a.exp() * ll), grid(batch["spec_valid"].float()), grid(change))
        rank = objective.matching(scores, unit)
        n = rank["units"].clamp_min(1)
        loss = nll + (.65 * rank["ce"] + .35 * rank["qce"] + .20 * rank["gauge"]) / n
        metrics = torch.stack((loss.detach(), nll.detach(), rank["ce"].detach() / n,
                               rank["qce"].detach() / n, rank["raw_top1"] / n,
                               out["edge_overflow"], out["hit_overflow"]))
        return loss, metrics
