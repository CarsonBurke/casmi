"""Fresh PathIon law and donor-centred slate relative density scorer."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.data.domains import DOMAINS
from casmi.e2s import gpumatch
from casmi.forward.data import ITEMS
from casmi.forward.model import INDEX_FIELDS, ConditionEncoder, ForwardConfig
from casmi.forward.path_ion import PathIonEmission, pool_packed_rates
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


class ConditionedPathLaw(nn.Module):
    """Model each drawn route with acquisition FiLM and independent transition logits."""

    def __init__(self, width, hidden):
        super().__init__()
        self.path = nn.Linear(width, hidden)
        self.film = nn.Linear(width, 2 * hidden)
        self.hidden = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.items = nn.Linear(hidden, ITEMS)
        self.transition = nn.Linear(5, hidden, bias=False)
        self.noise = nn.Linear(width, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.zeros_(self.transition.weight)

    def packed_rates(self, path, condition, transition, pair_frag, pair_row, row_scan):
        projected = self.path(path)
        gain, offset = self.film(condition).chunk(2, -1)
        scan = row_scan[pair_row]
        active = projected[pair_frag] * (1 + gain.tanh()[scan]) + offset[scan]
        hidden = self.hidden(active)
        basis = self.items.weight + self.transition(transition)
        logits = F.linear(hidden, basis, self.items.bias)
        return pool_packed_rates(logits, pair_row, len(row_scan))


def parent_formula(v):
    """The full neutral parent is the last mass-sorted formula of each graph."""
    return (v["m_formulas"].long().cumsum(0) - 1).clamp_min(0)


def hard_slate_loss(scores, unit, mass):
    """Mine the top eight rival scores as served, with crossed-scan margins."""
    cols = torch.arange(unit.live.shape[-1], device=mass.device)
    rivals = unit.live & (cols != unit.truth[..., None])
    order = torch.where(rivals, scores.raw.detach(), -torch.inf)
    idx = order.topk(min(8, order.shape[-1]), dim=-1).indices
    live = rivals.gather(-1, idx)
    centred = objective.donor_centred(scores, unit)
    own = centred.gather(-1, unit.truth[..., None])
    margin_loss = F.softplus(.7 + centred.gather(-1, idx) - own)
    each = torch.where(live, margin_loss, 0.).sum(-1) / live.sum(-1).clamp_min(1)
    wide = (unit.n >= 32) & (unit.k >= 2)
    active = unit.member & wide[:, None]
    weight = active * torch.where((mass >= 550) & (unit.n >= 60)[:, None], 8., 1.)
    return (weight * each).sum() / weight.sum().clamp_min(1.)


class PathIonScorer(nn.Module):
    def __init__(self, n_adducts, recipe="v1"):
        super().__init__()
        if recipe not in ("v1", "v2", "v3"):
            raise ValueError(f"unknown PathIon recipe {recipe}")
        self.v2 = recipe == "v2"
        contextual = recipe != "v1"
        width = 192 if contextual else 64
        cfg = ForwardConfig(d_model=width, n_layers=6 if contextual else 2,
                            n_heads=8 if contextual else 4, ffn_mult=4 if contextual else 2,
                            n_adducts=n_adducts, library=False)
        self.structure = FragmentEncoder(cfg)
        self.condition = ConditionEncoder(cfg)
        self.path_ion = ConditionedPathLaw(width, 64) if contextual else PathIonEmission(64, 64, 5, 32)
        self.neutral_loss = nn.Linear(2 * len(ELEMENTS), width, bias=False) if contextual else None
        h, loss, carrier = gpumatch.columns("cpu", dtype=torch.float32)
        self.register_buffer("transition", torch.stack((h / 3, h.abs() / 3, loss / 2,
                                                        carrier, carrier * h / 3), -1))
        self.offset_ppm = nn.Parameter(torch.zeros(len(DOMAINS), 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((len(DOMAINS),), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(5e-4)))
        self.readout = None if recipe == "v3" else Readout(hidden=64 if contextual else 32)
        if self.readout is not None:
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
        if self.neutral_loss is not None:
            fv = batch["formula_vec"].float()
            parent = fv[parent_formula(v)][x["formula_mol"]]
            neutral = (parent - fv).clamp_min(0)
            lost = self.neutral_loss(torch.cat((neutral.log1p(), (neutral > 0).float()), dim=-1))
            frag = frag + lost[batch["frag_formula"]]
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
            self.log_sigma_abs, edges=shape.edges, hits=hits, peak_signal=self.readout is not None,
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
        if model.readout is None:
            raise ValueError("slate fit requires a registered readout")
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
        if self.net.v2:
            mass = v["formula_mass"][parent_formula(v)].float()
            targets = unit.mol.gather(-1, unit.truth)
            loss = loss + .65 * hard_slate_loss(scores, unit, mass[targets])
        metrics = torch.stack((loss.detach(), nll.detach(), rank["ce"].detach() / n,
                               rank["qce"].detach() / n, rank["raw_top1"] / n,
                               out["edge_overflow"], out["hit_overflow"]))
        return loss, metrics
