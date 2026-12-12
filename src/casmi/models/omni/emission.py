from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import nn

from casmi.core.data.domains import DOMAINS
from casmi.models.e2s.gpumatch import SCALE
from casmi.models.e2s.ktrain import FusedPairHead
from casmi.models.forward.data import I_H, I_O
from casmi.models.forward.kinetics import Acquisition, SpectrumTerms, peak_features
from casmi.models.forward.kinetics import Emission as KineticEmission
from casmi.models.forward.model import (
    NOISE_GATE_BOUND,
    NOISE_GATES,
    ConditionEncoder,
    ForwardConfig,
    PeakNoise,
    cap_stats,
)
from casmi.models.kernels.gather import gather, segment_pool
from casmi.models.omni.contracts import (
    EdgeTable,
    EmissionOut,
    ItemPrice,
    OmniShape,
    QueryOut,
    StructureOut,
    lattice_index,
)
from casmi.models.omni.pathways import FragmentEnergyPathways


class PairHead(FusedPairHead, nn.Module):
    pair_lse_backend = "scatter"

    def __init__(self, cfg: ForwardConfig, build: bool = True):
        super().__init__()
        self.cfg = cfg
        if build:
            self.cond = ConditionEncoder(cfg)
            self._build_pair(cfg)

    def drop_gate(self) -> None:
        delattr(self, NOISE_GATES[self.cfg.noise_gate])

    @property
    def output_layers(self) -> tuple[nn.Linear, ...]:
        return (self.item_out,)

    def forward(self, s: StructureOut, q: QueryOut | None, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                shape: OmniShape, index: dict[str, torch.Tensor] | None, edges: int, hits: int,
                gate_detach: torch.Tensor | None = None, read: bool = False) -> EmissionOut:
        gate = None if q is None else gather(q.gate[:, None], batch["peak_u"])[:, 0].float()
        out = self.emit(batch, s.frag, s.glob, edges, hits, None if q is not None else gate_detach, read, gate)
        if q is None:
            inst = out["noise_gate"]
        else:
            S = batch["spec_valid"].shape[0]
            inst = segment_pool((batch["peak_w"] * gate)[:, None], batch["peak_spec"], S)[:, 0]
        return EmissionOut(out["spec_ll"], inst, out["logit_absmax"], out["edges"], out["edge_overflow"],
                           out["hit_overflow"], gate_cap=None if q is None else q.gate_cap)


class Emission(nn.Module):
    def __init__(self, adducts: tuple[str, ...], lattice: bool, table: bool, gate: ForwardConfig | None = None,
                 price: ItemPrice | None = None, floor: str = "domain", *, bilateral: bool = False, veto: bool = False,
                 energy_pathways: FragmentEnergyPathways | None = None, no_ce_quadrature: bool = False,
                 learned_stepped_weights: bool = False, domain_blind_r: bool = False, grass_tau: float = 0.0,
                 absence_weight: float = 0.0):
        super().__init__()
        if energy_pathways is not None and (price is not None or lattice):
            raise ValueError("energy pathways require their own unmodified native row layout")
        self.price = price
        self.energy_pathways = energy_pathways
        self.adducts, self.with_lattice, self.with_table = tuple(adducts), lattice, table
        self.bilateral = bilateral
        self.veto = veto
        self.output_layers: tuple[nn.Linear, ...] = ()
        self.acquisition = Acquisition(
            self.adducts, floor=floor, no_ce_quadrature=no_ce_quadrature,
            learned_stepped_weights=learned_stepped_weights, domain_blind_r=domain_blind_r,
        )
        self.observe = KineticEmission(self.adducts, grass_tau=grass_tau, absence_weight=absence_weight)
        D = len(DOMAINS)
        self.offset_ppm = nn.Parameter(torch.zeros(D, 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((D,), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.full((D,), math.log(5e-4)))
        if gate is not None:
            if gate.n_adducts != len(self.adducts):
                raise ValueError("the gate's condition encoder reads the n_adducts adduct vocabulary")
            self.cond = ConditionEncoder(replace(gate, library=False))
            self.peak_noise = PeakNoise(gate)
        else:
            self.cond = self.peak_noise = None

    def peak_gate(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._peak_gate(batch)[0]

    def _peak_gate(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x = batch
        with torch.autocast(x["up_mz"].device.type, enabled=False):
            feat = peak_features(x["up_mz"], x["up_w"], x["up_spec"], x["u_pmz"], x["u_peaks"])
            cond = self.cond(x["u_adduct"], None, x["u_domain"], (x["u_charge"] > 0).long(), x["u_ce"],
                             x["u_pmz"].float())
            cond = torch.cat([cond, cond.new_zeros(1, cond.shape[1])])
            raw = self.peak_noise(feat, x["up_spec"], cond)
            return NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND), cap_stats(raw, NOISE_GATE_BOUND, x["up_valid"])

    def spectrum_terms(self, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                       q: QueryOut | None) -> SpectrumTerms:
        cut = peaks = None
        if "s_raw_peaks" in v:
            cut = (v["s_raw_peaks"] > v["s_peaks"]) & batch["u_valid"]
            peaks = torch.maximum(v["s_raw_peaks"], v["s_peaks"])
        spec = self.acquisition(batch, cut, peaks)
        if q is None:
            return spec
        return spec._replace(u1=spec.u1 + q.du1.float()[:, None], u2=spec.u2 + q.du2.float()[:, None],
                             r=spec.r + q.dr.float(), floor_shift=spec.floor_shift + q.floor_shift.float())

    def forward(self, s: StructureOut, q: QueryOut | None, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                shape: OmniShape, index: dict[str, torch.Tensor] | None, edges: int, hits: int,
                gate_detach: torch.Tensor | None = None, read: bool = False, *,
                physics_mask: torch.Tensor | None = None) -> EmissionOut:
        if s.row_terms is None:
            raise ValueError("the kinetics emission reads S's row terms")
        if gate_detach is not None:
            raise ValueError("gate_detach is fwd-v2's molecule gate's: the kinetics gate is per peak")
        if q is not None:
            per_peak, gate_cap = q.gate.float(), q.gate_cap
        elif self.peak_noise is not None:
            per_peak, gate_cap = self._peak_gate(batch)
        else:
            raise ValueError("no gate: Q is off and the emission was built without its own (`gate`)")
        gate = gather(per_peak[:, None], batch["peak_u"])[:, 0]
        b = batch
        if self.with_lattice:
            size = shape.formulas + shape.lattice
            if s.row_terms.shape[0] != size:
                raise ValueError(f"lattice rows on: the structure table holds {size} rows (formulas, then lattice)")
            b = batch | merge_lattice(batch, v, shape, index, sampled=s.norm is None)
        elif s.norm is not None:
            raise ValueError("an unseen-lattice normaliser (StructureOut.norm) without lattice rows")
        if self.price is not None:
            b = b | self.price(s, q, b, v, shape)
        spec = self.spectrum_terms(batch, v, q)
        if self.energy_pathways is not None:
            b = b | {"row_price": self.energy_pathways(s.frag, b, spec)}
        if physics_mask is not None:
            if self.with_lattice or physics_mask.dtype != torch.bool or physics_mask.shape != b["spec_valid"].shape:
                raise ValueError("the generative loss needs a Boolean mask on native candidate–scan instances")
            b = b | {"physics_inst": physics_mask}
        veto = self.veto or physics_mask is not None
        if veto:
            b = b | {"veto_cut": (v["s_raw_peaks"] > v["s_peaks"])[b["inst_spec"]]}
        out = self.observe(s.row_terms, spec, gate,
                           (self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs), b, edges, hits,
                           table=self.with_table, norm=s.norm, bilateral=self.bilateral or physics_mask is not None,
                           veto=veto)
        table = None
        if self.with_table:
            t = out["table"] | {"table_row": out["table"]["row"]}
            table = EdgeTable(**{k: t[k] for k in EdgeTable._fields})
        return EmissionOut(out["spec_ll"], out["noise_gate"], out["logit_absmax"], out["edges"], out["edge_overflow"],
                           out["hit_overflow"], table, out["logit_cap"], gate_cap, out.get("bilateral"),
                           out.get("bright_absence"))

    def edge_rows(self, v: dict[str, torch.Tensor], shape: OmniShape):
        if not self.with_lattice:
            return self.observe.rows
        index = lattice_index(v, shape)

        def rows(bx: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            merged = merge_lattice(bx, v, shape, index)
            return merged | self.observe.rows(bx | merged)

        return rows


def merge_lattice(batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor], shape: OmniShape,
                  index: dict[str, torch.Tensor], sampled: bool = True) -> dict[str, torch.Tensor]:
    S, U, L = shape.spectra, shape.formulas, shape.lattice
    R = batch["row_mass"].shape[0]
    dev = batch["row_mass"].device
    valid, seen = index["lattice_valid"], index["lattice_seen"]
    lat = torch.where(valid[:, None], v["lattice"], 0).to(batch["formula_vec"].dtype)
    mass = torch.where(valid, v["lattice_mass"], 0.0)
    h, o = lat[:, I_H].long(), lat[:, I_O].long()
    table = U + torch.arange(L, device=dev)
    first = torch.where(seen, torch.cumsum(seen.long(), 0) - 1, seen.sum() + torch.cumsum((~seen).long(), 0) - 1)
    sel = torch.empty_like(first).scatter_(0, first, torch.arange(L, device=dev))
    s_seen = seen[sel]
    l_spec = torch.where(s_seen, index["lattice_inst"][sel], S - 1)
    l_mass = torch.where(s_seen, mass[sel], 0.0)
    f_key = batch["row_spec"].long().to(torch.float64) * SCALE + batch["row_mass"]
    l_key = l_spec.to(torch.float64) * SCALE + l_mass
    pos = torch.cat([torch.arange(R, device=dev) + torch.searchsorted(l_key, f_key),
                     torch.arange(L, device=dev) + torch.searchsorted(f_key, l_key, right=True)])
    src = torch.full_like(pos, R + L - 1).scatter_(0, pos, torch.arange(R + L, device=dev))

    def merged(f: torch.Tensor, lt: torch.Tensor) -> torch.Tensor:
        return torch.cat([f, lt.to(f.dtype)])[src]

    out = {"row_spec": merged(batch["row_spec"], l_spec), "row_mass": merged(batch["row_mass"], l_mass),
           "row_h": merged(batch["row_h"].long(), h[sel]), "row_o": merged(batch["row_o"].long(), o[sel]),
           "row_formula": merged(batch["row_formula"].long(), table[sel]),
           "row_lattice": merged(torch.zeros(R, dtype=torch.bool, device=dev), s_seen),
           "table_vec": torch.cat([batch["formula_vec"], lat])}
    if sampled:
        rest = valid & ~seen
        out |= {"norm_spec": torch.where(rest, index["lattice_inst"], S - 1).to(batch["row_spec"].dtype),
                "norm_mass": mass, "norm_h": h, "norm_o": o, "norm_formula": table,
                "norm_logw": torch.where(rest, index["lattice_logw"].float(), -torch.inf)}
    return out
