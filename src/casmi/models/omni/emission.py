"""E, the emission: per (candidate, spectrum) instance, log p(x | c, z) from S's rows and Q's per-spectrum and
per-peak outputs under the observation model (`docs/history/omni-model-2026-11-15.md`; target design, sections 2-4).
Owner: the emission builder (rung 2's author). The kinetics form is rung 2's code, imported, not restated:
`casmi.forward.kinetics` (`Acquisition`, the observation model `Emission`, the edge table), `casmi.forward.isotopes`,
`casmi.kernels.match_lik` (its `edge_table` export).

Two forms, `OmniConfig.emission`, one signature (`OmniModel` calls whichever is built):
  "pair"      rung 1's, the control path only: fwd-v2's FiLM pair head (`PairHead`, `casmi.e2s.ktrain.FusedPairHead`'s
              computation, run as is: this is what makes the all-off model rung 1) over S's fragment states, its
              noise gate, the fused matching likelihood. With Q on, Q's per-peak gate replaces fwd-v2's; Q's u-axis
              offsets have nothing to act on.
  "kinetics"  rung 2's: per structure-table row (formula and lattice rows alike) and adduct class the Arrhenius
              logits at the spectrum's energies, a stepped spectrum's mixture over its energies, exact isotope
              sub-items, the detection floor and the lattice remainder, renormalised by the fused likelihood with a
              candidate-free per-peak gate. Its query side is rung 2's `Acquisition` (u1, u2, r(x), splines, floor)
              plus Q's offsets.

The kinetics form reads `terms` per structure-table row (ROW_TERMS) and the batch fields `casmi.e2s.gpumatch.expand`
provides (row_formula, inst_spec, u_*, up_*, peak_u, inst_mol_formula). With lattice rows the structure table is the
formulas, then the lattice rows (`contracts.StructureOut`), and the rows are `merge_lattice`'s: the item rows per
instance its molecule's formula rows and its own selected lattice rows in one mass order (a lattice row holding its
plain items), and its sampled lattice rows as normaliser rows, weighted by their lattice_logw, in its normalisers
alone (`casmi.forward.kinetics.Emission`). Rung 2's `Acquisition` is parameterised per (domain, adduct class); Q's
offsets add to its outputs (du1 to every energy component's u1, du2, dr, floor_shift), never replace them, so Q off
is du = 0 exactly; Q's per-peak gate replaces the emission's own, which exists only when Q is off.
The edge export R reads (`contracts.EdgeTable`) is this file's.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import nn

from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import SCALE
from casmi.e2s.ktrain import FusedPairHead
from casmi.forward.data import I_H, I_O
from casmi.forward.kinetics import Acquisition, SpectrumTerms, peak_features
from casmi.forward.kinetics import Emission as KineticEmission
from casmi.forward.model import (
    NOISE_GATE_BOUND,
    NOISE_GATES,
    ConditionEncoder,
    ForwardConfig,
    PeakNoise,
    cap_stats,
)
from casmi.kernels.gather import gather, segment_pool
from casmi.omni.contracts import (
    EdgeTable,
    EmissionOut,
    ItemPrice,
    OmniShape,
    QueryOut,
    StructureOut,
    lattice_index,
)
from casmi.omni.pathways import FragmentEnergyPathways


class PairHead(FusedPairHead, nn.Module):
    """fwd-v2's pair head without its trunk (`casmi.forward.model.PairHeading`: cond, frag_proj, frag_set, film,
    item_hidden, item_out, the noise gate, the measurement model), named as in `ForwardModel`, so the head's keys of
    a fwd-v2 state dict load into it as they are (`OmniModel.load_forward`). `build` False: the modules come from
    `casmi.forward.model.build_forward` (`OmniModel`: rung 1's stream, interleaved with the trunk's)."""

    pair_lse_backend = "scatter"

    def __init__(self, cfg: ForwardConfig, build: bool = True):
        super().__init__()
        self.cfg = cfg
        if build:
            self.cond = ConditionEncoder(cfg)
            self._build_pair(cfg)

    def drop_gate(self) -> None:
        """Remove the head's own noise gate where Q supplies the per-peak gate: nothing would train it. (Built
        first, so the stream the parts after it draw from is the control's.)"""
        delattr(self, NOISE_GATES[self.cfg.noise_gate])

    @property
    def output_layers(self) -> tuple[nn.Linear, ...]:
        return (self.item_out,)

    def forward(self, s: StructureOut, q: QueryOut | None, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                shape: OmniShape, index: dict[str, torch.Tensor] | None, edges: int, hits: int,
                gate_detach: torch.Tensor | None = None, read: bool = False) -> EmissionOut:
        """`FusedPairHead.emit` on S's trunk states. With `q`, its per-peak gate (taken to the instance peaks by
        the batch's peak_u) replaces fwd-v2's, and the instance gate is its peak-weighted mean (the gate a spectrum's
        peaks carry, as rung 2 reports it); Q's gate depth (`QueryOut.gate_cap`) passes through. The item logits
        report their largest |x| alone (`logit_absmax`: rung 2's `emit` reports no more)."""
        gate = None if q is None else gather(q.gate[:, None], batch["peak_u"])[:, 0].float()  # atomic-free backward
        out = self.emit(batch, s.frag, s.glob, edges, hits, None if q is not None else gate_detach, read, gate)
        if q is None:
            inst = out["noise_gate"]
        else:
            S = batch["spec_valid"].shape[0]
            inst = segment_pool((batch["peak_w"] * gate)[:, None], batch["peak_spec"], S)[:, 0]  # deterministic
        return EmissionOut(out["spec_ll"], inst, out["logit_absmax"], out["edges"], out["edge_overflow"],
                           out["hit_overflow"], gate_cap=None if q is None else q.gate_cap)


class Emission(nn.Module):
    """The kinetics form (module docstring): the acquisition (`casmi.forward.kinetics.Acquisition`), the measurement
    model per domain (offset per (domain, mode), ppm and absolute sigma per domain: rung 2's), the observation model
    (`casmi.forward.kinetics.Emission`: isotope tables as buffers, parameter-free) and, where Q does not supply the
    gate, the emission's own per-peak gate (`gate`: the fwd-v2 config of rung 2's `ConditionEncoder` + `PeakNoise`
    over device peak features, candidate-free). The structure numbers arrive from S. `adducts`: the spectra's adduct
    vocabulary (its classes and carriers); `lattice`: the structure table holds lattice rows (`merge_lattice`);
    `table`: export the edges (R runs); `price`: priced explanations (`contracts.ItemPrice`), None for none;
    `floor`: the acquisition's detection floor form (`Acquisition`'s: by domain, or by the raw peak count)."""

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
        self.output_layers: tuple[nn.Linear, ...] = ()  # no learned projection: S's row terms are the numbers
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
            self.cond = ConditionEncoder(replace(gate, library=False))  # the acquisition, its domain: no library
            self.peak_noise = PeakNoise(gate)
        else:
            self.cond = self.peak_noise = None

    def peak_gate(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """The emission's own bounded noise logits per distinct peak (upeaks,), Q's `gate` layout: `PeakNoise` once
        per distinct spectrum on device peak features and the acquisition, float32 (rung 2's
        `ForwardModel.spectrum_noise`). Nothing of any candidate enters."""
        return self._peak_gate(batch)[0]

    def _peak_gate(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """`peak_gate`, and the valid peaks' depth in the bound (`cap_stats`)."""
        x = batch
        with torch.autocast(x["up_mz"].device.type, enabled=False):
            feat = peak_features(x["up_mz"], x["up_w"], x["up_spec"], x["u_pmz"], x["u_peaks"])
            cond = self.cond(x["u_adduct"], None, x["u_domain"], (x["u_charge"] > 0).long(), x["u_ce"],
                             x["u_pmz"].float())
            cond = torch.cat([cond, cond.new_zeros(1, cond.shape[1])])  # padding peaks' spectrum Su
            raw = self.peak_noise(feat, x["up_spec"], cond)
            return NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND), cap_stats(raw, NOISE_GATE_BOUND, x["up_valid"])

    def spectrum_terms(self, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                       q: QueryOut | None) -> SpectrumTerms:
        """The acquisition's terms per distinct spectrum slot, plus Q's offsets (added, never replacing: Q's zero
        initialisation is the acquisition alone). A slot was cut where the shape ships its raw peak count and that
        exceeds its kept peaks (`OmniShape.queries`'s s_raw_peaks); else by rung 2's rule (`MAX_PEAKS` kept). The
        density floor reads the raw count where shipped, else the kept one."""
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
        """`EmissionOut` for every instance of the batch: `s.row_terms` over the structure table (with lattice rows
        `merge_lattice`'s item and normaliser rows), `q`'s offsets and gate (None: the acquisition alone and the emission's own per-peak gate), and
        with `table` the `EdgeTable`. `index`: the structure table's (`contracts.structure_index` |
        `lattice_index`), what `merge_lattice` reads; None with no row terms. `edges`, `hits`: the shape's edge
        capacity (counted over this emission's rows: `edge_rows`) and window cap. `gate_detach` is always None here
        (fwd-v2's molecule gate's; `OmniConfig` refuses it); `read`: forward only, fused where a kernel exists."""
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
        gate = gather(per_peak[:, None], batch["peak_u"])[:, 0]  # each instance's peaks read their distinct peak's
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
        """`casmi.e2s.gpumatch.count_edges`' `rows` for a batch `v` of `shape`: the item rows this emission matches
        (with lattice rows `merge_lattice`'s, then the isotope sub-rows), so a packer's edge capacity counts them."""
        if not self.with_lattice:
            return self.observe.rows
        index = lattice_index(v, shape)

        def rows(bx: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            merged = merge_lattice(bx, v, shape, index)
            return merged | self.observe.rows(bx | merged)

        return rows


def merge_lattice(batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor], shape: OmniShape,
                  index: dict[str, torch.Tensor], sampled: bool = True) -> dict[str, torch.Tensor]:
    """The kinetics emission's rows with lattice rows (`casmi.forward.kinetics.Emission`), as fields that replace or
    add to `expand`'s. Item rows, `shape.item_rows + shape.lattice` of them: per instance its molecule's formula rows
    (`expand`'s, `batch`) and its own selected lattice rows (`v`'s lattice and lattice_mass where
    `contracts.lattice_index`'s lattice_seen) merged into one (instance, mass) order, the matching's (each part is in
    it already, so a merge, two sorted searches, not a sort; ties put the formula row first), the padding of both
    last: row_spec, row_mass, row_h, row_o; "row_formula" (int64) the structure-table row (formula r, or lattice row
    formulas + l); "row_lattice" (bool), a row holding its plain items alone. With `sampled`, normaliser rows, one per
    lattice row: the sampled rows (lattice_valid, not lattice_seen) on their instance with their lattice_logw, every
    other row on the dummy instance with weight -inf (norm_spec, norm_mass, norm_h, norm_o, norm_formula, norm_logw;
    without, the unseen lattice is S's exact normaliser, `StructureOut.norm`, and the sampled rows are unread). And
    "table_vec" (formulas + lattice, ELEMENTS) the table's compositions. Geometry only: nothing here is
    differentiable."""
    S, U, L = shape.spectra, shape.formulas, shape.lattice
    R = batch["row_mass"].shape[0]
    dev = batch["row_mass"].device
    valid, seen = index["lattice_valid"], index["lattice_seen"]
    lat = torch.where(valid[:, None], v["lattice"], 0).to(batch["formula_vec"].dtype)
    mass = torch.where(valid, v["lattice_mass"], 0.0)
    h, o = lat[:, I_H].long(), lat[:, I_O].long()
    table = U + torch.arange(L, device=dev)
    # The selected rows first, in their (instance, mass) order, then the rest: a stable compaction.
    first = torch.where(seen, torch.cumsum(seen.long(), 0) - 1, seen.sum() + torch.cumsum((~seen).long(), 0) - 1)
    sel = torch.empty_like(first).scatter_(0, first, torch.arange(L, device=dev))  # compacted position -> lattice row
    s_seen = seen[sel]
    l_spec = torch.where(s_seen, index["lattice_inst"][sel], S - 1)  # the rest on the dummy instance, after all
    l_mass = torch.where(s_seen, mass[sel], 0.0)
    f_key = batch["row_spec"].long().to(torch.float64) * SCALE + batch["row_mass"]  # `expand`'s: (instance, mass)
    l_key = l_spec.to(torch.float64) * SCALE + l_mass
    pos = torch.cat([torch.arange(R, device=dev) + torch.searchsorted(l_key, f_key),
                     torch.arange(L, device=dev) + torch.searchsorted(f_key, l_key, right=True)])
    # merged position -> part row: a permutation while both parts are in (instance, mass) order (the contract's);
    # were they not, the unfilled positions read the dummy row rather than uninitialised memory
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
