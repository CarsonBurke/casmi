from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import torch

from casmi.core.chem import ELEMENTS
from casmi.models.e2s.gpumatch import segments
from casmi.models.e2s.ktrain import KShape
from casmi.models.forward.data import ITEMS
from casmi.models.forward.kinetics import (  # noqa: F401
    ADDUCT_CLASSES,
    CLASS_OUT,
    N_ENERGIES,
    R_DIM,
    RHO_KNOTS,
    ROW_TERMS,
)
from casmi.models.forward.peak_mass import PeakMass

if TYPE_CHECKING:
    from casmi.models.omni.readout import ListInputs

PEAK_POWER = 0.5
DROP_BITS = {"domain": 2, "adduct": 4}

PRIOR_CLASSES = ("natural", "pubchem_lit", "pubchem", "generated_one", "generated_deep")


class RowTerms(NamedTuple):
    alpha: torch.Tensor
    kappa: torch.Tensor
    barrier: torch.Tensor
    eta: torch.Tensor
    w: torch.Tensor

    @classmethod
    def of(cls, t: torch.Tensor) -> RowTerms:
        n, C = t.shape[0], len(ADDUCT_CLASSES)
        per = t[:, : C * CLASS_OUT].view(n, C, CLASS_OUT)
        tail = t[:, C * CLASS_OUT :]
        return cls(per[..., :ITEMS], per[..., ITEMS : 2 * ITEMS], per[..., -1], tail[:, 0], tail[:, 1:])


@dataclass(frozen=True)
class OmniShape(KShape):
    members: int = 1
    weighted: bool = False
    queries: int = 0
    raw_peaks: bool = False
    drop: bool = False
    lattice: int = 0
    lattice_sample: int = 64
    lattice_box: int = 0
    lattice_combos: int = 0
    prior_inputs: bool = False
    edits: int = 0
    options: int = 0
    matched_donors: bool = False

    def __post_init__(self):
        if self.members < 1 or (self.members > 1 and not self.units):
            raise ValueError("members >= 1, and more than one only with units")
        if self.matched_donors and (not self.units or min(self.members, self.cands) < 2):
            raise ValueError("matched donors require a two-member candidate grid")
        if bool(self.edits) != bool(self.options):
            raise ValueError("edit pairs and options come together")
        if self.edits and not self.queries:
            raise ValueError("an edit pair's query is its truth's spectra: edits need queries")
        if bool(self.lattice_box) != bool(self.lattice_combos) or (self.lattice_box and not self.lattice):
            raise ValueError("the box and its heavy combinations come together, and with lattice rows")

    @property
    def cells(self) -> int:
        return self.units * self.members * self.cands

    def fields(self):
        u8, i16, i32, i64, f32, f64 = np.uint8, np.int16, np.int32, np.int64, np.float32, np.float64
        f = super().fields()
        U, K, C, M, E = self.units, self.members, self.cands, self.mols, len(ELEMENTS)
        if U:
            f["q_truth"], f["q_prior"] = (i32, (U * K,)), (u8, (U * K * C,))
            if K > 1:
                f["q_k"] = (i32, (U,))
            if self.weighted:
                f["q_logw"] = (f32, (U * C,))
            if self.queries:
                f["q_query"] = (i32, (U * K,))
            if self.matched_donors:
                f["q_matched"] = (u8, (U,))
        if self.queries or self.edits:
            f["n_omni"] = (i64, (4,))
        if self.queries:
            f["s_query"] = (i32, (self.uspectra,))
        if self.queries or self.raw_peaks:
            f["s_raw_peaks"] = (i32, (self.uspectra,))
        if self.drop:
            f["s_drop"] = (u8, (self.uspectra,))
        if self.lattice:
            f |= {"i_lattice": (i32, (self.spectra,)), "i_lattice_rest": (i32, (self.spectra,)),
                  "i_lattice_unseen": (i32, (self.spectra,)), "lattice": (i16, (self.lattice, E)),
                  "lattice_mass": (f64, (self.lattice,))}
        if self.prior_inputs:
            f |= {"m_class": (u8, (M,)), "m_lit": (f32, (M,))}
        if self.edits:
            P, Op = self.edits, self.options
            f |= {"g_mol": (i32, (P,)), "g_query": (i32, (P,)), "g_n": (i32, (P,)), "g_target": (i32, (P,)),
                  "o_pair": (i32, (Op,)), "o_frag": (i32, (Op,)), "o_delta": (i16, (Op, E)), "o_dmass": (f64, (Op,))}
        return f


class Units(NamedTuple):
    k: torch.Tensor
    n: torch.Tensor
    truth: torch.Tensor
    mol: torch.Tensor
    member: torch.Tensor
    live: torch.Tensor
    prior_den: torch.Tensor
    logw: torch.Tensor
    query: torch.Tensor | None


def units(v: dict[str, torch.Tensor], shape: OmniShape) -> Units:
    U, K, C = shape.units, shape.members, shape.cands
    n = v["q_n"].long()
    k = v["q_k"].long() if K > 1 else (n > 0).long()
    pos = torch.arange(C, device=n.device)
    member = torch.arange(K, device=n.device)[None, :] < k[:, None]
    live = member[:, :, None] & (pos[None, None, :] < n[:, None, None])
    logw = v["q_logw"].float().view(U, C) if shape.weighted else torch.zeros(U, C, device=n.device)
    return Units(k=k, n=n, truth=v["q_truth"].long().view(U, K), mol=v["q_mol"].long().view(U, C), member=member,
                 live=live, prior_den=live & (v["q_prior"].view(U, K, C) == 1), logw=logw,
                 query=v["q_query"].long().view(U, K) if shape.queries else None)


def cell_sum(x: torch.Tensor, i_cell: torch.Tensor, cells: int) -> torch.Tensor:
    return torch.zeros(cells + 1, device=x.device, dtype=x.dtype).index_add(0, i_cell.long(), x)[:cells]


class Edits(NamedTuple):
    mol: torch.Tensor
    query: torch.Tensor
    n: torch.Tensor
    target: torch.Tensor
    pair: torch.Tensor
    frag: torch.Tensor
    delta: torch.Tensor
    dmass: torch.Tensor


def edits(v: dict[str, torch.Tensor], shape: OmniShape) -> Edits:
    P, Op = shape.edits, shape.options
    n_opt = v["n_omni"][3]
    real = torch.arange(Op, device=n_opt.device) < n_opt
    return Edits(mol=v["g_mol"].long(), query=v["g_query"].long(), n=v["g_n"].long(), target=v["g_target"].long(),
                 pair=torch.where(real, v["o_pair"].long(), P), frag=v["o_frag"].long(), delta=v["o_delta"].long(),
                 dmass=v["o_dmass"])


STRUCTURE_INDEX = ("slot_formula", "formula_mol", "inst_mol_formula")
SPECTRUM_INDEX = ("u_valid", "up_spec", "up_valid")


def structure_index(x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: x[k] for k in STRUCTURE_INDEX}


def spectrum_index(v: dict[str, torch.Tensor], shape: OmniShape) -> dict[str, torch.Tensor]:
    npk = v["s_peaks"].long()
    us, _, upv, _ = segments(npk, shape.upeaks)
    return {"u_valid": npk > 0, "up_spec": torch.where(upv, us, shape.uspectra), "up_valid": upv}


def lattice_index(v: dict[str, torch.Tensor], shape: OmniShape) -> dict[str, torch.Tensor]:
    seen, rest = v["i_lattice"].long(), v["i_lattice_rest"].long()
    inst, local, valid, _ = segments(seen + rest, shape.lattice)
    i = inst.clamp(max=shape.spectra - 1)
    sampled = valid & (local >= seen[i])
    logw = torch.log(v["i_lattice_unseen"].float()[i] / rest[i].clamp(min=1).float())
    return {"lattice_inst": torch.where(valid, inst, shape.spectra),
            "lattice_mol": torch.where(valid, v["i_mol"].long()[i], 0),
            "lattice_valid": valid, "lattice_seen": valid & ~sampled,
            "lattice_logw": torch.where(sampled, logw, 0.0)}


def check_units(q_n: np.ndarray, q_k: np.ndarray, q_truth: np.ndarray, members: int) -> None:
    truth = np.asarray(q_truth).reshape(len(q_n), members)
    for u, (n, k) in enumerate(zip(np.asarray(q_n), np.asarray(q_k), strict=True)):
        if n == 0:
            if k:
                raise ValueError(f"unit {u}: a padding unit (n = 0) with {k} members")
            continue
        if not 2 <= k <= min(members, n):
            raise ValueError(f"unit {u}: k = {k} members, need 2 <= k <= min(members {members}, n {n})")
        t = truth[u, :k]
        if t.min() < 0 or t.max() >= n or len(np.unique(t)) != k:
            raise ValueError(f"unit {u}: truths {t.tolist()} must be distinct columns < n = {n}")


class LatticeNorm(Protocol):
    absmax: torch.Tensor
    overflow: torch.Tensor
    unseen_max: torch.Tensor

    def normalise(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        ...


class ItemPrice(Protocol):
    def __call__(self, s: StructureOut, q: QueryOut | None, b: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                 shape: OmniShape) -> dict[str, torch.Tensor]: ...


class StructureOut(NamedTuple):
    frag: torch.Tensor
    glob: torch.Tensor
    row_terms: torch.Tensor | None = None
    row_state: torch.Tensor | None = None
    norm: LatticeNorm | None = None


class QueryOut(NamedTuple):
    z: torch.Tensor
    du1: torch.Tensor
    du2: torch.Tensor
    dr: torch.Tensor
    floor_shift: torch.Tensor
    log_rho: torch.Tensor
    gate: torch.Tensor
    state: torch.Tensor | None
    gate_cap: torch.Tensor | None = None
    query_h: torch.Tensor | None = None
    peak_h: torch.Tensor | None = None
    peak_query: torch.Tensor | None = None
    peak_valid: torch.Tensor | None = None


class EdgeTable(NamedTuple):
    peak: torch.Tensor
    table_row: torch.Tensor
    iso: torch.Tensor
    col: torch.Tensor
    dmz: torch.Tensor
    ppm: torch.Tensor
    gate: torch.Tensor
    log_share: torch.Tensor
    n: torch.Tensor


class EmissionOut(NamedTuple):
    spec_ll: torch.Tensor
    gate: torch.Tensor
    logit_absmax: torch.Tensor
    edges: torch.Tensor
    edge_overflow: torch.Tensor
    hit_overflow: torch.Tensor
    table: EdgeTable | None = None
    logit_cap: torch.Tensor | None = None
    gate_cap: torch.Tensor | None = None
    bilateral: PeakMass | None = None
    bright_absence: torch.Tensor | None = None


class Scores(NamedTuple):
    ll: torch.Tensor
    w: torch.Tensor
    r: torch.Tensor | None = None

    @property
    def raw(self) -> torch.Tensor:
        return self.ll if self.r is None else self.ll + self.r


class OmniOut(NamedTuple):
    s: StructureOut
    e: EmissionOut
    prior: torch.Tensor
    readout: torch.Tensor | None
    edit: torch.Tensor | None
    log_rho: torch.Tensor | None
    rho: torch.Tensor | None
    readout_list: ListInputs | None = None
