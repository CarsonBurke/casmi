"""Every tensor that crosses a part boundary of `casmi.omni` (`docs/history/omni-model-2026-11-15.md`): the batch, in
ktrain's ragged packed form, and the outputs of S, Q, E, R and G. Shared: changes go through the lead.

The batch. One flat host buffer of named fixed-shape fields (`casmi.batchbuf`), one static `OmniShape` per CUDA
graph (a step takes the smallest of a few, `casmi.e2s.ktrain.bucket_caps`), moved to the device in one copy and
expanded there (`casmi.e2s.gpumatch.expand`; `structure_index`, `spectrum_index` below). Counts never enter a shape:
every array has its capacity, real entries first, and each part masks by the counts it is given (padding is inert:
a value field's padding may hold any finite value, never NaN or inf that a masked sum would carry; an index field's
padding must be a valid index, 0 or the field's documented sentinel, since parts gather before they mask). Two value
fields carry NaN on real entries by the spectra's own encoding: s_ce for an absent energy and s_carrier_mass for an
adduct without a carrier (`PackedSpectra`); a part selects on them (`torch.where`, `isnan`), never multiplies by a
mask. The collator writes every field in full each batch (zeros where unused; omni's collators start each batch
from a zeroed buffer): views over a reused host buffer otherwise hold the last batch's bytes.

  dimension   cap        what one entry is                              host fields (dtype)
  molecule    mols       a distinct store row (a candidate structure)    m_* (i32), m_class (u8), m_lit (f32)
  atom        atoms      a heavy atom, in its molecule's token row       atom_feat (i8, N_ATOM_FEAT); codes: pair codes (u8)
  fragment    frags      a <= 3-cut fragment of a molecule               frag_* (`casmi.molstore.GROUPS`)
  formula     formulas   a fragment formula of a molecule, mass order    formulas (i16, ELEMENTS), formula_mass (f64)
  lattice     lattice    an instance's peak-annotating subformula        lattice (i16, ELEMENTS), lattice_mass (f64)
                         that no fragment reaches, mass order
  spectrum    uspectra   a distinct (query, spectrum) slot               s_* (`RaggedShape`), s_query, s_raw_peaks
                                                                            (i32), s_drop (u8)
  peak        upeaks     a peak of a distinct spectrum, m/z order        p_mz (f64), p_w (f32)
  instance    spectra    a (molecule, spectrum slot) pair; last a dummy  i_mol, i_spec (i32), i_cell (i32), i_nll (u8),
                                                                            i_lattice (i32)
  unit        units      k members of one formula group x their list    q_n, q_k (i32)
  member      units*K    (unit, member i): a query of the unit           q_truth, q_query (i32)
  column      units*C    (unit, list position c): a candidate            q_mol (i32), q_logw (f32)
  cell        units*K*C  (unit, member, column): one score s(i, c)       q_prior (u8)
  edit pair   edits      (seed, truth) one-exchange pair (G)             g_mol, g_query, g_n, g_target (i32)
  option      options    (pair, cut, delta) of a pair                    o_pair, o_frag (i32), o_delta (i16), o_dmass (f64)

and on the device, built inside the step from the above: item rows (instance x its molecule's formula, and with the
lattice its lattice, rows), pairs (instance x fragment), instance peaks, and (row, peak) edges (`gpumatch.match`,
fused in `casmi.kernels.match_lik`).

Queries. A query is the set of spectra one structure is judged on: an NLL item's spectra, a unit member's, an edit
pair's truth's. Q is candidate-independent, so its outputs are per spectrum slot, and a slot is a (query, spectrum)
pair: a spectrum two queries of a batch read is shipped twice (Q's z, and so every output, depends on the query's
other spectra). With Q off every per-instance value is a function of the spectrum alone, so a duplicated slot changes
nothing (rung 1 dedups by spectrum; either layout reduces to it).

Units. The matching stream's unit is one formula group: k <= K members, each a query (its spectra), against the
group's list of n <= C rows (which holds the members' truths: q_truth[u, i] is member i's column). Every member's
spectra are scored against every column: instance (molecule q_mol[u, c], a spectrum slot of member i) adds to cell
(u * K + i) * C + c (`i_cell`; U * K * C for NLL and padding instances). K = 1 is rung 1's `KShape` byte for byte (a
unit is one R member against its list), which is why `OmniShape` subclasses it and `KCollator` fills it unchanged.

Reads. The decision rule (score(c) = lambda log prior + tau sum_x rho_x log p(x | c, z) + R + the own reference)
has no donors, so a read batch is units of K = 1: per query (an S1 query's spectra, one query), its candidate list
in units of C columns (a long list spans several units of the one query, whose slots the units share), every
instance in a cell. `OmniRead` returns per instance spec_ll, per slot log_rho and per cell R; the reader forms the
rho-weighted sum per cell (instance -> slot is i_spec). q_truth is the truth's column where the list holds it (0
else): reads never train, so `check_units` does not apply.

Static shapes. Everything a graph reads is a capacity of `OmniShape`; per-step variation is in the counts
(`n`: molecules, instances; `n_omni`: queries, units, edit pairs, options) and in which shape the step takes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import torch

from casmi.chem import ELEMENTS
from casmi.e2s.gpumatch import segments
from casmi.e2s.ktrain import KShape
from casmi.forward.data import ITEMS
from casmi.forward.kinetics import (  # noqa: F401
    ADDUCT_CLASSES,
    CLASS_OUT,
    N_ENERGIES,
    R_DIM,
    RHO_KNOTS,
    ROW_TERMS,
)
from casmi.forward.peak_mass import PeakMass

if TYPE_CHECKING:
    from casmi.omni.readout import ListInputs

# --------------------------------------------------------------------------------------------- kinetic numbers
# The emission's per-row layout (`docs/history/e2s-target-design-2026-11-15.md`, section 4) is rung 2's
# (`casmi.forward.kinetics`: ADDUCT_CLASSES, N_ENERGIES, R_DIM, RHO_KNOTS, CLASS_OUT, ROW_TERMS), imported above, the
# one source.
PEAK_POWER = 0.5  # p_w is intensity ** PEAK_POWER, normalised per spectrum (`PackedSpectra.build`'s `power`)
# `s_drop`'s acquisition dropout bits (rung 2's `KCollator`'s values; its library bit 1 has no reader: no arm embeds
# the library, `casmi.forward.model.ForwardConfig.library`).
DROP_BITS = {"domain": 2, "adduct": 4}

# The prior's source classes (target design, section 7), `m_class`'s values.
PRIOR_CLASSES = ("natural", "pubchem_lit", "pubchem", "generated_one", "generated_deep")


class RowTerms(NamedTuple):
    """A (rows, ROW_TERMS) float32 block of kinetic numbers, viewed per term (no copy). Row r's item logit at
    adduct class a, energy component e of spectrum x (rung 2's form):
        alpha[r, a, i] - (E[r, a] - kappa[r, a, i]) u1(x, e) - eta[r] u2(x, e) + <w[r], r(x)> + tau terms."""

    alpha: torch.Tensor  # (rows, classes, ITEMS)
    kappa: torch.Tensor  # (rows, classes, ITEMS)
    barrier: torch.Tensor  # (rows, classes)
    eta: torch.Tensor  # (rows,)
    w: torch.Tensor  # (rows, R_DIM)

    @classmethod
    def of(cls, t: torch.Tensor) -> RowTerms:
        n, C = t.shape[0], len(ADDUCT_CLASSES)
        per = t[:, : C * CLASS_OUT].view(n, C, CLASS_OUT)
        tail = t[:, C * CLASS_OUT :]
        return cls(per[..., :ITEMS], per[..., ITEMS : 2 * ITEMS], per[..., -1], tail[:, 0], tail[:, 1:])


# ------------------------------------------------------------------------------------------------------- batch


@dataclass(frozen=True)
class OmniShape(KShape):
    """`KShape` (`RaggedShape` + rank units) generalised to K members a unit, plus queries, lattice rows, prior inputs
    and edit pairs. Each block is present only if its capacity is nonzero (or its flag set), so a shape carries only
    what its step reads; with members = 1 and nothing else the layout is `KShape`'s, field for field.

    units, members (K), cands (C): unit grids (module docstring). weighted: per column a log-weight `q_logw` (the
    mining rounds' sampled-softmax correction, added to the candidate direction's logits; 0 for a member's truth).
    queries: per spectrum slot its query `s_query` (slots of a query contiguous), and per member its query
    `q_query`. raw_peaks (implied by queries: Q reads it): per slot its peak count before any cap `s_raw_peaks`
    (cut: s_raw_peaks > s_peaks; every kept peak is shipped), the kinetics emission's cut flag.
    drop: per slot its acquisition dropout bits `s_drop` (`DROP_BITS`, drawn by the collator; rung 2's field, which
    `KShape` carries once rung 2 lands, and this flag then goes).
    lattice: lattice rows a batch holds, in instance order; per instance first its selected rows (`i_lattice` of
    them, mass order: the subformulas that annotate an observed peak and no fragment reaches, `casmi.omni.structure`'s
    docstring), then its sampled rows (`i_lattice_rest`, at most `lattice_sample`): a uniform draw without
    replacement from its unselected lattice, `i_lattice_unseen` subformulas in all (every one when it has at most
    `lattice_sample`). The unselected lattice: the subformulas u <= M of the molecule's formula that no fragment
    row's items reach, not selected, and with a valid plain item in some column (`gpumatch.item_table`'s validity
    without the window: n_H + dh >= 0, 1 < m <= the precursor cap); a subformula with no valid item emits nothing,
    so it is no part of the normaliser. Both kinds in (mass, index) order. 64 by default: on real NLL instances
    (unseen p50 6k, none <= 64) the estimate's relative std is CV / sqrt(rest), about .16 at 64 against .32 at 16
    for N(0, 1) logits, and its log is biased low by about half its square, which grows as training spreads the
    logits. The sampled rows estimate the unselected lattice mass for the normaliser: scored by the same
    S as the selected rows, each enters it with weight unseen / rest (`lattice_index`'s lattice_logw), so the
    normaliser's lattice sum is unbiased (exact when every one is shipped) and the lattice's unobserved mass is
    paid by the same parameters that earn its observed mass; a free remainder term would be driven to zero by any
    likelihood loss, and lattice mass then seen only where it explains a peak. The collator draws fresh each
    training batch; reads draw from a seed of (molecule, spectrum), so a read is deterministic.
    lattice_box, lattice_combos: the exact unseen-lattice normaliser's (`LatticeNorm`) capacities, summed over a
    batch's instances: its whole box prod_e (M_e + 1) (reached and selected rows included: the op enumerates the box
    on the device and masks it, so the box, not the unseen count, is what it holds; it bounds the per-molecule reach
    mask too, every molecule having an instance), and its heavy combinations prod_{e != H} (M_e + 1) (the op's
    programs). Each depends on the formula alone (`casmi.omni.lattice.box_counts`). An instance past either is
    dropped whole, a prefix-closed cut, and counted in `LatticeNorm.overflow`, which must read 0. prior_inputs: per molecule its source class and literature count (`ScalarPrior`). edits, options:
    G's pairs and their (cut, delta) options, options of a pair contiguous."""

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
    matched_donors: bool = False  # the unit is an explicitly matched two-way rank comparison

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
        f = super().fields()  # KShape's, whatever it holds; K members widen two of its fields in place (same order)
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
            f["n_omni"] = (i64, (4,))  # queries, units, edit pairs, options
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
    """The unit grids of a batch, decoded (`units`). K, C: the shape's members and cands."""

    k: torch.Tensor  # (U,) int64 members (0: a padding unit)
    n: torch.Tensor  # (U,) int64 list rows
    truth: torch.Tensor  # (U, K) int64 member i's column: < n, distinct within a unit (the collator's to ensure)
    mol: torch.Tensor  # (U, C) int64 column c's batch molecule
    member: torch.Tensor  # (U, K) bool: member i is real
    live: torch.Tensor  # (U, K, C) bool: member i real and column c a list row
    prior_den: torch.Tensor  # (U, K, C) bool: rung 1's prior denominator (every row but another member's truth)
    logw: torch.Tensor  # (U, C) float32 log-weights (zeros unless `weighted`)
    query: torch.Tensor | None  # (U, K) int64 member i's query (with queries)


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
    """Per cell the sum of its instances' x (S,): (cells,). Instances outside every cell (NLL, padding) carry the
    sentinel `cells` and fall in the dropped slot (rung 1's `KLoss` sum, the same order)."""
    return torch.zeros(cells + 1, device=x.device, dtype=x.dtype).index_add(0, i_cell.long(), x)[:cells]


class Edits(NamedTuple):
    """G's pairs and options, decoded (`edits`)."""

    mol: torch.Tensor  # (P,) int64 the seed's batch molecule
    query: torch.Tensor  # (P,) int64 the truth's query
    n: torch.Tensor  # (P,) int64 options (0: padding)
    target: torch.Tensor  # (P,) int64 the true option, within the pair's
    pair: torch.Tensor  # (O,) int64 the option's pair (P for padding)
    frag: torch.Tensor  # (O,) int64 the substituent: a 1-cut fragment of the seed (batch fragment index)
    delta: torch.Tensor  # (O, ELEMENTS) int64 new minus old substituent formula
    dmass: torch.Tensor  # (O,) float64 its mass


def edits(v: dict[str, torch.Tensor], shape: OmniShape) -> Edits:
    P, Op = shape.edits, shape.options
    n_opt = v["n_omni"][3]
    real = torch.arange(Op, device=n_opt.device) < n_opt
    return Edits(mol=v["g_mol"].long(), query=v["g_query"].long(), n=v["g_n"].long(), target=v["g_target"].long(),
                 pair=torch.where(real, v["o_pair"].long(), P), frag=v["o_frag"].long(), delta=v["o_delta"].long(),
                 dmass=v["o_dmass"])


# ------------------------------------------------------------------------------------------- device indexes


STRUCTURE_INDEX = ("slot_formula", "formula_mol", "inst_mol_formula")
SPECTRUM_INDEX = ("u_valid", "up_spec", "up_valid")


def structure_index(x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What S's per-row heads read beyond the batch, taken from `gpumatch.expand`'s second dict `x` (which computes
    them): per fragment slot its batch formula ("slot_formula", (slots,) int64; `formulas` for padding slots), per
    formula its molecule ("formula_mol", (formulas,) int64), per instance its molecule's own formula, the last of
    its rows ("inst_mol_formula", (S,) int64; 0 for padding)."""
    return {k: x[k] for k in STRUCTURE_INDEX}


def spectrum_index(v: dict[str, torch.Tensor], shape: OmniShape) -> dict[str, torch.Tensor]:
    """Q's view of the distinct spectrum slots and their peaks, from the spectrum fields alone (s_peaks), so Q runs,
    and is tested, with no candidate in the batch: "u_valid" (Su,) bool; "up_spec" (Pu,) int64 a peak's slot (Su for
    padding); "up_valid" (Pu,) bool. The same values as `gpumatch.expand`'s fields of these names (SPECTRUM_INDEX),
    which the model passes instead; the instance side (an instance's slot "inst_spec", an instance peak's distinct
    peak "peak_u") is `expand`'s alone."""
    npk = v["s_peaks"].long()
    us, _, upv, _ = segments(npk, shape.upeaks)
    return {"u_valid": npk > 0, "up_spec": torch.where(upv, us, shape.uspectra), "up_valid": upv}


def lattice_index(v: dict[str, torch.Tensor], shape: OmniShape) -> dict[str, torch.Tensor]:
    """Per lattice row its instance ("lattice_inst", (lattice,) int64; `spectra` for padding rows), its molecule
    ("lattice_mol", 0 for padding), whether it is real ("lattice_valid", bool), whether it is a selected row (an
    item row the matching scores: "lattice_seen", bool) or a sampled one (normaliser only), and its log weight in
    the normaliser ("lattice_logw", float32: 0 for selected and padding rows, log(unseen / rest) for sampled), from
    the instances' counts (`OmniShape.lattice`: per instance its selected rows, then its sampled rows)."""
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
    """The collator's host check of the unit conventions (`Units`), before a buffer ships: per real unit
    2 <= k <= members (one-member units leave the rank stream: their negatives cannot be centred; they stay in the
    NLL), k <= n, and its members' truths distinct columns < n; padding units (n = 0) have k = 0. The device never
    checks (a check there is a host sync per step)."""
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


# ------------------------------------------------------------------------------------------------- outputs


class LatticeNorm(Protocol):
    """The exact unseen-lattice normaliser, `kinetics.Emission.forward`'s `norm` hook: per instance its unseen
    lattice rows (the box u <= M minus its reached and selected rows, under the validity cut; weight 1) summed over
    their valid plain items. S builds it (`StructureOut.norm`): it holds what values the rows (psi, the lattice head)
    and enumerates them on the device, never materialised (`casmi.omni.lattice_norm`); `kinetics.NormaliserRows`
    over the same rows materialised is its oracle. One call, so a fused op can run one backward pass over the rows
    for both of its outputs: the detected mass needs the full energy normaliser, which the kinetic mass completes,
    and the detected mass's gradient into z joins the kinetic one's upstream before any row is touched.

    `normalise(terms, inst, cls, z)`: `terms` the table's row terms (ROW_TERMS) float32, `inst` (S, INST_WIDTH)
    float32 per instance its acquisition terms (`kinetics.INST_LAYOUT`; it carries Q's gradient), `cls` (S,) int64
    its adduct class, `z` (S, N_ENERGIES) float32 the energy normaliser of the instance's own rows. Returns z merged
    with the unseen rows' summed exp(logit) per energy (where(finite, logaddexp), as `NormaliserRows.normalise`), and
    (S,) the log of the unseen rows' summed detected mass under the merged z: the likelihood's item normaliser's
    extra term (log_extra), -inf where an instance has no unseen row. Set by it: absmax, () float32, the unseen rows'
    largest |logit| before the cap (joined to the emission's monitor); optionally cap, (len(CAP_STATS),) float64,
    their depth in it (`casmi.forward.model.cap_stats`; joined to the emission's, which without it counts the item
    rows' alone); overflow, () int64, the instances dropped past
    `OmniShape.lattice_box` or `lattice_combos` (`OmniLoss`'s unseen_overflow, which must read 0); unseen_max, (S,)
    float32, per instance its unseen rows' largest capped logit (-inf for none), the monitor that sets it against
    the selected rows' logsumexp (unseen mass a step's rows would not see)."""

    absmax: torch.Tensor
    overflow: torch.Tensor
    unseen_max: torch.Tensor

    def normalise(self, terms: torch.Tensor, inst: torch.Tensor, cls: torch.Tensor, z: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """(S, N_ENERGIES) the merged energy normaliser; (S,) the unseen rows' log detected mass under it."""
        ...


class ItemPrice(Protocol):
    """Priced explanations, `Emission.price`'s hook: per item row of the kinetics emission an additive term in each
    of its items' soft-capped logits at every energy, at native [row, item] (`casmi.forward.kinetics.Emission.
    _kinetics`' `row_price`): a log factor on the item's share the cap does not bound, before the validity mask and
    every normaliser, so the price moves the energy normaliser, the item share, the isotope sub-items, detection
    and the detected mass as the row's own logits do. The cap that bounds the kinetic logit (30) does not bound a
    price; every normaliser it reaches is a max-shifted log-sum-exp in float32, so no finite price overflows one.

    `__call__(s, q, b, v, shape)`: S's and Q's outputs, the emission's batch `b` after `merge_lattice` (its rows:
    row_spec the instance, row_formula the structure table's row, row_mass, row_h, row_o, row_lattice; with
    sampled normaliser rows their norm_* alike), the views `v` and the shape. Returns {"row_price": (rows, ITEMS)
    float32}, and with materialised normaliser rows in `b` (norm_spec) also "norm_price" (norm rows, ITEMS): a
    priced item row over an unpriced partition is refused. Priced columns may instead have shape (rows, 1),
    supplying one shared scalar per formula/acquisition row. An enumerated normaliser (`StructureOut.norm`) takes no
    price, so the hook and it are exclusive."""

    def __call__(self, s: StructureOut, q: QueryOut | None, b: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                 shape: OmniShape) -> dict[str, torch.Tensor]: ...


class StructureOut(NamedTuple):
    """S, per candidate and query-free. The structure table is the batch's formula rows, then with lattice rows on
    its lattice rows: table row r < formulas is formula r; formulas + l lattice row l (selected or sampled per
    instance, `OmniShape.lattice`; valued per (c, u, a) alone by one function of both kinds; only its instance's
    adduct-class block is read, the others are 0). E matches the selected rows and puts the sampled ones in the
    normaliser alone, each weighted by `lattice_index`'s lattice_logw: no remainder term.

    frag, glob: the fwd-v2 trunk's fragment slot states (slots, d_model) at the autocast dtype and molecule states
    (mols, d_model) (`ForwardModel.fragment_states`). row_terms: (table rows, ROW_TERMS) float32 kinetic numbers
    (`RowTerms`; table rows = formulas, or formulas + lattice), None in the pair emission. row_state: (table
    rows, d_row) the rows' states, R's and
    G's input (R reads it detached unless `OmniConfig.readout_grad`), None where neither runs. norm: the exact
    unseen-lattice normaliser (`LatticeNorm`), which E passes through to the kinetics emission; None without the
    lattice."""

    frag: torch.Tensor
    glob: torch.Tensor
    row_terms: torch.Tensor | None = None
    row_state: torch.Tensor | None = None
    norm: LatticeNorm | None = None


class QueryOut(NamedTuple):
    """Q, per query and candidate-independent: computed from the query's spectra and their acquisitions alone (no
    candidate, no library). Zero-initialised offsets, so a fresh Q leaves the kinetics emission as the acquisition
    alone sets it (the gate excepted: Q's replaces the emission's own).

    z: (queries, d_z) float32 the query latent. Per spectrum slot (uspectra,) float32: du1 added to every energy
    component's u1 = 1/T (z reaches the emission only through it), du2 to u2, dr (uspectra, R_DIM) to r(x),
    floor_shift to the log detection floor (rung 2's `SpectrumTerms.floor_shift`); log_rho the log reliability
    weight, logsigmoid of Q's logit: rho_x = sigmoid in (0, 1), not normalised over a query, multiplies the
    spectrum's log-likelihood in every query sum (matching scores, the decision rule), never in the NLL training loss
    (where it would shrink trivially). Per distinct peak (upeaks,): gate, the bounded noise logit (|t| <=
    `casmi.forward.model.NOISE_GATE_BOUND`; E reads it through the batch's peak_u), and state (upeaks, d_q),
    q_p, R's and G's peak input (None where neither runs). gate_cap (len(CAP_STATS),) float64: how deep the valid
    peaks' gate logits sit in the bound (`casmi.forward.model.cap_stats`), a monitor (None: not reported). query_h,
    peak_h, peak_query, peak_valid: the trunk's final states J pools (`casmi.omni.inverse`)."""

    z: torch.Tensor
    du1: torch.Tensor
    du2: torch.Tensor
    dr: torch.Tensor
    floor_shift: torch.Tensor
    log_rho: torch.Tensor
    gate: torch.Tensor
    state: torch.Tensor | None
    gate_cap: torch.Tensor | None = None
    # J's inputs (`casmi.omni.inverse`): per query the mean of its valid slots' final states (queries, d); per distinct
    # peak its final state (upeaks, d), its query (upeaks,) int64 and whether it is a real peak (upeaks,) bool.
    query_h: torch.Tensor | None = None
    peak_h: torch.Tensor | None = None
    peak_query: torch.Tensor | None = None
    peak_valid: torch.Tensor | None = None


class EdgeTable(NamedTuple):
    """The (item, peak) edges of a batch's matching, exported by the kinetics emission (its owner) for R: one entry
    per (item row, item column, instance peak) within the matching tolerance, `shape.edges` entries, the first `n`
    real, grouped by peak (ascending), within a peak by column then item row (the kernel's order). R needs the
    peak order (its segment sums read the edges as presorted by peak), not the order within a peak; padding entries hold peak = the instance peak capacity and table_row = the
    structure table's size, `StructureOut.row_terms.shape[0]` (sentinels R's scatters drop; without lattice rows the
    table is the formulas alone, so this is rung 2's formula count), zeros elsewhere. Sampled lattice rows have no
    edges. An item row is a structure table row's
    ion at one isotope order (rung 2's `isotope_rows`: order 0 the monoisotope, 1 and 2 the +1, +2 centroids).
    Detached from nothing: dmz, ppm and log_share carry S's and E's gradient (`OmniModel` hands R them detached
    unless `OmniConfig.readout_grad`); gate carries Q's (candidate-free), always kept."""

    peak: torch.Tensor  # (E,) int64 instance peak (its instance: peak_spec[peak], its distinct peak: peak_u[peak])
    table_row: torch.Tensor  # (E,) int64 the structure table row (formula r, or selected lattice row
    #                           formulas + l)
    iso: torch.Tensor  # (E,) int64 the isotope order of the edge's item row (0, 1, 2)
    col: torch.Tensor  # (E,) int64 item column (H shift, water losses, carrier: `gpumatch.columns`)
    dmz: torch.Tensor  # (E,) float32 the calibrated mass error d (peak minus item m/z, less the (domain, mode)
    #                    offset) in units of the instance's mass tolerance sigma
    ppm: torch.Tensor  # (E,) float32 the same d in ppm of the peak m/z
    gate: torch.Tensor  # (E,) float32 the bounded noise logit of the edge's peak (Q's, or the emission's own)
    log_share: torch.Tensor  # (E,) float32 log of the item's predicted share of the candidate's spectrum: the log
    #                          softmax over the spectrum's valid items, isotopes and detection included (not a
    #                          responsibility within the peak; R forms that from log_share, dmz and gate)
    n: torch.Tensor  # () int64 real edges


class EmissionOut(NamedTuple):
    """E, per (candidate, spectrum) instance. spec_ll (S,) float32: log p(x | c, z), the weighted peak log-likelihood
    (rung 1's "spec_ll"). gate (S,) float32: the instance's noise logit, rung 1's "noise_gate" (the molecule gate's
    per instance, or the peak-weighted mean of a per-peak gate). logit_absmax () float32: the largest item logit
    before its cap. edges, edge_overflow, hit_overflow () int64: the matching's counts (overflows must be 0). table:
    the edges themselves where R runs, else None. Monitors (None: not reported), (len(CAP_STATS),) float64 each
    (`casmi.forward.model.cap_stats`): logit_cap, how deep the valid item logits sit in their cap; gate_cap, the
    per-peak gate logits in their bound (Q's or the emission's own)."""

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
    """A batch's unit grids (U, K, C) float32, in the two parts a structure-only term can enter (`objective`'s C1):
    ll(i, c) = sum over member i's instances x in cell (i, c) of rho_x log p(x | c, z); w(i, c) = sum of their rho_x
    (the spectrum count with Q off), so a per-spectrum term f(c) enters ll as w(i, c) f(c); r(i, c) R's logit, a
    per-cell term (None with R off). s(i, c) = ll + r (`raw`), what inference ranks."""

    ll: torch.Tensor
    w: torch.Tensor
    r: torch.Tensor | None = None

    @property
    def raw(self) -> torch.Tensor:
        return self.ll if self.r is None else self.ll + self.r


class OmniOut(NamedTuple):
    """`OmniModel`'s forward. prior: (mols,) float32 log prior of each batch molecule, from the detached molecule
    states (rung 1's: the prior trains on them, never into them; zeros without a prior). readout:
    (cells,) float32 R(i, c), None with R off. edit: (options,) float32 G's logits, None with G off. log_rho:
    (uspectra,) float32, None with Q off (rho = 1); rho: (S,) float32 its exp per instance, None with Q off.
    readout_list: in a read with R's list term, its inputs per instance peak (`casmi.omni.readout.ListInputs`; the
    reader adds R_list over whole lists), else None (a step adds R_list to `readout` itself)."""

    s: StructureOut
    e: EmissionOut
    prior: torch.Tensor
    readout: torch.Tensor | None
    edit: torch.Tensor | None
    log_rho: torch.Tensor | None
    rho: torch.Tensor | None
    readout_list: ListInputs | None = None
