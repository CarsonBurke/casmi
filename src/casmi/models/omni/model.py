"""`OmniModel`: S, Q, E, R, G and the prior wired into one network, each part behind a switch
(`docs/history/omni-model-2026-11-15.md`, "The network" and "Build"). Shared: changes go through the lead.

Every switch off is rung 1 (`casmi.e2s.ktrain.KNet`): fwd-v2's network split into S's `FragmentEncoder` and E's
`PairHead` (the same modules under the same names, the same computation: `casmi.forward.model.FragmentEncoding`,
`casmi.e2s.ktrain.FusedPairHead`), so a fwd-v2 checkpoint loads into it (`OmniModel.load_forward`) and computes what
`KNet` computes, operation for operation, with the same losses and the same optimiser split. `tests/models/test_omni.py`
asserts equal outputs and gradients on the toy packed batches of `tests/models/test_e2s_ktrain.py`, and that a fresh model
of a seed is a fresh `KNet` of that seed (rung 1 trains from its seed: `casmi.forward.model.build_forward`).
The one difference: no arm embeds the spectrum's library (`ForwardConfig.library` False; `casmi.omni.query`,
"Labels"), the control included, so the control is rung 1 without fwd-v2's library embedding (`KNet` of the same
config), and a fwd-v2 checkpoint's library rows are dropped on load. Rung 1 as trained (with them) is not
reproduced bit for bit. That control is what each ladder step (control; + E; + matching; + Q; + R; + prior; + G) and each removal arm is
read against.

  switch      off (rung 1)                                     on
  emission    "pair": fwd-v2's FiLM pair head, its gate         "kinetics": per-row kinetic numbers under the
                                                                observation model (isotopes, detection floor)
  lattice     fragment formula rows only                       + lattice rows (psi(c) x e(u, a)); needs kinetics
  query       spectra independent, rho = 1, the emission's     Q: z, u-axis offsets, rho_x, per-peak gate and q_p;
              own gate
  readout     R = 0                                            R(i, c) from (row, peak) edges; needs Q (q_p);
                                                                readout_list adds the list term R_list
  edit        no edit stream                                   G's (seed, cut, delta) logits (not built: H1);
                                                                needs Q
  matching    "list": per member a raw-s CE over its list      "donor": query direction + donor-centred
                                                                candidate direction (C1)
  prior       "head" (full arm) / "none" (mle arm)             "scalar": beta_class + gamma min(log1p(lit), cap)

The step modules (`OmniLoss`, `OmniRead`) are `RaggedModel`s like `KLoss` and `KRead`: they take the host buffer's
device views, expand them inside the compiled, captured step and return dicts of tensors, so `GraphedForward` and
`compile_static` run them unchanged. `KStep` runs rung 1 only; the omni step (`OmniStep`, summing every loss
`OmniLoss` returns) is the trainer builder's.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import nn

from casmi.e2s.gpumatch import RaggedModel, expand
from casmi.e2s.ktrain import MATCH_INFO, prior_optimizers
from casmi.forward.kinetics import FLOORS, adduct_tables
from casmi.forward.model import INDEX_FIELDS, NOISE_GATES, ForwardConfig, ForwardModel, build_forward
from casmi.forward.train import hidden_matrices
from casmi.omni import objective
from casmi.omni.contracts import (
    SPECTRUM_INDEX,
    OmniOut,
    OmniShape,
    Scores,
    cell_sum,
    edits,
    lattice_index,
    structure_index,
    units,
)
from casmi.omni.edit import EditHead
from casmi.omni.emission import Emission, PairHead
from casmi.omni.intensity import IntensityHead
from casmi.omni.inverse import Inverse
from casmi.omni.pathways import FragmentEnergyPathways, FragmentPathways
from casmi.omni.prior import Prior, ScalarPrior
from casmi.omni.query import DOMAIN_UNKNOWN, Query
from casmi.omni.readout import Readout
from casmi.omni.structure import FragmentEncoder, Structure
from casmi.training import make_optimizers

EMISSIONS = ("pair", "kinetics")
MATCHINGS = ("list", "donor")
PRIORS = ("none", "head", "scalar")


@dataclass
class OmniConfig:
    """The network (module docstring). `model`: fwd-v2's trunk config (`KConfig.model` of the checkpoint's), taken
    without the library embedding whatever it says (`ForwardConfig.library`: the network reads no library). Part
    sizes: d_row the structure table rows' state; d_psi the lattice's molecule factor; Q's token width, layers,
    latent and peak state; R's and G's hidden widths."""

    model: ForwardConfig
    emission: str = "pair"
    lattice: bool = False
    query: bool = False
    readout: bool = False
    edit: bool = False
    matching: str = "list"
    prior: str = "head"
    prior_hidden: int = 256  # "head": rung 1's `KConfig.prior_hidden`
    gate_detach: bool = False  # "pair" without Q: rung 1's `KConfig.gate_detach`
    readout_grad: bool = False  # R reads S's row states and E's edge numbers with their gradient (an arm; C1)
    readout_list: bool = False  # R's list term, R_list (`casmi.omni.readout`); its evidence detached in every arm
    inverse: bool = False  # J, the inverse channel (`casmi.omni.inverse`): added to R's per-cell term; needs Q
    inverse_grad: bool = False  # J reads S's molecule states with their gradient (an arm; C1)
    adducts: tuple[str, ...] = ()  # the spectra's adduct vocabulary ("kinetics")
    # The kinetics acquisition's detection floor and scale: per domain, or per domain plus an offset by the raw peak
    # count ("density", `casmi.forward.kinetics.Acquisition`).
    floor: str = "domain"
    d_row: int = 128
    d_psi: int = 32
    query_dim: int = 128
    query_layers: int = 2
    d_z: int = 16
    d_q: int = 64
    query_heads: int = 4
    readout_dim: int = 64
    readout_heads: int = 4
    edit_dim: int = 64
    inverse_dim: int = 128
    inverse_heads: int = 4
    neutral_domain: bool = False
    no_ce_quadrature: bool = False  # 3-point learned monotonic quadrature for CE=NaN scans
    learned_stepped_weights: bool = False  # learned energy-dependent mixture weights for stepped-CE scans
    domain_blind_r: bool = False  # remove domain_id from r(x) & Q.dr so domain enters ONLY low-DOF measurement/CE calibration
    grass_tau: float = 0.0  # >0: soft <1% grass peak reweighting in Emission (Forward-v5-Physics-v3 style)
    absence_weight: float = 0.0  # >0: bilateral absent-peak matching weight (c * smooth_log_m via item_presence)
    intensity_scale: float = 0.0  # conditional relative-intensity score from the existing kinetic edges
    bilateral_scale: float = 0.0  # divergence of conserved detected ion mass and linear retained intensities
    missing_peak_scale: float = 0.0  # penalty of a high-intensity predicted ion outside retained peak windows
    fragment_pathways: str = ""  # "early"/"late" fixed-state controls, "energy" trainable nodewise pooling

    def __post_init__(self):
        if isinstance(self.model, dict):  # a JSON round trip
            self.model = ForwardConfig(**self.model)
        self.adducts = tuple(self.adducts)
        self.model = replace(self.model, library=False)  # no arm embeds the library: a label, not a measurement
        if self.emission not in EMISSIONS or self.matching not in MATCHINGS or self.prior not in PRIORS:
            raise ValueError(f"emission in {EMISSIONS}, matching in {MATCHINGS}, prior in {PRIORS}")
        if self.floor not in FLOORS or (self.floor != "domain" and self.emission != "kinetics"):
            raise ValueError(f"floor in {FLOORS}, and other than 'domain' only under the kinetics emission")
        if self.lattice and self.emission != "kinetics":
            raise ValueError("lattice rows are scored only by the kinetics emission")
        if self.emission == "kinetics" and (len(self.adducts) != self.model.n_adducts or self.model.noise_gate != "peak"):
            raise ValueError("the kinetics emission needs the n_adducts adduct names and the peak gate (its own, "
                             "sized by the model's noise_dim, noise_layers and noise_ffn, as rung 2's head)")
        if self.gate_detach and (self.query or self.emission != "pair"):
            raise ValueError("gate_detach is fwd-v2's molecule gate's: no such gate with Q or the kinetics emission")
        if (self.readout or self.edit) and not self.query:
            raise ValueError("R and G read Q's peak states (q_p): readout and edit need query")
        if (self.readout or self.edit) and self.d_q < 1:
            raise ValueError("R and G read Q's peak states: d_q > 0")
        if self.inverse and not self.query:
            raise ValueError("J reads Q's per-query and per-peak states: inverse needs query")
        if self.readout_list and not self.readout:
            raise ValueError("R's list term is part of R: readout_list needs readout")
        if self.readout and self.emission != "kinetics":
            raise ValueError("R reads the kinetics emission's edge table: readout needs emission 'kinetics'")
        if not 0 <= self.intensity_scale < float("inf") or (self.intensity_scale and self.emission != "kinetics"):
            raise ValueError("intensity_scale must be finite and nonnegative, and needs kinetic edges")
        if not 0 <= self.bilateral_scale < float("inf") or (self.bilateral_scale and self.emission != "kinetics"):
            raise ValueError("bilateral_scale must be finite and nonnegative, and needs kinetic edges")
        if not 0 <= self.missing_peak_scale < float("inf") or (
                self.missing_peak_scale and (not self.bilateral_scale or self.lattice)):
            raise ValueError("missing_peak_scale needs a positive bilateral_scale and materialized native ion rows")
        if self.fragment_pathways not in ("", "early", "late", "energy") or (
                self.fragment_pathways and (self.emission != "kinetics" or self.lattice)):
            raise ValueError("fragment pathways need native kinetic formula rows without a lattice")
        if self.prior == "head" and self.prior_hidden < 1:
            raise ValueError("the prior head needs prior_hidden > 0 (the mle arm is prior 'none')")

    @property
    def rung1(self) -> bool:
        """Whether every switch is off: the network is `KNet`'s."""
        return (self.emission, self.lattice, self.query, self.readout, self.edit, self.matching) == (
            "pair", False, False, False, False, "list") and self.prior != "scalar" and not self.neutral_domain


def _fresh(on: bool, part, *args, **kwargs):
    """`part(*args)` built in a fork of the RNG (None if not `on`): it draws from the state it found and leaves it
    as it was, so no part's initialisation depends on which other parts exist."""
    if not on:
        return None
    with torch.random.fork_rng(devices=[]):
        return part(*args, **kwargs)


# The losses a step may carry: every batch's NLL; a unit batch's matching (and the prior head's CE); an edit batch's
# edit CE. A parameter set is stepped in a step iff one of its losses is there (`OmniModel.param_sets`).
LOSSES = frozenset({"nll", "units", "edit"})


class ParamSet(NamedTuple):
    """Parameters every one of `losses` reaches, and no other loss: stepped exactly in the steps carrying one of
    them, so an optimiser never sees a parameter without its gradient (Muon stacks its matrices; a captured step
    fixes its parameter list). `hidden`: those of `params` Muon takes (`hidden_matrices`' rule)."""

    params: list[nn.Parameter]
    hidden: list[nn.Parameter]
    losses: frozenset[str]


class OmniModel(nn.Module):
    """The parts (module docstring), initialised as rung 1 is: S's encoder and the pair head in fwd-v2's one stream
    (`build_forward`), then the prior head (`KNet`'s order), so a fresh all-off model is a fresh `KNet` of the same
    seed parameter for parameter (rung 1 trains from its seed, not from a checkpoint). The pair head is drawn in
    every config (the kinetics emission discards it; Q drops its gate), so the encoder's initialisation never
    depends on the switches; the new parts each draw from the state the prior head leaves (`_fresh`)."""

    def __init__(self, cfg: OmniConfig):
        super().__init__()
        self.cfg = cfg
        kinetics = cfg.emission == "kinetics"
        intensity = cfg.intensity_scale > 0
        encoder, pair = FragmentEncoder(cfg.model, build=False), PairHead(cfg.model, build=False)
        build_forward(cfg.model, encoder, pair)
        if kinetics and cfg.model.frag_layers:
            encoder.attach_cascade(pair)
        self.structure = Structure(cfg.model, kinetics, cfg.lattice, cfg.readout or cfg.edit or intensity,
                                   cfg.d_row, cfg.d_psi,
                                   adduct_tables(cfg.adducts) if cfg.lattice else None, encoder)
        d = cfg.model.d_model
        d_frag = encoder.out_dim
        self.prior = Prior(d, cfg.prior_hidden) if cfg.prior == "head" else None
        self.scalar_prior = _fresh(cfg.prior == "scalar", ScalarPrior)
        if cfg.query and not kinetics:
            pair.drop_gate()  # Q's per-peak gate replaces it
        # The kinetics emission keeps its own per-peak gate (fwd-v2's config) only with Q off: Q's replaces it.
        pathway = _fresh(cfg.fragment_pathways in ("early", "late"), FragmentPathways,
                         d_frag, cfg.adducts, cfg.fragment_pathways == "early")
        energy_pathway = _fresh(cfg.fragment_pathways == "energy", FragmentEnergyPathways, d_frag, cfg.adducts)
        self.emission = (_fresh(True, Emission, cfg.adducts, cfg.lattice, cfg.readout or intensity,
                                None if cfg.query else cfg.model, price=pathway, floor=cfg.floor,
                                bilateral=bool(cfg.bilateral_scale), veto=bool(cfg.missing_peak_scale),
                                energy_pathways=energy_pathway, no_ce_quadrature=cfg.no_ce_quadrature,
                                learned_stepped_weights=cfg.learned_stepped_weights,
                                domain_blind_r=cfg.domain_blind_r, grass_tau=cfg.grass_tau,
                                absence_weight=cfg.absence_weight)
                         if kinetics else pair)
        self.query = _fresh(cfg.query, Query, cfg.query_dim, cfg.query_layers, cfg.d_z,
                            cfg.d_q if cfg.readout or cfg.edit else 0, cfg.model.n_adducts, cfg.query_heads,
                            domain_blind_r=cfg.domain_blind_r)
        self.readout = _fresh(cfg.readout, Readout, cfg.d_row, cfg.d_q, cfg.readout_dim, cfg.readout_heads,
                              cfg.readout_list)
        self.edit = _fresh(cfg.edit, EditHead, cfg.d_row, cfg.d_q, cfg.edit_dim)
        self.inverse = _fresh(cfg.inverse, Inverse, cfg.query_dim, cfg.model.d_model, cfg.inverse_dim,
                              cfg.inverse_heads, cfg.inverse_grad)
        self.intensity = _fresh(intensity, IntensityHead, cfg.d_row, cfg.model.n_adducts)

    # The pair-reduction protocol `RaggedModel` checks (scatter reduction; nothing of a batch to admit).
    pair_lse_backend = "scatter"

    def _validate_forward(self, batch, *, amp_dtype=None):
        return "scatter"

    def load_forward(self, state: dict[str, torch.Tensor]) -> None:
        """A fwd-v2 checkpoint's weights (`ForwardModel.state_dict()`, the arms' start): the encoder's keys into S's
        encoder, the pair head's into E's `PairHead`, each loaded strictly, so a key that belongs to neither, or a
        module missing from the checkpoint, is an error; the noise gate's keys are dropped where Q supplies the
        gate (the head has none). The kinetics emission has no pair head; its own gate (Q off) is fwd-v2's per-peak
        gate by construction (`ConditionEncoder` `cond`, `PeakNoise` `peak_noise`), so each of the two the
        checkpoint holds loads strictly (a molecule-gated checkpoint has no `peak_noise`: that one starts fresh) and
        the rest of the head's keys are dropped. The condition's library embedding (`cond.lib`, fwd-v2's) is dropped
        in every arm: none reads the library (`OmniConfig`)."""
        enc = set(self.structure.encoder.state_dict())
        # fwd-v2's full head's keys under either gate (the checkpoint's may be other than this config's: fwd-v2's is
        # the molecule gate, the kinetics emission's the peak gate), on the meta device: no memory, no draws.
        with torch.random.fork_rng(devices=[]), torch.device("meta"):
            head = {k for g in NOISE_GATES
                    for k in PairHead(replace(self.cfg.model, noise_gate=g, library=True)).state_dict()}
        if stray := set(state) - enc - head:
            raise ValueError(f"keys of neither the encoder nor the pair head: {sorted(stray)[:5]}")
        state = {k: t for k, t in state.items() if not k.startswith("cond.lib.")}
        self.structure.encoder.load_state_dict({k: t for k, t in state.items() if k in enc})
        if isinstance(self.emission, PairHead):
            own = set(self.emission.state_dict())
            self.emission.load_state_dict({k: t for k, t in state.items() if k in own})
            return
        for name in ("cond", "peak_noise"):
            sub = {k.removeprefix(f"{name}."): t for k, t in state.items() if k.startswith(f"{name}.")}
            if (m := getattr(self.emission, name)) is not None and sub:
                m.load_state_dict(sub)

    def param_sets(self) -> dict[str, ParamSet]:
        """The trained parameters partitioned by the losses that reach them (`ParamSet`):
          core     S's encoder and kinetic rows, E, Q's trunk and gate (and, under the kinetics emission, its
                   spectrum heads): the emission reads them, so every loss (the matching and edit scores are built
                   from the same log-likelihoods)
          q_rho    under the pair emission, Q's latent and spectrum heads: the pair head reads Q's gate alone, so
                   only log rho reaches them, in the matching
          s_state  what only S's row states reach (`Structure.state_only`): R's loss with `readout_grad` (else R
                   reads them detached), G's
          q_state  Q's per-peak state projection (q_p): R's, G's
          readout  R: the matching
          inverse  J: the matching (Q's trunk, which J also reads, is core's)
          edit     G: the edit CE
          prior    rung 1's prior head: its CE, in unit steps
        A set no loss reaches is left out, untrained: S's row head under the pair emission with R reading its states
        detached and no G (a fixed random projection of the trained fragment states). The scalar prior is fitted,
        not trained (`ScalarPrior.fit`). With every switch off: core and prior, `KNet.optimizers`' two sides."""
        cfg, q = self.cfg, self.query
        edit = {"edit"} if cfg.edit else set()
        s_state = self.structure.state_only()
        q_state = [q.state_out] if q is not None and q.state_out is not None else []
        q_rho = [q.z_out, q.spec_out, q.domain_out] if q is not None and cfg.emission == "pair" else []
        split = {id(p) for m in s_state + q_state + q_rho for p in m.parameters()}
        core = [m for m in (self.structure, self.emission, q) if m is not None]
        hidden = {id(w) for m in core + [self.readout, self.edit, self.inverse] if m is not None
                  for w in hidden_matrices(m)}
        sets = {"core": (self._rung1_ordered([p for m in core for p in m.parameters() if id(p) not in split]), LOSSES),
                "s_state": ([p for m in s_state for p in m.parameters()],
                            ({"units"} if cfg.readout and cfg.readout_grad else set()) | edit),
                "q_rho": ([p for m in q_rho for p in m.parameters()], {"units"}),
                "q_state": ([p for m in q_state for p in m.parameters()], ({"units"} if cfg.readout else set()) | edit),
                "readout": ([] if self.readout is None else list(self.readout.parameters()), {"units"}),
                "inverse": ([] if self.inverse is None else list(self.inverse.parameters()), {"units"}),
                "edit": ([] if self.edit is None else list(self.edit.parameters()), {"edit"}),
                "prior": ([] if self.prior is None else list(self.prior.parameters()), {"units"}),
                "intensity": ([] if self.intensity is None else list(self.intensity.parameters()), {"nll"})}
        return {k: ParamSet(ps, [p for p in ps if id(p) in hidden], frozenset(ls))
                for k, (ps, ls) in sets.items() if ps and ls}

    def _rung1_ordered(self, params: list[nn.Parameter]) -> list[nn.Parameter]:
        """`params` with fwd-v2's (the encoder's and pair head's) in `ForwardModel`'s registration order, the rest
        after them as given: the order a step sums gradient norms and an optimiser stacks its matrices in, so the
        all-off step is `KStep`'s bit for bit, not only to rounding."""
        with torch.random.fork_rng(devices=[]), torch.device("meta"):
            order = {n: i for i, (n, _) in enumerate(ForwardModel(self.cfg.model).named_parameters())}
        name = {id(p): n for m in (self.structure.encoder, self.emission) for n, p in m.named_parameters()}
        return sorted(params, key=lambda p: order.get(name.get(id(p)), len(order)))

    def optimizers(self, tcfg, lr_scale: dict[int, float] | None = None) -> dict[str, list[torch.optim.Optimizer]]:
        """Per `param_sets` set its optimisers, as `KNet.optimizers`' sides: NorMuon on the hidden matrices (Linear
        layers between hidden states: fwd-v2's `hidden_matrices` rule, each part declaring its output layers),
        AdamW on the rest; the prior head's own AdamW (`prior_optimizers`). A step steps the sets whose losses it
        carries (`ParamSet.losses`). `lr_scale`: `make_optimizers`' (parameter id -> learning-rate factor, in groups
        of their own)."""
        return {k: prior_optimizers(self.prior, tcfg) if k == "prior"
                else make_optimizers(self, s.hidden, tcfg, lr_scale=lr_scale, params=s.params)
                for k, s in self.param_sets().items()}

    def spectral_views(self, v: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Use the same learned domain row for all acquisitions when the checkpoint requests it."""
        if not self.cfg.neutral_domain:
            return v
        return v | {"s_domain": torch.full_like(v["s_domain"], DOMAIN_UNKNOWN)}

    def forward_parts(self, v: dict[str, torch.Tensor], shape: OmniShape, hits: int,
                      gate_detach: torch.Tensor | None = None, read: bool = False, *,
                      intensity_only: bool = False) -> OmniOut:
        """The network on a batch's device views `v`: expand, S, Q, E, prior, R, G (`OmniOut`). `gate_detach`, `read`:
        `KForward.parts`' (rung 1's molecule gate read detached by some instances; the fused read head)."""
        cfg = self.cfg
        v = self.spectral_views(v)
        b, x = expand(v, shape)
        batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
        rows = cfg.emission == "kinetics" or cfg.readout or cfg.edit
        s_index = structure_index(x) | (lattice_index(v, shape) if cfg.lattice else {}) if rows else None
        q_index = {k: x[k] for k in SPECTRUM_INDEX} if cfg.query else None
        s = self.structure(batch, v, shape, s_index)
        q = self.query(v, shape, q_index) if self.query is not None else None
        e = self.emission(s, q, batch, v, shape, s_index, shape.edges, hits, gate_detach, read)
        glob = s.glob.detach().float()  # rung 1's: the prior trains on the states, never into them
        if self.prior is not None:
            prior = self.prior(glob)
        elif self.scalar_prior is not None:
            prior = self.scalar_prior(v["m_class"], v["m_lit"])
        else:
            prior = torch.zeros(glob.shape[0], device=glob.device)
        readout = edit = lists = None
        if self.readout is not None and not intensity_only:
            rs, re = s, e
            if not cfg.readout_grad:  # C1: R's loss trains R alone, never S's or E's numbers (Q's inputs keep theirs)
                t = e.table
                rs = s if s.row_state is None else s._replace(row_state=s.row_state.detach())
                re = e._replace(table=t._replace(dmz=t.dmz.detach(), ppm=t.ppm.detach(),
                                                 log_share=t.log_share.detach()))
            readout, lists = self.readout(rs, q, re, batch, v, shape, units(v, shape) if shape.units else None, read)
        if self.inverse is not None and shape.units:
            j = self.inverse(s.glob, q, units(v, shape))  # R's per-cell term gains J's: centred and pinned with it
            readout = j if readout is None else readout + j
        if self.edit is not None:
            edit = self.edit(s, q, batch, edits(v, shape))
        if e.bilateral is not None and not intensity_only:
            adjusted = e.spec_ll - cfg.bilateral_scale * e.bilateral.divergence
            if e.bright_absence is not None:
                adjusted -= cfg.missing_peak_scale * e.bright_absence
            e = e._replace(spec_ll=adjusted)
        if self.intensity is not None:
            mark = self.intensity(s.row_state, e.table, batch).score
            e = e._replace(spec_ll=mark if intensity_only else e.spec_ll + cfg.intensity_scale * mark)
        if q is None:
            return OmniOut(s, e, prior, readout, edit, None, None, lists)
        return OmniOut(s, e, prior, readout, edit, q.log_rho, torch.exp(q.log_rho)[batch["inst_spec"]], lists)

    def scores(self, out: OmniOut, v: dict[str, torch.Tensor], shape: OmniShape) -> Scores:
        """The unit grids (`contracts.Scores`, (U, K, C) each): per cell the rho-weighted sum of member i's
        log-likelihoods under c, the sum of the weights, and R."""
        ll = out.e.spec_ll.float()
        w = torch.ones_like(ll) if out.rho is None else out.rho
        if out.rho is not None:
            ll = ll * out.rho
        grid = (shape.units, shape.members, shape.cands)
        cells = lambda x: cell_sum(x, v["i_cell"], shape.cells).view(grid)  # noqa: E731
        return Scores(cells(ll), cells(w), None if out.readout is None else out.readout.view(grid))


def _check(cfg: OmniConfig, shape: OmniShape) -> None:
    """The fields a config's parts read must be in the shape (else a KeyError deep inside a compiled step)."""
    if cfg.prior == "scalar" and not shape.prior_inputs:
        raise ValueError("the scalar prior reads m_class and m_lit: the shape needs prior_inputs")
    if cfg.query and not shape.queries:
        raise ValueError("Q reads each slot's query: the shape needs queries")
    if cfg.emission == "kinetics" and "s_raw_peaks" not in shape.layout()[0]:
        raise ValueError("the kinetics emission reads each slot's raw peak count (its cut flag): the shape needs "
                         "raw_peaks")
    if cfg.lattice and not shape.lattice:
        raise ValueError("lattice rows on: the shape needs a lattice capacity")


def mask_ce_by_query(
    v: dict[str, torch.Tensor], p: float, n_queries: int = 0
) -> dict[str, torch.Tensor]:
    """Randomly mask `v["s_ce"]` to `NaN` with probability `p` per query (falling back to per-slot for solo scans).

    Zero host syncs and CUDA-graph safe (on-device Philox RNG). Drops all scans belonging to the same query
    together so training matches 0%-CE held-out queries (H1 / NP500).
    """
    if p <= 0.0:
        return v
    ce = v["s_ce"]
    dev = ce.device
    if p >= 1.0:
        return v | {"s_ce": torch.full_like(ce, float("nan"))}
    slot_drop = torch.rand(ce.shape[0], device=dev) < p
    if n_queries > 0 and "s_query" in v:
        q_drop = torch.rand(n_queries, device=dev) < p
        sq = v["s_query"].long()
        in_q = (sq >= 0) & (sq < n_queries)
        slot_drop = torch.where(in_q, q_drop[sq.clamp(0, n_queries - 1)], slot_drop)
    return v | {"s_ce": torch.where(slot_drop[:, None], float("nan"), ce)}


def load_cascade_warm_start(
    net: OmniModel,
    fwd_state: dict[str, torch.Tensor],
    omni_state: dict[str, torch.Tensor] | None = None,
) -> dict[str, int | dict[str, int] | list[str]]:
    """Strictly load 100% of `structure.encoder` (`mol`, pooling, `frag_proj`, `frag_set`, `cascade_byte_table`)
    from a `Forward-v4-cascade` / `Forward-v4.1-disc` state dict, and optionally load `query`/`emission`/`readout`
    from an existing kinetic `OmniModel` state dict while leaving `structure.rows` (`RowHead(d_frag=d_pair)`) fresh."""
    if net.cfg.emission != "kinetics" or not net.cfg.model.frag_layers:
        raise ValueError("Omni-v5-Cascade requires emission='kinetics' and frag_layers > 0")
    enc_keys = set(net.structure.encoder.state_dict())
    if missing := sorted(enc_keys - set(fwd_state)):
        raise ValueError(f"forward checkpoint missing encoder/cascade keys: {missing[:5]}")
    net.load_forward(fwd_state)
    loaded_enc = sum(t.numel() for t in net.structure.encoder.state_dict().values())

    loaded_qer: dict[str, int] = {}
    if omni_state is not None:
        for name in ("query", "emission", "readout"):
            mod = getattr(net, name)
            if mod is None:
                continue
            prefix = f"{name}."
            sub = {k.removeprefix(prefix): v for k, v in omni_state.items() if k.startswith(prefix)}
            mod.load_state_dict(sub, strict=True)
            loaded_qer[name] = sum(t.numel() for t in mod.state_dict().values())
    return {
        "loaded_encoder_params": loaded_enc,
        "n_encoder_keys": len(enc_keys),
        "loaded_qer_params": loaded_qer,
        "fresh_modules": ["structure.rows"] + ([] if omni_state is not None else ["query", "emission", "readout"]),
    }


def load_physics_warm_start(
    net: OmniModel,
    fwd_state: dict[str, torch.Tensor],
    omni_state: dict[str, torch.Tensor] | None = None,
) -> dict[str, int | dict[str, int] | list[str]]:
    """Warm-start `Omni-v6-Physics` from `Forward-v5-Physics-v3` (100% of `structure.encoder` + low-DOF `obs.*`
    mass/CE calibration) and an optional kinetic `OmniModel` (`query`/`emission`/`readout`), broadcasting
    `DOMAIN_UNKNOWN` rows across domains when transitioning from `neutral_domain=True`."""
    if net.cfg.emission != "kinetics" or not net.cfg.model.frag_layers:
        raise ValueError("Omni-v6-Physics requires emission='kinetics' and frag_layers > 0")
    enc_keys = set(net.structure.encoder.state_dict())
    if missing := sorted(enc_keys - set(fwd_state)):
        raise ValueError(f"forward checkpoint missing encoder/cascade keys: {missing[:5]}")
    net.structure.encoder.load_state_dict({k: fwd_state[k] for k in enc_keys}, strict=True)
    loaded_enc = sum(t.numel() for t in net.structure.encoder.state_dict().values())

    loaded_qer: dict[str, int] = {}
    if omni_state is not None:
        # 1. Readout: strict load
        if net.readout is not None:
            sub = {k.removeprefix("readout."): v for k, v in omni_state.items() if k.startswith("readout.")}
            net.readout.load_state_dict(sub, strict=True)
            loaded_qer["readout"] = sum(t.numel() for t in net.readout.state_dict().values())
        # 2. Query: adapt domain_out if domain_blind_r
        if net.query is not None:
            sub = {k.removeprefix("query."): v for k, v in omni_state.items() if k.startswith("query.")}
            if net.cfg.domain_blind_r and "domain_out.weight" in sub:
                w = sub["domain_out.weight"]  # (D, 12) -> (D, 4) for [du1, du2, floor_shift, log_rho]
                if w.shape[1] != 4:
                    row = w[DOMAIN_UNKNOWN, [0, 1, w.shape[1] - 2, w.shape[1] - 1]]
                    sub["domain_out.weight"] = row[None, :].expand(w.shape[0], 4).clone()
            net.query.load_state_dict(sub, strict=True)
            loaded_qer["query"] = sum(t.numel() for t in net.query.state_dict().values())
        # 3. Emission: load compatible keys, broadcast DOMAIN_UNKNOWN across D rows for neutral->per-domain transition
        sub = {k.removeprefix("emission."): v for k, v in omni_state.items() if k.startswith("emission.")}
        em_sd = net.emission.state_dict()
        adapted: dict[str, torch.Tensor] = {}
        dom_bcast_keys = {
            "acquisition.t0", "acquisition.beta", "acquisition.scale", "acquisition.gamma",
            "acquisition.beta2", "acquisition.scale2", "acquisition.tau", "acquisition.tau_slope",
            "acquisition.precursor", "acquisition.precursor_slope", "acquisition.floor",
            "acquisition.log_detect", "acquisition.log_t_domain",
        }
        for k, target in em_sd.items():
            if k not in sub:
                continue
            src = sub[k]
            if k == "acquisition.r_domain" and net.cfg.domain_blind_r and src.shape[0] > 1:
                adapted[k] = src[DOMAIN_UNKNOWN : DOMAIN_UNKNOWN + 1].clone()
            elif src.shape == target.shape:
                if k in dom_bcast_keys and not net.cfg.neutral_domain and src.shape[0] > DOMAIN_UNKNOWN:
                    row = src[DOMAIN_UNKNOWN : DOMAIN_UNKNOWN + 1]
                    adapted[k] = row.expand_as(src).clone()
                else:
                    adapted[k] = src
        net.emission.load_state_dict(adapted, strict=False)
        loaded_qer["emission"] = sum(t.numel() for t in adapted.values())

    # 4. Transplant Forward-v5-Physics-v3's trained low-DOF measurement & CE quadrature/stepped weights!
    transplanted: list[str] = []
    obs_map = {
        "obs.offset_ppm": "offset_ppm",
        "obs.log_sigma_ppm": "log_sigma_ppm",
        "obs.log_sigma_abs": "log_sigma_abs",
        "obs.ce_quad_raw": "acquisition.ce_quad_raw",
        "obs.quad_pi_logits": "acquisition.quad_pi_logits",
        "obs.step_pi_w": "acquisition.step_pi_w",
    }
    em_params = dict(net.emission.named_parameters())
    with torch.no_grad():
        for src_k, dst_k in obs_map.items():
            if src_k in fwd_state and dst_k in em_params and fwd_state[src_k].shape == em_params[dst_k].shape:
                em_params[dst_k].copy_(fwd_state[src_k].to(em_params[dst_k].dtype))
                transplanted.append(dst_k)

    return {
        "loaded_encoder_params": loaded_enc,
        "n_encoder_keys": len(enc_keys),
        "loaded_qer_params": loaded_qer,
        "transplanted_obs": transplanted,
        "fresh_modules": ["structure.rows"] + ([] if omni_state is not None else ["query", "emission", "readout"]),
    }


def cascade_optimizers(
    net: OmniModel,
    tcfg,
    *,
    encoder_lr_scale: float = 0.15,
    qer_lr_scale: float = 0.50,
    warm_qer: bool = True,
) -> dict[str, list[torch.optim.Optimizer]]:
    """Build NorMuon + AdamW optimizer sets with differential LR scales for `Omni-v5-Cascade`:
    loaded `structure.encoder.*` at `encoder_lr_scale`, fresh `structure.rows.*` at `1.0`,
    and warm-loaded `query`/`emission`/`readout` at `qer_lr_scale` (or `1.0` when fresh)."""
    if not (0.0 < encoder_lr_scale <= 1.0 and 0.0 < qer_lr_scale <= 1.0):
        raise ValueError("encoder_lr_scale and qer_lr_scale must be in (0, 1]")
    lr_scale: dict[int, float] = {}
    for name, p in net.named_parameters():
        if name.startswith("structure.encoder."):
            lr_scale[id(p)] = encoder_lr_scale
        elif warm_qer and name.startswith(("query.", "emission.", "readout.")):
            lr_scale[id(p)] = qer_lr_scale
    return net.optimizers(tcfg, lr_scale or None)


class OmniLoss(RaggedModel):
    """The training step's forward on an `OmniShape` batch (`KLoss`'s, generalised): sums of the NLL over the
    likelihood's instances, the matching CEs (`objective.list_ce` or `objective.matching`), rung 1's prior CE, G's
    edit CE; and the counts and diagnostics a step totals. Keys: nll, n_nll, ce, units, top1, prior_ce (rung 1's);
    with units unit_nll, n_unit_nll (the NLL of the units' truth cells, as nll; a loss only with the trainer's
    `unit_nll`); qce (donor matching); edit_ce, edit_pairs (G); logit_absmax, logit_cap and gate_cap (where E reports them:
    `EmissionOut`) and `MATCH_INFO`."""

    def __init__(self, net: OmniModel, shape: OmniShape, hits: int, donor_readout_weight: float = 0,
                 blocker_readout_weight: float = 0, *, broader_challengers: bool = False,
                 intensity_only: bool = False, ce_missing: float = 0.0):
        super().__init__(net, shape, hits)
        _check(net.cfg, shape)
        if net.cfg.matching == "donor" and shape.units and shape.members < 2:
            raise ValueError("donor matching needs units of k >= 2 members: a members = 1 shape trains nothing")
        if not 0.0 <= ce_missing <= 1.0:
            raise ValueError("ce_missing must be a probability in [0, 1]")
        self.gate_detach = net.cfg.gate_detach and bool(shape.units)
        self.donor_readout_weight = donor_readout_weight
        self.blocker_readout_weight = blocker_readout_weight
        self.blocker_loss = objective.challenger_readout if broader_challengers else objective.blocker_readout
        if intensity_only and (net.intensity is None or shape.units or net.query is not None):
            raise ValueError("mark-only likelihood requires a positive-only kinetic shape with Q off")
        self.intensity_only = intensity_only
        self.ce_missing = float(ce_missing)

    def _forward_tensor(self, v):
        net, sh = self.model, self.shape
        if self.ce_missing > 0.0 and self.training:
            v = mask_ce_by_query(v, self.ce_missing, sh.queries)
        valid = torch.arange(sh.spectra, device=v["n"].device) < v["n"][1]
        # The rank instances' gates read their molecules' states detached: the CE's path into the gate stops there.
        detach = valid & (v["i_nll"] == 0) if self.gate_detach else None
        out = net.forward_parts(v, sh, self.hits, detach, intensity_only=self.intensity_only)
        e = out.e
        spec_ll = e.spec_ll.float()
        res = {"logit_absmax": e.logit_absmax, "edges": e.edges, "edge_overflow": e.edge_overflow,
               "hit_overflow": e.hit_overflow}
        res |= {k: t for k, t in (("logit_cap", e.logit_cap), ("gate_cap", e.gate_cap)) if t is not None}
        if out.edit is not None:
            res |= objective.edit_ce(out.edit, edits(v, sh))
        if not sh.units:
            return res | {"nll": objective.nll(spec_ll, valid), "n_nll": valid.sum()}
        is_nll = valid & (v["i_nll"] == 1)
        res |= {"nll": objective.nll(spec_ll, is_nll), "n_nll": is_nll.sum()}
        u = units(v, sh)
        # The units' truth cells: each member's spectra under its own truth column, stream A's quantity (the plain
        # log-likelihood, rho out of it) on the unit's members and the list's form of their truths.
        cell = v["i_cell"].long()
        slot = (cell // sh.cands).clamp(max=sh.units * sh.members - 1)
        truth = valid & (cell < sh.cells) & (cell % sh.cands == u.truth.view(-1)[slot])
        matched = None
        if sh.matched_donors:
            matched = v["q_matched"].bool()
            truth = truth & ~matched[slot // sh.members]
        res |= {"unit_nll": objective.nll(spec_ll, truth), "n_unit_nll": truth.sum()}
        s = net.scores(out, v, sh)
        res |= objective.list_ce(s.raw, u) if net.cfg.matching == "list" else objective.matching(s, u)
        if matched is not None and self.donor_readout_weight:
            res["ce"] = res["ce"] + self.donor_readout_weight * objective.matched_readout(s.r, u, matched)
        if self.blocker_readout_weight:
            ordinary = torch.ones_like(u.k, dtype=torch.bool) if matched is None else ~matched
            res["ce"] = res["ce"] + self.blocker_readout_weight * self.blocker_loss(s, u, ordinary)
        if net.prior is not None:
            res["prior_ce"] = objective.prior_ce(out.prior[u.mol], u)
        else:  # no prior head: nothing to train (`KStep` adds the key whenever "ce" is there)
            res["prior_ce"] = torch.zeros((), device=spec_ll.device)
        return res


class OmniRead(RaggedModel):
    """The read forward (`KRead`'s): per instance its log-likelihood and gate; per distinct molecule its state and
    log prior; with Q per slot its log rho; with R per cell its logit (R_cell alone with the list term, whose inputs
    per instance peak are "list_<field>" of `ListInputs`: the reader adds R_list over whole lists, `list_post`)."""

    def __init__(self, net: OmniModel, shape: OmniShape, hits: int):
        super().__init__(net, shape, hits)
        _check(net.cfg, shape)

    def _forward_tensor(self, v):
        out = self.model.forward_parts(v, self.shape, self.hits, read=True)
        e = out.e
        res = {"spec_ll": e.spec_ll.float(), "gate": e.gate.float(), "glob": out.s.glob.float(), "prior": out.prior,
               **dict(zip(MATCH_INFO, (e.edges, e.edge_overflow, e.hit_overflow), strict=True))}
        if out.log_rho is not None:
            res["log_rho"] = out.log_rho
        if out.readout is not None:
            res["readout"] = out.readout
        if out.readout_list is not None:  # R's list term's inputs, per instance peak (`LIST_READ`)
            res |= {f"list_{k}": t for k, t in out.readout_list._asdict().items()}
        return res
