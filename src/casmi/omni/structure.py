"""S, the structure trunk: per candidate and query-free, the molecule's atom and fragment states, its formula rows
and lattice rows, and per row and adduct class the kinetic numbers the emission reads
(`docs/history/omni-model-2026-11-15.md`, "The network"; target design, sections 3-5). Owner: the S builder.

The trunk is fwd-v2's fragment encoder (`FragmentEncoder`: graph transformer, fragment pooling, the cut and formula
blocks, the fused kernels; `casmi.forward.model.FragmentEncoding`'s computation, not a copy), named as in
`ForwardModel`, so the encoder's keys of a fwd-v2 checkpoint load into it as they are (`OmniModel.load_forward`).
fwd-v2's pair head is not here: it is E's control form (`casmi.omni.emission.PairHead`).

New here (the builder's): `RowHead`, per formula row its kinetic numbers and state from the fragment slot states
pooled to their formulas (fragments pool to formula rows before anything spectrum-dependent: ~262 rows against
~638 fragments a molecule); `LatticeHead`, per lattice row the factorised rearrangement path psi(c) x e(u, a) in the
same layout, so E normalises fragment and lattice rows together and a predicted-but-missing ion is paid for.

Lattice rows (the lead's layout, `contracts.OmniShape.lattice`): per instance (molecule x spectrum slot), only the
subformulas of the molecule's formula that annotate an observed peak of that spectrum and that no fragment row
reaches (the selected rows), then a uniform sample of the rest of the lattice (the sampled rows, which stand for
all the unobserved lattice mass in E's normaliser, weighted by `contracts.lattice_index`'s lattice_logw), both
enumerated on the host by the collator (`casmi.omni.lattice`, this builder's, torch-free; `contracts` fixes the
fields). A row's numbers depend on (c, u, a) only, never on the spectrum that selected or drew it, so one function
scores both kinds; a lattice row fills only its instance's adduct-class block (`LatticeHead`'s `adduct_class`).

C1 holds here by construction of the objective, not of S: the rows carry the molecule state (rung 2's head adds it
to every formula row), and the donor-centred matching cancels whatever S says about c alone.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.forward.cascade import CascadeContext, FragmentCascadeBlock, _build_byte_table
from casmi.forward.model import (
    ForwardConfig,
    FragmentEncoding,
    FragmentSetBlock,
    MoleculeEncoder,
    PairHeading,
)
from casmi.kernels.gather import gather, segment_pool
from casmi.omni.contracts import ADDUCT_CLASSES, CLASS_OUT, ROW_TERMS, OmniShape, StructureOut
from casmi.omni.lattice_norm import CONSTANTS, ExactLatticeNorm, constants, lattice_box


class FragmentEncoder(FragmentEncoding, nn.Module):
    """fwd-v2's trunk alone (module docstring): `forward(batch)` is `fragment_states`, the fragment slot states
    (slots, out_dim) at the autocast dtype (after optional intra-molecule `frag_proj` + `frag_set` cascade
    context under the kinetics emission) and the molecule states (mols, d_model)."""

    output_layers: tuple[nn.Linear, ...] = ()  # no output projection: every hidden matrix is Muon's

    def __init__(self, cfg: ForwardConfig, build: bool = True, *, with_cascade: bool = False):
        """`build` False: the modules come from `casmi.forward.model.build_forward` (`OmniModel`: rung 1's stream,
        interleaved with the pair head's). `with_cascade`: carry `frag_proj`, `frag_set` and `cascade_byte_table`
        on the encoder itself (used under `emission="kinetics"` when `cfg.frag_layers > 0`, where `PairHead` is
        not kept)."""
        super().__init__()
        self.cfg = cfg
        self.frag_proj: nn.Linear | None = None
        self.frag_set: nn.ModuleList | None = None
        self.cascade_checkpoint: bool = False
        if build:
            self.mol = MoleculeEncoder(cfg)
            self._build_pooling(cfg)
            self._build_query_pooling(cfg)
            if with_cascade and cfg.frag_layers:
                self._build_cascade(cfg)

    def _build_cascade(self, cfg: ForwardConfig) -> None:
        self.frag_proj = nn.Linear(cfg.d_model, cfg.d_pair)
        with torch.random.fork_rng(devices=[]):
            if cfg.frag_cascade:
                self.frag_set = nn.ModuleList(
                    FragmentCascadeBlock(
                        cfg.d_pair, cfg.frag_heads, cfg.ffn_mult, cfg.qk_norm, cfg.zero_init, cfg.relu2,
                        ssmax=cfg.frag_cascade_scale,
                        exact_dag=cfg.frag_cascade_dag,
                    )
                    for _ in range(cfg.frag_layers)
                )
            else:
                self.frag_set = nn.ModuleList(
                    FragmentSetBlock(cfg.d_pair, cfg.frag_heads, cfg.ffn_mult, cfg.qk_norm, cfg.zero_init, cfg.relu2)
                    for _ in range(cfg.frag_layers)
                )
        if cfg.frag_cascade and cfg.frag_cascade_dag is not True:
            self.register_buffer("cascade_byte_table", _build_byte_table(), persistent=True)

    def attach_cascade(self, pair: PairHeading) -> None:
        """Adopt `pair`'s `frag_proj`, `frag_set` and `cascade_byte_table` built in `build_forward`'s RNG stream."""
        if not self.cfg.frag_layers:
            return
        self.frag_proj = pair.frag_proj
        self.frag_set = pair.frag_set
        if self.cfg.frag_cascade and self.cfg.frag_cascade_dag is not True:
            self.register_buffer("cascade_byte_table", pair.cascade_byte_table, persistent=True)

    @property
    def out_dim(self) -> int:
        return self.cfg.d_pair if self.frag_proj is not None else self.cfg.d_model

    def fragment_context(self, x: torch.Tensor, batch: dict[str, torch.Tensor], glob: torch.Tensor) -> torch.Tensor:
        if self.cascade_checkpoint and self.cfg.frag_cascade and torch.is_grad_enabled():
            fm, lo, hi = batch["frag_mol"], batch["frag_lo"], batch["frag_hi"]
            chunk_len = lo.shape[0] // batch["chunk_row"].shape[0]
            x = x.float()
            ctx = CascadeContext.build(
                fm, lo, hi, batch["mol_atoms"], batch["frag_formula"], batch["frag_cuts"],
                chunk_len, glob.shape[0], batch["formula_vec"].shape[0],
                None if self.cfg.frag_cascade_dag is True else self.cascade_byte_table,
                scale_invariant=self.cfg.frag_cascade_scale,
                asymmetric=self.cfg.frag_cascade_asym,
                exact_dag=self.cfg.frag_cascade_dag,
                head_dim=self.cfg.d_pair // self.cfg.frag_heads,
            )
            for block in self.frag_set:
                x = rematerialize(block, x, ctx, use_reentrant=False, preserve_rng_state=False)
            return x
        return PairHeading.fragment_context(self, x, batch, glob)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        frag, glob = self.fragment_states(batch)
        if self.frag_proj is not None:
            frag = self.frag_proj(frag)
            frag = self.fragment_context(frag, batch, glob)
        return frag, glob


class RowHead(nn.Module):
    """Per formula row: ROW_TERMS kinetic numbers (`casmi.omni.contracts.RowTerms`: per adduct class alpha, kappa,
    E; eta; w) and a d_row state, from the slot states pooled to their formula (`structure_index`'s slot_formula),
    the formula's composition and its molecule's state. Rung 2's `FormulaKinetics`
    (`.worktrees/rung2/src/casmi/forward/model.py`) is the form: multi-head attention pooling with bounded scores
    (exp(s) needs no per-formula max), the pooled state, the composition and the slot count, and the molecule state
    each projected to d_row, a narrow MLP (the row state), and the output projection, zero (every item starts
    uniform) and float32 (bf16 logits quantise at ~.05 nats, the size of close isomers' gaps). The pooling sums
    are `segment_pool`'s, float32 and deterministic.
    `terms` False (the pair emission, which reads no kinetic numbers): the state alone, no output projection."""

    def __init__(self, d_model: int, d_row: int, heads: int, terms: bool = True, *, d_frag: int | None = None):
        super().__init__()
        df = d_model if d_frag is None else d_frag
        if df % heads:
            raise ValueError("d_frag must be divisible by attn_pool_heads")
        self.d_model, self.d_frag, self.d_row, self.heads = d_model, df, d_row, heads
        self.pool_q = nn.Linear(df, heads)
        self.pool_v = nn.Linear(df, df)
        self.pool_norm = nn.LayerNorm(df)
        self.in_pool = nn.Linear(df, d_row)
        self.in_formula = nn.Linear(2 * len(ELEMENTS) + 1, d_row)
        self.in_glob = nn.Linear(d_model, d_row)
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(d_row, d_row), nn.LayerNorm(d_row), nn.GELU())
        self.out = nn.Linear(d_row, ROW_TERMS) if terms else None
        if terms:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.output_layers: tuple[nn.Linear, ...] = (self.out,) if terms else ()

    def forward(self, frag: torch.Tensor, glob: torch.Tensor, batch: dict[str, torch.Tensor],
                index: dict[str, torch.Tensor]) -> tuple[torch.Tensor | None, torch.Tensor]:
        """(formulas, ROW_TERMS) float32 (None without `terms`) and (formulas, d_row): `frag` (slots, d_model), `glob` (mols, d_model),
        `batch` the expanded batch (its formula_vec), `index` `structure_index`'s."""
        dev = frag.device.type
        fv = batch["formula_vec"].float()
        U = fv.shape[0]
        sf = index["slot_formula"]  # U for padding slots: summed into the dropped row
        v = self.pool_v(frag).float().view(frag.shape[0], self.heads, -1)  # the autocast precision's values
        with torch.autocast(dev, enabled=False):
            f = frag.float()
            s = 10 * torch.tanh(self.pool_q(f) / 10)
            w = torch.exp(s) * (sf < U)[:, None]
            d = f.shape[1]
            x = torch.cat([(w[..., None] * v).flatten(1), w, (sf < U)[:, None].float()], -1)
            sums = segment_pool(x, sf, U)
            pooled = (sums[:, :d].view(U, self.heads, -1) / sums[:, d : d + self.heads, None].clamp(min=1e-30)).view(U, d)
            feats = torch.cat([torch.log1p(fv), (fv > 0).float(), torch.log1p(sums[:, -1:])], -1)
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
        h = self.in_pool(self.pool_norm(pooled).to(act)) + self.in_formula(feats.to(act))
        h = h + gather(self.in_glob(glob.to(act)).float(), index["formula_mol"]).to(h.dtype)
        state = self.mlp(h)
        if self.out is None:
            return None, state
        with torch.autocast(dev, enabled=False):
            return self.out(state.float()), state


class LatticeHead(nn.Module):
    """Per lattice row (module docstring), the kinetic numbers through the factorised path: a molecule factor
    psi(c) (d_psi, from its state) times a row factor e(u, a) (d_psi, from u's composition, its complement M - u in
    the molecule's formula M, its mass share and the instance's adduct class a), so the structure dependence is one
    vector per molecule and the cost one small product per row. h = psi(c) * e(u, a) gives the row's class-a block
    (alpha, kappa, E), written into block a of the RowTerms layout (the other classes' blocks 0: no instance reads
    them), its eta and w, and its d_row state; selected and sampled rows alike, and the unseen lattice through the
    exact normaliser (`norm`, `casmi.omni.lattice_norm`), which reads these same weights. Output projections start
    at zero and run in float32, as `RowHead`'s.
    `adducts`: rung 2's `adduct_tables` of the vocabulary (each adduct's class, carrier, precursor delta).
    `state` False (neither R nor G runs): no state projection, which nothing would train."""

    def __init__(self, d_model: int, d_row: int, d_psi: int, adducts: dict[str, np.ndarray], state: bool = True):
        super().__init__()
        self.d_model, self.d_row, self.d_psi = d_model, d_row, d_psi
        self.register_buffer("adduct_class", torch.as_tensor(adducts["cls"], dtype=torch.int64), persistent=False)
        self.register_buffer("adduct_carrier", torch.as_tensor(adducts["carrier"], dtype=torch.float64),
                             persistent=False)
        self.register_buffer("adduct_has_carrier", torch.as_tensor(adducts["has_carrier"], dtype=torch.bool),
                             persistent=False)
        self.register_buffer("adduct_delta", torch.as_tensor(adducts["delta"], dtype=torch.float64), persistent=False)
        self.register_buffer("masses", torch.as_tensor(ELEMENT_MASSES), persistent=False)
        for k, t in constants().items():  # the exact normaliser's (`lattice_norm.constants`)
            self.register_buffer(f"norm_{k}", t, persistent=False)
        C, E = len(ADDUCT_CLASSES), len(ELEMENTS)
        self.psi = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_psi), nn.GELU(), nn.Linear(d_psi, d_psi))
        self.e = nn.Sequential(nn.Linear(4 * E + 1 + C, d_psi), nn.GELU(), nn.Linear(d_psi, d_psi))
        self.state = nn.Sequential(nn.Linear(d_psi, d_row), nn.LayerNorm(d_row)) if state else None
        self.block = nn.Linear(d_psi, CLASS_OUT)
        self.shared = nn.Linear(d_psi, ROW_TERMS - C * CLASS_OUT)
        self.output_layers: tuple[nn.Linear, ...] = (self.block, self.shared)
        for layer in self.output_layers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def factor(self, glob: torch.Tensor) -> torch.Tensor:
        """psi(c) (mols, d_psi) float32 from the molecule states."""
        with torch.autocast(glob.device.type, enabled=False):
            return self.psi(glob.float())

    def rows(self, psi: torch.Tensor, u: torch.Tensor, mass: torch.Tensor, M: torch.Tensor, mol: torch.Tensor,
             cls: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(n, ROW_TERMS) float32 and (n, d_row) (None without `state`) of rows u (n, ELEMENTS) with masses (n,)
        float64 of molecules `mol` with formulas M (n, ELEMENTS) under adduct classes `cls`; rows not `valid` read
        0, whatever their bytes (a product with the mask would keep a NaN and its gradient)."""
        C = len(ADDUCT_CLASSES)
        with torch.autocast(psi.device.type, enabled=False):
            u = torch.where(valid[:, None], u, 0).float()
            M = M.float()
            share = torch.where(valid, mass, 0) / (M.double() @ self.masses).clamp(min=1.0)
            onehot = nn.functional.one_hot(cls, C).float()
            rest = (M - u).clamp(min=0)
            feats = torch.cat([torch.log1p(u), (u > 0).float(), torch.log1p(rest), (rest > 0).float(),
                               share.float()[:, None], onehot], -1)
            h = gather(psi, mol) * self.e(feats) * valid[:, None]  # (n, d_psi)
            blocks = (onehot[:, :, None] * self.block(h)[:, None, :]).flatten(1)
            terms = torch.cat([blocks, self.shared(h)], -1) * valid[:, None]
            state = None if self.state is None else self.state(h)
        return terms, state

    def forward(self, psi: torch.Tensor, v: dict[str, torch.Tensor], shape: OmniShape, formula_vec: torch.Tensor,
                index: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(lattice, ROW_TERMS) float32 and (lattice, d_row) (None without `state`): the batch's lattice rows, selected
        and sampled (`v`'s lattice, lattice_mass, i_spec, s_adduct; `index` `structure_index`'s with
        `contracts.lattice_index`'s: each row's instance and molecule, each instance's own formula; `formula_vec` the
        batch's formulas, the complement's reference), under the molecule factors `psi` (`factor`)."""
        S = shape.spectra
        valid = index["lattice_valid"]
        inst = index["lattice_inst"].clamp(max=S - 1)  # padding rows read instance S - 1 (any valid index)
        M = formula_vec[index["inst_mol_formula"][inst]]
        cls = self.adduct_class[v["s_adduct"].long()[v["i_spec"].long()[inst]]]
        return self.rows(psi, v["lattice"], v["lattice_mass"], M, index["lattice_mol"], cls, valid)

    def norm(self, psi: torch.Tensor, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor], shape: OmniShape,
             index: dict[str, torch.Tensor]) -> ExactLatticeNorm:
        """The batch's exact unseen-lattice normaliser (`contracts.LatticeNorm`) over these weights."""
        tables = {"carrier": self.adduct_carrier, "has_carrier": self.adduct_has_carrier, "delta": self.adduct_delta}
        tables |= {k: getattr(self, f"norm_{k}") for k in CONSTANTS}
        box = lattice_box(batch, v, index, tables, psi.shape[0], shape.lattice_box, shape.lattice_combos)
        return ExactLatticeNorm(self, psi, box)


class Structure(nn.Module):
    """S (module docstring). `kinetics`: the emission reads kinetic numbers (`RowHead`); `lattice`: lattice rows
    too; `row_state`: S must emit row states (R or G runs); `encoder` a trunk built elsewhere (`OmniModel`'s, in
    rung 1's stream), else its own."""

    def __init__(self, model_cfg: ForwardConfig, kinetics: bool, lattice: bool, row_state: bool, d_row: int,
                 d_psi: int, adducts: dict[str, np.ndarray] | None = None, encoder: FragmentEncoder | None = None):
        super().__init__()
        if lattice and not kinetics:
            raise ValueError("lattice rows have no fragments: only the kinetics emission scores them")
        self.encoder = (
            FragmentEncoder(model_cfg, with_cascade=kinetics and bool(model_cfg.frag_layers))
            if encoder is None else encoder
        )
        self.kinetics, self.with_state = kinetics, row_state
        d = model_cfg.d_model
        with torch.random.fork_rng(devices=[]):  # the encoder's stream (and the parts built after it) untouched
            self.rows = (
                RowHead(d, d_row, model_cfg.attn_pool_heads, kinetics, d_frag=self.encoder.out_dim)
                if kinetics or row_state else None
            )
            self.lattice = LatticeHead(d, d_row, d_psi, adducts, row_state) if lattice else None

    def state_only(self) -> list[nn.Module]:
        """The submodules only the row states reach, so only R's and G's losses train them (`OmniModel.param_sets`):
        the whole row head under the pair emission (it reads no kinetic numbers), the lattice's state projection."""
        out = [self.rows] if self.rows is not None and not self.kinetics else []
        return out + ([self.lattice.state] if self.lattice is not None and self.lattice.state is not None else [])

    @property
    def output_layers(self) -> tuple[nn.Linear, ...]:
        """Output projections Muon leaves to AdamW (`casmi.forward.train.hidden_matrices`' rule)."""
        heads = [m for m in (self.rows, self.lattice) if m is not None]
        return tuple(layer for h in heads for layer in h.output_layers)

    def forward(self, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor], shape: OmniShape,
                index: dict[str, torch.Tensor] | None) -> StructureOut:
        """`batch`: the expanded batch (`gpumatch.expand`'s two dicts merged, index fields int64); `v` the host
        fields; `index` `structure_index`'s, with `lattice_index`'s where lattice rows run."""
        frag, glob = self.encoder(batch)
        if self.rows is None:
            return StructureOut(frag, glob)
        if self.encoder.cascade_checkpoint and torch.is_grad_enabled():
            terms, state = rematerialize(
                self.rows, frag, glob, batch, index, use_reentrant=False, preserve_rng_state=False
            )
        else:
            terms, state = self.rows(frag, glob, batch, index)
        norm = None
        if self.lattice is not None:
            psi = self.lattice.factor(glob)
            lt, ls = self.lattice(psi, v, shape, batch["formula_vec"], index)
            terms, state = torch.cat([terms, lt]), None if ls is None else torch.cat([state, ls])
            assert terms.shape[0] == shape.formulas + shape.lattice
            if shape.lattice_box:
                norm = self.lattice.norm(psi, batch, v, shape, index)
        assert terms is None or terms.shape[1] == ROW_TERMS
        return StructureOut(frag, glob, terms if self.kinetics else None, state if self.with_state else None, norm)
