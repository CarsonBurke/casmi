"""Retrieval-augmented forward model: the fragment-grounded forward model conditioned on the measured
spectra of the target's nearest library structure (`casmi.forward.reference`).

MARASON (docs/papers/marason.md) aligns reference fragments to target fragments with a learned dense graph
matcher. Here the target and reference are close analogs, so alignment is mostly a join on exact keys:

  * Formula-delta join. A reference fragment either excludes the modification site (same formula u, same
    m/z) or contains it (formula u - delta, delta = target formula - reference formula). Per target item row
    (spectrum, formula u) the collator gathers the reference spectrum's annotated item weights at u
    ("same") and at u - delta ("shifted") from the precomputed annotations: O(rows), no dense match.
  * Atom mapping. Target atoms whose Weisfeiler-Lehman environment occurs in the reference
    (`reference.correspondence`) enter the graph transformer as a per-atom embedding, and each fragment
    gets how many unmapped atoms it holds, so its state knows whether it lies in the shared part.
  * Learned matching on top. Per (spectrum, fragment) pair a softmax gate over {same, shifted, none}
    reads the conditioned fragment state, and the gated reference item vector (42 items: H shifts x water
    losses x carrier, aligned item for item) enters the item head both as features and as a learned
    per-item additive copy term on the logits.

Spectrum conditions carry the reference's similarity, adduct/domain agreement, collision-energy gap and
annotated share. A reference is dropped per molecule in training (`ref_dropout`), and molecules without
one take the same path with every reference input zero, so the model degrades to the plain forward model.
New parameters are zero-initialised where they enter, so training starts from fwd-v2's function family.

The library itself is a condition the model has to know: the competition's test library
(`enveda-np-examples`) has almost no training spectra, so its condition row would be untrained.
`lib_alias` maps it to the same instrument and pipeline's library (`enveda-180`) in training and scoring
alike; every other library keeps its own row (dropping the library altogether cost pub .054 in v12).

Batches extend `casmi.forward.data.BatchShape` with `RefBatchShape`'s fields; the reference side reads only
precomputed arrays, so serving encodes no reference molecule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from numba import njit
from torch import nn

from casmi.forward.data import ITEMS, BatchOverflow, BatchShape, Collator, MoleculeSource, Placement
from casmi.forward.model import (
    INDEX_FIELDS,
    LOGIT_CAP,
    ForwardConfig,
    ForwardModel,
    mixture_likelihood,
    scatter_lse,
)
from casmi.forward.reference import (
    MAPPED_RADIUS,
    Neighbours,
    Pool,
    correspondence,
    formula_keys,
    mean_ce,
    molecule_formula,
    molecule_hashes,
)
from casmi.molstore import MolStore
from casmi.spectra import LIB_INDEX, LIBS, SpectrumStore

ROOT = Path(__file__).resolve().parents[4]
CHANNELS = 2  # same formula, formula shifted by the molecules' difference
N_LEVELS = MAPPED_RADIUS + 4  # 0: no reference; 1 + matched radii 0..3 (`reference.correspondence`)
SPEC_FEATURES = ("has", "similarity", "same_adduct", "same_domain", "ce_known", "ce_gap", "spectra",
                 "same_formula", "explained", "heavy_gap")
FRAG_FEATURES = ("has", "unmapped_inside", "holds_all_unmapped", "unmapped_share_in", "unmapped_share_out",
                 "fully_mapped")
NO_LIB = len(LIBS)
# Reference weights w in [0, 1] enter as log1p(w / TAU): zero for no peak, about 4.6 for a base peak alone.
TAU = 0.01
RAG_INDEX_FIELDS = frozenset({"tok_ref", "spec_ref_lib", "ref_row", "ref_item"})


@dataclass
class RagSettings:
    """The reference side of a retrieval-augmented forward run (`casmi.forward.train` `architecture="rag"`)."""

    reference_dir: str = "data/tmp/ragfwd_20261108/ref"  # `casmi.forward.reference` artifacts
    neighbours: str = "neighbours_corpus.npz"  # of the training store's molecules
    n_ref_spectra: int = 3  # nearest-collision-energy reference spectra averaged per target spectrum
    ref_dropout: float = 0.15
    ref_entries_per_spectrum: int = 384  # static capacity of reference (row, item) entries (measured: mean 233, batch max 248)
    lib_alias: dict[str, str] = field(default_factory=lambda: {"enveda-np-examples": "enveda-180"})


@dataclass(frozen=True)
class RefBatchShape(BatchShape):
    """`BatchShape` plus the reference fields:

      tok_ref       per token, the atom's reference correspondence level (N_LEVELS; 0 none)
      mol_ref       per molecule, whether it has a reference
      frag_size     per fragment slot, its atom count; frag_unm its unmapped atoms; mol_unm per molecule
      spec_ref      per spectrum, SPEC_FEATURES; spec_ref_lib its reference's library (NO_LIB none)
      row_ref_bits  per item row, bit c: the reference has the row's channel-c formula
      ref_row/ref_item/ref_val  sparse (row, channel * ITEMS + item, weight) reference item weights; padding
                    points at the dummy row with weight 0
    """

    ref_entries: int = 0

    def fields(self):
        T, SL, S, R, E = self.tokens, self.slots, self.spectra, self.item_rows, self.ref_entries
        return super().fields() | {
            "tok_ref": (np.uint8, (T,)),
            "mol_ref": (np.bool_, (self.mols,)),
            "frag_size": (np.uint8, (SL,)),
            "frag_unm": (np.uint8, (SL,)),
            "mol_unm": (np.uint8, (self.mols,)),
            "spec_ref": (np.float32, (S, len(SPEC_FEATURES))),
            "spec_ref_lib": (np.int32, (S,)),
            "row_ref_bits": (np.uint8, (R,)),
            "ref_row": (np.int32, (E,)),
            "ref_item": (np.uint8, (E,)),
            "ref_val": (np.float16, (E,)),
        }

    @classmethod
    def extend(cls, shape: BatchShape, entries_per_spectrum: int) -> RefBatchShape:
        base = {k: v for k, v in asdict(shape).items() if k != "ref_entries"}
        return cls(**base, ref_entries=-(-entries_per_spectrum * (shape.spectra - 1) // 64) * 64)


def shape_from(record: dict) -> BatchShape:
    """The batch shape a checkpoint or prepared index recorded."""
    return RefBatchShape(**record) if "ref_entries" in record else BatchShape(**record)


@njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def fragment_counts(lo, hi, ulo, uhi):
    """(atoms, unmapped atoms) per fragment from its atom mask words and the unmapped atoms' mask."""
    n = len(lo)
    size = np.empty(n, np.uint8)
    unm = np.empty(n, np.uint8)
    for f in range(n):
        size[f] = _popcount(lo[f]) + _popcount(hi[f])
        unm[f] = _popcount(lo[f] & ulo) + _popcount(hi[f] & uhi)
    return size, unm


@njit(cache=True)
def transfer(same, shift, formula, item, weight, n_ref_formulas, scale):
    """Reference item weights per target formula row: for target formula u, the (summed, times `scale`)
    annotated weights of reference formula same[u] (channel 0) and shift[u] (channel 1), -1 for none.
    Returns (row, channel * ITEMS + item, weight) entries."""
    # CSR of the merged annotations by reference formula, duplicates (several spectra) summed.
    flat = formula.astype(np.int64) * ITEMS + item.astype(np.int64)
    order = np.argsort(flat, kind="mergesort")
    keys = flat[order]
    w = weight[order].astype(np.float32)
    m = 0
    uk = np.empty(len(keys), np.int64)
    uw = np.empty(len(keys), np.float32)
    for a in range(len(keys)):
        if m > 0 and uk[m - 1] == keys[a]:
            uw[m - 1] += w[a]
        else:
            uk[m] = keys[a]
            uw[m] = w[a]
            m += 1
    off = np.zeros(n_ref_formulas + 1, np.int64)
    for a in range(m):
        off[uk[a] // ITEMS + 1] += 1
    for v in range(n_ref_formulas):
        off[v + 1] += off[v]
    n_out = 0
    for u in range(len(same)):
        for c in range(2):
            v = same[u] if c == 0 else shift[u]
            if v >= 0:
                n_out += off[v + 1] - off[v]
    rows = np.empty(n_out, np.int32)
    cols = np.empty(n_out, np.uint8)
    vals = np.empty(n_out, np.float32)
    k = 0
    for u in range(len(same)):
        for c in range(2):
            v = same[u] if c == 0 else shift[u]
            if v < 0:
                continue
            for a in range(off[v], off[v + 1]):
                rows[k] = u
                cols[k] = c * ITEMS + uk[a] % ITEMS
                vals[k] = uw[a] * scale
                k += 1
    return rows, cols, vals


def _lookup(sorted_keys: np.ndarray, order: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Positions (in the unsorted table) of `keys` in a key table, -1 where absent."""
    j = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return np.where(sorted_keys[j] == keys, order[j], -1)


@dataclass(frozen=True)
class Assignment:
    """A target item's reference: the reference molecule (corpus id), its similarity, and per target
    spectrum the pool positions of its reference spectra (possibly none)."""

    mol: int
    similarity: float
    spectra: list[np.ndarray]


class ReferenceContext:
    """The fixed reference side a collator reads: pool (spectra, annotations), the corpus molecule store
    the references live in, and the neighbours of the target store's molecules."""

    def __init__(self, settings: RagSettings, neighbours: Neighbours | None, ref_store: MolStore | None = None,
                 pool: Pool | None = None):
        self.settings = settings
        self.pool = pool if pool is not None else Pool.load(ROOT / settings.reference_dir)
        self.ref_store = ref_store if ref_store is not None else MolStore(ROOT / "data/molstore/corpus")
        self.neighbours = neighbours
        alias = np.arange(len(LIBS))
        for a, b in settings.lib_alias.items():
            alias[LIB_INDEX[a]] = LIB_INDEX[b]
        self.lib_alias = alias

    @lru_cache(maxsize=4096)  # noqa: B019  (per process; the context lives as long as its workers)
    def reference(self, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """A reference molecule's atom environment hashes, its formula keys sorted with their order, and its
        whole formula."""
        st = self.ref_store
        keys = formula_keys(np.asarray(st.formula_table(m)[0]))
        order = np.argsort(keys, kind="stable")
        return molecule_hashes(st, m), keys[order], order, molecule_formula(st, m)

    def assign(self, index: int, spectra: SpectrumStore, specs: list[int]) -> Assignment | None:
        """The reference of target molecule `index` (row of the target store) measured as `specs`: its
        nearest pool molecule with a spectrum of the specs' majority polarity; per target spectrum, up to
        `n_ref_spectra` of that molecule's spectra of the same polarity, preferring the same adduct, then
        the same domain, then the nearest collision energy, all of one adduct."""
        if self.neighbours is None:
            return None
        pool = self.pool
        modes = (spectra.adducts.charge[spectra.adduct_id[specs]] > 0).astype(np.int8)
        majority = int(modes.sum() * 2 >= len(modes))
        row = self.neighbours.of(index)
        if row is None:
            return None
        for j, m in enumerate(self.neighbours.mol[row]):
            if m < 0:
                return None
            pos = np.arange(pool.mol_off[m], pool.mol_off[m + 1])
            if (pool.mode[pos] == majority).any():
                sim = self.neighbours.sim[row, j]
                break
        else:
            return None
        ce = mean_ce(spectra.ce[specs])
        chosen = []
        for s, mode, c in zip(specs, modes, ce, strict=True):
            cand = pos[pool.mode[pos] == mode]
            if not len(cand):
                chosen.append(cand)
                continue
            gap = np.abs(pool.ce[cand] - c)
            gap = np.where(np.isfinite(gap), gap, 1e3)
            order = np.lexsort((pool.spec[cand], gap, pool.domain[cand] != spectra.domain_id[s],
                                pool.adduct[cand] != spectra.adduct_id[s]))
            cand = cand[order]
            cand = cand[pool.adduct[cand] == pool.adduct[cand[0]]][: self.settings.n_ref_spectra]
            chosen.append(cand)
        return Assignment(int(m), float(sim), chosen)


class RefCollator(Collator):
    """`Collator` that also fills `RefBatchShape`'s reference fields from a `ReferenceContext`.

    Items are (molecule source, spectra) as for the base collator; a source's index is its row in the
    target store the context's neighbours describe."""

    def __init__(self, spectra: SpectrumStore, shape: RefBatchShape, context: ReferenceContext, **kwargs):
        super().__init__(spectra, shape, **kwargs)
        self.context = context

    def extend(self, v: dict[str, np.ndarray], batch: list[tuple[MoleculeSource, list[int]]],
               placement: Placement) -> None:
        ctx, pool, sp = self.context, self.context.pool, self.spectra
        v["lib_id"][: placement.n_spec] = ctx.lib_alias[v["lib_id"][: placement.n_spec]]
        v["spec_ref_lib"][:] = NO_LIB
        n_ent = 0
        E = self.shape.ref_entries
        for b, (src, specs) in enumerate(batch):
            st, i = src.store, src.index
            a = ctx.assign(i, sp, specs)
            if a is None:
                continue
            ref_hash, ref_keys, ref_order, ref_formula = ctx.reference(a.mol)
            level = correspondence(molecule_hashes(st, i), ref_hash)
            tok = int(v["mol_tok"][b])
            n = len(level)
            v["mol_ref"][b] = True
            v["tok_ref"][tok + 1 : tok + 1 + n] = level + 1
            unmapped = level <= MAPPED_RADIUS
            idx = np.flatnonzero(unmapped)
            ulo = np.uint64(np.bitwise_or.reduce(np.uint64(1) << idx[idx < 64].astype(np.uint64), initial=np.uint64(0)))
            uhi = np.uint64(np.bitwise_or.reduce(np.uint64(1) << (idx[idx >= 64] - 64).astype(np.uint64),
                                                 initial=np.uint64(0)))
            lo, hi, _, _, _ = st.fragments(i)
            size, unm = fragment_counts(np.asarray(lo, np.uint64), np.asarray(hi, np.uint64), ulo, uhi)
            slots = slice(placement.frag_slot[b], placement.frag_slot[b] + len(lo))
            v["frag_size"][slots], v["frag_unm"][slots] = size, unm
            v["mol_unm"][b] = int(unmapped.sum())
            # Formula join: same formula, and shifted by the molecules' difference.
            fv = np.asarray(st.formula_table(i)[0])
            t_keys = formula_keys(fv)
            delta = molecule_formula(st, i) - ref_formula
            same = _lookup(ref_keys, ref_order, t_keys)
            if delta.any():
                shift = _lookup(ref_keys, ref_order, t_keys - formula_keys(delta[None])[0])
            else:
                shift = np.full(len(t_keys), -1)
            heavy_gap = abs(int(delta.sum() - delta[1]))  # heavy atoms (H is element 1)
            for k, (s, refs) in enumerate(zip(specs, a.spectra, strict=True)):
                q = placement.spec_start[b] + k
                if not len(refs):
                    continue
                r0 = placement.row_start[q]
                v["row_ref_bits"][r0 : r0 + len(fv)] = (same >= 0) | ((shift >= 0) << 1)
                parts = [slice(pool.ann_off[p], pool.ann_off[p + 1]) for p in refs]
                rows, cols, vals = transfer(
                    same, shift, np.concatenate([pool.ann_formula[x] for x in parts]),
                    np.concatenate([pool.ann_item[x] for x in parts]),
                    np.concatenate([pool.ann_w[x] for x in parts]).astype(np.float32), len(ref_keys), 1.0 / len(refs))
                if n_ent + len(rows) > E:
                    raise BatchOverflow("reference entries")
                e = slice(n_ent, n_ent + len(rows))
                v["ref_row"][e], v["ref_item"][e], v["ref_val"][e] = rows + r0, cols, vals
                n_ent += len(rows)
                ce_t, ce_r = mean_ce(sp.ce[[s]])[0], pool.ce[refs]
                gap = np.abs(ce_r - ce_t)
                known = np.isfinite(gap)
                v["spec_ref"][q] = (
                    1.0, a.similarity, float((pool.adduct[refs] == sp.adduct_id[s]).mean()),
                    float((pool.domain[refs] == sp.domain_id[s]).mean()), float(known.mean()),
                    float(np.minimum(gap[known], 100).mean() / 50) if known.any() else 0.0,
                    len(refs) / ctx.settings.n_ref_spectra, float(not delta.any()),
                    float(pool.explained[refs].mean()), min(heavy_gap, 10) / 10)
                v["spec_ref_lib"][q] = ctx.lib_alias[int(pool.lib[refs[0]])]
        v["ref_row"][n_ent:] = self.shape.item_rows - 1


class RagForwardModel(ForwardModel):
    """`ForwardModel` conditioned on a reference (module docstring). Batches are `RefBatchShape`'s."""

    REFERENCE_MODULES = ("atom_ref", "ref_cond", "ref_lib", "frag_ref", "ref_gate", "gate_presence", "ref_in", "copy")

    def __init__(self, cfg: ForwardConfig, rag: RagSettings, *, pair_lse_backend: str = "scatter"):
        super().__init__(cfg, pair_lse_backend=pair_lse_backend)
        if pair_lse_backend != "scatter" or cfg.frag_layers or cfg.fragment_query_pooling:
            raise ValueError("the retrieval-augmented model extends the plain fwd-v2 recipe only")
        self.rag = rag
        d, dp = cfg.d_model, cfg.d_pair
        # New modules never shift the base model's initialization stream.
        with torch.random.fork_rng(devices=[]):
            self.atom_ref = nn.Embedding(N_LEVELS, d)
            self.ref_cond = nn.Linear(len(SPEC_FEATURES), d)
            self.ref_lib = nn.Embedding(NO_LIB + 1, d)
            self.frag_ref = nn.Linear(len(FRAG_FEATURES), dp)
            self.ref_gate = nn.Linear(dp, CHANNELS + 1)
            self.gate_presence = nn.Linear(CHANNELS, CHANNELS + 1, bias=False)
            self.ref_in = nn.Linear(ITEMS + 2 * CHANNELS + 1, dp)
            self.copy = nn.Linear(dp, ITEMS)
            for module in (self.atom_ref, self.ref_cond, self.ref_lib, self.frag_ref, self.ref_in, self.copy):  # enter at zero
                nn.init.zeros_(module.weight)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
        self.output_layers = (self.item_out, self.copy)

    def _forward_tensor(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {k: v.long() if k in INDEX_FIELDS or k in RAG_INDEX_FIELDS else v for k, v in batch.items()}
        has = batch["mol_ref"]
        if self.training and self.rag.ref_dropout > 0:
            has = has & (torch.rand(has.shape, device=has.device) >= self.rag.ref_dropout)
        tok_level = torch.where(has[batch["tok_mol"]], batch["tok_ref"], 0)
        frag, glob = self.fragment_states(batch, self.atom_ref(tok_level))

        spec_has = has[batch["spec_mol"]] & (batch["spec_ref"][:, 0] > 0)
        lib = torch.where(spec_has, batch["spec_ref_lib"], NO_LIB)
        extra = self.ref_cond(batch["spec_ref"] * spec_has[:, None]) + self.ref_lib(lib)
        cond = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"], batch["ce"],
                         batch["precursor_mz"], extra=extra)
        row_spec = batch["row_spec"]
        pair_row = batch["pair_row"]
        pair_spec = row_spec[pair_row]
        gamma, beta = self.film(cond).chunk(2, -1)

        fm = batch["frag_mol"]
        m_has = has[fm].float()
        size, unm = batch["frag_size"].float(), batch["frag_unm"].float()
        mol_unm, mol_atoms = batch["mol_unm"][fm].float(), batch["mol_atoms"][fm].float()
        frag_feats = torch.stack([
            torch.ones_like(size), (unm > 0).float(), ((unm == mol_unm) & (mol_unm > 0)).float(),
            unm / size.clamp(min=1), (mol_unm - unm) / (mol_atoms - size).clamp(min=1), (mol_unm == 0).float(),
        ], -1) * m_has[:, None]
        projected = self.frag_proj(frag) + self.frag_ref(frag_feats)
        h = projected[batch["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]

        # Reference item weights per row, both channels; zero where the spectrum has no reference.
        R = row_spec.shape[0]
        row_has = spec_has[row_spec]
        dense = torch.zeros(R, CHANNELS * ITEMS, device=h.device)
        dense = dense.index_put((batch["ref_row"], batch["ref_item"]), batch["ref_val"].float(), accumulate=True)
        act = h.dtype
        phi = (torch.log1p(dense / TAU) * row_has[:, None]).to(act)[pair_row]  # (P, CHANNELS * ITEMS)
        bits = batch["row_ref_bits"].long()
        present = torch.stack([(bits & 1) > 0, (bits & 2) > 0], -1) & row_has[:, None]
        present = present.to(act)[pair_row]
        gate = torch.softmax((self.ref_gate(h) + self.gate_presence(present)).float(), -1).to(act)
        t = gate[:, :1] * phi[:, :ITEMS] + gate[:, 1:2] * phi[:, ITEMS:]
        gate_in = gate * row_has[pair_row, None].to(act)  # no reference: every reference input is zero
        hidden = self.item_hidden(h + self.ref_in(torch.cat([t, gate_in, present], -1)))
        with torch.autocast(h.device.type, enabled=False):
            hidden32 = hidden.float()
            raw_logits = self.item_out(hidden32) + self.copy(hidden32) * t.float()
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
        row_logits = scatter_lse(logits, pair_row, R)
        # A per-peak noise model re-encodes the acquisition alone: `cond` carries the candidate's reference.
        t_gate = self.noise_logits(batch, glob, cond)
        return mixture_likelihood(batch, row_logits, t_gate, self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs,
                                  per_peak=self.per_peak_noise) | {"logit_absmax": raw_logits.detach().abs().amax()}


def make_rag_collator(spectra: SpectrumStore, shape: RefBatchShape, settings: RagSettings, neighbours: Neighbours | None,
                      **kwargs) -> RefCollator:
    return RefCollator(spectra, shape, ReferenceContext(settings, neighbours), **kwargs)
