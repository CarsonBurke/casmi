"""Local bond-lability forward model: the forward likelihood without a graph transformer or per-fragment MLP.

Forward-v2 spends most of its compute on molecule-side work per fragment slot (a 7·256 → 512 → 256 MLP over
pooled atom states, about 1.1M MACs a slot, about 500 slots a molecule) and a 6×256 graph transformer. Yet
lost isomer pairs share about 70 % of their reachable intensity and differ in how it is distributed over common
peaks (ABLATIONS ~l.785): which bonds break, which is mostly local chemistry. This model keeps the fragment
vocabulary, the item set and the whole likelihood (`casmi.forward.model.mixture_likelihood`) and replaces the
molecule side with:

  atom states   sum of atom-feature embeddings, then `mp_layers` rounds of bond message passing (radius
                `mp_layers` environments), width `d_atom`
  cut term      sum over the fragment's cut bonds of an MLP of (inside atom, outside atom, bond features);
                the first layer is applied per atom and gathered, so a cut costs one add and the nonlinearity
  fragment      cut term + formula (log counts and presence) + cut-count + size (fraction of heavy atoms)
                → `d_frag`
  item head     per (spectrum, fragment): FiLM of the fragment vector by the acquisition condition, GELU,
                linear to the 42 items (about d_frag × 42 MACs a pair against about 22k in v2)
  noise gate    from the condition only: no structure-only lever to buy noise share for unexplained peaks

About 6e4 parameters. Batches are the forward collator's (`casmi.forward.data`), so training, scoring and the
ranking evaluator run unchanged; the graph-only fields (pair codes) are ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.data.domains import DOMAINS
from casmi.forward.data import ITEMS
from casmi.forward.fragset import atom_counts
from casmi.forward.model import (
    ATOM_VOCAB,
    INDEX_FIELDS,
    LOGIT_CAP,
    NOISE_GATE_BOUND,
    ConditionEncoder,
    ForwardConfig,
    embed_sum,
    mixture_likelihood,
    multi_hot,
    scatter_lse,
)


@dataclass
class LocalConfig:
    d_atom: int = 64
    mp_layers: int = 2
    d_frag: int = 32
    d_cond: int = 64
    n_adducts: int = 64


class LocalForwardModel(nn.Module):
    def __init__(self, cfg: LocalConfig):
        super().__init__()
        self.cfg = cfg
        da, df = cfg.d_atom, cfg.d_frag
        self.atom_emb = nn.ModuleList(nn.Embedding(v, da) for v in ATOM_VOCAB)
        self.bond_emb = nn.ModuleList(nn.Embedding(v, da) for v in (5, 2, 2))
        self.mp = nn.ModuleList(nn.Linear(da, da) for _ in range(cfg.mp_layers))
        self.mp_norm = nn.ModuleList(nn.LayerNorm(da) for _ in range(cfg.mp_layers))
        self.cut_in = nn.Linear(da, da)
        self.cut_out = nn.Linear(da, da, bias=False)
        self.cut_bond = nn.Linear(da, da, bias=False)
        self.cut_proj = nn.Linear(da, df)
        self.formula_lin = nn.Linear(2 * len(ELEMENTS), df)
        self.cuts_emb = nn.Embedding(4, df)
        self.size_lin = nn.Linear(2, df)
        self.frag_norm = nn.LayerNorm(df)
        self.cond = ConditionEncoder(ForwardConfig(d_model=cfg.d_cond, n_adducts=cfg.n_adducts))
        self.film = nn.Linear(cfg.d_cond, 2 * df)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.item_hidden = nn.Linear(df, df)
        self.item_out = nn.Linear(df, ITEMS)
        self.output_layers = (self.item_out,)
        self.noise_head = nn.Sequential(nn.Linear(cfg.d_cond, cfg.d_cond), nn.GELU(), nn.Linear(cfg.d_cond, 1))
        self.offset_ppm = nn.Parameter(torch.zeros(len(DOMAINS), 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((len(DOMAINS),), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(5e-4)))

    def atom_states(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """(tokens, d_atom) local environment states; global and padding tokens stay zero."""
        atom = (batch["tok_kind"] == 2)[:, None]
        h = embed_sum(batch["tok_feat"], self.atom_emb) * atom
        bt, bf = batch["bond_tok"], batch["bond_feat"]
        real = (bf[:, 0] > 0)[:, None]  # padded bonds have type 0
        bond = embed_sum(bf, self.bond_emb) * real
        u, v = bt[:, 0], bt[:, 1]
        for lin, norm in zip(self.mp, self.mp_norm, strict=True):
            m = F.gelu(lin(h))
            agg = torch.zeros_like(h).index_add_(0, v, (m[u] + bond) * real).index_add_(0, u, (m[v] + bond) * real)
            h = norm(h + agg) * atom
        return h

    def fragment_states(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.atom_states(batch)
        lo, hi = batch["frag_lo"], batch["frag_hi"]
        cb = batch["frag_cut_bonds"]
        valid = cb >= 0
        cbs = cb.clamp(min=0)
        bu = batch["bond_u"][cbs]
        u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
        tu, tv = batch["bond_tok"][cbs, 0], batch["bond_tok"][cbs, 1]
        a_in, a_out = torch.where(u_in, tu, tv), torch.where(u_in, tv, tu)
        bond = embed_sum(batch["bond_feat"], self.bond_emb)[cbs]
        # Gathered from float32 so the many duplicate-index gradients accumulate in float32.
        g = F.gelu(self.cut_in(h).float()[a_in] + self.cut_out(h).float()[a_out] + self.cut_bond(bond))
        cut = self.cut_proj((g * valid[..., None]).sum(1))
        fv = batch["formula_vec"][batch["frag_formula"]].float()
        form = self.formula_lin(torch.cat([torch.log1p(fv), (fv > 0).float()], -1))
        n_in = atom_counts(lo, hi).float()
        n_atoms = batch["mol_atoms"][batch["frag_mol"]].float().clamp(min=1)
        size = self.size_lin(torch.stack([n_in / n_atoms, torch.log1p(n_in) / 4], -1))
        cuts = multi_hot(batch["frag_cuts"][:, None], [4]).to(form.dtype) @ self.cuts_emb.weight
        return self.frag_norm(cut + form + size + cuts)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Pair codes (graph-model input) are dropped rather than widened.
        batch = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items() if k != "pair_code"}
        frag = self.fragment_states(batch)
        cond = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"], batch["ce"],
                         batch["precursor_mz"])
        row_spec = batch["row_spec"]
        pair_spec = row_spec[batch["pair_row"]]
        gamma, beta = self.film(cond).float().chunk(2, -1)
        x = frag[batch["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
        hidden = F.gelu(self.item_hidden(F.gelu(x)))
        with torch.autocast(hidden.device.type, enabled=False):
            raw_logits = self.item_out(hidden.float())
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
        row_logits = scatter_lse(logits, batch["pair_row"], row_spec.shape[0])
        raw = self.noise_head(cond).float().squeeze(-1)
        t = NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)
        return mixture_likelihood(batch, row_logits, t, self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs) | {
            "logit_absmax": raw_logits.detach().abs().amax()}
