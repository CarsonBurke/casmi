"""The E2S model: a spectrum trunk and a candidate module that predicts a molecule's corrupted graph entries.

Trunk (`E2SConfig.trunk`). "inverse": the inverse model's spectrum encoder (`casmi.inverse.model.SpectrumEncoder`,
each spectrum's peaks attending within the spectrum), its weights from `trunk_ckpt`, frozen unless `train_trunk`.
Every spectrum is conditioned as the "unknown" library, in training as in scoring: a test spectrum's library has
no training spectra, so that is the only library conditioning the two share. The trunk returns a state per token
of every query slot; the candidate module reads `E2SShape.keys` of them per slot.

Candidate module. A copy (`casmi.e2s.data`) is a molecule with some pair entries (bond types) and node entries
(hydrogens, charge) corrupted. Its state is a single representation per atom and a pair representation per atom
pair. Inputs: the atom's element and its (possibly masked) hydrogens and charge; the pair's (possibly masked)
bond type and the ring class of a visible bond; and the random-walk positional encoding of the visible bond
graph (`rrwp` powers of its row-normalised adjacency: return probabilities per atom, walk probabilities per
pair), which tells atoms of one element apart by where they sit. Nothing depends on the atom order.

Each block: a triangle multiplicative update and a transition on the pairs; self-attention over the atoms biased
by the pairs; cross-attention from the atoms to the slot's read tokens, biased by a peak-by-atom state; and an
outer sum of the atoms back into the pairs. The peak-by-atom state starts from what the peak's annotation says
about the atom (how many atoms of its element the peak's subformula and its neutral loss hold) and is re-read in
every block against the atom's state through one nonlinearity (no transition of its own: it is atoms x peaks x
`d_peak_atom` per copy). The pairs read it too (`CoFragment`): pair (i, j) from the products of atom i's and
atom j's states over the peaks, the triangle update with a peak as the third party. A fragment is a connected
piece of the molecule, so which atoms a peak holds together is what the spectrum says about bonds; without this
the pairs would hear the spectrum only as an outer sum of two atoms that each read it alone. The copy's role and
masked share enter every block as a vector added to the atoms.

A copy that does not see its spectrum (`UNCOND`, `STRUCTURE`) has the cross-attention's and the pairs' peak
update's outputs multiplied by zero and its own role vector, so its output is a function of the corrupted graph alone: the same network gives
the unconditional term of the likelihood ratio.

Heads: bond-type logits per pair from the symmetrised pair state, hydrogen and charge logits per atom. And the
judge's, read on a copy whose graph is whole (a candidate, a seed): `atom_err` and `pair_err`, logits that the
atom touches, and that the pair entry is, something in which the copy differs from the true structure, and
`judge`, one logit per copy from its atoms' mean state and its error logits' summary, compared across the copies
of a query (the candidate's score; the error logits say where a seed is to be re-decoded).

Self-conditioning (`pair_prev`, optional in the batch: (C, N, N, bond types) probabilities, zero where there are
none): the model's own earlier prediction of the bond types, added to the pair input. A first pass without
gradient supplies it in training for a share of the steps and in decoding at every step after the first.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.e2s.data import COND, ROLES, TWINNED, UNCOND, E2SShape
from casmi.e2s.flow import MASK_BOND, MASK_CHARGE, MASK_HS, N_CHARGE, N_HS, N_RING, PAIR_RING
from casmi.e2s.graphs import N_BOND_TYPES
from casmi.inverse.annotate import A_MATCHED
from casmi.inverse.model import (
    N_ANN_FEATURES,
    CrossAttention,
    InverseConfig,
    SpectrumEncoder,
    annotation_features,
)
from casmi.transformer import ReLU2, TransformerBlock

N_ELEMENTS = len(ELEMENTS)
SELF_PAIR = MASK_BOND + 1  # the pair input class of an atom with itself
N_PEAK_ATOM = 6  # `peak_atom_features`
TRUNKS = ("inverse",)


@dataclass
class E2SConfig:
    trunk: str = "inverse"
    # The inverse checkpoint the trunk starts from (`load_trunk`) and its model config (filled from it).
    trunk_ckpt: str = "runs/inverse/v3_frag/best.pt"
    trunk_model: dict = field(default_factory=dict)
    train_trunk: bool = False
    d_single: int = 256
    d_pair: int = 64
    blocks: int = 4
    heads: int = 8
    ffn_mult: int = 4
    d_tri: int = 32
    d_peak_atom: int = 32
    d_cofragment: int = 16
    # The judge's heads and the self-conditioning input (module docstring); a model without them has neither's
    # weights.
    judge: bool = False
    self_condition: bool = False
    rrwp: int = 8
    dropout: float = 0.0
    # Transformer recipe, as the forward and inverse models' (casmi.transformer.TransformerBlock).
    qk_norm: bool = True
    zero_init: bool = True
    relu2: bool = True

    def __post_init__(self):
        assert self.trunk in TRUNKS, f"unknown trunk {self.trunk}"


class InverseTrunk(nn.Module):
    """The inverse model's spectrum encoder as the trunk: token states (queries, row_len, `d`)."""

    def __init__(self, cfg: E2SConfig):
        super().__init__()
        self.spec = SpectrumEncoder(InverseConfig(**cfg.trunk_model))
        self.spec.condition_all_as_unseen()
        self.d, self.trainable = self.spec.ln.normalized_shape[0], cfg.train_trunk
        self.spec.requires_grad_(self.trainable)

    def train(self, mode: bool = True):
        return super().train(mode and self.trainable)  # frozen: no dropout, whatever the model's mode

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            states = self.spec.encode(batch)[1]
        return states.view(*batch["tok_mz"].shape, -1)


def load_trunk(model: E2SModel, ckpt: dict) -> None:
    """The trunk's weights from a loaded inverse checkpoint (its spectrum encoder), conditioned as the module
    says."""
    state = ckpt["model"]
    model.trunk.spec.load_state_dict({k.removeprefix("spec."): v for k, v in state.items() if k.startswith("spec.")})
    model.trunk.spec.condition_all_as_unseen()


def trunk_config(ckpt: dict) -> dict:
    """The model config of a loaded inverse checkpoint (`E2SConfig.trunk_model`)."""
    return asdict(InverseConfig(**ckpt["config"]["model"]))


def rrwp(bonds: torch.Tensor, real: torch.Tensor, powers: int) -> torch.Tensor:
    """Random-walk probabilities over the visible bonds (C, N, N; input classes) between the molecule's atoms
    (`real` (C, N, N) bool), (C, N, N, powers) float32: entry (i, j, k) is the probability that a walk of k + 1
    steps from atom i ends at atom j. An atom without a visible bond stays nowhere (zeros)."""
    with torch.autocast("cuda", enabled=False):
        adjacency = ((bonds > 0) & (bonds < MASK_BOND) & real).float()
        step = adjacency / adjacency.sum(-1, keepdim=True).clamp(min=1)
        walks = [step]
        for _ in range(powers - 1):
            walks.append(walks[-1] @ step)
        return torch.stack(walks, -1)


def peak_atom_features(ann: torch.Tensor, element: torch.Tensor) -> torch.Tensor:
    """What a read token's annotation (C, P, N_ANN) says about each atom (`element` (C, N)), (C, N, P,
    `N_PEAK_ATOM`): the atoms of the atom's element in the peak's subformula and in its neutral loss (log count
    and presence each), the share of the element's atoms the subformula holds, and whether the peak is matched."""
    kind = F.one_hot(element.long(), N_ELEMENTS).float()  # (C, N, E)
    held = kind @ ann[..., :N_ELEMENTS].float().transpose(1, 2)  # (C, N, P)
    lost = kind @ ann[..., N_ELEMENTS : 2 * N_ELEMENTS].float().transpose(1, 2)
    matched = ann[..., A_MATCHED].float()[:, None].expand_as(held)
    return torch.stack([torch.log1p(held), (held > 0).float(), torch.log1p(lost), (lost > 0).float(),
                        held / (held + lost).clamp(min=1), matched], -1)


class TriangleMultiplication(nn.Module):
    """The triangle multiplicative update of pair states (C, N, N, d): pair (i, j) from the pairs (i, k) and
    (j, k) over third atoms k (`outgoing`), or from (k, i) and (k, j)."""

    def __init__(self, d: int, hidden: int, outgoing: bool):
        super().__init__()
        self.outgoing = outgoing
        self.ln, self.ln_out = nn.LayerNorm(d), nn.LayerNorm(hidden)
        self.sides, self.side_gates = nn.Linear(d, 2 * hidden), nn.Linear(d, 2 * hidden)
        self.gate, self.out = nn.Linear(d, d), nn.Linear(hidden, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """`real` (C, N, N, 1): 1 for pairs of two atoms of the molecule."""
        h = self.ln(z)
        a, b = (torch.sigmoid(self.side_gates(h)) * self.sides(h) * real).permute(0, 3, 1, 2).chunk(2, 1)  # (C, d, N, N)
        x = a @ b.transpose(2, 3) if self.outgoing else a.transpose(2, 3) @ b
        return torch.sigmoid(self.gate(h)) * self.out(self.ln_out(x.permute(0, 2, 3, 1)))


class CoFragment(nn.Module):
    """The update of pair states from the peak-by-atom state `w` (C, N, P, d_peak_atom): pair (i, j) from the
    products of atoms i's and j's states at each peak, averaged over the slot's read tokens. Symmetric in i, j."""

    def __init__(self, d_peak_atom: int, hidden: int, d_pair: int):
        super().__init__()
        self.side, self.ln, self.out = nn.Linear(d_peak_atom, hidden), nn.LayerNorm(hidden), nn.Linear(hidden, d_pair)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, w: torch.Tensor, read: torch.Tensor) -> torch.Tensor:
        """`read` (..., 1, P, 1), broadcast against `w` (..., N, P, d_peak_atom): 1 at the read tokens, 0 at a
        slot's unused ones."""
        a = (self.side(w) * read).movedim(-1, -3)  # (..., hidden, N, P)
        x = a @ a.transpose(-1, -2) / read.sum(-2, keepdim=True).clamp(min=1)
        return self.out(self.ln(x.movedim(-3, -1)))


class StructureBlock(nn.Module):
    """The part of a block that reads the graph alone: a triangle update and a transition on the pairs,
    self-attention over the atoms biased by the pairs, and the atoms' outer sum back into the pairs. What the
    retired slice scorer's structure tower was made of; `CandidateBlock` adds the spectrum to it. `conditioned`:
    whether a per-copy condition vector is added to the atoms."""

    def __init__(self, cfg, outgoing: bool, conditioned: bool = True):
        super().__init__()
        d, dp = cfg.d_single, cfg.d_pair
        self.triangle = TriangleMultiplication(dp, cfg.d_tri, outgoing)
        self.transition = nn.Sequential(nn.LayerNorm(dp), nn.Linear(dp, 2 * dp), ReLU2() if cfg.relu2 else nn.GELU(),
                                        nn.Linear(2 * dp, dp))
        self.condition = nn.Linear(d, d) if conditioned else None
        self.pair_bias = nn.Sequential(nn.LayerNorm(dp), nn.Linear(dp, cfg.heads))
        self.attention = TransformerBlock(d, cfg.heads, cfg.ffn_mult, cfg.dropout, cfg.qk_norm, cfg.zero_init, cfg.relu2)
        self._spectrum_path(cfg)
        self.to_pair = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * dp))
        for lin in (self.transition[-1], self.condition, self.to_pair[-1]):  # the block starts as the identity
            if lin is not None:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def _spectrum_path(self, cfg) -> None:
        """A subclass's modules, created where `CandidateBlock` always had them (the order of a model's
        parameters is the order of its optimizer state)."""

    def graph(self, s: torch.Tensor, z: torch.Tensor, cond: torch.Tensor | None, real: torch.Tensor,
              atom_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The pairs after their own updates and the atoms after attention (`forward`'s arguments)."""
        z = z + self.triangle(z, real)
        z = z + self.transition(z)
        if cond is not None:
            s = s + self.condition(cond)[:, None]
        return self.attention(s, self.pair_bias(z).permute(0, 3, 1, 2) + atom_bias), z

    def forward(self, s: torch.Tensor, z: torch.Tensor, cond: torch.Tensor | None, real: torch.Tensor,
                atom_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Atoms `s` (C, N, d) and pairs `z` (C, N, N, dp) after the block. `cond` (C, d): the copy's condition;
        `real` (C, N, N, 1): 1 for pairs of two atoms of the molecule; `atom_bias` (C, 1, 1, N): -inf at the
        atoms attention may not read."""
        s, z = self.graph(s, z, cond, real, atom_bias)
        left, right = self.to_pair(s).chunk(2, -1)
        return s, z + left[:, :, None] + right[:, None]


class CandidateBlock(StructureBlock):
    def _spectrum_path(self, cfg: E2SConfig) -> None:
        d = cfg.d_single
        self.peak_atom = nn.Linear(d, cfg.d_peak_atom)
        self.peak_bias = nn.Linear(cfg.d_peak_atom, cfg.heads)
        self.cofragment = CoFragment(cfg.d_peak_atom, cfg.d_cofragment, cfg.d_pair)
        self.cross = CrossAttention(d, cfg.heads, cfg.qk_norm, cfg.zero_init)

    def forward(self, s: torch.Tensor, z: torch.Tensor, cond: torch.Tensor, keys: torch.Tensor | None,
                u: torch.Tensor | None, real: torch.Tensor, atom_bias: torch.Tensor, key_bias: torch.Tensor,
                lit: torch.Tensor | int):
        """Atoms `s` (C, N, d) and pairs `z` (C, N, N, dp) after the block. `cond` (C, d): the copy's condition;
        `atom_bias` (C, 1, 1, N): -inf at the atoms attention may not read. The spectrum is read in one of two
        layouts (`CandidateModule.forward`):

        `lit` (C, 1, 1), whether each copy sees its spectrum: `keys` (C, P, d), `u` (C, N, P, d_peak_atom) and
        `key_bias` (C, 1, 1, P; -inf at the keys attention may not read) per copy, every copy computed and the
        unlit ones' updates multiplied by zero.

        `lit` an int L, the first L copies of every slot see it: `keys` (Q, P, d) and `key_bias` (Q, 1, 1, P)
        per slot, `u` (Q, L, N, P, d_peak_atom) for the lit copies alone. The other copies compute nothing of
        it, and a slot's keys are projected once."""
        s, z = self.graph(s, z, cond, real, atom_bias)
        if not isinstance(lit, int):
            w = F.relu(u + self.peak_atom(s)[:, :, None])
            s = s + lit * self.cross(s, keys, self.peak_bias(w).permute(0, 3, 1, 2) + key_bias)
            pairs = lit[..., None] * self.cofragment(w, torch.isfinite(key_bias).transpose(2, 3).float())
        elif lit:
            seen = s.view(keys.shape[0], -1, *s.shape[1:])[:, :lit]  # (Q, L, N, d)
            unlit = s.shape[0] // keys.shape[0] - lit
            w = F.relu(u + self.peak_atom(seen)[..., None, :])
            bias = self.peak_bias(w).flatten(1, 2).permute(0, 3, 1, 2) + key_bias  # (Q, heads, L N, P)
            read = self.cross(seen.flatten(1, 2), keys, bias).view(seen.shape)
            s = s + F.pad(read, (0, 0, 0, 0, 0, unlit)).view(s.shape)
            pairs = self.cofragment(w, torch.isfinite(key_bias)[..., None].float())  # (Q, L, N, N, dp)
            pairs = F.pad(pairs, (0, 0, 0, 0, 0, 0, 0, unlit)).view(z.shape)
        else:
            pairs = 0
        left, right = self.to_pair(s).chunk(2, -1)
        return s, z + left[:, :, None] + right[:, None] + pairs


def embed_graph(m: nn.Module, atom_in: torch.Tensor, pair_in: torch.Tensor, c_atoms: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The input states of molecules' graphs from `m`'s embeddings (`element`, `hs`, `charge`, `returns`; `bond`,
    `ring`, `walks`; `powers`): atoms `s` (C, N, d) and pairs `z` (C, N, N, dp), with the atom mask (C, N), `real`
    (C, N, N, 1; 1 for pairs of two atoms of the molecule) and `atom_bias` (C, 1, 1, N; -inf at the padding).
    `atom_in` (C, N, 3): element, hydrogen class, charge class; `pair_in` (C, N, N): bond input class +
    `PAIR_RING` * ring class; `c_atoms` (C,). A copy with no atom keeps one, so that no attention row is empty
    (those rows are read by nothing)."""
    N = pair_in.shape[1]
    atoms = torch.arange(N, device=pair_in.device) < c_atoms[:, None].clamp(min=1)
    atom_bias = torch.zeros(len(atoms), 1, 1, N, device=pair_in.device).masked_fill(~atoms[:, None, None], -torch.inf)
    real = (atoms[:, :, None] & atoms[:, None])[..., None].float()
    bond = pair_in % PAIR_RING
    eye = torch.eye(N, dtype=torch.bool, device=pair_in.device)
    walks = rrwp(bond, real[..., 0] > 0, m.powers)
    s = (m.element(atom_in[..., 0]) + m.hs(atom_in[..., 1]) + m.charge(atom_in[..., 2])
         + m.returns(walks.diagonal(dim1=1, dim2=2).transpose(1, 2)))
    z = m.bond(torch.where(eye, SELF_PAIR, bond)) + m.ring(pair_in // PAIR_RING) + m.walks(walks)
    return s, z, atoms, real, atom_bias


class CandidateModule(nn.Module):
    def __init__(self, cfg: E2SConfig, d_trunk: int):
        super().__init__()
        d, dp = cfg.d_single, cfg.d_pair
        self.powers = cfg.rrwp
        self.element = nn.Embedding(N_ELEMENTS, d)
        self.hs = nn.Embedding(MASK_HS + 1, d)
        self.charge = nn.Embedding(MASK_CHARGE + 1, d)
        self.returns = nn.Linear(cfg.rrwp, d)
        self.bond = nn.Embedding(SELF_PAIR + 1, dp)
        self.ring = nn.Embedding(N_RING, dp)
        self.walks = nn.Linear(cfg.rrwp, dp)
        self.prev = nn.Linear(N_BOND_TYPES, dp, bias=False) if cfg.self_condition else None
        self.role = nn.Embedding(len(ROLES), d)
        self.masked = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.key = nn.Linear(d_trunk, d)
        self.key_ann = nn.Linear(N_ANN_FEATURES, d)
        self.u_ann = nn.Linear(N_ANN_FEATURES, cfg.d_peak_atom)
        self.u_atom = nn.Linear(N_PEAK_ATOM, cfg.d_peak_atom)
        self.blocks = nn.ModuleList(CandidateBlock(cfg, outgoing=i % 2 == 0) for i in range(cfg.blocks))
        self.ln_pair, self.ln_single = nn.LayerNorm(dp), nn.LayerNorm(d)
        self.bond_out = nn.Linear(dp, N_BOND_TYPES)
        self.node_out = nn.Linear(d, N_HS + N_CHARGE)
        if cfg.self_condition:
            nn.init.zeros_(self.prev.weight)
        self.judged = cfg.judge
        if cfg.judge:
            self.atom_err, self.pair_err = nn.Linear(d, 1), nn.Linear(dp, 1)
            self.judge = nn.Sequential(nn.Linear(d + 4, d), nn.GELU(), nn.Linear(d, 1))
            for lin in (self.atom_err, self.pair_err, self.judge[-1]):
                nn.init.zeros_(lin.weight)

    def forward(self, batch: dict[str, torch.Tensor], states: torch.Tensor | None, lit: int | None = None
                ) -> dict[str, torch.Tensor]:
        """`states` (Q, P, d_trunk): each slot's read tokens. Logits `bond` (C, N, N, bond types; symmetric in the
        atoms), `hs` and `charge` (C, N, classes), and with `E2SConfig.judge` `atom_err` (C, N), `pair_err`
        (C, N, N; symmetric) and `judge` (C,).

        `lit`: which copies see their spectrum. None: those of a lit role, wherever they are. An int L: the
        caller's word that they are the first L copies of every slot (a constant of the traced graph), which lets
        the spectrum be read per slot and by the lit copies only; 0 needs no `states`. The two agree wherever
        the layout holds."""
        atom_in = batch["atom_in"].long()
        s, z, atoms, real, atom_bias = embed_graph(self, atom_in, batch["pair_in"].long(), batch["c_atoms"])
        C, N = atoms.shape
        Q, P = batch["x_valid"].shape
        M = C // Q
        role = batch["c_role"].long()
        device = atom_in.device
        # A slot with no token keeps one key, so that no attention row is empty (those rows are read by nothing).
        valid = batch["x_valid"] | (torch.arange(P, device=device) == 0)
        key_bias = torch.zeros(valid.shape, device=device).masked_fill(~valid, -torch.inf)[:, None, None]
        if self.prev is not None and "pair_prev" in batch:
            z = z + self.prev(batch["pair_prev"].to(z.dtype))
        # A twinned copy is a conditional one: what its gain is measured on is what scoring sums.
        cond = self.role(torch.where(role == TWINNED, COND, role)) + self.masked(batch["c_frac"][:, None])

        keys = u = None
        if lit != 0:
            ann = batch["x_ann"]
            features = annotation_features(ann)
            keys = self.key(states) + self.key_ann(features)
        if lit is None:
            keys, key_bias = keys.repeat_interleave(M, 0), key_bias.repeat_interleave(M, 0)
            u = (self.u_ann(features).repeat_interleave(M, 0)[:, None]
                 + self.u_atom(peak_atom_features(ann.repeat_interleave(M, 0), atom_in[..., 0])))
            lit = (role < UNCOND).float()[:, None, None]
        elif lit:
            # The peak-by-atom state's start depends on the atom through its element alone: a table per slot.
            elements = torch.arange(N_ELEMENTS, device=device).expand(Q, -1)
            table = self.u_ann(features)[:, None] + self.u_atom(peak_atom_features(ann, elements))  # (Q, E, P, dpa)
            u = table[torch.arange(Q, device=device)[:, None, None], atom_in[..., 0].view(Q, M, N)[:, :lit]]
        for block in self.blocks:
            s, z = block(s, z, cond, keys, u, real, atom_bias, key_bias, lit)
        s, z = self.ln_single(s), self.ln_pair(z + z.transpose(1, 2))
        node = self.node_out(s)
        out = {"bond": self.bond_out(z), "hs": node[..., :N_HS], "charge": node[..., N_HS:]}
        if not self.judged:
            return out
        atom_err, pair_err = self.atom_err(s)[..., 0], self.pair_err(z)[..., 0]
        # The judge reads the copy's atoms (mean state) and what its own error logits add up to: the expected
        # share of atoms and of pair entries in error, and the worst of each.
        count = atoms.sum(1, keepdim=True)
        pairs = real[..., 0] > 0
        p_atom = torch.sigmoid(atom_err.float()).masked_fill(~atoms, 0)
        p_pair = torch.sigmoid(pair_err.float()).masked_fill(~pairs, 0)
        summary = torch.stack([p_atom.sum(1) / count[:, 0], p_atom.amax(1), p_pair.sum((1, 2)) / count[:, 0] ** 2,
                               p_pair.amax((1, 2))], 1)
        mean = (s * atoms[..., None]).sum(1) / count
        judge = self.judge(torch.cat([mean, summary.to(mean.dtype)], 1))[:, 0]
        return out | {"atom_err": atom_err, "pair_err": pair_err, "judge": judge}


class E2SModel(nn.Module):
    def __init__(self, cfg: E2SConfig):
        super().__init__()
        self.trunk = InverseTrunk(cfg)
        self.candidate = CandidateModule(cfg, self.trunk.d)

    def forward(self, batch: dict[str, torch.Tensor], lit: int | None = None) -> dict[str, torch.Tensor]:
        """`lit`: `CandidateModule.forward`'s. With no copy lit the trunk does not run."""
        if lit == 0:
            return self.candidate(batch, None, 0)
        states = self.trunk(batch)  # (Q, L, d)
        read = states.gather(1, batch["x_tok"].long()[..., None].expand(-1, -1, states.shape[-1]))
        return self.candidate(batch, read, lit)


def hidden_matrices(model: nn.Module) -> list[nn.Parameter]:
    """Trained weights Muon applies to: Linear layers between hidden states, not narrow ones (feature inputs,
    attention biases, heads)."""
    return [m.weight for m in model.modules()
            if isinstance(m, nn.Linear) and min(m.weight.shape) >= 16 and m.weight.requires_grad]


def example_shape(atoms: int = 32) -> E2SShape:
    """A small shape for tests and smoke runs."""
    return E2SShape(queries=2, copies=4, atoms=atoms, spectra=2, peaks=16, cross=8)
