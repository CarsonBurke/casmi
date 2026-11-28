"""Learn formula-indexed atom latents and decode one complete molecular graph."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.specworld.generator import _ATOMIC, _AtomBlock


class _BondAttention(nn.Module):
    """Bias graph-encoder attention by physical bond type."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.bias = nn.Embedding(5, heads)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                 nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, atoms, bonds, mask):
        b, n, d = atoms.shape
        q, k, v = self.qkv(self.norm(atoms)).reshape(b, n, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4,
        ).unbind()
        bias = self.bias(bonds).permute(0, 3, 1, 2).to(q.dtype)
        bias = bias.masked_fill(~mask[:, None, None, :], -torch.inf)
        update = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        atoms = atoms + self.out(update.transpose(1, 2).reshape(b, n, d))
        return atoms + self.mlp(atoms)


class GraphAutoencoder(nn.Module):
    """Compress each formula slot into a noisy continuous code with a shared graph encoder.

    Atom order is the stable, element-sorted packed order. Only these learned
    codes and the formula-defined slots reach the decoder. A chemistry projection
    can then jointly commit the output edges and orders without querying the model again.
    """

    def __init__(self, *, width: int = 128, encoder_layers: int = 4, decoder_layers: int = 6,
                 latent_dim: int = 32, max_atoms: int = 96, bond_rank: int = 32,
                 noise_scale: float = .04):
        super().__init__()
        if width % 4 or min(width, encoder_layers, decoder_layers, latent_dim, max_atoms, bond_rank) < 1:
            raise ValueError("graph autoencoder dimensions must be positive and width divisible by four")
        if noise_scale < 0:
            raise ValueError("latent noise scale cannot be negative")
        self.width = width
        self.latent_dim = latent_dim
        self.max_atoms = max_atoms
        self.bond_rank = bond_rank
        self.noise_scale = noise_scale
        self.atom = nn.Embedding(max(_ATOMIC) + 1, width, padding_idx=0)
        self.position = nn.Embedding(max_atoms, width)
        self.formula = nn.Linear(len(ELEMENTS), width)
        self.charge = nn.Embedding(5, width)
        self.hydrogen = nn.Embedding(5, width)
        self.neighbors = nn.Linear(4 * width, width, bias=False)
        self.encoder = nn.ModuleList(_BondAttention(width, 4) for _ in range(encoder_layers))
        self.compress = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim),
                                      nn.LayerNorm(latent_dim, elementwise_affine=False))
        self.expand = nn.Linear(latent_dim, width)
        self.decoder = nn.ModuleList(_AtomBlock(width, 4) for _ in range(decoder_layers))
        self.output_norm = nn.LayerNorm(width)
        self.atom_out = nn.Linear(width, 10)
        self.bond_out = nn.Linear(width, 2 * 5 * bond_rank)
        self.bond_bias = nn.Parameter(torch.tensor([-2., 0., 0., 0., 0.]))

    def _formula_slots(self, elements, formulas):
        return (self.atom(elements) + self.position.weight[:elements.shape[-1]]
                + self.formula(formulas.float().asinh())[:, None, :])

    def encode(self, elements, formulas, charges, hydrogens, bonds):
        """Encode observed chemistry into one continuous vector per heavy atom."""
        mask = elements != 0
        slots = self._formula_slots(elements, formulas)
        atom = slots + self.charge(charges) + self.hydrogen(hydrogens)
        # A bond-type-specific sum over learned slot embeddings supplies direct
        # one-hop information before the learned graph attention.
        adjacency = F.one_hot(bonds, 5)[..., 1:].permute(0, 3, 1, 2).to(atom.dtype)
        neighbors = adjacency @ slots.masked_fill(~mask[..., None], 0)[:, None]
        atom = atom + self.neighbors(neighbors.transpose(1, 2).flatten(-2))
        for block in self.encoder:
            atom = block(atom, bonds, mask)
        return self.compress(atom).masked_fill(~mask[..., None], 0)

    def decode(self, latent, elements, formulas):
        """Score charges, hydrogens, and all possible bonds in one network evaluation."""
        atom = self._formula_slots(elements, formulas) + self.expand(latent)
        mask = elements != 0
        for block in self.decoder:
            atom = block(atom, mask)
        atom = self.output_norm(atom)
        charge, hydrogen = self.atom_out(atom).chunk(2, dim=-1)
        n, rank = atom.shape[1], self.bond_rank
        left, right = self.bond_out(atom).reshape(-1, n, 2, 5, rank).permute(2, 0, 3, 1, 4).unbind()
        affinity = left @ right.transpose(-1, -2)
        edge_logits = (affinity + affinity.transpose(-1, -2)) * (0.5 * rank**-0.5)
        return charge, hydrogen, edge_logits.permute(0, 2, 3, 1) + self.bond_bias

    def objective(self, elements, formulas, charges, hydrogens, bonds):
        latent = self.encode(elements, formulas, charges, hydrogens, bonds)
        if self.training and self.noise_scale:
            latent = latent + self.noise_scale * torch.randn_like(latent)
        return self.reconstruction_loss(elements, charges, hydrogens, bonds, self.decode(latent, elements, formulas))

    @staticmethod
    def reconstruction_loss(elements, charges, hydrogens, bonds, logits):
        """Score an existing decode for held model selection or supervised training."""
        charge, hydrogen, edge = logits
        mask = elements != 0
        real_pairs = mask[:, :, None] & mask[:, None, :]
        upper = torch.ones_like(bonds[0], dtype=torch.bool).triu(1)
        pair_mask = real_pairs & upper
        bonded = bonds != 0
        connected = pair_mask & bonded
        presence = edge[..., 0].float()
        pair_loss = F.binary_cross_entropy_with_logits(presence, bonded.float(), reduction="none")
        order_loss = F.cross_entropy(edge[..., 1:].float().permute(0, 3, 1, 2),
                                     (bonds - 1).clamp_min(0), reduction="none")
        charge_loss = F.cross_entropy(charge.float().transpose(1, 2), charges, reduction="none")
        hydrogen_loss = F.cross_entropy(hydrogen.float().transpose(1, 2), hydrogens, reduction="none")
        degree = presence.sigmoid().masked_fill(~(pair_mask | pair_mask.transpose(1, 2)), 0).sum(-1)
        degree_loss = F.smooth_l1_loss(degree, bonded.sum(-1).float(), reduction="none")
        return (
            (pair_loss * pair_mask).sum() / pair_mask.sum().clamp_min(1)
            + (order_loss * connected).sum() / connected.sum().clamp_min(1)
            + ((charge_loss + hydrogen_loss + 0.1 * degree_loss) * mask).sum() / mask.sum().clamp_min(1)
        )

    def forward(self, elements, formulas, charges, hydrogens, bonds):
        return self.objective(elements, formulas, charges, hydrogens, bonds)
