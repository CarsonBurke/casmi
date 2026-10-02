"""Inverse (retrieval) model: spectrum encoder and fingerprint molecule encoder in a shared space.

The score of molecule M for spectrum S is cos(f(S), g(M)) / tau. Spectra are encoded by a peak-set
transformer whose tokens see absolute m/z, neutral loss from the precursor, and intensity, with a
condition token carrying adduct / instrument / collision energy. Molecules are encoded from count
fingerprints (Morgan r<=3, atom pairs, topological torsions), cheap enough to rank tens of thousands
of database candidates per query.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from torch import nn

from casmi.data.domains import DOMAINS
from casmi.spectra import LIBS

FP_MORGAN = 4096
FP_MORGAN_RADIUS = 3
FP_PAIR = 2048
FP_TORSION = 1024
FP_DIM = FP_MORGAN + FP_PAIR + FP_TORSION

_GEN = None


def _generators():
    global _GEN
    if _GEN is None:
        _GEN = (
            rdFingerprintGenerator.GetMorganGenerator(radius=FP_MORGAN_RADIUS, fpSize=FP_MORGAN),
            rdFingerprintGenerator.GetAtomPairGenerator(fpSize=FP_PAIR),
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=FP_TORSION),
        )
    return _GEN


def fingerprint(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """Sparse concatenated count fingerprint: (feature indices uint16, counts uint8 saturated at 255).

    Unparseable SMILES give an empty fingerprint."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(0, np.uint16), np.zeros(0, np.uint8)
    dense = np.concatenate([g.GetCountFingerprintAsNumPy(mol) for g in _generators()])
    idx = np.flatnonzero(dense)
    return idx.astype(np.uint16), np.minimum(dense[idx], 255).astype(np.uint8)


@dataclass
class InverseConfig:
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    d_embed: int = 512
    mol_hidden: int = 2048
    dropout: float = 0.1
    n_adducts: int = 64
    n_fourier: int = 64


class Fourier(nn.Module):
    """Sinusoidal features of a mass over periods spanning 1 mDa to 2000 Da."""

    def __init__(self, n: int, lo: float = 1e-3, hi: float = 2000.0):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(lo), math.log(hi), n))
        self.register_buffer("freq", 2 * math.pi / periods, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # float64 phase so that milli-dalton periods stay exact at m/z ~ 1000.
        ang = x.double()[..., None] * self.freq.double()
        ang = torch.remainder(ang, 2 * math.pi).float()
        return torch.cat([ang.sin(), ang.cos()], -1)


class SpectrumEncoder(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        d = cfg.d_model
        self.fourier = Fourier(cfg.n_fourier)
        self.peak_in = nn.Sequential(nn.Linear(4 * cfg.n_fourier + 2, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.domain = nn.Embedding(len(DOMAINS), d)
        self.lib = nn.Embedding(len(LIBS), d)
        self.cond = nn.Sequential(nn.Linear(2 * cfg.n_fourier + 4, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, cfg.ffn_mult * d, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.d_embed)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        mz, inten, mask = batch["mz"], batch["intensity"], batch["peak_mask"]  # (S, P)
        prec = batch["precursor_mz"]  # (S,)
        loss = prec[:, None] - mz
        feats = torch.cat(
            [self.fourier(mz), self.fourier(loss), inten[..., None], torch.log(inten.clamp(min=1e-4))[..., None] / 10],
            -1,
        )
        tok = self.peak_in(feats)
        ce = batch["ce"]
        known = torch.isfinite(ce)
        has = known.any(1, keepdim=True).float()
        mean = torch.where(known, ce, torch.zeros_like(ce)).sum(1, keepdim=True) / known.sum(1, keepdim=True).clamp(min=1)
        spread = (torch.where(known, ce, -torch.inf).amax(1, keepdim=True) - torch.where(known, ce, torch.inf).amin(1, keepdim=True))
        spread = torch.where(has > 0, spread, torch.zeros_like(spread))
        cond_feats = torch.cat([self.fourier(prec), has, mean / 100, spread / 100, (prec[:, None] / 1000).float()], -1)
        adduct = torch.where(batch["adduct_id"] >= 0, batch["adduct_id"], self.adduct.num_embeddings - 1)
        c = self.cond(cond_feats) + self.adduct(adduct) + self.domain(batch["domain_id"]) + self.lib(batch["lib_id"])
        x = torch.cat([c[:, None], tok], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        x = self.encoder(x, src_key_padding_mask=pad)
        return F.normalize(self.out(self.ln(x[:, 0])), dim=-1)


class MoleculeEncoder(nn.Module):
    """MLP over log1p count fingerprints; the first layer is a sparse bag (fingerprints are ~2% dense)."""

    def __init__(self, cfg: InverseConfig):
        super().__init__()
        h = cfg.mol_hidden
        self.first = nn.EmbeddingBag(FP_DIM, h, mode="sum")
        self.bias = nn.Parameter(torch.zeros(h))
        nn.init.normal_(self.first.weight, std=1 / math.sqrt(150))
        self.net = nn.Sequential(
            nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.LayerNorm(h), nn.Linear(h, cfg.d_embed),
        )

    def forward(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_off: torch.Tensor) -> torch.Tensor:
        x = self.first(fp_idx, fp_off, per_sample_weights=torch.log1p(fp_val.float())) + self.bias
        return F.normalize(self.net(x), dim=-1)


class InverseModel(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        self.cfg = cfg
        self.spec = SpectrumEncoder(cfg)
        self.mol = MoleculeEncoder(cfg)
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=100.0)
