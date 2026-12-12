from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.pipeline.crossfit import lists

PPM_DEGREE = 6


@dataclass(frozen=True)
class Config:
    width: int = 384
    layers: int = 6
    heads: int = 8
    embed: int = 256
    candidate_width: int = 1024
    frequencies: int = 32
    adducts: int = 22
    dropout: float = 0.1


def fourier(x: torch.Tensor, frequencies: int, lo: float = 1e-3, hi: float = 1e3) -> torch.Tensor:
    period = torch.logspace(math.log10(lo), math.log10(hi), frequencies, device=x.device, dtype=torch.float64)
    phase = x.to(torch.float64)[..., None] * (2 * math.pi / period)
    return torch.cat([phase.sin(), phase.cos()], dim=-1).float()


class Spectra:
    def __init__(self, pack: dict, device: torch.device):
        self.mz = torch.from_numpy(np.asarray(pack["mz"])).to(device)
        self.inten = torch.from_numpy(np.asarray(pack["inten"])).to(device)
        self.count = torch.from_numpy(np.asarray(pack["count"]).astype(np.int64)).to(device)
        self.precursor = torch.from_numpy(np.asarray(pack["precursor"])).to(device)
        self.adduct = torch.from_numpy(np.asarray(pack["adduct"]).astype(np.int64)).to(device)
        self.ce = torch.from_numpy(np.asarray(pack["ce"])).to(device)
        self.has_ce = torch.from_numpy(np.asarray(pack["has_ce"])).to(device)


class Query(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.peak = nn.Sequential(nn.Linear(4 * c.frequencies + 6, c.width), nn.GELU(), nn.Linear(c.width, c.width))
        self.adduct = nn.Embedding(c.adducts, c.width)
        self.head = nn.Sequential(nn.Linear(2 * c.frequencies + 1, c.width), nn.GELU(), nn.Linear(c.width, c.width))
        self.domain = nn.Embedding(len(lists.DOMAINS), c.width)
        layer = nn.TransformerEncoderLayer(c.width, c.heads, 4 * c.width, c.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, c.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(c.width)
        self.out = nn.Linear(c.width, c.embed)
        self.null = nn.Sequential(nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, 1))
        self.bits = nn.Linear(c.width, 2048)

    def forward(self, spectra: Spectra, scans: torch.Tensor, mass: torch.Tensor, domain: torch.Tensor):
        b, s = scans.shape
        real = scans >= 0
        at = scans.clamp_min(0)
        mz, inten = spectra.mz[at], spectra.inten[at].float()
        peaks = mz.shape[-1]
        live = real[..., None] & (torch.arange(peaks, device=mz.device) < spectra.count[at][..., None])
        precursor = spectra.precursor[at]
        loss = precursor[..., None] - mz.double()
        ce = spectra.ce[at] / 100.0
        scan = torch.cat([ce, spectra.has_ce[at][..., None].float()], dim=-1)[:, :, None, :].expand(b, s, peaks, 4)
        x = torch.cat([fourier(mz, self.c.frequencies), fourier(loss, self.c.frequencies), inten.sqrt()[..., None],
                       inten[..., None], scan], dim=-1)
        x = self.peak(x) + self.adduct(spectra.adduct[at])[:, :, None, :]
        x = x.reshape(b, s * peaks, -1)
        head = self.head(torch.cat([fourier(mass, self.c.frequencies), real.sum(1, keepdim=True).float() / s], dim=-1)) + self.domain(domain)
        x = torch.cat([head[:, None], x], dim=1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), ~live.reshape(b, -1)], dim=1)
        keep = int((~pad).sum(1).max())
        order = pad.float().argsort(dim=1, stable=True)[:, :keep]
        x, pad = x.gather(1, order[..., None].expand(-1, -1, x.shape[-1])), pad.gather(1, order)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])
        return F.normalize(self.out(h).float(), dim=-1), self.null(h).squeeze(-1), self.bits(h)


def unpack(bits: torch.Tensor) -> torch.Tensor:
    shift = torch.arange(8, dtype=torch.uint8, device=bits.device)
    return ((bits.view(torch.uint8).reshape(len(bits), 256, 1) >> shift) & 1).reshape(len(bits), 2048)


class Candidate(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        w = c.candidate_width
        self.bits = nn.Linear(2048, w)
        self.formula = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Linear(128, w))
        self.body = nn.Sequential(nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.LayerNorm(w), nn.Linear(w, c.embed))

    def forward(self, fp: torch.Tensor, formula: torch.Tensor) -> torch.Tensor:
        h = self.bits(unpack(fp).to(torch.bfloat16 if torch.is_autocast_enabled() else torch.float32)) + self.formula(formula.float() / 16.0)
        return F.normalize(self.body(h).float(), dim=-1)


class Scorer(nn.Module):
    def __init__(self, c: Config | None = None):
        super().__init__()
        self.config = c = c or Config()
        self.query, self.candidate = Query(c), Candidate(c)
        self.scale = nn.Parameter(torch.tensor(math.log(30.0)))
        self.ppm = nn.Parameter(torch.zeros(PPM_DEGREE))

    def mass_term(self, ppm: torch.Tensor) -> torch.Tensor:
        x = ppm.clamp(-lists.WINDOW_PPM, lists.WINDOW_PPM) / lists.WINDOW_PPM
        out = torch.zeros_like(x)
        for a in self.ppm.flip(0):
            out = (out + a) * x
        return out

    def forward(self, spectra: Spectra, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        q, null, bits = self.query(spectra, batch["scans"], batch["mass"], batch["domain"])
        c = self.candidate(torch.cat([batch["fp"], batch["truth_bits"]]), torch.cat([batch["formula"], batch["truth_formula"]]))
        rows = len(batch["fp"])
        with torch.autocast("cuda", enabled=False):
            q, scale = q.float(), self.scale.exp().float()
            mass = batch["mass"][:, None]
            ppm = ((batch["row_mass"][None, :] - mass) / mass * 1e6).float()
            sim = scale * (q @ c[:rows].T) + self.mass_term(ppm)
            own = ((batch["truth_mass"] - batch["mass"]) / batch["mass"] * 1e6).float()
            truth = scale * (q * c[rows:]).sum(-1) + self.mass_term(own)
            return {"rows": sim.masked_fill(~batch["seen"], -torch.inf), "null": null.float(), "bits": bits.float(), "truth": truth}

    def describe(self) -> dict:
        return asdict(self.config)


class Prior(nn.Module):
    def __init__(self, priors: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(priors))

    def forward(self, prior: torch.Tensor) -> torch.Tensor:
        return prior.float() @ self.weight


def loss_of(rows: torch.Tensor, null: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits = torch.cat([rows, null[:, None]], dim=1)
    return F.cross_entropy(logits, torch.where(target >= 0, target, rows.shape[1]))


def to_device(b: lists.Batch, device: torch.device) -> dict[str, torch.Tensor]:
    def t(a, dtype=None):
        x = torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)
        return x if dtype is None else x.to(dtype)

    at = torch.arange(len(b.rows), device=device)
    lo, hi = t(b.lo), t(b.hi)
    bit, skel, withheld = t(b.bit), t(b.skel), t(b.withheld)
    inside = ((at >= lo[:, :, None]) & (at < hi[:, :, None])).any(dim=1)
    gone = withheld[:, None] & ((skel[None, :] & bit[:, None]) != 0)
    return {
        "scans": t(b.scans, torch.int64), "mass": t(b.mass), "domain": t(b.domain, torch.int64),
        "fp": t(b.fp.view(np.int64)), "prior": t(b.prior.astype(np.float32)), "formula": t(b.formula),
        "row_mass": t(b.row_mass), "seen": inside & t(b.valid)[None, :] & ~gone,
        "target": t(b.target, torch.int64), "truth_bits": t(b.truth_fp.view(np.int64)), "truth_formula": t(b.truth_formula),
        "truth_prior": t(b.truth_prior.astype(np.float32)), "truth_mass": t(b.truth_mass),
    }


def places(rows: torch.Tensor, own: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (rows > own[:, None]).sum(1), (rows == own[:, None]).sum(1)
