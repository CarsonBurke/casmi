from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.denovo.model import count_features
from casmi.models.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.core.spectra import LIB_INDEX, LIBS

N_ELEMENTS = 16
N_LIBS = len(LIBS)
UNKNOWN_LIB = LIB_INDEX["unknown"]
N_DOMAINS = 8
N_ADDUCTS = 32
MAX_CUTS = 3
NOISE_BOUND = 6.0
LOGIT_CAP = 30.0


@dataclass
class ForwardConfig:
    d: int = 512
    d_pair: int = 64
    d_frag: int = 256
    d_emit: int = 128
    d_cond: int = 256
    energy_bands: int = 16
    noise_dim: int = 128
    item_hidden: int = 32


def relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x).square()


def fourier(x: torch.Tensor, bands: int, lo: float, hi: float) -> torch.Tensor:
    period = torch.logspace(math.log10(lo), math.log10(hi), bands, device=x.device)
    phase = 2 * math.pi * x[..., None].float() / period
    return torch.cat([phase.sin(), phase.cos()], -1)


class Acquisition(nn.Module):
    def __init__(self, c: ForwardConfig):
        super().__init__()
        self.c = c
        d = c.d_cond
        self.lib, self.domain, self.adduct = nn.Embedding(N_LIBS, d), nn.Embedding(N_DOMAINS, d), nn.Embedding(N_ADDUCTS, d)
        self.register_buffer("lib_seen", torch.ones(N_LIBS, dtype=torch.bool))
        self.mode = nn.Embedding(2, d)
        n_energy = 1 + 2 * c.energy_bands
        self.cont = nn.Linear(n_energy + 2 + 2 * c.energy_bands + 1, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + "lib_seen", torch.ones(N_LIBS, dtype=torch.bool))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, lib, domain, adduct, mode, ce, pmz) -> torch.Tensor:
        c = self.c
        lib = torch.where(self.lib_seen[lib], lib, UNKNOWN_LIB)
        with torch.autocast("cuda", enabled=False):
            known = ce.isfinite()
            e = torch.where(known, ce, 0.0).float().clamp(min=0)
            each = torch.cat([torch.log1p(e)[..., None] / 5, fourier(e, c.energy_bands, 4.0, 400.0)], -1) * known[..., None]
            n = known.sum(-1, keepdim=True).float()
            energy = torch.cat([each.sum(-2) / n.clamp(min=1), (n > 0).float(), n / ce.shape[-1]], -1)
            p = pmz.float()
            mass = torch.cat([fourier(p, c.energy_bands, 50.0, 2000.0), torch.log(p.clamp(min=1.0))[..., None] / 7], -1)
            x = self.cont(torch.cat([energy, mass], -1))
        x = x + self.lib(lib) + self.domain(domain) + self.adduct(adduct.clamp(0, N_ADDUCTS - 1)) + self.mode(mode)
        return self.norm(x + self.mlp(x))


def fragment_masks(lo: torch.Tensor, hi: torch.Tensor, n: int) -> torch.Tensor:
    bits = torch.arange(64, device=lo.device)
    low = ((lo[..., None] >> bits) & 1).bool()
    high = ((hi[..., None] >> bits) & 1).bool()
    return torch.cat([low, high], -1)[..., :n]


class FragmentStates(nn.Module):
    def __init__(self, c: ForwardConfig):
        super().__init__()
        d, f = c.d, c.d_frag
        self.inside, self.outside, self.molecule = nn.Linear(d, f), nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
        self.kept, self.lost, self.pair = nn.Linear(d, f), nn.Linear(d, f, bias=False), nn.Linear(c.d_pair, f, bias=False)
        self.cut = nn.Sequential(nn.LayerNorm(f), nn.Linear(f, f))
        self.cuts = nn.Embedding(MAX_CUTS + 1, f)
        self.formula = nn.Linear(2 * N_ELEMENTS + 3, f)
        self.mlp = nn.Sequential(nn.LayerNorm(f), nn.Linear(f, 2 * f), nn.ReLU(), nn.Linear(2 * f, f))
        self.out = nn.Sequential(nn.LayerNorm(f), nn.Linear(f, c.d_emit))

    def forward(self, atoms: torch.Tensor, pairs: torch.Tensor, molecule: torch.Tensor, b: dict) -> torch.Tensor:
        B, N, _ = atoms.shape
        real = (b["element"] >= 0).to(atoms.dtype)
        mask = fragment_masks(b["frag_lo"], b["frag_hi"], N).to(atoms.dtype) * b["frag_valid"][..., None].to(atoms.dtype)
        rest = (real[:, None, :] - mask).clamp(min=0) * b["frag_valid"][..., None].to(atoms.dtype)
        n_in, n_out = mask.sum(-1, keepdim=True).clamp(min=1), rest.sum(-1, keepdim=True).clamp(min=1)
        x = self.inside((mask @ atoms) / n_in) + self.outside((rest @ atoms) / n_out) + self.molecule(molecule)[:, None]
        cin, cout = b["cut_in"], b["cut_out"]
        has = (cin >= 0)
        i, j = cin.clamp(min=0), cout.clamp(min=0)
        rows = torch.arange(B, device=atoms.device)[:, None, None]
        kept, lost = self.kept(atoms), self.lost(atoms)
        msg = kept[rows, i] + lost[rows, j] + self.pair(pairs[rows, i, j])
        msg = self.cut(relu2(msg)) * has[..., None].to(msg.dtype)
        fu = b["frag_u"]
        counts = torch.gather(b["u_formula"], 1, fu[..., None].expand(-1, -1, N_ELEMENTS))
        mass = torch.gather(b["u_mass"], 1, fu).float()
        size = torch.stack([n_in[..., 0].float() / real.sum(-1, keepdim=True).float().clamp(min=1),
                            torch.log1p(n_in[..., 0].float()) / 4, torch.log(mass.clamp(min=1.0)) / 7], -1)
        what = self.formula(torch.cat([count_features(counts), size], -1).to(x.dtype))
        x = x + msg.sum(-2) + self.cuts(b["frag_cuts"].clamp(0, MAX_CUTS)) + what
        x = x + self.mlp(x)
        return self.out(x)


class PeakNoise(nn.Module):
    def __init__(self, c: ForwardConfig):
        super().__init__()
        d = c.noise_dim
        self.peak, self.cond = nn.Linear(N_PEAK_FEATURES, d), nn.Linear(c.d_cond, d, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, -1.2)

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.peak(feat) + self.cond(cond)[:, None]
        t = self.mlp(x).squeeze(-1).float()
        return NOISE_BOUND * torch.tanh(t / NOISE_BOUND)


class Emission(nn.Module):
    def __init__(self, c: ForwardConfig):
        super().__init__()
        e = c.d_emit
        self.film = nn.Linear(c.d_cond, 2 * e)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm = nn.LayerNorm(e)
        self.hidden = nn.Linear(e, 2 * e)
        self.items = nn.Linear(2 * e, ITEMS)
        self.item_bias = nn.Linear(c.d_cond, ITEMS)

    def forward(self, v: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g, beta = self.film(cond).chunk(2, -1)
        h = self.norm(v) * (1 + g[:, None]) + beta[:, None]
        z = self.items(relu2(self.hidden(h))).float() + self.item_bias(cond).float()[:, None]
        return LOGIT_CAP * torch.tanh(z / LOGIT_CAP)


class ItemMass(nn.Module):
    GRID = 64
    R_MAX = 1.2

    def __init__(self, c: ForwardConfig):
        super().__init__()
        h, self.bands = c.item_hidden, 8
        self.mass = nn.Linear(2 * self.bands + 1, h)
        self.cond = nn.Linear(c.d_cond, h, bias=False)
        self.out = nn.Linear(h, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        r = torch.linspace(0, self.R_MAX, self.GRID)
        phase = r[:, None] * (math.pi * 2.0 ** torch.arange(self.bands))
        self.register_buffer("grid", torch.cat([phase.sin(), phase.cos(), r[:, None]], -1), persistent=False)

    def forward(self, mz: torch.Tensor, pmz: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = relu2(self.mass(self.grid)[None] + self.cond(cond)[:, None])
        table = self.out(h).squeeze(-1).float()
        x = (mz / pmz.float().clamp(min=1.0)[:, None, None]).clamp(0, self.R_MAX) * ((self.GRID - 1) / self.R_MAX)
        lo = x.floor().clamp(max=self.GRID - 2)
        frac = x - lo
        lo = lo.long().reshape(x.shape[0], -1)
        a, b = table.gather(1, lo), table.gather(1, lo + 1)
        return (a + frac.reshape(a.shape) * (b - a)).reshape(mz.shape)


def safe_log(s: torch.Tensor) -> torch.Tensor:
    return torch.where(s > 0, torch.log(s.clamp(min=torch.finfo(s.dtype).tiny)), -torch.inf)


def lse_rows(x: torch.Tensor) -> torch.Tensor:
    m = x.amax(-1, keepdim=True).detach()
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    return safe_log(torch.exp(x - m).sum(-1, keepdim=True)) + m


def segment_lse(x: torch.Tensor, index: torch.Tensor, size: int, valid: torch.Tensor) -> torch.Tensor:
    S, _, n_items = x.shape
    x = x.masked_fill(~valid[..., None], -torch.inf)
    idx = index[..., None].expand(-1, -1, n_items)
    m = torch.full((S, size, n_items), -torch.inf, device=x.device, dtype=x.dtype).scatter_reduce(1, idx, x, "amax")
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()
    s = torch.zeros((S, size, n_items), device=x.device, dtype=x.dtype).scatter_add(1, idx, torch.exp(x - m_safe.gather(1, idx)))
    return safe_log(s) + m_safe


class Forward(nn.Module):
    def __init__(self, c: ForwardConfig | None = None):
        super().__init__()
        c = c or ForwardConfig()
        self.config = c
        self.acquisition = Acquisition(c)
        self.fragments = FragmentStates(c)
        self.emission = Emission(c)
        self.noise = PeakNoise(c)
        self.item_mass = ItemMass(c)
        self.offset_ppm = nn.Parameter(torch.zeros(N_DOMAINS, 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((N_DOMAINS,), math.log(5.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(0.001)))

    def states(self, atoms: torch.Tensor, pairs: torch.Tensor, molecule: torch.Tensor, b: dict) -> torch.Tensor:
        return self.fragments(atoms, pairs, molecule, b)

    def items(self, v: torch.Tensor, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        S = b["spec_row"].shape[0]
        U = b["u_mass"].shape[1]
        cond = self.acquisition(b["lib"], b["domain"], b["adduct"], b["mode"], b["ce"], b["pmz"])
        row = b["spec_row"]
        logits = self.emission(v[row], cond)
        item = segment_lse(logits, b["frag_u"][row], U, b["frag_valid"][row])
        item_mz = b["u_mass"][row].float()[..., None] + b["item_delta"].float()[:, None, :]
        item = item + self.item_mass(item_mz, b["pmz"], cond)
        item = item.masked_fill(~b["item_valid"], -torch.inf)
        flat = item.reshape(S, -1)
        lse = lse_rows(flat)
        return flat - torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse)), item_mz.reshape(S, -1), cond

    def spectrum_ll(self, v: torch.Tensor, b: dict) -> dict[str, torch.Tensor]:
        S, P = b["peak_w"].shape
        log_item, _, cond = self.items(v, b)
        log_item = log_item.reshape(-1)
        e_peak, e_valid = b["e_peak"], b["e_valid"]
        e_spec = e_peak // P
        mz = b["peak_mz"].reshape(-1)[e_peak].float()
        var = (torch.exp(self.log_sigma_ppm[b["domain"][e_spec]]) * mz * 1e-6) ** 2 + torch.exp(self.log_sigma_abs) ** 2
        d = b["e_dmz"].float() - self.offset_ppm[b["domain"][e_spec], b["mode"][e_spec]] * mz * 1e-6
        log_gauss = -0.5 * d * d / var - 0.5 * torch.log(2 * math.pi * var)
        e_lp = torch.where(e_valid, log_item[b["e_item"]] + log_gauss, -torch.inf)
        peak_items = torch.full((S * P,), -torch.inf, device=v.device).scatter_reduce(0, e_peak, e_lp, "amax")
        m_safe = torch.where(torch.isfinite(peak_items), peak_items, torch.zeros_like(peak_items)).detach()
        sums = torch.zeros(S * P, device=v.device).scatter_add(0, e_peak, torch.where(e_valid, torch.exp(e_lp - m_safe[e_peak]), 0.0))
        peak_items = (safe_log(sums) + m_safe).reshape(S, P)
        t = self.noise(b["peak_feat"], cond)
        log_range = torch.log(b["pmz"].float().clamp(min=50.0))[:, None]
        noise = F.logsigmoid(t) - log_range
        peak_ll = torch.logaddexp(F.logsigmoid(-t) + peak_items, noise)
        w = b["peak_w"].float() * b["peak_valid"]
        ll = (w * torch.where(b["peak_valid"], peak_ll, 0.0)).sum(-1)
        explained = (w * torch.sigmoid(F.logsigmoid(-t) + peak_items - noise)).sum(-1)
        valid = b["spec_valid"]
        return {"ll": torch.where(valid, ll, 0.0), "explained": torch.where(valid, explained, 0.0),
                "noise_gate": torch.where(valid, (w * t).sum(-1), 0.0)}

    def forward(self, atoms: torch.Tensor, pairs: torch.Tensor, molecule: torch.Tensor, b: dict) -> torch.Tensor:
        out = self.spectrum_ll(self.states(atoms, pairs, molecule, b), b)
        return -out["ll"]


def f_loss(f: Forward, trunk_out, b: dict) -> torch.Tensor:
    return f(trunk_out.atoms, trunk_out.pairs, trunk_out.molecule, b)
