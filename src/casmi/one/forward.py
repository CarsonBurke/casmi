"""The forward readout F = p(Q | G, acquisition): how likely a structure makes each measured spectrum of a query.

F reads the shared trunk's query-free states T(G) (`casmi.one.trunk.Trunk` at t = 0 with no condition:
`TrunkOut`, cacheable per structure) and the acquisition of each spectrum, never the spectrum's peaks, so it can
score any graph against any query and can synthesise spectra for structures nobody measured.

Fragment states (`FragmentStates`, query-free). Every bond-cleavage fragment g of at most 3 cuts (`casmi.one.fdata`)
gets a state from the trunk: the mean of its atoms' states and of the rest's, one message per cut bond (the atom
kept, the atom lost and their pair state: which bonds break, and which side keeps the charge), its cut count, its
formula's element counts, its share of the molecule's atoms and its mass, and the molecule token. Projected to `d_emit`: `v` (B, F, d_emit) is what a structure's cache holds.

Emission (`Emission`). Per instance (structure, spectrum) the acquisition a (library = source/lab, domain, adduct,
collision energies, precursor m/z, polarity; `Acquisition`) modulates each fragment's state (FiLM) and a small head
gives logits over fwd-v2's 42 ion items of the fragment (hydrogen shift, water loss, carrier). An item of formula u
is the log-sum-exp over the fragments with formula u (several bond sets can make one ion formula), and the
distribution is normalised over every valid item of the structure for that spectrum. Each item's logit also gets
a term of its own m/z (relative to the precursor and absolute) under the acquisition (`ItemMass`): how likely ions
of a mass are at an energy, which fwd-v2's items carry too. So predicting a strong ion the
spectrum lacks costs the structure: its mass is taken from the ions that are there.

Likelihood (`spectrum_ll`). Each kept peak p (weights w_p summing to 1 per spectrum, sqrt intensity) has density
  sigmoid(-t_p) * sum_{matched items i} pi(i) N(dmz_i; sigma(mz)) + sigmoid(t_p) / range
with t_p a noise logit from the measured peak and the acquisition alone (`PeakNoise`): whether a peak is noise is a
property of the measurement, so every candidate is scored under the same noise model and differs only in pi. The
spectrum's log-likelihood is sum_p w_p log density_p: every peak of every spectrum (each collision energy is its own
spectrum here), with the candidate-independent part identical across a query's candidates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.denovo.model import count_features
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.spectra import LIB_INDEX, LIBS

N_ELEMENTS = 16  # `casmi.chem.ELEMENTS`
N_LIBS = len(LIBS)
UNKNOWN_LIB = LIB_INDEX["unknown"]
N_DOMAINS = 8  # `casmi.data.domains.DOMAINS`
N_ADDUCTS = 32
MAX_CUTS = 3
NOISE_BOUND = 6.0
LOGIT_CAP = 30.0


@dataclass
class ForwardConfig:
    d: int = 512  # the trunk's atom width
    d_pair: int = 64  # the trunk's pair width
    d_frag: int = 256
    d_emit: int = 128
    d_cond: int = 256
    energy_bands: int = 16
    noise_dim: int = 128
    item_hidden: int = 32  # the per-item mass term (`ItemMass`)


def relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x).square()


def fourier(x: torch.Tensor, bands: int, lo: float, hi: float) -> torch.Tensor:
    """(..., 2 bands) sin/cos of x at log-spaced periods from lo to hi."""
    period = torch.logspace(math.log10(lo), math.log10(hi), bands, device=x.device)
    phase = 2 * math.pi * x[..., None].float() / period
    return torch.cat([phase.sin(), phase.cos()], -1)


class Acquisition(nn.Module):
    """Per spectrum, its acquisition as a vector: library (the source lab and protocol, the axis M1 found matters),
    instrument domain, adduct, polarity, every collision energy of the spectrum (a stepped spectrum's several, the
    unknown ones flagged), precursor m/z.

    A library's row is trained only by that library's spectra, so a library with none (enveda-np-examples, the
    label of every competition test spectrum: `casmi.data.test_set.PROXY_LIB`) would condition on its random
    initial row. `lib_seen` (persistent, set by the trainer from its training spectra: `ftrain.seen_libraries`)
    sends every other library to the "unknown" row, which training trains by relabelling a share of its spectra
    as unknown (`ftrain.Recipe.lib_dropout`). A checkpoint that predates the buffer loads with every library seen
    (its behaviour unchanged)."""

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
    """(B, F) int64 words of 128-bit atom masks -> (B, F, n) bool."""
    bits = torch.arange(64, device=lo.device)
    low = ((lo[..., None] >> bits) & 1).bool()
    high = ((hi[..., None] >> bits) & 1).bool()
    return torch.cat([low, high], -1)[..., :n]


class FragmentStates(nn.Module):
    """Query-free state of every fragment, from the trunk's atoms, pairs and molecule token (module docstring)."""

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
        real = (b["element"] >= 0).to(atoms.dtype)  # (B, N)
        mask = fragment_masks(b["frag_lo"], b["frag_hi"], N).to(atoms.dtype) * b["frag_valid"][..., None].to(atoms.dtype)
        rest = (real[:, None, :] - mask).clamp(min=0) * b["frag_valid"][..., None].to(atoms.dtype)
        n_in, n_out = mask.sum(-1, keepdim=True).clamp(min=1), rest.sum(-1, keepdim=True).clamp(min=1)
        x = self.inside((mask @ atoms) / n_in) + self.outside((rest @ atoms) / n_out) + self.molecule(molecule)[:, None]
        # One message per cut bond: the kept atom's and the lost atom's states and their pair state.
        cin, cout = b["cut_in"], b["cut_out"]  # (B, F, 3)
        has = (cin >= 0)
        i, j = cin.clamp(min=0), cout.clamp(min=0)
        rows = torch.arange(B, device=atoms.device)[:, None, None]
        kept, lost = self.kept(atoms), self.lost(atoms)  # (B, N, f)
        msg = kept[rows, i] + lost[rows, j] + self.pair(pairs[rows, i, j])  # (B, F, 3, f)
        msg = self.cut(relu2(msg)) * has[..., None].to(msg.dtype)
        # What the fragment is: its formula's counts, its share of the atoms, its mass.
        fu = b["frag_u"]
        counts = torch.gather(b["u_formula"], 1, fu[..., None].expand(-1, -1, N_ELEMENTS))
        mass = torch.gather(b["u_mass"], 1, fu).float()
        size = torch.stack([n_in[..., 0].float() / real.sum(-1, keepdim=True).float().clamp(min=1),
                            torch.log1p(n_in[..., 0].float()) / 4, torch.log(mass.clamp(min=1.0)) / 7], -1)
        what = self.formula(torch.cat([count_features(counts), size], -1).to(x.dtype))
        x = x + msg.sum(-2) + self.cuts(b["frag_cuts"].clamp(0, MAX_CUTS)) + what
        x = x + self.mlp(x)
        return self.out(x)  # (B, F, d_emit)


class PeakNoise(nn.Module):
    """Noise logit of each measured peak from its own features and its spectrum's acquisition (no structure)."""

    def __init__(self, c: ForwardConfig):
        super().__init__()
        d = c.noise_dim
        self.peak, self.cond = nn.Linear(N_PEAK_FEATURES, d), nn.Linear(c.d_cond, d, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, -1.2)  # fwd-v2's mean gate on its data: a noise share near .23

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.peak(feat) + self.cond(cond)[:, None]
        t = self.mlp(x).squeeze(-1).float()
        return NOISE_BOUND * torch.tanh(t / NOISE_BOUND)


class Emission(nn.Module):
    """Item logits of every (instance, fragment) under the instance's acquisition."""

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
        """v (S, F, e) each instance's structure's fragment states; cond (S, d_cond) -> (S, F, ITEMS) fp32."""
        g, beta = self.film(cond).chunk(2, -1)
        h = self.norm(v) * (1 + g[:, None]) + beta[:, None]
        z = self.items(relu2(self.hidden(h))).float() + self.item_bias(cond).float()[:, None]
        return LOGIT_CAP * torch.tanh(z / LOGIT_CAP)


class ItemMass(nn.Module):
    """An additive logit per (instance, formula, item) from the item's m/z relative to the precursor's, under the
    acquisition (which holds the precursor m/z, so absolute mass too); zero at initialisation. It is a function of
    (spectrum, r = m/z over precursor m/z) alone, so it is evaluated on a per-spectrum grid of r and interpolated
    linearly at each item: the cost is per spectrum, not per (formula, item)."""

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
        """mz (S, U, I), pmz (S,), cond (S, d_cond) -> (S, U, I) fp32."""
        h = relu2(self.mass(self.grid)[None] + self.cond(cond)[:, None])  # (S, GRID, h)
        table = self.out(h).squeeze(-1).float()  # (S, GRID)
        x = (mz / pmz.float().clamp(min=1.0)[:, None, None]).clamp(0, self.R_MAX) * ((self.GRID - 1) / self.R_MAX)
        lo = x.floor().clamp(max=self.GRID - 2)
        frac = x - lo
        lo = lo.long().reshape(x.shape[0], -1)
        a, b = table.gather(1, lo), table.gather(1, lo + 1)
        return (a + frac.reshape(a.shape) * (b - a)).reshape(mz.shape)


def safe_log(s: torch.Tensor) -> torch.Tensor:
    """log s with -inf at 0 and a finite gradient there (a plain log's infinite one times a zero gradient is NaN)."""
    return torch.where(s > 0, torch.log(s.clamp(min=torch.finfo(s.dtype).tiny)), -torch.inf)


def lse_rows(x: torch.Tensor) -> torch.Tensor:
    """log-sum-exp over the last dimension, -inf (with zero gradient) for a row of -inf only."""
    m = x.amax(-1, keepdim=True).detach()
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    return safe_log(torch.exp(x - m).sum(-1, keepdim=True)) + m


def segment_lse(x: torch.Tensor, index: torch.Tensor, size: int, valid: torch.Tensor) -> torch.Tensor:
    """log-sum-exp of x (S, F, I) over F grouped by index (S, F) into (S, size, I); empty groups -inf. `valid` (S, F)."""
    S, _, n_items = x.shape
    x = x.masked_fill(~valid[..., None], -torch.inf)
    idx = index[..., None].expand(-1, -1, n_items)
    m = torch.full((S, size, n_items), -torch.inf, device=x.device, dtype=x.dtype).scatter_reduce(1, idx, x, "amax")
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()
    s = torch.zeros((S, size, n_items), device=x.device, dtype=x.dtype).scatter_add(1, idx, torch.exp(x - m_safe.gather(1, idx)))
    return safe_log(s) + m_safe


class Forward(nn.Module):
    """F as a readout of the trunk (module docstring). `states` is the query-free part (cache it per structure);
    `spectrum_ll` scores instances; `forward` is the training loss interface: per-instance NLL (S,) (0 on padding)."""

    def __init__(self, c: ForwardConfig | None = None):
        super().__init__()
        c = c or ForwardConfig()
        self.config = c
        self.acquisition = Acquisition(c)
        self.fragments = FragmentStates(c)
        self.emission = Emission(c)
        self.noise = PeakNoise(c)
        self.item_mass = ItemMass(c)
        self.offset_ppm = nn.Parameter(torch.zeros(N_DOMAINS, 2))  # per (domain, polarity): a calibration offset
        self.log_sigma_ppm = nn.Parameter(torch.full((N_DOMAINS,), math.log(5.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(0.001)))

    def states(self, atoms: torch.Tensor, pairs: torch.Tensor, molecule: torch.Tensor, b: dict) -> torch.Tensor:
        return self.fragments(atoms, pairs, molecule, b)

    def items(self, v: torch.Tensor, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per instance its structure's ion distribution under the instance's acquisition: `log_item` (S, U * ITEMS),
        normalised over the valid items (-inf elsewhere; a row with none is all -inf), each item's m/z (S, U * ITEMS),
        and the acquisition's state (S, d). It reads no peak: what the likelihood scores a spectrum against, and what
        a synthesised spectrum is drawn from (`casmi.one.fsynth`)."""
        S = b["spec_row"].shape[0]
        U = b["u_mass"].shape[1]
        cond = self.acquisition(b["lib"], b["domain"], b["adduct"], b["mode"], b["ce"], b["pmz"])
        row = b["spec_row"]
        logits = self.emission(v[row], cond)  # (S, F, ITEMS)
        item = segment_lse(logits, b["frag_u"][row], U, b["frag_valid"][row])  # (S, U, ITEMS)
        item_mz = b["u_mass"][row].float()[..., None] + b["item_delta"].float()[:, None, :]
        item = item + self.item_mass(item_mz, b["pmz"], cond)
        item = item.masked_fill(~b["item_valid"], -torch.inf)
        flat = item.reshape(S, -1)
        lse = lse_rows(flat)
        return flat - torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse)), item_mz.reshape(S, -1), cond

    def spectrum_ll(self, v: torch.Tensor, b: dict) -> dict[str, torch.Tensor]:
        """Per instance log-likelihood (S,) of its spectrum under its structure's fragment states v (B, F, e)."""
        S, P = b["peak_w"].shape
        log_item, _, cond = self.items(v, b)
        log_item = log_item.reshape(-1)
        # Measurement: Gaussian m/z error, per domain in ppm plus an absolute floor.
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
        t = self.noise(b["peak_feat"], cond)  # (S, P)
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
        """Per-instance NLL (S,), 0 on padding instances: what `casmi.one.train` sums with its other losses."""
        out = self.spectrum_ll(self.states(atoms, pairs, molecule, b), b)
        return -out["ll"]


def f_loss(f: Forward, trunk_out, b: dict) -> torch.Tensor:
    """Per-spectrum NLL (S,) of a batch (`casmi.one.fdata.Batch` fields), 0 on padding, from the trunk's
    `TrunkOut` of the batch's own graphs at t = 0: the term a joint trainer adds to its loss."""
    return f(trunk_out.atoms, trunk_out.pairs, trunk_out.molecule, b)
