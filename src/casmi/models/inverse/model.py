"""Inverse model: a spectrum encoder, a molecule encoder in a shared embedding space, and optionally a
cross head that reads one (spectrum, molecule) pair jointly.

The retrieval score of molecule M for spectrum S is cos(f(S), g(M)) / tau. Spectra are encoded by a
peak-set transformer whose tokens see absolute m/z, neutral loss from the precursor, and intensity,
with a condition token carrying adduct / instrument / collision energy. Molecules are encoded from
count fingerprints (Morgan r<=3, atom pairs, topological torsions) by an MLP (`mol_tower` "fp"), or
by a graph transformer over the heavy atoms whose global token starts from that MLP's output
(`mol_tower` "graph"; `casmi.molgraph`).

The cross head (`cross_layers` > 0, graph tower only) scores a pair by letting the spectrum's
strongest peaks attend to the molecule's atom states. Each peak token also carries its annotation by
subformulas of the molecule's formula (`casmi.inverse.annotate`), which every isomer shares, so the
head's job is the one retrieval embeddings do worst: deciding which isomer can produce those
fragments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.data.domains import DOMAIN_INDEX, DOMAINS
from casmi.forward.model import ForwardConfig
from casmi.forward.model import MoleculeEncoder as GraphEncoder
from casmi.inverse.annotate import A_ERR, A_KIND, A_MATCHED, A_MATCHES, N_ELEMENTS
from casmi.inverse.atom_masks import unpack_atom_masks
from casmi.inverse.fingerprint import FP_DIM
from casmi.inverse.fragments import MAX_CUTS, N_FRAGMENT_CODES, N_FRAGMENT_STATS
from casmi.molgraph import MAX_ATOMS, graph_pairs
from casmi.spectra import LIB_INDEX, LIBS
from casmi.transformer import TransformerBlock


@dataclass
class InverseConfig:
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    d_embed: int = 512
    mol_hidden: int = 2048
    dropout: float = 0.1
    # What a spectrum's condition token reads besides its peaks: "domain", its measured physics (precursor m/z, adduct
    # and so polarity, collision energies) plus learned embeddings of its instrument domain and library; "physics",
    # the measured physics alone, so nothing in the conditioning can name the library or the lab a spectrum came
    # from (the domain and library fields below must be off).
    condition: str = "domain"
    # Training spectra conditioned as the "unknown" library with this probability, which trains the
    # slot that spectra of libraries without training spectra (the test's) are conditioned on.
    lib_dropout: float = 0.1
    # Training spectra conditioned as the "unknown" library *and* the "unknown" instrument domain with this
    # probability. Library dropout alone trains "unknown library" only within each domain, and every timsTOF
    # training spectrum is enveda-180's, so "timstof + unknown library" (the test's conditioning) is an
    # enveda-180 identity; dropping both trains "unknown library + unknown domain" on every library.
    domain_dropout: float = 0.0
    # The domain test spectra are conditioned as ("": their own; e.g. "unknown" after domain dropout), applied
    # by `casmi.inverse.score.load_inverse` (SpectrumEncoder.condition_domain_as).
    serve_domain: str = ""
    n_adducts: int = 64
    n_fourier: int = 64
    # Transformer recipe, as the forward model's (casmi.transformer.TransformerBlock).
    qk_norm: bool = True
    zero_init: bool = True
    relu2: bool = True
    mol_tower: str = "fp"  # "fp" (fingerprint MLP) or "graph" (graph transformer over the fingerprint MLP)
    graph_d: int = 256
    graph_layers: int = 6
    graph_heads: int = 8
    # Cross head (graph tower only): layers (0: none), peaks read (the strongest) and heads.
    cross_layers: int = 0
    cross_peaks: int = 64
    cross_heads: int = 8
    # Fragment evidence for the cross head (casmi.inverse.fragments): each query matched to the
    # candidate's fragments of at most this many bond cuts (0: none).
    fragment_cuts: int = 0
    # Packed best-penalty explanations per pair; zero retains the legacy union representation.
    fragment_alternatives: int = 0
    # > 0: the model is a source prior b(lib, domain, m) = <e(lib, domain), h(m)> of this dimension instead (e an
    # embedding per library and instrument domain, h a 2-layer MLP of `prior_hidden` over the fingerprint): no
    # spectrum, precursor or acquisition input, scored and trained as a model of the cross head's batch layout is,
    # for a fixed logit offset of another run's training (`casmi.inverse.train` priors).
    source_prior: int = 0
    prior_hidden: int = 512

    def __post_init__(self):
        assert self.mol_tower in ("fp", "graph"), f"unknown mol_tower {self.mol_tower}"
        assert self.condition in ("domain", "physics"), f"unknown condition {self.condition}"
        assert self.condition == "domain" or (self.lib_dropout == 0 and self.domain_dropout == 0
                                              and self.serve_domain == ""), \
            "physics conditioning has no library or domain: lib_dropout, domain_dropout and serve_domain stay off"
        assert self.serve_domain == "" or self.serve_domain in DOMAIN_INDEX, f"unknown domain {self.serve_domain}"
        assert self.cross_layers == 0 or self.mol_tower == "graph", "the cross head reads the graph tower's atom states"
        assert self.fragment_cuts == 0 or (self.cross_layers and self.fragment_cuts <= MAX_CUTS)
        assert self.fragment_alternatives == 0 or (
            self.fragment_cuts and self.cross_peaks + 1 <= self.fragment_alternatives <= 32767)
        assert self.source_prior == 0 or (self.lib_dropout == 0 and self.domain_dropout == 0
                                          and self.serve_domain == ""), \
            "a source prior reads every spectrum's own library and domain: no dropout or served domain"


TOWER_TOKENS = MAX_ATOMS + 1  # a molecule's global token and atoms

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
        self.physics = cfg.condition == "physics"
        # Whether scoring conditions spectra as test spectra (an unseen library, a served domain): only an encoder
        # conditioned on its library and domain has that to redirect.
        self.redirectable = not self.physics
        if not self.physics:
            self.domain = nn.Embedding(len(DOMAINS), d)
            self.lib = nn.Embedding(len(LIBS), d)
            self.lib_dropout = cfg.lib_dropout
            self.domain_dropout = cfg.domain_dropout
            # The domain every spectrum is conditioned as (-1: its own); scoring-time only, not in checkpoints.
            self.register_buffer("domain_as", torch.tensor(-1), persistent=False)
            # Libraries with training spectra (set by training); the others are conditioned as `unseen_lib`:
            # "unknown", or a proxy library chosen at scoring time (see `condition_unseen_as`).
            self.register_buffer("lib_seen", torch.ones(len(LIBS), dtype=torch.bool))
            self.register_buffer("unseen_lib", torch.tensor(LIB_INDEX["unknown"]))
        self.cond = nn.Sequential(nn.Linear(2 * cfg.n_fourier + 4, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(
            TransformerBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout, cfg.qk_norm, cfg.zero_init, cfg.relu2)
            for _ in range(cfg.n_layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.d_embed)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Unit embeddings of the spectra packed into `batch`'s token rows (casmi.inverse.data.pack_spectra):
        each spectrum's tokens attend within the spectrum only, and its condition token is read out."""
        return self.encode(batch)[0]

    def encode(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False):
        """(unit embeddings per spectrum, final states of every token, flattened over the rows)."""
        mz, inten, seg = batch["tok_mz"], batch["tok_int"], batch["tok_spec"].long()  # (R, L)
        prec = batch["precursor_mz"]  # (S,)
        own = seg.clamp(min=0)  # padding tokens (-1) borrow spectrum 0's conditions; they are never read
        loss = prec[own] - mz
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
        cond_feats = [self.fourier(prec), has, mean / 100, spread / 100, (prec[:, None] / 1000).float()]
        adduct = torch.where(batch["adduct_id"] >= 0, batch["adduct_id"], self.adduct.num_embeddings - 1)
        c = self.cond(torch.cat(cond_feats, -1)) + self.adduct(adduct)
        if not self.physics:
            domain, lib = self._source(batch)
            c = c + self.domain(domain) + self.lib(lib)
        x = torch.where(batch["tok_cond"][..., None], c[own], tok)  # float32 (as c): the residual stream
        allowed = (seg[:, :, None] == seg[:, None, :])[:, None]  # (R, 1, L, L), block-diagonal by spectrum
        for layer in self.layers:
            x = layer(x, allowed)
        x = self.ln(x).flatten(0, 1)
        if return_raw:
            raw = self.out(x[batch["spec_tok"].long()])
            return F.normalize(raw, dim=-1), x, raw
        return F.normalize(self.out(x[batch["spec_tok"].long()]), dim=-1), x

    def _source(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """The domain and library each spectrum is conditioned as (`condition` "domain"), after their dropouts."""
        lib = torch.where(self.lib_seen[batch["lib_id"]], batch["lib_id"], self.unseen_lib)
        domain = torch.where(self.domain_as >= 0, self.domain_as, batch["domain_id"].long())
        if self.training and self.lib_dropout > 0:
            lib = torch.where(torch.rand(lib.shape, device=lib.device) < self.lib_dropout, LIB_INDEX["unknown"], lib)
        if self.training and self.domain_dropout > 0:
            both = torch.rand(lib.shape, device=lib.device) < self.domain_dropout
            lib = torch.where(both, LIB_INDEX["unknown"], lib)
            domain = torch.where(both, DOMAIN_INDEX["unknown"], domain)
        return domain, lib

    def _sourced(self, what: str) -> None:
        if self.physics:
            raise ValueError(f"{what}: a physics-conditioned encoder has no library or domain conditioning")

    @torch.no_grad()
    def set_seen_libs(self, lib_ids: np.ndarray) -> None:
        """Mark the libraries of these (training) spectra as seen; spectra of any other library are
        conditioned as `unseen_lib`."""
        self._sourced("set_seen_libs")
        seen = torch.zeros_like(self.lib_seen)
        seen[torch.as_tensor(np.unique(lib_ids), dtype=torch.long)] = True
        self.lib_seen.copy_(seen)

    @torch.no_grad()
    def condition_unseen_as(self, lib: str) -> None:
        """Condition spectra of libraries without training spectra as `lib` (e.g. one from the same
        instrument and pipeline) instead of the "unknown" slot."""
        self._sourced("condition_unseen_as")
        assert self.lib_seen[LIB_INDEX[lib]] or lib == "unknown", f"{lib} had no training spectra"
        self.unseen_lib.fill_(LIB_INDEX[lib])

    @torch.no_grad()
    def condition_domain_as(self, domain: str | None) -> None:
        """Condition every spectrum as instrument domain `domain` (None or "": its own domain)."""
        self._sourced("condition_domain_as")
        self.domain_as.fill_(DOMAIN_INDEX[domain] if domain else -1)

    @torch.no_grad()
    def condition_all_as_unseen(self) -> None:
        """Condition every spectrum as `unseen_lib`, whatever its library: what a test spectrum gets. A physics
        encoder conditions every spectrum so already (none by its library), so this leaves it as it is."""
        if not self.physics:
            self.lib_seen.zero_()


def fingerprint_matrix(fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, n: int,
                       dtype: torch.dtype, bit_dropout: float = 0.0) -> torch.Tensor:
    """Dense (n, FP_DIM) log1p counts from sparse (row, feature, count) entries. Entries are unique
    per (row, feature), except zero-count padding, which writes zeros."""
    x = torch.zeros(n, FP_DIM, dtype=dtype, device=fp_idx.device)
    if bit_dropout:
        # Entries are unique per real bit. Drop its log-count amplitude, keeping sparse indices and
        # padding fixed; inverted dropout preserves the expected input to the projection.
        values = F.dropout(torch.log1p(fp_val.float()), p=bit_dropout, training=True).to(dtype)
        return x.index_put_((fp_row.long(), fp_idx.long()), values)
    return x.index_put_((fp_row.long(), fp_idx.long()), torch.log1p(fp_val.float()).to(dtype))


class MoleculeEncoder(nn.Module):
    """MLP over log1p count fingerprints, to unit embeddings (`forward`) or to `d_out` features
    (`features`). The first layer is a dense GEMM over the densified fingerprints: a sparse bag
    (fingerprints are ~3.5 % dense) gathers one table row per entry, ~8 GB per training batch, and its
    backward scatters them back with atomics; the GEMM runs on tensor cores and is deterministic."""

    def __init__(self, cfg: InverseConfig, d_out: int | None = None):
        super().__init__()
        h = cfg.mol_hidden
        self.fp_bit_dropout = 0.0  # training recipe only; no checkpoint tensor or inference config
        self.fp_weight = nn.Parameter(torch.randn(FP_DIM, h) / math.sqrt(150))  # (features, hidden), an embedding table
        self.bias = nn.Parameter(torch.zeros(h))
        self.net = nn.Sequential(
            nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.LayerNorm(h), nn.Linear(h, d_out or cfg.d_embed),
        )

    def features(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, fp_n: int) -> torch.Tensor:
        dev = fp_idx.device.type
        dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else self.fp_weight.dtype
        if self.training and self.fp_bit_dropout:
            x = fingerprint_matrix(fp_idx, fp_val, fp_row, fp_n, dtype, self.fp_bit_dropout) @ self.fp_weight + self.bias
        else:
            x = fingerprint_matrix(fp_idx, fp_val, fp_row, fp_n, dtype) @ self.fp_weight + self.bias
        return self.net(x)

    def forward(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, fp_n: int) -> torch.Tensor:
        return F.normalize(self.features(fp_idx, fp_val, fp_row, fp_n), dim=-1)


class GraphTower(nn.Module):
    """Graph transformer (the forward model's encoder) whose global tokens start from the fingerprint
    MLP. Returns unit embeddings (from the global token) and every molecule's token states padded to
    TOWER_TOKENS (global token first), with their validity."""

    def __init__(self, cfg: InverseConfig):
        super().__init__()
        self.fp = MoleculeEncoder(cfg, cfg.graph_d)
        self.graph = GraphEncoder(ForwardConfig(d_model=cfg.graph_d, n_layers=cfg.graph_layers, n_heads=cfg.graph_heads,
                                                ffn_mult=cfg.ffn_mult, dropout=cfg.dropout, qk_norm=cfg.qk_norm,
                                                zero_init=cfg.zero_init, relu2=cfg.relu2), global_input=True)
        self.out = nn.Linear(cfg.graph_d, cfg.d_embed)

    def tokens(self, batch: dict[str, torch.Tensor], fp_n: int, fingerprint: bool = True,
               hide: torch.Tensor | None = None, unknown: torch.Tensor | None = None,
               pair: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """States of every packed graph token (flat) and of each molecule's global token. Without
        `fingerprint`, every global token starts from the MLP of an empty fingerprint (the batch needs
        no fingerprint fields); `hide` and `unknown` hide atom features (`casmi.forward.model.MoleculeEncoder`);
        `pair` replaces the pair codes built from the batch's bonds (`casmi.molgraph.graph_pairs`). All three
        are for pretraining (`casmi.inverse.pretrain`)."""
        if fingerprint:
            glob = self.fp.features(batch["fp_idx"], batch["fp_val"], batch["fp_row"], fp_n)
        else:
            glob = self.fp.net(self.fp.bias[None]).expand(fp_n, -1)
        pair = graph_pairs(batch) if pair is None else pair
        return self.graph(batch["g_feat"].long(), batch["g_kind"].long(), pair.long(), batch["g_mol_tok"].long(), glob,
                          batch["g_mol"].long(), hide, unknown)

    def forward(self, batch: dict[str, torch.Tensor], fp_n: int, *, return_raw: bool = False):
        x, g = self.tokens(batch, fp_n)
        states = x[batch["g_tok"].long()]  # (molecules, TOWER_TOKENS, graph_d)
        valid = torch.arange(states.shape[1], device=states.device) < batch["g_len"][:, None]
        if return_raw:
            raw = self.out(g)
            return F.normalize(raw, dim=-1), states, valid, raw
        return F.normalize(self.out(g), dim=-1), states, valid


def annotation_features(ann: torch.Tensor) -> torch.Tensor:
    """Float features of `casmi.inverse.annotate` annotations (..., N_ANN)."""
    f, loss = ann[..., :N_ELEMENTS].float(), ann[..., N_ELEMENTS : 2 * N_ELEMENTS].float()
    kind = F.one_hot(ann[..., A_KIND].long(), 3).float()
    return torch.cat([torch.log1p(f), (f > 0).float(), torch.log1p(loss), (loss > 0).float(),
                      ann[..., A_MATCHED, None].float(), torch.log1p(ann[..., A_MATCHES, None].float()), kind,
                      ann[..., A_ERR, None].float() / 100], -1)


N_ANN_FEATURES = 4 * N_ELEMENTS + 6


class CrossAttention(nn.Module):
    """Multi-head attention from query tokens (P, Lq, d) to key tokens (P, Lk, d) of the same pair."""

    def __init__(self, d: int, heads: int, qk_norm: bool, zero_init: bool):
        super().__init__()
        self.heads, self.qk_norm = heads, qk_norm
        self.ln_q, self.ln_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        if zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        P, Lq, d = x.shape
        h = self.heads
        q = self.q(self.ln_q(x)).view(P, Lq, h, d // h).transpose(1, 2)
        k, v = self.kv(self.ln_kv(kv)).view(P, -1, 2, h, d // h).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(a.transpose(1, 2).reshape(P, Lq, d))


def fragment_atoms(mask: torch.Tensor) -> torch.Tensor:
    """Atom membership (..., MAX_ATOMS) bool of fragment atom masks (..., 2) int64
    (`casmi.inverse.fragments.unpack_atoms` on the GPU)."""
    atom = torch.arange(MAX_ATOMS, device=mask.device)
    return (torch.bitwise_right_shift(mask[..., atom // 64], atom % 64) & 1).bool()


class CrossHead(nn.Module):
    """Score of (spectrum, molecule) pairs. A spectrum's condition token and strongest peaks (states of
    the spectrum encoder, plus their annotation against the molecule's formula) form the queries; each
    layer attends from them to the molecule's tower states, then among them (self-attention and MLP).
    The condition token is read out as one logit.

    With fragment evidence, each query also embeds its match among the molecule's fragments (bond cuts
    and hydrogen shift, or none) and reads the mean tower state of the matched fragment's atoms and of
    the rest of the molecule (the neutral loss), so a peak is explained by a specific substructure."""

    def __init__(self, cfg: InverseConfig):
        super().__init__()
        d = cfg.graph_d
        self.q_in = nn.Linear(cfg.d_model, d)
        self.ann_in = nn.Linear(N_ANN_FEATURES, d)
        self.cfg_fragments = cfg.fragment_cuts
        self.cfg_alternatives = cfg.fragment_alternatives
        if cfg.fragment_cuts:
            self.frag_in = nn.Embedding(N_FRAGMENT_CODES, d)
            self.frag_stat = nn.Linear(N_FRAGMENT_STATS, d)
            self.frag_ln = nn.LayerNorm(d)
            self.frag_states = nn.Linear(2 * d, d)
            if cfg.zero_init:  # start as the head without evidence
                for w in (self.frag_in.weight, self.frag_stat.weight, self.frag_stat.bias, self.frag_states.weight,
                          self.frag_states.bias):
                    nn.init.zeros_(w)
            if cfg.fragment_alternatives:
                self.alt_error = nn.Linear(1, d)
                self.alt_attention = CrossAttention(d, cfg.cross_heads, cfg.qk_norm, cfg.zero_init)
        self.cross = nn.ModuleList(CrossAttention(d, cfg.cross_heads, cfg.qk_norm, cfg.zero_init)
                                   for _ in range(cfg.cross_layers))
        self.blocks = nn.ModuleList(TransformerBlock(d, cfg.cross_heads, cfg.ffn_mult, cfg.dropout, cfg.qk_norm,
                                                     cfg.zero_init, cfg.relu2) for _ in range(cfg.cross_layers))
        self.ln = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1)

    def queries(self, q: torch.Tensor, ann: torch.Tensor, frag: torch.Tensor | None = None,
                fstat: torch.Tensor | None = None) -> torch.Tensor:
        """Query tokens (..., Lq, graph_d) from spectrum-encoder states q (..., Lq, d_model), their
        annotations ann (..., Lq, N_ANN) against one formula and (fragment evidence) their fragment
        match codes frag (..., Lq) and statistics fstat (..., Lq, N_FRAGMENT_STATS)."""
        x = self.q_in(q) + self.ann_in(annotation_features(ann))
        assert (frag is None) == (self.cfg_fragments == 0), "fragment evidence is the model's input iff configured"
        return x if frag is None else x + self.frag_in(frag.long()) + self.frag_stat(fstat)

    def forward(self, x: torch.Tensor, x_valid: torch.Tensor, kv: torch.Tensor, kv_valid: torch.Tensor,
                atoms: torch.Tensor | None = None, alternatives: dict[str, torch.Tensor] | None = None,
                return_state: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Logits (P,) of pairs: query tokens x (P, Lq, graph_d) (`queries`) with validity x_valid
        (P, Lq), molecule tower states kv (P, Lk, graph_d) with validity kv_valid (P, Lk) and (fragment
        evidence) the atoms of each query's matched fragment, atoms (P, Lq, MAX_ATOMS) bool. Token 0 of each must be
        valid (the condition token; the global token)."""
        assert (atoms is None) == (self.cfg_fragments == 0), "fragment evidence is the model's input iff configured"
        assert (alternatives is None) == (self.cfg_alternatives == 0)
        if alternatives is not None:
            # One pooled state per explanation, not peak x explanation copies of atom values.
            atoms = unpack_atom_masks(alternatives["mask"])[..., :kv.shape[1] - 1]
            inside = F.pad(atoms, (1, 0)) & kv_valid[:, None]
            atom_valid = kv_valid.clone()
            atom_valid[:, 0] = False
            rest = atom_valid[:, None] & ~inside & inside.any(-1, keepdim=True)
            members = torch.stack([inside, rest], 1).to(kv.dtype)
            # Pool the complement directly: subtracting a BF16 fragment sum from a FP32 total
            # introduces cancellation error and gives whole-molecule fragments a nonzero complement.
            pooled = (members @ kv[:, None]) / members.sum(-1, keepdim=True).clamp(min=1)
            evidence = self.frag_states(self.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))
            evidence = evidence + self.frag_in(alternatives["code"].long())
            evidence = evidence + self.alt_error(alternatives["error"][..., None])
            owner = alternatives["query"].long()
            allowed = owner[:, None, :] == torch.arange(x.shape[1], device=x.device)[None, :, None]
            allowed = allowed & inside.any(-1)[:, None, :]
            update = self.alt_attention(x, evidence, allowed[:, None])
            x = x + update * allowed.any(-1)[..., None]
        elif atoms is not None:
            inside = F.pad(atoms, (1, 0)) & kv_valid[:, None]  # (P, Lq, Lk): tower token 1 + a is atom a
            matched = inside.any(-1, keepdim=True)
            atoms = kv_valid.clone()
            atoms[:, 0] = False
            rest = atoms[:, None] & ~inside & matched
            members = torch.stack([inside, rest], 1).to(kv.dtype)  # (P, 2, Lq, Lk)
            pooled = members @ kv[:, None] / members.sum(-1, keepdim=True).clamp(min=1)
            x = x + self.frag_states(self.frag_ln(pooled).permute(0, 2, 1, 3).flatten(2))
        self_mask = x_valid[:, None, None, :]
        cross_mask = kv_valid[:, None, None, :]
        last = len(self.blocks) - 1
        for i, (cross, block) in enumerate(zip(self.cross, self.blocks, strict=True)):
            x = x + cross(x, kv, cross_mask)
            # Only the condition token is read out: the last block computes its query, attention output and MLP
            # alone (every token still serves as a key), ~10 % of the training step's FLOPs.
            x = block(x, self_mask, queries=1 if i == last else None)
        with torch.autocast(x.device.type, enabled=False):
            state = self.ln(x[:, 0].float())
            logit = self.score(state).squeeze(-1)
            return (logit, state) if return_state else logit


class SourceEmbedding(nn.Module):
    """A source prior's spectrum side: an embedding per (library, instrument domain) of each spectrum, and nothing
    else of it."""

    redirectable = False  # every spectrum is read as its own source, in training as in scoring

    def __init__(self, cfg: InverseConfig):
        super().__init__()
        self.table = nn.Embedding(len(LIBS) * len(DOMAINS), cfg.source_prior)

    def encode(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False):
        e = self.table(batch["lib_id"].long() * len(DOMAINS) + batch["domain_id"].long())
        return (e, None, e) if return_raw else (e, None)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encode(batch)[0]


class FingerprintPrior(nn.Module):
    """A source prior's molecule side: a 2-layer MLP over the log1p count fingerprint (`fingerprint_matrix`)."""

    def __init__(self, cfg: InverseConfig):
        super().__init__()
        h = cfg.prior_hidden
        self.fp_bit_dropout = 0.0  # training recipe only, as MoleculeEncoder's
        self.fp_weight = nn.Parameter(torch.randn(FP_DIM, h) / math.sqrt(150))  # (features, hidden), as MoleculeEncoder's
        self.bias = nn.Parameter(torch.zeros(h))
        self.net = nn.Sequential(nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(h, cfg.source_prior))

    def forward(self, fp_idx: torch.Tensor, fp_val: torch.Tensor, fp_row: torch.Tensor, fp_n: int) -> torch.Tensor:
        dev = fp_idx.device.type
        dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else self.fp_weight.dtype
        dropout = self.fp_bit_dropout if self.training else 0.0
        x = fingerprint_matrix(fp_idx, fp_val, fp_row, fp_n, dtype, dropout)
        return self.net(x @ self.fp_weight + self.bias)


class InverseModel(nn.Module):
    def __init__(self, cfg: InverseConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.source_prior:
            self.spec, self.mol, self.cross = SourceEmbedding(cfg), FingerprintPrior(cfg), None
            # b is the inner product itself: the scale stays 1.
            self.log_scale = nn.Parameter(torch.zeros(()), requires_grad=False)
            return
        self.spec = SpectrumEncoder(cfg)
        self.mol = MoleculeEncoder(cfg) if cfg.mol_tower == "fp" else GraphTower(cfg)
        self.cross = CrossHead(cfg) if cfg.cross_layers else None
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=100.0)

    def molecules(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False):
        """(unit embeddings, tower states, their validity) of a batch's molecule slots; the states are
        None for the fingerprint tower."""
        n = batch["mol_valid"].shape[0]
        if isinstance(self.mol, FingerprintPrior):
            h = self.mol(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n)
            return (h, None, None, h) if return_raw else (h, None, None)
        if isinstance(self.mol, GraphTower):
            if return_raw:
                return self.mol(batch, n, return_raw=True)
            return self.mol(batch, n)
        if return_raw:
            raw = self.mol.features(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n)
            return F.normalize(raw, dim=-1), None, None, raw
        return self.mol(batch["fp_idx"], batch["fp_val"], batch["fp_row"], n), None, None

    def forward(self, batch: dict[str, torch.Tensor], *, return_raw: bool = False) -> dict[str, torch.Tensor]:
        """For a static batch (InverseShape): unit embeddings of its spectra and molecule slots and, with
        a cross head, the logits (spectra, slots per spectrum) of each spectrum against its own slots
        (spectrum i owns molecule slots i * C .. i * C + C - 1, or with shared lists the molecules
        `pair_mol` names, C per spectrum)."""
        if return_raw:
            spec, tokens, spec_raw = self.spec.encode(batch, return_raw=True)
            mol, states, valid, mol_raw = self.molecules(batch, return_raw=True)
            out = {"spec": spec, "mol": mol, "spec_raw": spec_raw, "mol_raw": mol_raw}
        else:
            spec, tokens = self.spec.encode(batch)
            mol, states, valid = self.molecules(batch)
            out = {"spec": spec, "mol": mol}
        if self.cfg.source_prior and self.cfg.cross_layers:  # the cross head's logits of a prior: b at own slots
            own = batch["pair_mol"].long() if "pair_mol" in batch else \
                torch.arange(mol.shape[0] - 1, device=mol.device).view(spec.shape[0], -1)
            with torch.autocast(spec.device.type, enabled=False):
                out["cross"] = (spec.float()[:, None] * mol.float()[own]).sum(-1)
        if self.cross is not None:
            S, Lq = batch["x_tok"].shape
            if "pair_mol" in batch:  # shared lists: each pair's molecule, the dummy for empty slots
                C = batch["pair_mol"].shape[1]
                pair_mol = batch["pair_mol"].long().flatten()
                states, valid = states[pair_mol], valid[pair_mol]
            else:
                C = (mol.shape[0] - 1) // S
            # Queries per pair: the spectrum's token states, annotated against each slot's formula.
            frag, fstat, atoms = batch.get("x_frag"), batch.get("x_fstat"), batch.get("x_fatoms")
            x = self.cross.queries(tokens[batch["x_tok"].long()][:, None], batch["x_ann"], frag, fstat).flatten(0, 1)
            x_valid = (torch.arange(Lq, device=x.device) < batch["x_len"][:, None])[:, None].expand(S, C, Lq).flatten(0, 1)
            alternatives = None
            if self.cfg.fragment_alternatives:
                alternatives = {k: batch[f"x_alt_{k}"].flatten(0, 1)
                                for k in ("query", "code", "error", "mask")}
            logits = self.cross(x, x_valid, states[: S * C], valid[: S * C],
                                None if atoms is None else atoms.flatten(0, 1), alternatives)
            out["cross"] = logits.view(S, C)
        return out


def hidden_matrices(model: InverseModel, adam_io: bool = False) -> list[nn.Parameter]:
    """Weights Muon applies to: Linear layers between hidden states, not the fingerprint table (an
    embedding over sparse features) nor narrow layers; with `adam_io`, nor `io_matrices`."""
    io = {id(p) for p in io_matrices(model)} if adam_io else set()
    return [m.weight for m in model.modules()
            if isinstance(m, nn.Linear) and min(m.weight.shape) >= 16 and id(m.weight) not in io]


def io_matrices(model: InverseModel) -> list[nn.Parameter]:
    """The Linear weights that read raw input features or write the retrieval embedding, which modded-nanogpt leaves
    to Adam (its embedding and head): the peak, condition and annotation input projections, and both towers'
    embedding outputs. Muon's orthogonalised step gives every singular direction of a matrix the same size, which
    for an input layer over heterogeneous hand-made features (Fourier phases, log intensities, element counts) means
    the same step for informative and barely-used features; Adam scales per coordinate."""
    out = []
    spec, mol, cross = model.spec, model.mol, model.cross
    if isinstance(spec, SpectrumEncoder):
        out += [spec.peak_in[0].weight, spec.cond[0].weight, spec.out.weight]
    if isinstance(mol, GraphTower):
        out.append(mol.out.weight)
    elif isinstance(mol, MoleculeEncoder):
        out.append(mol.net[-1].weight)
    if cross is not None:
        out.append(cross.ann_in.weight)
    return out
