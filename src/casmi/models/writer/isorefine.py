"""`IsoRefine v1`: Same-Formula Isomer-Swap Supervised Refiner conditioned on `Atom-pLDDT` Error Maps.

Architecture (`IsoRefineWriter(SpecGenWriterV4)`):
  - 100% lossless warm-start from `SpecGen v4` (`runs/specgen/v4_analog_maxrl/best.pt`), preserving:
      * 6L lossless rotary m/z MS/MS evidence encoder (`Writer.encode`, `sources=2`: 0=real, 1=distilled),
      * frozen `SpecUni` (`data10x_v1_c1rag`) `MultiScanBagEncoder` + `SpecUniMemoryAdapter`,
      * 2L bidirectional SMILES context encoder (`Writer.encode_context`, `K=4` slots, `slot_kind=1` DB seeds),
      * 8L formula-constrained SMILES decoder (`Writer.decode`) + `GuidedDecodeWorkspace` CUDA-graph support!
  - Adds **`AtomErrorAdapter` (~0.22M params, ZERO-INITIALIZED at step 0)**:
      * Injects per-token wrong-atom probability features `[p_wrong, 1-p_wrong, p>0.5, p>0.7, is_atom, valid]`
        directly into `tok_e` inside `encode_context` (gated by zero-init `gate_tok`), preserving exact atom
        identities (`C`, `O`, `N`, ...) while flagging sites to rewire vs verified core atoms to preserve!
      * Injects per-seed summary `[mean_p_wrong, max_p_wrong, frac_bad, valid]` into `hdr` (zero-init `gate_hdr`).
      * Step-0 output is bit-for-bit identical to `SpecGenWriterV4`.

Anti-Shortcut / Anti-`discriminate-not-denoise` Training Stream:
  - `DistilledIsomerBatches`: streams `2.56M` flipped-distilled `timsTOF` COCONUT+LOTUS dual-pol `{20, 40, 60} eV`
    spectra (`source=1`) paired with Top-`K=4` same-formula COCONUT+LOTUS isomer seeds (`slot_kind=1`),
    realistic TOF mass/intensity noise, `sqrt(I / base_peak)` scaling matching `WriterPack`, and exact
    Numba `annotate_top_iso` subformula annotation!
  - `RealIsomerBatches`: streams strictly V4-clean real `WriterPack` MS/MS spectra (`source=0`) paired with
    Top-`K=4` same-formula DB isomer seeds (`slot_kind=1`) from `specuni_tanimoto_hard_v4_k24`.
  - On-GPU `apply_isorefine_perturbations` (zero CUDA syncs):
      * Calibrated `Atom-pLDDT` posterior noise on exact FindMCS masks (`sigmoid(mu*(2y-1) + N(0,1))`,
        `mu ~ U(0.8, 2.4)` -> AUROC ~0.70–0.95 matching real `Atom-pLDDT`!),
      * `p_err_drop=0.25` error-map dropout so the refiner reads the MS/MS spectrum even without error maps,
      * `p_seed_drop=0.10` full-seed dropout preserving de novo fallback,
      * `ce_drop_p=0.25` collision-energy dropout,
      * mixed-quality multi-seed slots + 50% slot shuffling so slot 0 cannot be blindly copied!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numba import njit
from torch import nn

from casmi.aligned.annotate import ALTS, annotate_top_iso
from casmi.aligned.pack import WriterPack
from casmi.aligned.wdata import fill_query
from casmi.aligned.writer import (
    ABSENT,
    N_ELEMENTS,
    WriterConfig,
    c_feat_dim,
    config_of,
    context_len,
    evidence_fields,
)
from casmi.batchbuf import layout as buf_layout
from casmi.batchbuf import views as buf_views
from casmi.denovo.tokens import Vocab
from casmi.distill.isomer_pairs import DistillPairsStore, RealPairsStore
from casmi.distill.store import PROTON_MASS, DistillStore
from casmi.writer.specgen_v4 import SpecGenWriterV4

ADDUCT_ID_POS = 6  # [M+H]+ in SpectrumStore / WriterPack
ADDUCT_ID_NEG = 19  # [M-H]- in SpectrumStore / WriterPack


@dataclass(frozen=True)
class IsoBucket:
    """Static length-bucket shape for `IsoRefine v1` supervised same-formula refinement."""

    length: int
    rows: int


ISOREFINE_BUCKETS: tuple[IsoBucket, ...] = (
    IsoBucket(56, 96),
    IsoBucket(88, 64),
    IsoBucket(162, 32),
)
ISOREFINE_BUCKET_PROBS: tuple[float, ...] = (0.35, 0.35, 0.30)


def map_atom_errors_to_tokens(
    tok_ids: np.ndarray,
    is_atom_vocab: np.ndarray,
    p_wrong_atoms: np.ndarray,
    out_len: int,
) -> tuple[np.ndarray, bool]:
    """Map heavy-atom error probabilities `(n_atoms,)` 1-to-1 onto SMILES token positions `(out_len,)`.

    Because RDKit's `Chem.MolFromSmiles(stereo_free_canonical_smi)` assigns heavy-atom indices `0..n_atoms-1`
    in exact left-to-right SMILES atom-token order, `np.flatnonzero(is_atom_vocab[tok_ids])` aligns 1-to-1!
    Returns `(tok_err float32 (out_len,), ok bool)`.
    """
    out = np.zeros(out_len, dtype=np.float32)
    ln = min(len(tok_ids), out_len)
    if ln <= 0:
        return out, False
    pos = np.flatnonzero(is_atom_vocab[tok_ids[:ln]])
    n_at = len(pos)
    if n_at <= 0 or n_at > len(p_wrong_atoms):
        return out, False
    out[pos] = np.clip(p_wrong_atoms[:n_at].astype(np.float32, copy=False), 0.0, 1.0)
    return out, True


class AtomErrorAdapter(nn.Module):
    """Zero-initialized per-token & per-seed wrong-atom error conditioning for `Writer.encode_context`.

    Injects continuous `p_wrong` (exact MCS + calibrated noise during training; `Atom-pLDDT` at test time)
    directly onto each heavy-atom token embedding `tok_e` and seed header `hdr` without changing `Vocab`
    or breaking step-0 parity with `SpecGenWriterV4`.
    """

    def __init__(self, d_ctx: int, vocab: Vocab):
        super().__init__()
        self.d_ctx = int(d_ctx)
        is_atom = torch.as_tensor(vocab.atoms().sum(axis=-1) > 0, dtype=torch.bool)
        self.register_buffer("token_is_atom", is_atom, persistent=False)

        self.tok_mlp = nn.Sequential(
            nn.Linear(6, self.d_ctx),
            nn.SiLU(),
            nn.Linear(self.d_ctx, self.d_ctx),
        )
        self.tok_norm = nn.LayerNorm(self.d_ctx)
        self.gate_tok = nn.Parameter(torch.zeros(self.d_ctx))

        self.hdr_proj = nn.Linear(4, self.d_ctx)
        self.hdr_norm = nn.LayerNorm(self.d_ctx)
        self.gate_hdr = nn.Parameter(torch.zeros(self.d_ctx))

    def forward(
        self,
        c_tok: torch.Tensor,
        c_tok_err: torch.Tensor,
        c_err_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(ctx_tok_delta (B, K, L_a, d_ctx), ctx_hdr_delta (B, K, d_ctx))`."""
        c_tok_l = c_tok.long()
        is_atom = self.token_is_atom[c_tok_l]  # (B, K, L_a)
        valid_k = c_err_valid.bool()  # (B, K)
        valid_tok = valid_k[..., None] & is_atom

        pw = c_tok_err.float().clamp(0.0, 1.0)
        tok_in = torch.stack(
            [
                pw,
                1.0 - pw,
                (pw > 0.5).float(),
                (pw > 0.7).float(),
                is_atom.float(),
                valid_k.float()[..., None].expand_as(pw),
            ],
            dim=-1,
        )
        tok_h = self.tok_norm(self.tok_mlp(tok_in))
        tok_delta = (tok_h * self.gate_tok.to(tok_h.dtype)) * valid_tok[..., None].to(tok_h.dtype)

        atom_cnt = is_atom.float().sum(dim=-1).clamp(min=1.0)
        mean_pw = (pw * is_atom.float()).sum(dim=-1) / atom_cnt
        max_pw = pw.masked_fill(~is_atom, 0.0).amax(dim=-1)
        frac_bad = ((pw > 0.5) & is_atom).float().sum(dim=-1) / atom_cnt
        hdr_in = torch.stack([mean_pw, max_pw, frac_bad, valid_k.float()], dim=-1)
        hdr_h = self.hdr_norm(self.hdr_proj(hdr_in))
        hdr_delta = (hdr_h * self.gate_hdr.to(hdr_h.dtype)) * valid_k[..., None].to(hdr_h.dtype)
        return tok_delta, hdr_delta


class IsoRefineWriter(SpecGenWriterV4):
    """`SpecGenWriterV4` extended with zero-initialized `AtomErrorAdapter` for `Atom-pLDDT`-guided isomer refinement."""

    def __init__(self, config: WriterConfig, vocab: Vocab, *, d_specuni: int = 384, d_se: int = 256):
        super().__init__(config, vocab, d_specuni=d_specuni, d_se=d_se)
        self.err_adapter = AtomErrorAdapter(d_ctx=max(1, self.d_ctx), vocab=vocab)

    def encode_v4(
        self,
        counts: torch.Tensor,
        ev_t: dict[str, torch.Tensor],
        ctx_t: dict[str, torch.Tensor] | None,
        qp: torch.Tensor | None,
        pv: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode `B` queries ONCE into `(mem_cond, mask_cond, ctx_mem, ctx_mask)` for fast CUDA-graph decode."""
        c = self.config
        peaks_start = 1 + c.spectra
        se_extra_mem = se_extra_mk = ctx_hdr_delta = None
        if ctx_t is not None and "se_q" in ctx_t:
            se_extra_mem, se_extra_mk, ctx_hdr_delta = self.se_adapter(
                ctx_t["se_q"],
                ctx_t["se_q_valid"],
                ctx_t["se_d"],
                ctx_t["se_sim"],
                ctx_t["se_dm"],
                ctx_t["se_d_valid"],
            )

        ctx_tok_delta = None
        if ctx_t is not None and "c_tok_err" in ctx_t and "c_err_valid" in ctx_t:
            ctx_tok_delta, err_hdr_delta = self.err_adapter(
                ctx_t["c_tok"], ctx_t["c_tok_err"], ctx_t["c_err_valid"]
            )
            ctx_hdr_delta = err_hdr_delta if ctx_hdr_delta is None else (ctx_hdr_delta + err_hdr_delta)

        if ctx_t is not None and c.context > 0 and "c_tok" in ctx_t:
            c_tok = ctx_t["c_tok"]
            c_f = ctx_t["c_formula"]
            c_feat = ctx_t["c_feat"]
            p_an = ctx_t["p_analog"]
            c_present = (c_tok != c.pad).any(-1)
            mc, mkc = self.encode(counts, **ev_t, p_analog=p_an, c_present=c_present)
            cm, cmk = self.encode_context(
                counts,
                mc[:, peaks_start:],
                c_tok,
                c_f,
                c_feat,
                p_an,
                p_w=ev_t["p_w"],
                ctx_hdr_delta=ctx_hdr_delta,
                ctx_tok_delta=ctx_tok_delta,
            )
        else:
            mc, mkc = self.encode(counts, **ev_t)
            cm, cmk = None, None

        if qp is not None:
            extra_mem, extra_mk = self.specuni_extra_memory(qp, pv)
            mc = torch.cat((mc, extra_mem.to(mc.dtype)), dim=1)
            mkc = torch.cat((mkc, extra_mk), dim=1)
        if se_extra_mem is not None and se_extra_mk is not None:
            mc = torch.cat((mc, se_extra_mem.to(mc.dtype)), dim=1)
            mkc = torch.cat((mkc, se_extra_mk), dim=1)
        return mc, mkc, cm, cmk

    def forward_v4(
        self,
        tokens: torch.Tensor,
        formula: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        *,
        specuni_qp: torch.Tensor | None = None,
        specuni_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced logits for `IsoRefine v1` training."""
        c = self.config
        queries = evidence["p_slot"].shape[0]
        tokens = tokens.long()
        has_ctx = c.context > 0 and "c_tok" in evidence
        ev = {k: evidence[k] for k in evidence_fields(c)}

        se_extra_mem = se_extra_mk = ctx_hdr_delta = None
        if "se_q" in evidence:
            se_extra_mem, se_extra_mk, ctx_hdr_delta = self.se_adapter(
                evidence["se_q"],
                evidence["se_q_valid"],
                evidence["se_d"],
                evidence["se_sim"],
                evidence["se_dm"],
                evidence["se_d_valid"],
            )

        ctx_tok_delta = None
        if has_ctx and "c_tok_err" in evidence and "c_err_valid" in evidence:
            ctx_tok_delta, err_hdr_delta = self.err_adapter(
                evidence["c_tok"], evidence["c_tok_err"], evidence["c_err_valid"]
            )
            ctx_hdr_delta = err_hdr_delta if ctx_hdr_delta is None else (ctx_hdr_delta + err_hdr_delta)

        ctx_mem = ctx_mask = ctx_idx = None
        if has_ctx:
            c_idx = evidence.get("c_idx")
            c_tok = evidence["c_tok"]
            p_analog = evidence["p_analog"]
            c_present = (c_tok != c.pad).any(-1)
            memory, mask = self.encode(formula[:queries], **ev, p_analog=p_analog, c_idx=c_idx, c_present=c_present)
            peaks_start = 1 + c.spectra
            if c_idx is not None:
                ctx_idx = c_idx.long()
                fq = formula[ctx_idx]
                mp = memory[ctx_idx, peaks_start:]
                pw = evidence["p_w"][ctx_idx]
            else:
                fq = formula[:queries]
                mp = memory[:, peaks_start:]
                pw = evidence["p_w"][:queries]
                if queries < tokens.shape[0]:
                    ctx_idx = torch.arange(queries, device=tokens.device, dtype=torch.long)
            ctx_mem, ctx_mask = self.encode_context(
                fq,
                mp,
                c_tok,
                evidence["c_formula"],
                evidence["c_feat"],
                p_analog,
                p_w=pw,
                ctx_hdr_delta=ctx_hdr_delta,
                ctx_tok_delta=ctx_tok_delta,
            )
        else:
            memory, mask = self.encode(formula[:queries], **ev)

        if specuni_qp is not None:
            extra_mem, extra_mk = self.specuni_extra_memory(specuni_qp, specuni_mask)
            memory = torch.cat((memory, extra_mem.to(memory.dtype)), dim=1)
            mask = torch.cat((mask, extra_mk.to(device=mask.device, dtype=torch.bool)), dim=1)

        if se_extra_mem is not None and se_extra_mk is not None:
            b_se = se_extra_mem.shape[0]
            if b_se < queries:
                pad_b = queries - b_se
                se_extra_mem = torch.nn.functional.pad(se_extra_mem, (0, 0, 0, 0, 0, pad_b))
                se_extra_mk = torch.nn.functional.pad(se_extra_mk, (0, 0, 0, pad_b), value=False)
            memory = torch.cat((memory, se_extra_mem.to(memory.dtype)), dim=1)
            mask = torch.cat((mask, se_extra_mk.to(device=mask.device, dtype=torch.bool)), dim=1)

        if queries < tokens.shape[0]:
            alone, _ = self.encode_formula(formula[queries:])
            pad = memory.shape[1] - 1
            memory = torch.cat([memory, torch.nn.functional.pad(alone, (0, 0, 0, pad))], 0)
            mask = torch.cat([mask, torch.nn.functional.pad(mask.new_ones(alone.shape[0], 1), (0, pad))], 0)
        remaining = self.heavy(formula)[:, None] - self.token_atoms[tokens].cumsum(1)
        return self.decode(tokens, remaining, memory, mask, ctx_mem, ctx_mask, ctx_idx)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        *,
        device: torch.device | str = "cpu",
        d_specuni: int = 384,
        d_se: int = 256,
    ) -> tuple[IsoRefineWriter, dict]:
        """Load an `IsoRefineWriter`, `SpecGenWriterV4`, or `SpecGenWriter` checkpoint cleanly."""
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = config_of(state["config"])
        vocab = Vocab(tuple(state["vocab"]))
        model = cls(
            cfg,
            vocab,
            d_specuni=int(state.get("d_specuni", d_specuni)),
            d_se=int(state.get("d_se", d_se)),
        )
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        bad_missing = [
            k
            for k in missing
            if not (
                k.startswith("specuni_adapter.")
                or k.startswith("se_adapter.")
                or k.startswith("err_adapter.")
            )
        ]
        if bad_missing or unexpected:
            raise ValueError(f"Checkpoint mismatch loading {ckpt_path}: {bad_missing=} {unexpected=}")
        return model.to(device), state


def apply_isorefine_perturbations(
    evidence: dict[str, torch.Tensor],
    pad_id: int,
    *,
    err_drop_prob: float = 0.25,
    query_err_drop_prob: float = 0.0,
    seed_drop_prob: float = 0.10,
    ce_drop_prob: float = 0.25,
    calibrate_mcs_noise: bool = True,
    mu_range: tuple[float, float] = (0.25, 0.90),
    bias_jitter: float = 0.35,
    token_is_atom: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Zero-sync on-GPU anti-shortcut perturbations for `IsoRefine` training.

    1. Calibrated `Atom-pLDDT` noise on `c_tok_err`: converts crisp MCS `{0, 1}` targets into realistic
       continuous posteriors `sigmoid(mu * (2y - 1) + b_shift + N(0, 1))` with per-seed
       `mu ~ U(0.25, 0.90)` -> exact `AUROC = Phi(sqrt(2)*mu) = 0.64..0.90` (mean ~0.77 matching real
       `Atom-pLDDT` `0.67-0.80`) and logit shift `b_shift ~ N(0, bias_jitter)`.
    2. `query_err_drop_prob` drops ALL `K` error maps simultaneously on a fraction of queries (matching
       `no_errmap` inference!), while `err_drop_prob` drops individual seed error maps.
    3. `token_is_atom`: masks `c_tok_err` and `c_feat[..., 0:2]` strictly to heavy-atom tokens so train
       and test `c_feat` (`1 - mean(p_wrong_atoms)`) match 100% bit-consistently.
    4. `seed_drop_prob`: drops ALL seeds on `10%` of rows to preserve de novo fallback.
    5. `ce_drop_prob`: masks collision-energy metadata on `25%` of scans.
    """
    out = dict(evidence)
    c_tok = out["c_tok"]
    B, K, L_a = c_tok.shape
    dev = c_tok.device

    if "c_tok_err" in out and "c_err_valid" in out:
        err = out["c_tok_err"].float()
        ev = out["c_err_valid"].bool()
        is_atom = (
            token_is_atom.to(device=dev)[c_tok.long()]
            if token_is_atom is not None
            else (c_tok != pad_id)
        )
        if calibrate_mcs_noise:
            # Per-seed signal strength mu ~ U(mu_lo, mu_hi), standard normal noise + calibration shift
            mu_lo, mu_hi = mu_range
            mu = mu_lo + (mu_hi - mu_lo) * torch.rand((B, K, 1), device=dev, generator=generator)
            b_shift = (
                float(bias_jitter) * torch.randn((B, K, 1), device=dev, generator=generator)
                if bias_jitter > 0.0
                else 0.0
            )
            eps = torch.randn((B, K, L_a), device=dev, generator=generator)
            noisy_pw = torch.sigmoid(mu * (2.0 * err - 1.0) + b_shift + eps)
            err = torch.where(ev[..., None] & is_atom, noisy_pw, torch.zeros_like(err))
        if query_err_drop_prob > 0.0:
            drop_q = torch.rand((B, 1), device=dev, generator=generator) < float(query_err_drop_prob)
            ev = ev & (~drop_q)
        if err_drop_prob > 0.0:
            drop_e = torch.rand((B, K), device=dev, generator=generator) < float(err_drop_prob)
            ev = ev & (~drop_e)
        err = torch.where(ev[..., None] & is_atom, err, torch.zeros_like(err))
        out["c_tok_err"] = err.to(out["c_tok_err"].dtype)
        out["c_err_valid"] = ev.to(out["c_err_valid"].dtype)

        # Populate c_feat[..., 0:2] strictly from NOISY heavy-atom error map (or neutral 0.5 when absent):
        # ZERO oracle Tanimoto / oracle frac_wrong leakage into ctx_gate!
        if "c_feat" in out:
            c_feat = out["c_feat"].clone()
            atom_mask = is_atom if token_is_atom is not None else ((c_tok != pad_id) & (err > 0.0))
            cnt = atom_mask.float().sum(dim=-1).clamp(min=1.0)
            mean_pw = (err * atom_mask.float()).sum(dim=-1) / cnt
            compat = torch.where(ev, (1.0 - mean_pw).clamp(0.05, 0.99), torch.full_like(mean_pw, 0.5))
            c_feat[..., 0] = compat
            c_feat[..., 1] = compat
            out["c_feat"] = c_feat

    if seed_drop_prob > 0.0:
        drop_s = torch.rand((B,), device=dev, generator=generator) < float(seed_drop_prob)
        out["c_tok"] = torch.where(drop_s[:, None, None], pad_id, out["c_tok"])
        if "c_err_valid" in out:
            out["c_err_valid"] = torch.where(drop_s[:, None], torch.zeros_like(out["c_err_valid"]), out["c_err_valid"])
        if "c_tok_err" in out:
            out["c_tok_err"] = torch.where(drop_s[:, None, None], 0.0, out["c_tok_err"])

    if ce_drop_prob > 0.0 and "s_ce" in out:
        s_ce = out["s_ce"]
        drop_ce = torch.rand(s_ce.shape[:2], device=dev, generator=generator) < float(ce_drop_prob)
        out["s_ce"] = torch.where(drop_ce[..., None], float("nan"), s_ce)

    return out


@dataclass(frozen=True)
class IsoRefineShape:
    """Single flat uint8 buffer layout for `IsoRefine v1` training batches."""

    bucket: IsoBucket
    config: WriterConfig

    def fields(self) -> dict[str, tuple[Any, tuple[int, ...]]]:
        b, s, t, a = self.bucket.rows, self.config.spectra, self.config.peaks, self.config.alts
        K = self.config.context
        la = context_len(self.bucket.length)
        out: dict[str, tuple[Any, tuple[int, ...]]] = {
            "tokens": (np.uint8, (b, self.bucket.length)),
            "formula": (np.int16, (b, N_ELEMENTS)),
            "source": (np.uint8, (b,)),
            "s_adduct": (np.int16, (b, s)),
            "s_ce": (np.float32, (b, s, self.config.energies)),
            "s_pmz": (np.float32, (b, s)),
            "p_slot": (np.uint8, (b, t)),
            "p_mz": (np.float32, (b, t)),
            "p_w": (np.float32, (b, t)),
            "p_n": (np.uint8, (b, t)),
            "p_alt": (np.uint8, (b, t, a, N_ELEMENTS)),
            "p_err": (np.int16, (b, t, a)),
            "p_kind": (np.uint8, (b, t, a)),
            "c_idx": (np.int64, (b,)),
            "p_analog": (np.float32, (b, t, K, 4)),
            "c_tok": (np.uint8, (b, K, la)),
            "c_formula": (np.int16, (b, K, N_ELEMENTS)),
            "c_feat": (np.float32, (b, K, c_feat_dim(self.config))),
            "c_tok_err": (np.float32, (b, K, la)),
            "c_err_valid": (np.uint8, (b, K)),
        }
        if self.config.lossless:
            out["p_sw"] = (np.float32, (b, t, s))
        return out

    def layout(self):
        return buf_layout(self.fields())

    def views(self, buf):
        return buf_views(buf, self.layout()[0])

    def empty(self, pad: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tokens"][:] = pad
        v["s_adduct"][:] = -1
        v["s_ce"][:] = np.nan
        v["p_slot"][:] = ABSENT
        v["c_tok"][:] = pad
        v["c_idx"][:] = np.arange(self.bucket.rows, dtype=np.int64)
        return buf, v


@njit(cache=True, nogil=True)
def _fill_distill_row_lossless(
    row_i: int,
    formula: np.ndarray,
    channels: np.ndarray,
    mz_ch: np.ndarray,
    pr_ch: np.ndarray,
    mono: float,
    ppm_jitter: np.ndarray,
    int_jitter: np.ndarray,
    drop_u: np.ndarray,
    deltas_pos: np.ndarray,
    deltas_neg: np.ndarray,
    s_adduct: np.ndarray,
    s_ce: np.ndarray,
    s_pmz: np.ndarray,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    p_n: np.ndarray,
    p_alt: np.ndarray,
    p_err: np.ndarray,
    p_kind: np.ndarray,
    p_sw: np.ndarray,
) -> None:
    """Fill one distilled molecule's multi-scan lossless evidence row with TOF noise + exact `annotate_top_iso`."""
    n_scans = len(channels)
    t_cap = p_slot.shape[1]
    quota = t_cap // max(1, n_scans)
    ce_grid = np.array([20.0, 40.0, 60.0, 20.0, 40.0, 60.0], dtype=np.float32)

    t = 0
    f64 = formula.astype(np.int64)
    for slot in range(n_scans):
        ch = int(channels[slot])
        is_pos = ch < 3
        add_id = ADDUCT_ID_POS if is_pos else ADDUCT_ID_NEG
        pmz = mono + PROTON_MASS if is_pos else mono - PROTON_MASS
        s_adduct[row_i, slot] = add_id
        s_ce[row_i, slot, 0] = ce_grid[ch]
        s_pmz[row_i, slot] = pmz

        # Filter valid peaks, apply realistic timsTOF dynamic-range threshold + mass/intensity noise
        K_pk = mz_ch.shape[1]
        base_p = 0.0
        for j in range(K_pk):
            if float(mz_ch[slot, j]) > 1.0 and float(pr_ch[slot, j]) > base_p:
                base_p = float(pr_ch[slot, j])
        # Match real library_open_v2 timsTOF sparsity (~12-40 peaks >= 0.5-2.5% of base peak)
        rel_floor = base_p * (0.004 + 0.022 * float(drop_u[slot, 0]))
        tmp_mz = np.empty(K_pk, dtype=np.float64)
        tmp_pr = np.empty(K_pk, dtype=np.float32)
        cnt = 0
        for j in range(K_pk):
            m = float(mz_ch[slot, j])
            p = float(pr_ch[slot, j])
            if m <= 0.0 or p <= 1e-6:
                continue
            if p < rel_floor:
                continue
            if p < base_p * 0.05 and drop_u[slot, j] < 0.25:
                continue
            m_noisy = m * (1.0 + float(ppm_jitter[slot, j]) * 1e-6)
            p_noisy = p * float(int_jitter[slot, j])
            if m_noisy > 1.0 and p_noisy > 0.0:
                tmp_mz[cnt] = m_noisy
                tmp_pr[cnt] = p_noisy
                cnt += 1
        if cnt == 0:
            # Fallback: keep the single base peak un-dropped
            for j in range(K_pk):
                m = float(mz_ch[slot, j])
                p = float(pr_ch[slot, j])
                if m > 1.0 and p > 0.0:
                    tmp_mz[0] = m
                    tmp_pr[0] = p
                    cnt = 1
                    break
        if cnt == 0:
            continue

        # Keep up to `quota` heaviest peaks, sorted by ascending m/z, weighted as sqrt(I / base_peak)
        if cnt > quota:
            ord_w = np.argsort(-tmp_pr[:cnt])[:quota]
            sel_mz = np.empty(quota, dtype=np.float64)
            sel_pr = np.empty(quota, dtype=np.float32)
            for j in range(quota):
                sel_mz[j] = tmp_mz[ord_w[j]]
                sel_pr[j] = tmp_pr[ord_w[j]]
            cnt = quota
        else:
            sel_mz = tmp_mz[:cnt]
            sel_pr = tmp_pr[:cnt]

        ord_m = np.argsort(sel_mz)
        use_mz = np.empty(cnt, dtype=np.float64)
        use_w = np.empty(cnt, dtype=np.float32)
        top_p = float(sel_pr.max())
        inv_top = 1.0 / top_p if top_p > 0.0 else 0.0
        for j in range(cnt):
            idx = ord_m[j]
            use_mz[j] = sel_mz[idx]
            use_w[j] = np.sqrt(max(float(sel_pr[idx]) * inv_top, 0.0))

        # Exact subformula annotation matching WriterPack!
        alt = np.zeros((cnt, ALTS, N_ELEMENTS), dtype=np.uint8)
        err = np.zeros((cnt, ALTS), dtype=np.int16)
        kind = np.zeros((cnt, ALTS), dtype=np.uint8)
        n_fit = np.zeros(cnt, dtype=np.uint8)
        deltas = deltas_pos if is_pos else deltas_neg
        annotate_top_iso(f64, use_mz, deltas, alt, err, kind, n_fit)

        for j in range(cnt):
            if t >= t_cap:
                break
            p_slot[row_i, t] = slot
            p_mz[row_i, t] = use_mz[j]
            p_w[row_i, t] = use_w[j]
            p_n[row_i, t] = n_fit[j]
            p_alt[row_i, t] = alt[j]
            p_err[row_i, t] = err[j]
            p_kind[row_i, t] = kind[j]
            p_sw[row_i, t, slot] = use_w[j]
            t += 1


class DistilledIsomerBatches:
    """Streaming DataLoader-compatible batch source for Phase 2a (`2.56M` distilled COCONUT+LOTUS isomer pairs)."""

    def __init__(
        self,
        distill_dir: Path,
        pairs_dir: Path,
        config: WriterConfig,
        vocab: Vocab,
        adduct_deltas: np.ndarray,
        *,
        buckets: tuple[IsoBucket, ...] = ISOREFINE_BUCKETS,
        bucket_probs: tuple[float, ...] = ISOREFINE_BUCKET_PROBS,
        seed: int = 20261203,
        steps: int = 3000,
    ):
        self.distill_dir = Path(distill_dir)
        self.pairs_dir = Path(pairs_dir)
        self.config = config
        self.vocab = vocab
        self.pad_id = vocab.pad
        self.is_atom_vocab = (vocab.atoms().sum(axis=-1) > 0).astype(np.bool_)
        self.deltas_pos = np.asarray(adduct_deltas[ADDUCT_ID_POS], dtype=np.float64)
        self.deltas_neg = np.asarray(adduct_deltas[ADDUCT_ID_NEG], dtype=np.float64)
        self.buckets = buckets
        self.bucket_probs = np.asarray(bucket_probs, dtype=np.float64)
        self.bucket_probs = self.bucket_probs / self.bucket_probs.sum()
        self.seed = int(seed)
        self.steps = int(steps)
        self._distill: DistillStore | None = None
        self._pairs: DistillPairsStore | None = None
        self._shapes: tuple[IsoRefineShape, ...] = ()
        self._bucket_pools: list[np.ndarray] = []
        self._bucket_mcs_pools: list[np.ndarray] = []

    def _prepare(self) -> None:
        if self._distill is not None:
            return
        self._distill = DistillStore(self.distill_dir, load_meta=False)
        self._pairs = DistillPairsStore(self.pairs_dir)
        self._shapes = tuple(IsoRefineShape(b, self.config) for b in self.buckets)

        mol_ok = np.asarray(self._pairs.mol_ok, dtype=np.bool_)
        tlen = np.asarray(self._pairs.tok_len, dtype=np.int32)
        has_nb = np.asarray(self._pairs.nb_mol[:, 0], dtype=np.int32) >= 0
        has_mcs = (np.asarray(self._pairs.mcs_off[1:]) - np.asarray(self._pairs.mcs_off[:-1])) > 0
        elig = mol_ok & has_nb

        prev_hi = 0
        self._bucket_pools = []
        self._bucket_mcs_pools = []
        for b in self.buckets:
            in_b = elig & (tlen > prev_hi) & (tlen <= b.length)
            self._bucket_pools.append(np.flatnonzero(in_b).astype(np.int32))
            self._bucket_mcs_pools.append(np.flatnonzero(in_b & has_mcs).astype(np.int32))
            prev_hi = b.length

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, step_idx: int) -> tuple[int, torch.Tensor]:
        self._prepare()
        assert self._distill is not None and self._pairs is not None
        rng = np.random.default_rng([self.seed, 801, int(step_idx)])
        b_idx = int(rng.choice(len(self.buckets), p=self.bucket_probs))
        bucket = self.buckets[b_idx]
        shape = self._shapes[b_idx]
        buf, v = shape.empty(self.pad_id)

        pool_all = self._bucket_pools[b_idx]
        pool_mcs = self._bucket_mcs_pools[b_idx]
        K = self.config.context
        la = v["c_tok"].shape[2]
        pairs = self._pairs
        distill = self._distill

        # 35% draw from exact-MCS pool (for AtomErrorAdapter), 65% uniform across all 365k COCONUT+LOTUS NPs!
        n_rows = bucket.rows
        mols = np.empty(n_rows, dtype=np.int32)
        if len(pool_mcs) > 0:
            use_mcs = rng.random(n_rows) < 0.35
            n_m = int(use_mcs.sum())
            mols[use_mcs] = pool_mcs[rng.integers(0, len(pool_mcs), size=n_m)]
            mols[~use_mcs] = pool_all[rng.integers(0, len(pool_all), size=n_rows - n_m)]
        else:
            mols[:] = pool_all[rng.integers(0, len(pool_all), size=n_rows)]

        v["source"][:] = 1  # Flag as simulated/distilled spectra!

        for i in range(n_rows):
            m = int(mols[i])
            # Target tokens + exact formula
            a0, a1 = int(pairs.tok_off[m]), int(pairs.tok_off[m + 1])
            ln = min(a1 - a0, bucket.length)
            v["tokens"][i, :ln] = pairs.tok_flat[a0 : a0 + ln]
            f_vec = np.asarray(pairs.formula_vec[m], dtype=np.int16)
            v["formula"][i] = f_vec

            # Sample acquisition subset from 6 dual-pol x {20, 40, 60} eV channels
            u_acq = rng.random()
            if u_acq < 0.45:
                chs = np.array([0, 1, 2], dtype=np.int64)  # [M+H]+ 20/40/60 eV
            elif u_acq < 0.65:
                chs = np.array([3, 4, 5], dtype=np.int64)  # [M-H]- 20/40/60 eV
            elif u_acq < 0.90:
                chs = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)  # dual-pol 6-CE
            else:
                chs = np.array([int(rng.integers(0, 6))], dtype=np.int64)  # single scan

            mz_ch = np.asarray(distill.top_mz[m, chs], dtype=np.float32)
            pr_ch = np.asarray(distill.top_prob[m, chs], dtype=np.float32)
            ppm_jit = rng.normal(0.0, 2.5, size=mz_ch.shape).astype(np.float32)
            int_jit = np.exp(rng.normal(0.0, 0.35, size=mz_ch.shape)).astype(np.float32)
            drop_u = rng.random(size=mz_ch.shape).astype(np.float32)

            _fill_distill_row_lossless(
                i,
                f_vec,
                chs,
                mz_ch,
                pr_ch,
                float(pairs.mono[m]),
                ppm_jit,
                int_jit,
                drop_u,
                self.deltas_pos,
                self.deltas_neg,
                v["s_adduct"],
                v["s_ce"],
                v["s_pmz"],
                v["p_slot"],
                v["p_mz"],
                v["p_w"],
                v["p_n"],
                v["p_alt"],
                v["p_err"],
                v["p_kind"],
                v["p_sw"],
            )

            # Populate K same-formula isomer seed slots (slot_kind = 1.0)
            seeds: list[tuple[int, float, np.ndarray | None, float]] = []
            seen_s: set[int] = {m}
            # First add any precomputed exact FindMCS seeds for `m`
            mo0, mo1 = int(pairs.mcs_off[m]), int(pairs.mcs_off[m + 1])
            for mi in range(mo0, mo1):
                sm = int(pairs.mcs_seed[mi])
                if sm in seen_s or int(pairs.tok_len[sm]) > la:
                    continue
                seen_s.add(sm)
                na_s = int(pairs.mcs_na[mi])
                pw = np.asarray(pairs.mcs_pw[mi, :na_s], dtype=np.float32)
                fw = float(pairs.mcs_fw[mi])
                seeds.append((sm, float(pairs.mcs_tan[mi]), pw, 1.0 - fw))
            # Fill remaining up to K from Top-8 same-formula neighbors
            nb_row = pairs.nb_mol[m]
            nt_row = pairs.nb_tan[m]
            for j in range(len(nb_row)):
                if len(seeds) >= K:
                    break
                sm = int(nb_row[j])
                if sm < 0 or sm in seen_s or int(pairs.tok_len[sm]) > la:
                    continue
                seen_s.add(sm)
                t_val = float(nt_row[j])
                seeds.append((sm, t_val, None, max(0.25, t_val)))

            # Randomly skip top-1 20% of the time so the refiner also practices medium-Tanimoto seeds
            if len(seeds) > 1 and rng.random() < 0.20:
                seeds = seeds[1:]
            # Randomly keep 1..len(seeds) (weighted toward full K) and shuffle 50% of time
            if len(seeds) > 1:
                k_draw = len(seeds) if rng.random() < 0.70 else int(rng.integers(1, len(seeds) + 1))
                seeds = seeds[:k_draw]
                if rng.random() < 0.50:
                    perm = rng.permutation(len(seeds))
                    seeds = [seeds[int(p)] for p in perm]

            for r, (sm, _tan_v, pw_atoms, _compat_v) in enumerate(seeds[:K]):
                sa0, sa1 = int(pairs.tok_off[sm]), int(pairs.tok_off[sm + 1])
                sln = min(sa1 - sa0, la)
                s_tok = np.asarray(pairs.tok_flat[sa0 : sa0 + sln], dtype=np.uint8)
                v["c_tok"][i, r, :sln] = s_tok
                v["c_formula"][i, r] = f_vec  # EXACT same formula! delta_F = 0, delta_M = 0!
                v["c_feat"][i, r, 0] = 0.5  # Updated on-GPU from noisy error map (zero oracle leakage!)
                v["c_feat"][i, r, 1] = 0.5
                v["c_feat"][i, r, 5] = 1.0  # slot_kind = 1 (same-formula DB isomer seed)
                if pw_atoms is not None:
                    tok_err, ok_map = map_atom_errors_to_tokens(s_tok, self.is_atom_vocab, pw_atoms, la)
                    if ok_map:
                        v["c_tok_err"][i, r] = tok_err
                        v["c_err_valid"][i, r] = 1

        return b_idx, torch.from_numpy(buf)


class RealIsomerBatches:
    """Streaming DataLoader-compatible batch source for Phase 2b & Real-Only Ablation (real V4-clean MS/MS)."""

    def __init__(
        self,
        wpack_dir: Path,
        real_pairs_dir: Path,
        v4_clean_filter_npz: Path,
        config: WriterConfig,
        *,
        buckets: tuple[IsoBucket, ...] = ISOREFINE_BUCKETS,
        bucket_probs: tuple[float, ...] = ISOREFINE_BUCKET_PROBS,
        seed: int = 20261204,
        steps: int = 1500,
    ):
        self.wpack_dir = Path(wpack_dir)
        self.real_pairs_dir = Path(real_pairs_dir)
        self.v4_clean_filter_npz = Path(v4_clean_filter_npz)
        self.config = config
        self.buckets = buckets
        self.bucket_probs = np.asarray(bucket_probs, dtype=np.float64)
        self.bucket_probs = self.bucket_probs / self.bucket_probs.sum()
        self.seed = int(seed)
        self.steps = int(steps)

        self._pack: WriterPack | None = None
        self._pairs: RealPairsStore | None = None
        self._shapes: tuple[IsoRefineShape, ...] = ()
        self._is_atom_vocab: np.ndarray | None = None
        self._scan_off: np.ndarray | None = None
        self._scan_rows: np.ndarray | None = None
        self._bucket_pools: list[np.ndarray] = []
        self._bucket_weights: list[np.ndarray] = []

    def _prepare(self) -> None:
        if self._pack is not None:
            return
        pack = WriterPack(self.wpack_dir)
        pairs = RealPairsStore(self.real_pairs_dir)
        self._pack = pack
        self._pairs = pairs
        self._shapes = tuple(IsoRefineShape(b, self.config) for b in self.buckets)
        self._is_atom_vocab = (pack.vocab.atoms().sum(axis=-1) > 0).astype(np.bool_)

        filt = np.load(self.v4_clean_filter_npz)
        clean_mols_idx = np.asarray(filt["mols"], dtype=np.int64)
        clean_off = np.asarray(filt["off"], dtype=np.int64)
        clean_rows = np.asarray(filt["rows"], dtype=np.int64)

        # Build fast lookup wpack_mol -> position in clean_mols_idx (whose clean scans are clean_rows[off[p]:off[p+1]])
        n_m = len(pack.m_formula)
        wmol_to_cpos = np.full(n_m, -1, dtype=np.int32)
        wmol_to_cpos[clean_mols_idx] = np.arange(len(clean_mols_idx), dtype=np.int32)
        self._wmol_to_cpos = wmol_to_cpos
        self._scan_off = clean_off
        self._scan_rows = clean_rows

        # Canonical token length per wpack mol
        sp0 = np.asarray(pack.m_sp[:-1], dtype=np.int64)
        can_len = (np.asarray(pack.sp_off[sp0 + 1]) - np.asarray(pack.sp_off[sp0])).astype(np.int32)
        e180 = pack.molecules["e180"].to_numpy().astype(np.bool_)

        # Eligible owners: V4-clean, >=1 clean scan, has same-formula isomer in real_pairs
        owners = np.asarray(pairs.owner_wpack_mol, dtype=np.int32)
        seed_off = np.asarray(pairs.seed_off, dtype=np.int64)
        seed_mcs = np.asarray(pairs.seed_mcs_idx, dtype=np.int32)

        prev_hi = 0
        self._bucket_pools = []
        self._bucket_weights = []
        for b in self.buckets:
            pool_o: list[int] = []
            w_o: list[float] = []
            for oi, wm in enumerate(owners.tolist()):
                cpos = int(wmol_to_cpos[wm])
                if cpos < 0 or (clean_off[cpos + 1] - clean_off[cpos]) <= 0:
                    continue
                ln = int(can_len[wm])
                if not (prev_hi < ln <= b.length):
                    continue
                s0, s1 = int(seed_off[oi]), int(seed_off[oi + 1])
                if s1 <= s0:
                    continue
                has_mcs = bool((seed_mcs[s0:s1] >= 0).any())
                # Upweight Enveda-180 (timsTOF NPs!) and exact-MCS owners cleanly
                wt = (2.5 if e180[wm] else 1.0) * (2.0 if has_mcs else 1.0)
                pool_o.append(oi)
                w_o.append(wt)
            p_arr = np.asarray(pool_o, dtype=np.int32)
            w_arr = np.asarray(w_o, dtype=np.float64)
            w_arr = w_arr / max(w_arr.sum(), 1e-12)
            self._bucket_pools.append(p_arr)
            self._bucket_weights.append(w_arr)
            prev_hi = b.length

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, step_idx: int) -> tuple[int, torch.Tensor]:
        self._prepare()
        assert self._pack is not None and self._pairs is not None
        assert self._is_atom_vocab is not None and self._scan_off is not None and self._scan_rows is not None
        pack = self._pack
        pairs = self._pairs
        rng = np.random.default_rng([self.seed, 901, int(step_idx)])

        b_idx = int(rng.choice(len(self.buckets), p=self.bucket_probs))
        bucket = self.buckets[b_idx]
        shape = self._shapes[b_idx]
        buf, v = shape.empty(pack.vocab.pad)

        pool_o = self._bucket_pools[b_idx]
        w_o = self._bucket_weights[b_idx]
        chosen_oi = rng.choice(pool_o, size=bucket.rows, replace=True, p=w_o)

        K = self.config.context
        la = v["c_tok"].shape[2]
        n_spec_cap = self.config.spectra
        v["source"][:] = 0  # Flag as real measured MS/MS spectra!

        for i in range(bucket.rows):
            oi = int(chosen_oi[i])
            wm = int(pairs.owner_wpack_mol[oi])
            f_vec = np.asarray(pack.m_formula[wm], dtype=np.int16)
            v["formula"][i] = f_vec

            # Target spelling: 75% canonical (index 0), 25% random spelling (if available & fits bucket)
            sp_lo, sp_hi = int(pack.m_sp[wm]), int(pack.m_sp[wm + 1])
            sp_pick = sp_lo
            if (sp_hi - sp_lo) > 1 and rng.random() < 0.25:
                cand_sp = int(rng.integers(sp_lo + 1, sp_hi))
                if (int(pack.sp_off[cand_sp + 1]) - int(pack.sp_off[cand_sp])) <= bucket.length:
                    sp_pick = cand_sp
            ta, tb = int(pack.sp_off[sp_pick]), int(pack.sp_off[sp_pick + 1])
            ln = min(tb - ta, bucket.length)
            v["tokens"][i, :ln] = pack.sp_tok[ta : ta + ln]

            # Sample 1..min(n_spec_cap, n_avail) measured scans
            cpos = int(self._wmol_to_cpos[wm])
            sc0, sc1 = int(self._scan_off[cpos]), int(self._scan_off[cpos + 1])
            avail = self._scan_rows[sc0:sc1]
            n_av = len(avail)
            if n_av == 1:
                pick_sc = avail
            else:
                # Favor 2..6 multi-scan bags matching real evaluation panels
                n_draw = min(n_av, n_spec_cap, int(rng.integers(1, min(n_av, 6) + 1)))
                pick_sc = np.sort(rng.choice(avail, size=n_draw, replace=False))
            quota = self.config.peaks // max(1, len(pick_sc))
            fill_query(
                i,
                pick_sc,
                quota,
                pack.peak_off,
                pack.p_mz,
                pack.p_w,
                pack.p_n,
                pack.p_alt,
                pack.p_err,
                pack.p_kind,
                pack.s_adduct,
                pack.s_ce,
                pack.s_pmz,
                v["s_adduct"],
                v["s_ce"],
                v["s_pmz"],
                v["p_slot"],
                v["p_mz"],
                v["p_w"],
                v["p_n"],
                v["p_alt"],
                v["p_err"],
                v["p_kind"],
            )
            if self.config.lossless:
                # Populate p_sw for kept peaks
                slots = v["p_slot"][i]
                valid_p = slots != ABSENT
                if valid_p.any():
                    p_idx = np.flatnonzero(valid_p)
                    v["p_sw"][i, p_idx, slots[p_idx]] = v["p_w"][i, p_idx]

            # Populate K same-formula DB isomer seed slots (slot_kind = 1.0)
            s0, s1 = int(pairs.seed_off[oi]), int(pairs.seed_off[oi + 1])
            cand_s = [si for si in range(s0, s1) if int(pairs.seed_tok_len[si]) <= la]
            if not cand_s:
                continue
            # Ensure MCS-labeled seeds are prioritized, then sample 1..K & shuffle 50% of time
            cand_s.sort(key=lambda si: (0 if int(pairs.seed_mcs_idx[si]) >= 0 else 1, -float(pairs.seed_tan[si])))
            if len(cand_s) > K:
                # Keep top-2 + random from rest for diversity
                rest = cand_s[2:]
                extra = rng.choice(rest, size=min(K - 2, len(rest)), replace=False).tolist()
                cand_s = cand_s[:2] + extra
            # Randomly skip top-1 20% of the time so the refiner also practices medium-Tanimoto seeds
            if len(cand_s) > 1 and rng.random() < 0.20:
                cand_s = cand_s[1:]
            if len(cand_s) > 1:
                k_draw = len(cand_s) if rng.random() < 0.70 else int(rng.integers(1, len(cand_s) + 1))
                cand_s = cand_s[:k_draw]
                if rng.random() < 0.50:
                    perm = rng.permutation(len(cand_s))
                    cand_s = [cand_s[int(p)] for p in perm]

            for r, si in enumerate(cand_s[:K]):
                sa0, sa1 = int(pairs.seed_tok_off[si]), int(pairs.seed_tok_off[si + 1])
                sln = min(sa1 - sa0, la)
                s_tok = np.asarray(pairs.seed_tok_flat[sa0 : sa0 + sln], dtype=np.uint8)
                v["c_tok"][i, r, :sln] = s_tok
                v["c_formula"][i, r] = f_vec
                mi = int(pairs.seed_mcs_idx[si])
                v["c_feat"][i, r, 0] = 0.5  # Updated on-GPU from noisy error map (zero oracle leakage!)
                v["c_feat"][i, r, 1] = 0.5
                v["c_feat"][i, r, 5] = 1.0  # slot_kind = 1 (same-formula DB isomer seed)
                if mi >= 0:
                    na_s = int(pairs.seed_na[si])
                    pw_atoms = np.asarray(pairs.mcs_pw[mi, :na_s], dtype=np.float32)
                    tok_err, ok_map = map_atom_errors_to_tokens(s_tok, self._is_atom_vocab, pw_atoms, la)
                    if ok_map:
                        v["c_tok_err"][i, r] = tok_err
                        v["c_err_valid"][i, r] = 1

        return b_idx, torch.from_numpy(buf)


MIXED_DISTILL_ROWS: tuple[int, ...] = (72, 50, 29)  # b0: 72/24, b1: 50/14, b2: 29/3 -> ~78.5% distill / ~21.5% real


class MixedIsomerBatches:
    """Mixed-batch co-training stream for `IsoRefine v2` (Distilled COCONUT+LOTUS + Real `WriterPack` in EVERY batch).

    Every micro-batch contains BOTH simulated `Forward-v5` `timsTOF` COCONUT+LOTUS NPs AND strictly V4-clean
    real `WriterPack` MS/MS molecules (`source=0`) with NP-dominant per-bucket ratios (`b0: 72/24`, `b1: 50/14`,
    `b2: 29/3`), `8x` real-NP upweighting (real COCONUT+LOTUS NPs rather than synthetic `e180`), `distill_source0_prob`
    mixing so `source=0` directly inherits COCONUT+LOTUS heavy-NP capacity without antipodal source-embedding
    separation, rich seed-difficulty mixing across all `NB_K=8` isomers, and strict disjoint holdout exclusion.
    """

    def __init__(
        self,
        distill_dir: Path,
        distill_pairs_dir: Path,
        wpack_dir: Path,
        real_pairs_dir: Path,
        v4_clean_filter_npz: Path,
        config: WriterConfig,
        *,
        buckets: tuple[IsoBucket, ...] = ISOREFINE_BUCKETS,
        bucket_probs: tuple[float, ...] = ISOREFINE_BUCKET_PROBS,
        bucket_distill_rows: tuple[int, ...] = MIXED_DISTILL_ROWS,
        mcs_sample_prob: float = 0.45,
        hard_seed_mix_prob: float = 0.35,
        distill_source0_prob: float = 0.50,
        real_np_keys: set[str] | frozenset[str] | None = None,
        real_np_weight: float = 8.0,
        val_distill_mols: set[int] | None = None,
        val_real_wmols: set[int] | None = None,
        seed: int = 20261204,
        steps: int = 4000,
    ):
        self.distill_dir = Path(distill_dir)
        self.distill_pairs_dir = Path(distill_pairs_dir)
        self.wpack_dir = Path(wpack_dir)
        self.real_pairs_dir = Path(real_pairs_dir)
        self.v4_clean_filter_npz = Path(v4_clean_filter_npz)
        self.config = config
        self.buckets = buckets
        self.bucket_probs = np.asarray(bucket_probs, dtype=np.float64)
        self.bucket_probs = self.bucket_probs / self.bucket_probs.sum()
        assert len(bucket_distill_rows) == len(buckets)
        self.bucket_distill_rows = tuple(int(x) for x in bucket_distill_rows)
        self.mcs_sample_prob = float(mcs_sample_prob)
        self.hard_seed_mix_prob = float(hard_seed_mix_prob)
        self.distill_source0_prob = float(distill_source0_prob)
        self.real_np_keys = frozenset(real_np_keys) if real_np_keys else frozenset()
        self.real_np_weight = float(real_np_weight)
        self.val_distill_mols = frozenset(int(x) for x in (val_distill_mols or ()))
        self.val_real_wmols = frozenset(int(x) for x in (val_real_wmols or ()))
        self.seed = int(seed)
        self.steps = int(steps)

        self._ready = False
        self._pack: WriterPack | None = None
        self._distill: DistillStore | None = None
        self._dpairs: DistillPairsStore | None = None
        self._rpairs: RealPairsStore | None = None
        self._shapes: tuple[IsoRefineShape, ...] = ()
        self._is_atom_vocab: np.ndarray | None = None
        self._deltas_pos: np.ndarray | None = None
        self._deltas_neg: np.ndarray | None = None
        self._wmol_to_cpos: np.ndarray | None = None
        self._scan_off: np.ndarray | None = None
        self._scan_rows: np.ndarray | None = None
        self._d_pools: list[np.ndarray] = []
        self._d_mcs_pools: list[np.ndarray] = []
        self._r_pools: list[np.ndarray] = []
        self._r_weights: list[np.ndarray] = []

    def _prepare(self) -> None:
        if self._ready:
            return
        pack = WriterPack(self.wpack_dir)
        distill = DistillStore(self.distill_dir, load_meta=False)
        dpairs = DistillPairsStore(self.distill_pairs_dir)
        rpairs = RealPairsStore(self.real_pairs_dir)

        self._pack = pack
        self._distill = distill
        self._dpairs = dpairs
        self._rpairs = rpairs
        self._shapes = tuple(IsoRefineShape(b, self.config) for b in self.buckets)
        self._is_atom_vocab = (pack.vocab.atoms().sum(axis=-1) > 0).astype(np.bool_)
        self._deltas_pos = np.asarray(pack.adduct_deltas[ADDUCT_ID_POS], dtype=np.float64)
        self._deltas_neg = np.asarray(pack.adduct_deltas[ADDUCT_ID_NEG], dtype=np.float64)

        # 1. Distilled bucket pools (excluding val_distill_mols!)
        mol_ok = np.asarray(dpairs.mol_ok, dtype=np.bool_)
        tlen = np.asarray(dpairs.tok_len, dtype=np.int32)
        has_nb = np.asarray(dpairs.nb_mol[:, 0], dtype=np.int32) >= 0
        has_mcs = (np.asarray(dpairs.mcs_off[1:]) - np.asarray(dpairs.mcs_off[:-1])) > 0
        elig_d = mol_ok & has_nb
        if self.val_distill_mols:
            for vm in self.val_distill_mols:
                if 0 <= vm < len(elig_d):
                    elig_d[vm] = False

        prev_hi = 0
        self._d_pools = []
        self._d_mcs_pools = []
        for b in self.buckets:
            in_b = elig_d & (tlen > prev_hi) & (tlen <= b.length)
            self._d_pools.append(np.flatnonzero(in_b).astype(np.int32))
            self._d_mcs_pools.append(np.flatnonzero(in_b & has_mcs).astype(np.int32))
            prev_hi = b.length

        # 2. Real V4-clean bucket pools (excluding val_real_wmols!)
        filt = np.load(self.v4_clean_filter_npz)
        clean_mols_idx = np.asarray(filt["mols"], dtype=np.int64)
        clean_off = np.asarray(filt["off"], dtype=np.int64)
        clean_rows = np.asarray(filt["rows"], dtype=np.int64)

        n_m = len(pack.m_formula)
        wmol_to_cpos = np.full(n_m, -1, dtype=np.int32)
        wmol_to_cpos[clean_mols_idx] = np.arange(len(clean_mols_idx), dtype=np.int32)
        self._wmol_to_cpos = wmol_to_cpos
        self._scan_off = clean_off
        self._scan_rows = clean_rows

        sp0 = np.asarray(pack.m_sp[:-1], dtype=np.int64)
        can_len = (np.asarray(pack.sp_off[sp0 + 1]) - np.asarray(pack.sp_off[sp0])).astype(np.int32)
        mol_keys = pack.molecules["key"].to_list()
        is_real_np = np.asarray([k in self.real_np_keys for k in mol_keys], dtype=np.bool_)

        owners = np.asarray(rpairs.owner_wpack_mol, dtype=np.int32)
        seed_off = np.asarray(rpairs.seed_off, dtype=np.int64)
        seed_mcs = np.asarray(rpairs.seed_mcs_idx, dtype=np.int32)

        prev_hi = 0
        self._r_pools = []
        self._r_weights = []
        for b in self.buckets:
            pool_o: list[int] = []
            w_o: list[float] = []
            for oi, wm in enumerate(owners.tolist()):
                if wm in self.val_real_wmols:
                    continue
                cpos = int(wmol_to_cpos[wm])
                if cpos < 0 or (clean_off[cpos + 1] - clean_off[cpos]) <= 0:
                    continue
                ln = int(can_len[wm])
                if not (prev_hi < ln <= b.length):
                    continue
                s0, s1 = int(seed_off[oi]), int(seed_off[oi + 1])
                if s1 <= s0:
                    continue
                has_m = bool((seed_mcs[s0:s1] >= 0).any())
                # Upweight genuine real COCONUT+LOTUS NPs (NOT synthetic e180 screening drugs!)
                wt = (self.real_np_weight if is_real_np[wm] else 1.0) * (2.0 if has_m else 1.0)
                pool_o.append(oi)
                w_o.append(wt)
            p_arr = np.asarray(pool_o, dtype=np.int32)
            w_arr = np.asarray(w_o, dtype=np.float64)
            w_arr = w_arr / max(w_arr.sum(), 1e-12)
            self._r_pools.append(p_arr)
            self._r_weights.append(w_arr)
            prev_hi = b.length

        self._ready = True

    def __len__(self) -> int:
        return self.steps

    def _fill_distill_row(
        self,
        row_i: int,
        m: int,
        bucket: IsoBucket,
        v: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> None:
        assert self._distill is not None and self._dpairs is not None
        assert self._is_atom_vocab is not None and self._deltas_pos is not None and self._deltas_neg is not None
        dpairs = self._dpairs
        distill = self._distill
        K = self.config.context
        la = v["c_tok"].shape[2]

        v["source"][row_i] = 0 if (self.distill_source0_prob > 0.0 and rng.random() < self.distill_source0_prob) else 1
        a0, a1 = int(dpairs.tok_off[m]), int(dpairs.tok_off[m + 1])
        ln = min(a1 - a0, bucket.length)
        v["tokens"][row_i, :ln] = dpairs.tok_flat[a0 : a0 + ln]
        f_vec = np.asarray(dpairs.formula_vec[m], dtype=np.int16)
        v["formula"][row_i] = f_vec

        u_acq = rng.random()
        if u_acq < 0.45:
            chs = np.array([0, 1, 2], dtype=np.int64)
        elif u_acq < 0.65:
            chs = np.array([3, 4, 5], dtype=np.int64)
        elif u_acq < 0.90:
            chs = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
        else:
            chs = np.array([int(rng.integers(0, 6))], dtype=np.int64)

        mz_ch = np.asarray(distill.top_mz[m, chs], dtype=np.float32)
        pr_ch = np.asarray(distill.top_prob[m, chs], dtype=np.float32)
        ppm_jit = rng.normal(0.0, 2.5, size=mz_ch.shape).astype(np.float32)
        int_jit = np.exp(rng.normal(0.0, 0.35, size=mz_ch.shape)).astype(np.float32)
        drop_u = rng.random(size=mz_ch.shape).astype(np.float32)

        _fill_distill_row_lossless(
            row_i,
            f_vec,
            chs,
            mz_ch,
            pr_ch,
            float(dpairs.mono[m]),
            ppm_jit,
            int_jit,
            drop_u,
            self._deltas_pos,
            self._deltas_neg,
            v["s_adduct"],
            v["s_ce"],
            v["s_pmz"],
            v["p_slot"],
            v["p_mz"],
            v["p_w"],
            v["p_n"],
            v["p_alt"],
            v["p_err"],
            v["p_kind"],
            v["p_sw"],
        )

        # Build candidate seed list across MCS + all NB_K=8 neighbors for balanced easy/hard repairs
        seeds: list[tuple[int, float, np.ndarray | None]] = []
        seen_s: set[int] = {m}
        mo0, mo1 = int(dpairs.mcs_off[m]), int(dpairs.mcs_off[m + 1])
        for mi in range(mo0, mo1):
            sm = int(dpairs.mcs_seed[mi])
            if sm in seen_s or int(dpairs.tok_len[sm]) > la:
                continue
            seen_s.add(sm)
            na_s = int(dpairs.mcs_na[mi])
            pw = np.asarray(dpairs.mcs_pw[mi, :na_s], dtype=np.float32)
            seeds.append((sm, float(dpairs.mcs_tan[mi]), pw))

        nb_row = dpairs.nb_mol[m]
        nt_row = dpairs.nb_tan[m]
        for j in range(len(nb_row)):
            sm = int(nb_row[j])
            if sm < 0 or sm in seen_s or int(dpairs.tok_len[sm]) > la:
                continue
            seen_s.add(sm)
            seeds.append((sm, float(nt_row[j]), None))

        if not seeds:
            return
        # Mix medium/harder same-formula isomers on hard_seed_mix_prob of rows (prevents seed over-copying!)
        if len(seeds) > 1 and rng.random() < self.hard_seed_mix_prob:
            if len(seeds) > K:
                # Keep at most 1 MCS/top seed, fill rest randomly from deeper neighbors
                has_top_mcs = seeds[0][2] is not None
                if has_top_mcs and rng.random() < 0.65:
                    rest_idx = rng.choice(len(seeds) - 1, size=K - 1, replace=False) + 1
                    seeds = [seeds[0]] + [seeds[int(idx)] for idx in rest_idx]
                else:
                    pick_idx = rng.choice(len(seeds), size=K, replace=False)
                    seeds = [seeds[int(idx)] for idx in pick_idx]
            else:
                seeds = seeds[1:]
        else:
            seeds = seeds[:K]

        if len(seeds) > 1:
            k_draw = len(seeds) if rng.random() < 0.70 else int(rng.integers(1, len(seeds) + 1))
            seeds = seeds[:k_draw]
            if rng.random() < 0.50:
                perm = rng.permutation(len(seeds))
                seeds = [seeds[int(p)] for p in perm]

        for r, (sm, _tan_v, pw_atoms) in enumerate(seeds[:K]):
            sa0, sa1 = int(dpairs.tok_off[sm]), int(dpairs.tok_off[sm + 1])
            sln = min(sa1 - sa0, la)
            s_tok = np.asarray(dpairs.tok_flat[sa0 : sa0 + sln], dtype=np.uint8)
            v["c_tok"][row_i, r, :sln] = s_tok
            v["c_formula"][row_i, r] = f_vec
            v["c_feat"][row_i, r, 0] = 0.5
            v["c_feat"][row_i, r, 1] = 0.5
            v["c_feat"][row_i, r, 5] = 1.0
            if pw_atoms is not None:
                tok_err, ok_map = map_atom_errors_to_tokens(s_tok, self._is_atom_vocab, pw_atoms, la)
                if ok_map:
                    v["c_tok_err"][row_i, r] = tok_err
                    v["c_err_valid"][row_i, r] = 1

    def _fill_real_row(
        self,
        row_i: int,
        oi: int,
        bucket: IsoBucket,
        v: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> None:
        assert self._pack is not None and self._rpairs is not None
        assert self._is_atom_vocab is not None and self._wmol_to_cpos is not None
        assert self._scan_off is not None and self._scan_rows is not None
        pack = self._pack
        rpairs = self._rpairs
        K = self.config.context
        la = v["c_tok"].shape[2]
        n_spec_cap = self.config.spectra

        v["source"][row_i] = 0
        wm = int(rpairs.owner_wpack_mol[oi])
        f_vec = np.asarray(pack.m_formula[wm], dtype=np.int16)
        v["formula"][row_i] = f_vec

        sp_lo, sp_hi = int(pack.m_sp[wm]), int(pack.m_sp[wm + 1])
        sp_pick = sp_lo
        if (sp_hi - sp_lo) > 1 and rng.random() < 0.25:
            cand_sp = int(rng.integers(sp_lo + 1, sp_hi))
            if (int(pack.sp_off[cand_sp + 1]) - int(pack.sp_off[cand_sp])) <= bucket.length:
                sp_pick = cand_sp
        ta, tb = int(pack.sp_off[sp_pick]), int(pack.sp_off[sp_pick + 1])
        ln = min(tb - ta, bucket.length)
        v["tokens"][row_i, :ln] = pack.sp_tok[ta : ta + ln]

        cpos = int(self._wmol_to_cpos[wm])
        sc0, sc1 = int(self._scan_off[cpos]), int(self._scan_off[cpos + 1])
        avail = self._scan_rows[sc0:sc1]
        n_av = len(avail)
        if n_av == 1:
            pick_sc = avail
        else:
            n_draw = min(n_av, n_spec_cap, int(rng.integers(1, min(n_av, 6) + 1)))
            pick_sc = np.sort(rng.choice(avail, size=n_draw, replace=False))
        quota = self.config.peaks // max(1, len(pick_sc))
        fill_query(
            row_i,
            pick_sc,
            quota,
            pack.peak_off,
            pack.p_mz,
            pack.p_w,
            pack.p_n,
            pack.p_alt,
            pack.p_err,
            pack.p_kind,
            pack.s_adduct,
            pack.s_ce,
            pack.s_pmz,
            v["s_adduct"],
            v["s_ce"],
            v["s_pmz"],
            v["p_slot"],
            v["p_mz"],
            v["p_w"],
            v["p_n"],
            v["p_alt"],
            v["p_err"],
            v["p_kind"],
        )
        if self.config.lossless:
            slots = v["p_slot"][row_i]
            valid_p = slots != ABSENT
            if valid_p.any():
                p_idx = np.flatnonzero(valid_p)
                v["p_sw"][row_i, p_idx, slots[p_idx]] = v["p_w"][row_i, p_idx]

        s0, s1 = int(rpairs.seed_off[oi]), int(rpairs.seed_off[oi + 1])
        cand_s = [si for si in range(s0, s1) if int(rpairs.seed_tok_len[si]) <= la]
        if not cand_s:
            return
        cand_s.sort(key=lambda si: (0 if int(rpairs.seed_mcs_idx[si]) >= 0 else 1, -float(rpairs.seed_tan[si])))
        if len(cand_s) > 1 and rng.random() < self.hard_seed_mix_prob:
            if len(cand_s) > K:
                has_top_mcs = int(rpairs.seed_mcs_idx[cand_s[0]]) >= 0
                if has_top_mcs and rng.random() < 0.65:
                    extra = rng.choice(cand_s[1:], size=K - 1, replace=False).tolist()
                    cand_s = [cand_s[0]] + extra
                else:
                    cand_s = rng.choice(cand_s, size=K, replace=False).tolist()
            else:
                cand_s = cand_s[1:]
        elif len(cand_s) > K:
            rest = cand_s[2:]
            extra = rng.choice(rest, size=min(K - 2, len(rest)), replace=False).tolist()
            cand_s = cand_s[:2] + extra

        if len(cand_s) > 1:
            k_draw = len(cand_s) if rng.random() < 0.70 else int(rng.integers(1, len(cand_s) + 1))
            cand_s = cand_s[:k_draw]
            if rng.random() < 0.50:
                perm = rng.permutation(len(cand_s))
                cand_s = [cand_s[int(p)] for p in perm]

        for r, si in enumerate(cand_s[:K]):
            sa0, sa1 = int(rpairs.seed_tok_off[si]), int(rpairs.seed_tok_off[si + 1])
            sln = min(sa1 - sa0, la)
            s_tok = np.asarray(rpairs.seed_tok_flat[sa0 : sa0 + sln], dtype=np.uint8)
            v["c_tok"][row_i, r, :sln] = s_tok
            v["c_formula"][row_i, r] = f_vec
            mi = int(rpairs.seed_mcs_idx[si])
            v["c_feat"][row_i, r, 0] = 0.5
            v["c_feat"][row_i, r, 1] = 0.5
            v["c_feat"][row_i, r, 5] = 1.0
            if mi >= 0:
                na_s = int(rpairs.seed_na[si])
                pw_atoms = np.asarray(rpairs.mcs_pw[mi, :na_s], dtype=np.float32)
                tok_err, ok_map = map_atom_errors_to_tokens(s_tok, self._is_atom_vocab, pw_atoms, la)
                if ok_map:
                    v["c_tok_err"][row_i, r] = tok_err
                    v["c_err_valid"][row_i, r] = 1

    def __getitem__(self, step_idx: int) -> tuple[int, torch.Tensor]:
        self._prepare()
        assert self._pack is not None
        rng = np.random.default_rng([self.seed, 2026, int(step_idx)])
        b_idx = int(rng.choice(len(self.buckets), p=self.bucket_probs))
        bucket = self.buckets[b_idx]
        shape = self._shapes[b_idx]
        buf, v = shape.empty(self._pack.vocab.pad)

        d_pool = self._d_pools[b_idx]
        d_mcs = self._d_mcs_pools[b_idx]
        r_pool = self._r_pools[b_idx]
        r_wt = self._r_weights[b_idx]

        n_d = min(bucket.rows, self.bucket_distill_rows[b_idx]) if len(d_pool) > 0 else 0
        if len(r_pool) == 0:
            n_d = bucket.rows
        n_r = bucket.rows - n_d

        if n_d > 0:
            d_mols = np.empty(n_d, dtype=np.int32)
            if len(d_mcs) > 0:
                use_m = rng.random(n_d) < self.mcs_sample_prob
                n_m = int(use_m.sum())
                d_mols[use_m] = d_mcs[rng.integers(0, len(d_mcs), size=n_m)]
                d_mols[~use_m] = d_pool[rng.integers(0, len(d_pool), size=n_d - n_m)]
            else:
                d_mols[:] = d_pool[rng.integers(0, len(d_pool), size=n_d)]
            for i in range(n_d):
                self._fill_distill_row(i, int(d_mols[i]), bucket, v, rng)

        if n_r > 0:
            chosen_oi = rng.choice(r_pool, size=n_r, replace=True, p=r_wt)
            for j in range(n_r):
                self._fill_real_row(n_d + j, int(chosen_oi[j]), bucket, v, rng)

        return b_idx, torch.from_numpy(buf)


def fill_isorefine_context_chunk(
    config: WriterConfig,
    vocab: Vocab,
    formulas: np.ndarray,
    seed_smiles_per_query: list[list[str]],
    seed_p_wrong_per_query: list[list[np.ndarray | None]],
    seed_compat_per_query: list[list[float]] | None = None,
    *,
    use_error_maps: bool = True,
) -> dict[str, np.ndarray]:
    """Build exact `IsoRefine v1` context numpy arrays for evaluation or blind inference.

    Each query `i` receives up to `K = config.context` same-formula DB isomer seed SMILES (canonicalized
    stereo-free before calling so atom order matches `Atom-pLDDT` `p_wrong` 1-to-1!), with optional
    `Atom-pLDDT` per-atom wrong probabilities mapped directly onto heavy-atom tokens!
    """
    n = len(formulas)
    K = config.context
    la = context_len(config.max_len)
    is_atom_vocab = (vocab.atoms().sum(axis=-1) > 0).astype(np.bool_)

    ctx = {
        "c_idx": np.arange(n, dtype=np.int64),
        "c_tok": np.full((n, K, la), config.pad, dtype=np.uint8),
        "c_formula": np.zeros((n, K, formulas.shape[1]), dtype=np.int16),
        "c_feat": np.zeros((n, K, c_feat_dim(config)), dtype=np.float32),
        "p_analog": np.zeros((n, config.peaks, K, 4), dtype=np.float32),
        "c_tok_err": np.zeros((n, K, la), dtype=np.float32),
        "c_err_valid": np.zeros((n, K), dtype=np.uint8),
    }

    for i in range(n):
        smis = seed_smiles_per_query[i]
        pws = seed_p_wrong_per_query[i]
        comps = seed_compat_per_query[i] if seed_compat_per_query is not None else None
        r = 0
        for j, smi in enumerate(smis):
            if r >= K:
                break
            ids = vocab.encode(smi)
            if ids is None or len(ids) <= 0 or len(ids) > la:
                continue
            s_tok = ids.astype(np.uint8)
            ln = len(s_tok)
            ctx["c_tok"][i, r, :ln] = s_tok
            ctx["c_formula"][i, r] = formulas[i]
            pw = pws[j] if j < len(pws) else None
            if comps is not None and j < len(comps):
                comp = float(comps[j])
            elif use_error_maps and pw is not None and len(pw) > 0:
                comp = float(np.clip(1.0 - float(np.mean(pw)), 0.05, 0.99))
            else:
                comp = 0.5
            ctx["c_feat"][i, r, 0] = comp
            ctx["c_feat"][i, r, 1] = comp
            ctx["c_feat"][i, r, 5] = 1.0  # slot_kind = 1 (same-formula DB isomer seed)
            if use_error_maps and pw is not None:
                tok_err, ok_map = map_atom_errors_to_tokens(s_tok, is_atom_vocab, pw, la)
                if ok_map:
                    ctx["c_tok_err"][i, r] = tok_err
                    ctx["c_err_valid"][i, r] = 1
            r += 1
    return ctx
