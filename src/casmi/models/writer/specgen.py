"""SpecGen v1: Zero-DPO Open-NP Pretrained + Frozen SpecUni-Trunk Formula-Constrained Generator.

Architecture:
  - Base `Writer` (lossless encoder + 8L formula-constrained SMILES decoder + 4 analog `ctx_attn` slots).
  - `SpecUniMemoryAdapter`: projects frozen `SpecUni v7-arch` `MultiScanBagEncoder` peak tokens
    `qp (B, P<=160, 384)` -> `Linear(384, 512) + LayerNorm` with a zero-initialized output gate
    into `Writer`'s decoder cross-attention memory (`extra_memory`, with `extra_mask = peak_valid`).
  - `SpecUniTrunkWrapper`: loads ONLY the frozen `MultiScanBagEncoder` from `SpecUni v7-arch`
    (`runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`) and converts `Writer` evidence batches on-GPU
    into `MultiScanBagEncoder` inputs with soft grass (`tau=0.01`), dead-scan veto, and `s_prec_iso`.
  - Strict V4 zero-exposure guard (`collect_specgen_forbidden_keys` + `assert_zero_exposure`),
    never touching sealed `H2`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

import casmi.holdout
from casmi.aligned.pack import ROLE_TRAIN, WriterPack
from casmi.aligned.wdata import Batches, focus_shares, query_buckets
from casmi.aligned.writer import ABSENT, Writer, WriterConfig, config_of
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import A_MATCHED
from casmi.specuni.denoise import DenoiseConfig
from casmi.treecross.model import (
    MultiScanBagEncoder,
    _apply_dead_scan_veto,
    _apply_soft_grass_and_energy,
)
from casmi.writer.dpo import assert_zero_exposure, collect_v4_forbidden_keys

DEFAULT_SPECUNI_V7 = Path("runs/specuni/v7_arch_rag6ep/ema_stage2b.pt")
DEFAULT_SPECUNI_DATA10X = Path("runs/specuni/data10x_v1_c1rag/ema_stage2b.pt")
DEFAULT_WPACK = Path("data/tmp/writer_analog_20261124/wpack2_p128_guarded")
DEFAULT_ANALOG_STORE = Path("data/tmp/writer_analog_20261124/analog_store_v4_clean")
DEFAULT_ANALOG_V5 = Path("data/tmp/writer_analog_20261124/runs/analog_v5_24k")
DEFAULT_SYNTH_V5 = Path("data/tmp/writer_analog_20261124/synth_v5_clean")
DEFAULT_SYNTH_ANALOG_V5 = Path("data/tmp/writer_analog_20261124/synth_analog_v5_clean")


def collect_specgen_forbidden_keys(
    data_root: Path,
    pack: WriterPack,
    an_store_dir: Path,
) -> dict[str, set[str]]:
    """Collect all V4-embargoed and held-out evaluation keys (NEVER touching sealed H2)."""
    sources = collect_v4_forbidden_keys(data_root, pack, an_store_dir)

    # All evaluation queries in data/splits/queries.parquet (W1, z_np, z_other, etc.)
    q_path = data_root / "data/splits/queries.parquet"
    if q_path.is_file():
        qdf = pl.read_parquet(q_path, columns=["key"])
        sources["splits_queries"] = set(qdf["key"].drop_nulls().to_list())

    # H1 panel (both key and strict_family)
    h1_path = data_root / "data/splits/panel_policy_fresh.parquet"
    if h1_path.is_file():
        h1 = pl.read_parquet(h1_path, columns=["key", "strict_family"])
        h1_keys = set(h1["key"].drop_nulls().to_list()) | set(h1["strict_family"].drop_nulls().to_list())
        sources["h1_panel"] = h1_keys

    # Standard casmi.holdout held_out_keys()
    try:
        ho = casmi.holdout.held_out_keys()
        if ho:
            sources["casmi_holdout"] = {str(k) for k in ho if k}
    except Exception:
        pass

    # WFSR/Tuebingen V4 source-wide embargo keys (never touches H2)
    wfsr_path = data_root / "data/bench/series-guard/wfsr-tuebingen-v2/held-keys.parquet"
    if wfsr_path.is_file():
        sources["wfsr_tuebingen_v2"] = set(
            pl.read_parquet(wfsr_path, columns=["key"])["key"].drop_nulls().to_list()
        )

    # NP500 queries directly from verifier dir
    np500_q = data_root / "data/tmp/verifier_20261122/np500/queries.parquet"
    if np500_q.is_file():
        cols = pl.scan_parquet(np500_q).collect_schema().names()
        kcol = "key" if "key" in cols else ("ik14" if "ik14" in cols else None)
        if kcol is not None:
            sources["np500_queries"] = set(pl.read_parquet(np500_q, columns=[kcol])[kcol].drop_nulls().to_list())

    return sources


class OpenNPCorpus:
    """Memory-mapped V4-clean open-NP structure corpus built by Stage 0."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.tok = np.load(self.path / "tok.npy", mmap_mode="r")
        self.off = np.load(self.path / "off.npy", mmap_mode="r")
        self.formula = np.load(self.path / "formula.npy", mmap_mode="r")
        self.mass = np.load(self.path / "mass.npy", mmap_mode="r")
        self.length = np.load(self.path / "len.npy", mmap_mode="r")
        self.is_heavy = np.load(self.path / "is_heavy.npy", mmap_mode="r")
        self.source_bits = np.load(self.path / "source_bits.npy", mmap_mode="r")
        self.build = json.loads((self.path / "build.json").read_text())
        self.n = len(self.length)

        # Precompute bucket row indices for O(1) length-bucketed sampling
        self.buckets: dict[int, np.ndarray] = {
            56: np.flatnonzero(self.length <= 56).astype(np.int64),
            88: np.flatnonzero((self.length > 56) & (self.length <= 88)).astype(np.int64),
            162: np.flatnonzero((self.length > 88) & (self.length <= 162)).astype(np.int64),
        }

    def sample_bucket(
        self,
        bucket_len: int,
        count: int,
        rng: np.random.Generator,
        *,
        pad_id: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw `count` rows from length bucket `bucket_len` -> `(tokens [B, L] uint8, formula [B, 16] int16)`."""
        pool = self.buckets[bucket_len]
        idx = pool[rng.integers(0, len(pool), size=count)]
        toks = np.full((count, bucket_len), pad_id, dtype=np.uint8)
        for i, r in enumerate(idx.tolist()):
            a, b = int(self.off[r]), int(self.off[r + 1])
            n = min(b - a, bucket_len)
            toks[i, :n] = self.tok[a : a + n]
        forms = np.asarray(self.formula[idx], dtype=np.int16)
        return toks, forms


class SpecUniMemoryAdapter(nn.Module):
    """Projects frozen `SpecUni v7-arch` peak tokens `qp (B, P, 384)` into `Writer` memory `(B, P, 512)`.

    Output is gated by a zero-initialized vector `gate` (`nn.Parameter(torch.zeros(d_writer))`),
    ensuring exact zero-init parity (`adapter(qp) == 0` for all `qp`) while preserving clean
    first-step gradients `d(out)/d(gate) = LayerNorm(Linear(qp))`.
    """

    def __init__(self, d_spec: int = 384, d_writer: int = 512):
        super().__init__()
        self.d_spec = d_spec
        self.d_writer = d_writer
        self.proj = nn.Linear(d_spec, d_writer)
        self.norm = nn.LayerNorm(d_writer)
        self.gate = nn.Parameter(torch.zeros(d_writer))

    def forward(self, qp: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(self.proj(qp))
        out = h * self.gate.to(h.dtype)
        if mask is not None:
            out = out * mask[..., None].to(out.dtype)
        return out


def _adduct_abs_charge(adduct: str) -> int:
    """Parse absolute charge magnitude from adduct string (e.g., '[M+2H]2+' -> 2, '[M+H]+' -> 1)."""
    s = adduct.strip()
    if s.endswith(("+", "-")):
        s = s[:-1]
    digits = []
    for ch in reversed(s):
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    if digits:
        return max(1, int("".join(reversed(digits))))
    return 1


def apply_spec_denoise_abc_torch(
    p_mz: torch.Tensor,
    pmz: torch.Tensor,
    w_in: torch.Tensor,
    peak_valid: torch.Tensor,
    scan_idx: torch.Tensor,
    n_scans: int,
    cfg: DenoiseConfig,
    *,
    abs_charge: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-physics vectorized GPU `SpecDenoise ABC` with per-scan `min_peaks_keep` safety fallback.

    Matches `casmi.specuni.denoise.scan_keep_mask` (Filter A precursor ringing, Filter B above-precursor,
    Filter C impossible mass-defect for `|z| == 1`) and renormalizes kept weights per scan.
    """
    if not cfg.enabled:
        return w_in, peak_valid

    keep = peak_valid.clone()
    has_pmz = torch.isfinite(pmz) & (pmz > 0.0)
    if cfg.filter_ringing:
        delta = (p_mz - pmz).abs()
        is_ring = has_pmz & (delta > cfg.ringing_min_da) & (delta < cfg.ringing_max_da)
        keep = keep & (~is_ring)
    if cfg.filter_above_pmz:
        is_above = has_pmz & (p_mz > (pmz + cfg.above_pmz_da))
        keep = keep & (~is_above)
    if cfg.filter_mass_defect:
        frac = p_mz - torch.floor(p_mz)
        max_pos = cfg.defect_pos_slope * p_mz + cfg.defect_pos_intercept
        max_neg = cfg.defect_neg_slope * p_mz + cfg.defect_neg_intercept
        in_env = (frac <= max_pos) | (frac >= (1.0 - max_neg))
        if abs_charge is not None:
            in_env = in_env | (abs_charge != 1)
        keep = keep & in_env

    # Per-scan safety fallback: if a scan drops below `min_peaks_keep` or 0 total weight, keep original peaks
    B = p_mz.shape[0]
    scan_cnt = torch.zeros((B, n_scans), dtype=torch.int32, device=p_mz.device)
    scan_cnt.scatter_add_(1, scan_idx, keep.to(torch.int32))
    scan_wsum = torch.zeros((B, n_scans), dtype=torch.float32, device=p_mz.device)
    scan_wsum.scatter_add_(1, scan_idx, torch.where(keep, w_in.float(), torch.zeros_like(w_in, dtype=torch.float32)))

    scan_ok = (scan_cnt >= cfg.min_peaks_keep) & (scan_wsum > 0.0)
    peak_scan_ok = scan_ok.gather(1, scan_idx)
    pv_out = torch.where(peak_scan_ok, keep, peak_valid)

    # Renormalize per-scan weights to sum to 1.0 (preserving zero for invalid peaks)
    w_kept = torch.where(pv_out, w_in.float(), torch.zeros_like(w_in, dtype=torch.float32))
    final_wsum = torch.zeros((B, n_scans), dtype=torch.float32, device=p_mz.device)
    final_wsum.scatter_add_(1, scan_idx, w_kept)
    denom = final_wsum.gather(1, scan_idx).clamp(min=1e-12)
    w_out = torch.where(pv_out, w_kept / denom, torch.zeros_like(w_kept)).to(w_in.dtype)
    return w_out, pv_out


class SpecUniTrunkWrapper(nn.Module):
    """Frozen `SpecUni` `MultiScanBagEncoder` wrapper operating directly on `Writer` evidence tensors."""

    def __init__(
        self,
        ckpt_path: Path = DEFAULT_SPECUNI_DATA10X,
        *,
        p_max: int = 160,
        denoise_mode: str | None = None,
    ):
        super().__init__()
        self.p_max = int(p_max)
        self.ckpt_path = Path(ckpt_path)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_d = dict(raw["config"])
        self.adducts: tuple[str, ...] = tuple(cfg_d["adducts"])
        # Polarity encoding matching casmi.specuni.data: 0=pad, 1=neg (-), 2=pos (+)
        pol = [2 if a.endswith("+") else 1 for a in self.adducts]
        self.register_buffer("adduct_pol", torch.tensor(pol, dtype=torch.long), persistent=False)
        abs_z = [_adduct_abs_charge(a) for a in self.adducts]
        self.register_buffer("adduct_abs_z", torch.tensor(abs_z, dtype=torch.long), persistent=False)

        resolved_denoise = denoise_mode if denoise_mode is not None else str(cfg_d.get("denoise_mode") or "raw")
        self.denoise_cfg = DenoiseConfig.from_mode(resolved_denoise)

        # Extract ONLY `spec.*` weights from the SpecUni checkpoint
        sd = raw["model"]
        spec_sd = {k[len("spec.") :]: v for k, v in sd.items() if k.startswith("spec.")}
        n_adducts_sd = int(spec_sd["adduct_emb.weight"].shape[0]) - 2
        d_embed_sd = int(spec_sd["embed_out.weight"].shape[0])

        tc_cfg = SimpleNamespace(
            d_spec=int(cfg_d.get("d_spec", 384)),
            n_fourier=int(cfg_d.get("n_fourier", 64)),
            n_adducts=n_adducts_sd,
            spec_heads=int(cfg_d.get("spec_heads", 8)),
            spec_layers=int(cfg_d.get("spec_layers", 6)),
            spec_ffn_mult=int(cfg_d.get("spec_ffn_mult", 4)),
            dropout=0.0,
            d_embed=d_embed_sd,
            use_stepped_flag=bool(cfg_d.get("use_stepped_flag", True)),
            use_prec_iso_obs=("prec_iso_cond.weight" in spec_sd),
            use_latent_ce=("latent_ce_est.0.weight" in spec_sd),
            use_nl_pair_bias=bool(cfg_d.get("use_nl_pair_bias", True)),
            use_nl_triangle=bool(cfg_d.get("use_nl_triangle", True)),
            cross_grass_tau=float(cfg_d.get("cross_grass_tau", 0.01)),
            use_dead_scan_veto=bool(cfg_d.get("use_dead_scan_veto", True)),
            dead_scan_min_expl=float(cfg_d.get("dead_scan_min_expl", 0.10)),
            dead_scan_good_thresh=float(cfg_d.get("dead_scan_good_thresh", 0.25)),
        )
        self.tc_cfg = tc_cfg
        self.d_spec = tc_cfg.d_spec
        self.spec = MultiScanBagEncoder(tc_cfg)

        missing, unexpected = self.spec.load_state_dict(spec_sd, strict=True)
        assert not missing and not unexpected, f"SpecUni spec load mismatch: {missing=} {unexpected=}"

        self.spec.eval()
        for p in self.spec.parameters():
            p.requires_grad_(False)
        self._compiled_spec = None

    def compile_trunk(self, *, mode: str = "default", dynamic: bool = False) -> None:
        """Compile the frozen `MultiScanBagEncoder` with `torch.compile` for fast training/eval."""
        if self._compiled_spec is None:
            self._compiled_spec = torch.compile(self.spec, mode=mode, dynamic=dynamic)

    @torch.no_grad()
    def encode_writer_evidence(
        self,
        evidence: dict[str, torch.Tensor],
        *,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a `Writer` evidence dict into frozen `SpecUni` peak tokens `(qp, pv_in)`.

        Applies `SpecDenoise ABC` automatically when the loaded checkpoint was trained with it,
        and micro-chunks along batch dim (`chunk_size=64`) to keep `NeutralLossPairBias` VRAM < 0.5 GiB.
        """
        B = int(evidence["s_adduct"].shape[0])
        if B > chunk_size > 0:
            qps, pvs = [], []
            for a in range(0, B, chunk_size):
                z = min(a + chunk_size, B)
                sub = {k: v[a:z] for k, v in evidence.items() if torch.is_tensor(v) and v.shape[0] == B}
                qp_i, pv_i = self.encode_writer_evidence(sub, chunk_size=chunk_size)
                qps.append(qp_i)
                pvs.append(pv_i)
            return torch.cat(qps, dim=0), torch.cat(pvs, dim=0)

        s_adduct = evidence["s_adduct"].long()
        s_ce = evidence["s_ce"].float()
        s_pmz = evidence["s_pmz"].float()
        p_slot = evidence["p_slot"].long()
        p_mz = evidence["p_mz"].float()
        p_w = evidence["p_w"].float()

        B, S = s_adduct.shape
        T = p_slot.shape[1]
        P = min(T, self.p_max)
        dev = p_slot.device

        s_valid = s_adduct >= 0
        s_add = s_adduct.clamp(min=0, max=len(self.adducts) - 1)
        s_pol = torch.where(s_valid, self.adduct_pol[s_add], torch.zeros_like(s_add))
        s_abs_z = torch.where(s_valid, self.adduct_abs_z[s_add], torch.ones_like(s_add))

        peak_valid = p_slot != ABSENT
        w_raw = torch.where(peak_valid, p_w.clamp(min=0.0), torch.zeros_like(p_w))

        # Apply SpecDenoise ABC BEFORE top-P selection (exact SpecUni parity)
        if self.denoise_cfg.enabled:
            full_scan_idx = torch.where(peak_valid, p_slot.clamp(0, S - 1), torch.zeros_like(p_slot))
            full_pmz = s_pmz.gather(1, full_scan_idx)
            full_abs_z = s_abs_z.gather(1, full_scan_idx)
            w_raw, peak_valid = apply_spec_denoise_abc_torch(
                p_mz,
                full_pmz,
                w_raw,
                peak_valid,
                full_scan_idx,
                S,
                self.denoise_cfg,
                abs_charge=full_abs_z,
            )

        # Select top-P valid peaks by weight (preserving m/z order via stable sort on masked weight)
        if T > P:
            score = torch.where(peak_valid, w_raw, torch.full_like(w_raw, -1.0))
            _, top_idx = torch.topk(score, k=P, dim=1, largest=True, sorted=False)
            top_idx, _ = torch.sort(top_idx, dim=1)
            p_slot = p_slot.gather(1, top_idx)
            p_mz = p_mz.gather(1, top_idx)
            w_raw = w_raw.gather(1, top_idx)
            peak_valid = peak_valid.gather(1, top_idx)
            p_n = evidence["p_n"].gather(1, top_idx) if "p_n" in evidence else None
        else:
            p_n = evidence.get("p_n")

        scan_idx = torch.where(peak_valid, p_slot.clamp(0, S - 1), torch.zeros_like(p_slot))
        pmz = s_pmz.gather(1, scan_idx)
        adduct = torch.where(peak_valid, s_add.gather(1, scan_idx), torch.full_like(scan_idx, len(self.adducts)))
        polarity = torch.where(peak_valid, s_pol.gather(1, scan_idx), torch.zeros_like(scan_idx))
        ce = s_ce.gather(1, scan_idx[..., None].expand(B, P, s_ce.shape[-1]))
        ce = torch.where(peak_valid[..., None], ce, torch.full_like(ce, float("nan")))

        # Soft grass + scan energy profile (exact SpecUni logic)
        w_in, s_energy = _apply_soft_grass_and_energy(
            p_mz, pmz, w_raw, peak_valid, scan_idx, s_valid, self.tc_cfg.cross_grass_tau
        )
        pv_in = peak_valid
        sv_in = s_valid
        se_in = s_energy
        if self.tc_cfg.use_dead_scan_veto and p_n is not None:
            # Populate A_MATCHED channel from p_n > 0 for exact _apply_dead_scan_veto compatibility
            ann_proxy = torch.zeros((*pv_in.shape, A_MATCHED + 1), dtype=torch.float32, device=dev)
            ann_proxy[..., A_MATCHED] = ((p_n > 0) & pv_in).float()
            pv_in, sv_in, se_in = _apply_dead_scan_veto(
                w_in,
                pv_in,
                scan_idx,
                sv_in,
                se_in,
                ann_proxy,
                min_expl=self.tc_cfg.dead_scan_min_expl,
                good_thresh=self.tc_cfg.dead_scan_good_thresh,
            )

        spec_fn = self._compiled_spec if self._compiled_spec is not None else self.spec
        qp, _, _, _, _ = spec_fn(
            p_mz,
            pmz,
            w_in,
            pv_in,
            scan_idx,
            adduct,
            polarity,
            ce,
            sv_in,
            s_add,
            s_pol,
            s_ce,
            se_in,
            s_prec_iso=None,
        )
        return qp, pv_in


def apply_analog_dropout(
    evidence: dict[str, torch.Tensor],
    drop_prob: float,
    pad_id: int,
    *,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Randomly mask out all analog slots (`c_tok -> pad_id`, `p_analog -> 0.0`) per row with probability `drop_prob`.

    Zero CPU-GPU sync: always executes vectorized `torch.where` on-device.
    Returns a shallow copy of `evidence` with masked `c_tok` and `p_analog` when active.
    """
    if drop_prob <= 0.0 or "c_tok" not in evidence:
        return evidence
    c_tok = evidence["c_tok"]
    B_ctx = c_tok.shape[0]
    if drop_prob >= 1.0:
        drop_mask = torch.ones(B_ctx, dtype=torch.bool, device=c_tok.device)
    else:
        r = torch.rand((B_ctx,), device=c_tok.device, generator=generator)
        drop_mask = r < float(drop_prob)
    out = dict(evidence)
    out["c_tok"] = torch.where(drop_mask[:, None, None], pad_id, c_tok)
    if "p_analog" in evidence:
        out["p_analog"] = torch.where(drop_mask[:, None, None, None], 0.0, evidence["p_analog"])
    return out


class SpecGenWriter(Writer):
    """`Writer` extended with `SpecUniMemoryAdapter` for frozen `SpecUni v7-arch` peak conditioning."""

    def __init__(self, config: WriterConfig, vocab: Vocab, *, d_specuni: int = 384):
        super().__init__(config, vocab)
        self.vocab = vocab
        self.d_specuni = int(d_specuni)
        self.specuni_adapter = SpecUniMemoryAdapter(d_spec=self.d_specuni, d_writer=config.d)

    def prior_logits(self, tokens: torch.Tensor, formula: torch.Tensor) -> torch.Tensor:
        """Pure formula-conditioned sequence logits (Stage 1 prior pretraining)."""
        memory, mask = self.encode_formula(formula)
        tokens = tokens.long()
        remaining = self.heavy(formula)[:, None] - self.token_atoms[tokens].cumsum(1)
        return self.decode(tokens, remaining, memory, mask)

    def specuni_extra_memory(
        self,
        specuni_qp: torch.Tensor | None,
        specuni_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if specuni_qp is None:
            return None, None
        extra_mem = self.specuni_adapter(specuni_qp, specuni_mask)
        extra_mk = (
            specuni_mask.bool()
            if specuni_mask is not None
            else torch.ones(specuni_qp.shape[:2], dtype=torch.bool, device=specuni_qp.device)
        )
        return extra_mem, extra_mk

    def forward_with_specuni(
        self,
        tokens: torch.Tensor,
        formula: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        *,
        specuni_qp: torch.Tensor | None = None,
        specuni_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        extra_mem, extra_mk = self.specuni_extra_memory(specuni_qp, specuni_mask)
        return self.forward(tokens, formula, evidence, extra_memory=extra_mem, extra_mask=extra_mk)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        *,
        device: torch.device | str = "cpu",
        d_specuni: int = 384,
    ) -> tuple[SpecGenWriter, dict]:
        """Load either a `SpecGenWriter` or legacy `Writer` (`analog_v5_24k`) checkpoint."""
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = config_of(state["config"])
        vocab = Vocab(tuple(state["vocab"]))
        model = cls(cfg, vocab, d_specuni=int(state.get("d_specuni", d_specuni)))
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        # Only specuni_adapter keys are allowed to be missing (when warm-starting from Writer)
        bad_missing = [k for k in missing if not k.startswith("specuni_adapter.")]
        if bad_missing or unexpected:
            raise ValueError(f"Checkpoint mismatch loading {ckpt_path}: {bad_missing=} {unexpected=}")
        return model.to(device), state


def build_v4_clean_wpack_filter(
    data_root: Path,
    pack: WriterPack,
    an_store_dir: Path,
    *,
    save_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build strictly V4-clean `(mols, off, rows)` filter over `WriterPack` real MS/MS owners & scans.

    Enforces the union of `casmi.treecross.bienc._build_strict_v4_blocked` (W1, NP500, H1, z_np,
    CLEAN_SERIES, Omni-V4 blocked keys/owners/copy scans) AND `collect_specgen_forbidden_keys`
    (never touching sealed H2), and verifies 0 overlap via `assert_zero_exposure`.
    """
    import pyarrow.parquet as pq

    from casmi.treecross.bienc import _build_strict_v4_blocked

    blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, blk_receipt = _build_strict_v4_blocked(data_root)
    forb_sources = collect_specgen_forbidden_keys(data_root, pack, an_store_dir)
    forb_sources["strict_v4_blocked_keys"] = set(blocked_keys)
    all_forb_keys: set[str] = set()
    for ks in forb_sources.values():
        all_forb_keys |= ks

    mols_pq = pq.read_table(pack.path / "molecules.parquet", columns=["mol_id", "key", "e180"])
    m_mids = mols_pq["mol_id"].to_numpy()
    m_keys = mols_pq["key"].to_pylist()
    m_e180 = mols_pq["e180"].to_numpy()
    n_mols_total = len(m_keys)

    sp_ids = pq.read_table(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    s_role = np.asarray(pack.s_role)
    s_mol = np.asarray(pack.s_mol)
    spelled = np.diff(np.asarray(pack.m_sp)) > 0

    mol_ok = np.fromiter(
        (
            bool(spelled[i]) and (int(m_mids[i]) not in blocked_owners) and (m_keys[i] not in all_forb_keys)
            for i in range(n_mols_total)
        ),
        dtype=np.bool_,
        count=n_mols_total,
    )

    sp_ok = ((s_role & ROLE_TRAIN) > 0) & mol_ok[s_mol]
    if cs_spec_mask is not None:
        in_rng = (sp_ids >= 0) & (sp_ids < len(cs_spec_mask))
        bad_cs = np.zeros(len(sp_ids), dtype=np.bool_)
        bad_cs[in_rng] = np.asarray(cs_spec_mask, dtype=np.bool_)[sp_ids[in_rng]]
        sp_ok &= ~bad_cs
    if v4_copy_scans is not None and len(v4_copy_scans) > 0:
        vc_set = {int(x) for x in v4_copy_scans}
        bad_vc = np.fromiter((int(x) in vc_set for x in sp_ids), dtype=np.bool_, count=len(sp_ids))
        sp_ok &= ~bad_vc

    rows = np.flatnonzero(sp_ok)
    mol = s_mol[rows]
    order = np.argsort(mol, kind="stable")
    clean_mols, starts = np.unique(mol[order], return_index=True)
    clean_rows = rows[order].astype(np.int64, copy=False)
    clean_off = np.concatenate([starts, [len(order)]]).astype(np.int64)
    clean_mols = clean_mols.astype(np.int64, copy=False)

    # Strict zero-exposure assertion across EVERY forbidden source
    clean_keys = [m_keys[int(m)] for m in clean_mols.tolist()]
    overlap_counts = assert_zero_exposure(clean_keys, forb_sources)

    sp_idx = np.asarray(pack.m_sp)[clean_mols]
    lens = np.asarray(pack.sp_off)[sp_idx + 1] - np.asarray(pack.sp_off)[sp_idx]
    audit = {
        "n_clean_owners": int(len(clean_mols)),
        "n_clean_scans": int(len(clean_rows)),
        "n_e180_owners": int(m_e180[clean_mols].sum()),
        "n_non_e180_owners": int((~m_e180[clean_mols]).sum()),
        "bucket_counts": {
            "b56": int((lens <= 56).sum()),
            "b88": int(((lens > 56) & (lens <= 88)).sum()),
            "b162": int(((lens > 88) & (lens <= 162)).sum()),
        },
        "overlap_counts": overlap_counts,
        "blocked_keys_sha256": blk_receipt.get("blocked_keys_sha256", ""),
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_path, mols=clean_mols, off=clean_off, rows=clean_rows)
    return clean_mols, clean_off, clean_rows, audit


class V4CleanBatches(Batches):
    """`Batches` subclass restricted to strictly V4-clean real MS/MS owners & scans, with in-worker Open-NP replay.

    Performing the Open-NP `alone` replacement inside the DataLoader worker keeps the returned flat uint8
    buffer 100% pinned for zero-copy async H2D transfer and eliminates CPU work in the main training loop.
    """

    def __init__(
        self,
        *args,
        v4_filter_path: Path | None = None,
        open_np_corpus_path: Path | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.v4_filter_path = Path(v4_filter_path) if v4_filter_path is not None else None
        self.open_np_corpus_path = Path(open_np_corpus_path) if open_np_corpus_path is not None else None
        self._open_np: OpenNPCorpus | None = None

    def __getstate__(self) -> dict:
        st = super().__getstate__()
        st["v4_filter_path"] = self.v4_filter_path
        st["open_np_corpus_path"] = self.open_np_corpus_path
        st["_open_np"] = None
        return st

    def _prepare(self) -> None:
        super()._prepare()
        if self.v4_filter_path is not None:
            fz = np.load(self.v4_filter_path)
            self.mols = np.asarray(fz["mols"], dtype=np.int64)
            self.off = np.asarray(fz["off"], dtype=np.int64)
            self.rows = np.asarray(fz["rows"], dtype=np.int64)
            e180 = self.pack.molecules["e180"].to_numpy()[self.mols]
            g_e180, g_pub = np.flatnonzero(e180), np.flatnonzero(~e180)
            if len(g_e180) > 0 and len(g_pub) > 0:
                self.groups = [g_e180, g_pub]
            else:
                only = np.arange(len(self.mols))
                self.groups = [only, only]
            self.query_p = query_buckets(self.m_sp, self.sp_off, self.canonical, self.mols, self.groups, self.buckets)
            share = self.query_p / np.array([b.queries for b in self.buckets])
            self.bucket_p = share / share.sum()
            if (
                self.min_bucket2_p > 0.0
                and len(self.bucket_p) >= 3
                and self.query_p[2] > 0.0
                and self.bucket_p[2] < self.min_bucket2_p
            ):
                p2 = float(self.min_bucket2_p)
                p1 = max(float(self.bucket_p[1]), min(0.25, 1.0 - p2 - 0.50))
                p0 = max(0.05, 1.0 - p1 - p2)
                bp = np.array([p0, p1, p2], dtype=np.float64)
                self.bucket_p = bp / bp.sum()
            if self.synth is not None:
                n_focus = np.array([len(rows) for rows in self.synth_focus])
                self.focus_p = focus_shares(
                    self.focus_share, self.bucket_p, np.array([b.synth for b in self.buckets]), n_focus
                )
        if self.open_np_corpus_path is not None:
            self._open_np = OpenNPCorpus(self.open_np_corpus_path)

    def batch(self, n: int) -> tuple[int, torch.Tensor]:
        b, raw = super().batch(n)
        if self._open_np is not None:
            bucket = self.buckets[b]
            if bucket.alone > 0 and bucket.length in self._open_np.buckets:
                v = self.shapes[b].views(raw.numpy())
                rng_np = np.random.default_rng([self.seed, 99, n])
                op_tok, op_frm = self._open_np.sample_bucket(bucket.length, bucket.alone, rng_np, pad_id=self.pad)
                v["tokens"][bucket.evidence :] = op_tok
                v["formula"][bucket.evidence :] = op_frm
        return b, raw


_NP_TO_TORCH_DTYPE = {
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.int16): torch.int16,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.float32): torch.float32,
}


def gpu_buf_views(gpu_buf: torch.Tensor, layout_spec: dict) -> dict[str, torch.Tensor]:
    """Zero-copy tensor views from a single contiguous flat uint8 batch buffer."""
    out: dict[str, torch.Tensor] = {}
    for name, (dt, shape, off) in layout_spec.items():
        ndt = np.dtype(dt)
        td = _NP_TO_TORCH_DTYPE[ndt]
        nbytes = int(np.prod(shape)) * ndt.itemsize
        out[name] = gpu_buf[off : off + nbytes].view(td).view(shape)
    return out


def compute_specgen_v2_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
    *,
    eps: float = 0.0,
    tokens: torch.Tensor | None = None,
    formula: torch.Tensor | None = None,
    vocab: Vocab | None = None,
) -> torch.Tensor:
    """Fused hard cross-entropy when `eps == 0.0` (zero grammar-mask overhead), else grammar-smoothed NLL."""
    if eps <= 0.0:
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=pad_id,
        )
    from casmi.writer.dpo import compute_grammar_valid_masks, grammar_smoothed_nll_loss

    assert tokens is not None and formula is not None and vocab is not None
    valid_mask = compute_grammar_valid_masks(tokens, formula, vocab)
    return grammar_smoothed_nll_loss(logits, targets, valid_mask, pad_id, eps=eps)
