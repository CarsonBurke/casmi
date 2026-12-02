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
from torch import nn

import casmi.holdout
from casmi.aligned.pack import WriterPack
from casmi.aligned.writer import ABSENT, Writer, WriterConfig, config_of
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import A_MATCHED
from casmi.treecross.model import (
    MultiScanBagEncoder,
    _apply_dead_scan_veto,
    _apply_soft_grass_and_energy,
)
from casmi.writer.dpo import assert_zero_exposure, collect_v4_forbidden_keys

DEFAULT_SPECUNI_V7 = Path("runs/specuni/v7_arch_rag6ep/ema_stage2b.pt")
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


class SpecUniTrunkWrapper(nn.Module):
    """Frozen `SpecUni v7-arch` `MultiScanBagEncoder` wrapper operating directly on `Writer` evidence tensors."""

    def __init__(self, ckpt_path: Path = DEFAULT_SPECUNI_V7, *, p_max: int = 160):
        super().__init__()
        self.p_max = int(p_max)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_d = dict(raw["config"])
        self.adducts: tuple[str, ...] = tuple(cfg_d["adducts"])
        # Polarity encoding matching casmi.specuni.data: 0=pad, 1=neg (-), 2=pos (+)
        pol = [2 if a.endswith("+") else 1 for a in self.adducts]
        self.register_buffer("adduct_pol", torch.tensor(pol, dtype=torch.long), persistent=False)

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

    @torch.no_grad()
    def encode_writer_evidence(
        self,
        evidence: dict[str, torch.Tensor],
        *,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a `Writer` evidence dict into frozen `SpecUni v7-arch` peak tokens `(qp, pv_in)`.

        Micro-chunks along batch dim (`chunk_size=64`) to keep `NeutralLossPairBias` VRAM < 0.5 GiB.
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

        peak_valid = p_slot != ABSENT
        # Select top-P valid peaks by weight (preserving m/z order via stable sort on masked weight)
        if T > P:
            score = torch.where(peak_valid, p_w, torch.full_like(p_w, -1.0))
            _, top_idx = torch.topk(score, k=P, dim=1, largest=True, sorted=False)
            top_idx, _ = torch.sort(top_idx, dim=1)
            p_slot = p_slot.gather(1, top_idx)
            p_mz = p_mz.gather(1, top_idx)
            p_w = p_w.gather(1, top_idx)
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
        w_in = torch.where(peak_valid, p_w.clamp(min=0.0), torch.zeros_like(p_w))
        w_in, s_energy = _apply_soft_grass_and_energy(
            p_mz, pmz, w_in, peak_valid, scan_idx, s_valid, self.tc_cfg.cross_grass_tau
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

        qp, _, _, _, _ = self.spec(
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

    Returns a shallow copy of `evidence` with cloned `c_tok` and `p_analog` when active.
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
    if not bool(drop_mask.any()):
        return evidence
    out = dict(evidence)
    out["c_tok"] = torch.where(drop_mask[:, None, None], pad_id, c_tok)
    if "p_analog" in evidence:
        out["p_analog"] = torch.where(drop_mask[:, None, None, None], 0.0, evidence["p_analog"])
    return out


class SpecGenWriter(Writer):
    """`Writer` extended with `SpecUniMemoryAdapter` for frozen `SpecUni v7-arch` peak conditioning."""

    def __init__(self, config: WriterConfig, vocab: Vocab, *, d_specuni: int = 384):
        super().__init__(config, vocab)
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
