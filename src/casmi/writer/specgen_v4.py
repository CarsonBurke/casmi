"""SpecGen v4: Analog-Conditioned De Novo Generator (`SpecEmbed-ANN v2` 380k V4-Clean Donors).

Extends `SpecGenWriter` (`Writer` + frozen `SpecUni` `MultiScanBagEncoder` + `SpecUniMemoryAdapter`)
with:
  1. `SpecEmbedDonorStore`: memory-mapped strictly V4-clean `~380k`-key `data/library_open_v2`
     donor bank (0 overlap across all 9 forbidden sets, NEVER touching sealed `H2`, strict
     `ik14_donor != ik14_target` masking) carrying stereo-free canonical SMILES tokens, exact
     formulas, carrier-class ModiFinder peaks, and L2-normalized `SpecEmbed-ANN v2` FP16 embeddings.
  2. `SpecEmbedDonorAdapter`: zero-initialized residual conditioning module (`~0.95M` params)
     producing:
       - `(1 + K)` gated summary/edit tokens (`z_query`, per-donor `[z_d, z_q*z_d, z_q-z_d, cos_sim,
         cos_margin, delta_M]`) concatenated into decoder `extra_memory` (attended by all 8 layers),
       - per-donor `ctx_hdr_delta` injected into `Writer.encode_context` donor headers (feeding the
         2-layer bidirectional SMILES `ctx_encoder` and decoder layers 1/3/5/7 `ctx_attn`).
     Exact `0.0` output at step 0 guarantees exact `SpecGen v2 best.pt` parity before fine-tuning.
  3. `V4AnalogBatches`: single-DMA pinned `uint8` flat-buffer training stream giving 100% of
     strictly V4-clean real MS/MS queries their top-`K=4` `SpecEmbed-ANN v2` donors (before on-GPU
     `p_drop=0.35` donor dropout + rank jitter + 15% near-mass hard-negative distractor swap),
     paired with heavy-NP synth de novo rows and `644k` Open-NP formula-prior replay.

ZERO DPO, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

from casmi.aligned.analog_store import (
    calc_carrier_cos,
    fill_decoy_absent,
    fill_peak_analog,
)
from casmi.aligned.wdata import Bucket
from casmi.aligned.writer import (
    ABSENT,
    N_ELEMENTS,
    MassFeatures,
    WriterConfig,
    c_feat_dim,
    config_of,
    context_len,
    evidence_fields,
)
from casmi.batchbuf import layout as buf_layout
from casmi.batchbuf import views as buf_views
from casmi.chem import ELEMENT_MASSES
from casmi.denovo.tokens import Vocab
from casmi.writer.specgen import SpecGenWriter, V4CleanBatches

DEFAULT_SPECGEN_V2_BEST = Path("data/tmp/specgen_v2_20261201/train/best.pt")
DEFAULT_SPECEMBED_V2_CKPT = Path("runs/analogs/specembed_ann_v2/best.pt")
DEFAULT_SPECEMBED_V2_CACHE = Path("data/cache/specembed_ann_v2_library_open_v2")
DEFAULT_LIBRARY_OPEN_V2 = Path("data/library_open_v2")
DEFAULT_DONOR_STORE = Path("data/tmp/specgen_v4_analog_20261203/donor_store")

# Canonical inference-only SpecEmbedDonorStore file manifest (single source of truth
# shared by `build_kaggle_v10.py` staging and `release_gate.py` verification).
SPECGEN_DONOR_STORE_INFER_FILES: tuple[str, ...] = (
    "meta.json",
    "adduct_carrier.npy",
    "donor_cc_mz.npy",
    "donor_cc_off.npy",
    "donor_cc_w.npy",
    "donor_emb.npy",
    "donor_formula.npy",
    "donor_keys.parquet",
    "donor_len.npy",
    "donor_mass.npy",
    "donor_tok.npy",
    "donor_tok_off.npy",
)

# Capped Bucket-2 real query count (24 vs v2's 48) prevents post-step-500 heavy-owner memorization
# while keeping peak VRAM <= 11.5 GiB (fitting cleanly in a 12G VRAM slot for high-concurrency scheduling).
SPECGEN_V4_BUCKETS = (
    Bucket(56, 128, 64, 64),
    Bucket(88, 80, 40, 40),
    Bucket(162, 24, 32, 32),
)


class SpecEmbedDonorStore:
    """Memory-mapped strictly V4-clean `data/library_open_v2` donor store with `SpecEmbed-ANN v2` retrieval."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.d_emb = int(self.meta["d_emb"])
        self.n_donors = int(self.meta["n_donors"])
        self.k_train = int(self.meta["k_retrieve"])

        self.adduct_carrier = np.load(self.path / "adduct_carrier.npy")
        self.donor_tok = np.load(self.path / "donor_tok.npy", mmap_mode="r")
        self.donor_tok_off = np.load(self.path / "donor_tok_off.npy", mmap_mode="r")
        self.donor_len = np.load(self.path / "donor_len.npy", mmap_mode="r")
        self.donor_formula = np.load(self.path / "donor_formula.npy", mmap_mode="r")
        self.donor_mass = np.load(self.path / "donor_mass.npy", mmap_mode="r")
        self.donor_emb = np.load(self.path / "donor_emb.npy", mmap_mode="r")
        self.cc_off = np.load(self.path / "donor_cc_off.npy", mmap_mode="r")
        self.cc_mz = np.load(self.path / "donor_cc_mz.npy", mmap_mode="r")
        self.cc_w = np.load(self.path / "donor_cc_w.npy", mmap_mode="r")

        self.train_wpack_to_se = (
            np.load(p, mmap_mode="r") if (p := self.path / "train_wpack_to_se.npy").is_file() else None
        )
        self.train_nb = np.load(p, mmap_mode="r") if (p := self.path / "train_nb.npy").is_file() else None
        self.train_sim = np.load(p, mmap_mode="r") if (p := self.path / "train_sim.npy").is_file() else None

        # Mass-sorted donor index for O(log N) near-mass hard-negative distractor sampling during training
        masses = np.asarray(self.donor_mass, dtype=np.float64)
        ord_m = np.argsort(masses, kind="mergesort")
        self.donors_by_mass = ord_m.astype(np.int32)
        self.donor_mass_sorted = masses[ord_m]
        self._donor_keys: list[str] | None = None

        for arr in (self.donor_tok, self.donor_emb, self.cc_mz, self.cc_w, self.train_nb, self.train_sim):
            if arr is None:
                continue
            with contextlib.suppress(Exception):
                os.posix_fadvise(arr._mmap.fileno(), 0, 0, os.POSIX_FADV_RANDOM)

    @property
    def donor_keys(self) -> list[str]:
        if self._donor_keys is None:
            self._donor_keys = pl.read_parquet(self.path / "donor_keys.parquet", columns=["key"])["key"].to_list()
        return self._donor_keys

    def load_eval_panel(self, panel_name: str, qids: np.ndarray) -> dict[str, np.ndarray]:
        """Load precomputed strictly V4-clean `SpecEmbed-ANN v2` query embeddings & top-K donors aligned to `qids`."""
        npz_path = self.path / f"eval_{panel_name}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing eval donor file: {npz_path}")
        d = np.load(npz_path)
        src_qids = np.asarray(d["qids"], dtype=np.int64)
        src_qemb = np.asarray(d["q_emb"], dtype=np.float32)
        src_nb = np.asarray(d["nb"], dtype=np.int32)
        src_sim = np.asarray(d["sim"], dtype=np.float32)

        qid_to_row = {int(q): i for i, q in enumerate(src_qids.tolist())}
        n = len(qids)
        k = src_nb.shape[1]
        q_emb = np.zeros((n, self.d_emb), dtype=np.float32)
        q_valid = np.zeros(n, dtype=np.bool_)
        nb = np.full((n, k), -1, dtype=np.int32)
        sim = np.zeros((n, k), dtype=np.float32)
        for i, q in enumerate(np.asarray(qids, dtype=np.int64).tolist()):
            idx = qid_to_row.get(int(q))
            if idx is not None:
                q_emb[i] = src_qemb[idx]
                q_valid[i] = bool(np.linalg.norm(q_emb[i]) > 1e-3)
                nb[i] = src_nb[idx]
                sim[i] = src_sim[idx]
        return {"q_emb": q_emb, "q_valid": q_valid, "nb": nb, "sim": sim}


def fill_se_donor_slots(
    v: dict[str, np.ndarray],
    ctx_i: int,
    ev_i: int,
    q_mass: float,
    q_emb: np.ndarray | None,
    donor_ids: np.ndarray,
    donor_sims: np.ndarray,
    store: SpecEmbedDonorStore,
    *,
    slot_kind: float = 0.0,
) -> None:
    """Populate batch context row `ctx_i` (aligned to evidence row `ev_i`) with up to `K` `SpecEmbed-ANN v2` donors.

    Fills BOTH:
      - `Writer.encode_context` fields: `c_idx`, `c_tok`, `c_formula`, `c_feat` (6 scalars), `p_analog`
        (exact ModiFinder carrier-class direct + precursor-shifted peak matches & `frac_decoy_absent`), AND
      - `SpecEmbedDonorAdapter` fields: `se_q`, `se_q_valid`, `se_d`, `se_sim`, `se_dm`, `se_d_valid`.
    """
    v["c_idx"][ctx_i] = ev_i
    if q_emb is not None and float(np.linalg.norm(q_emb)) > 1e-3:
        v["se_q"][ctx_i] = q_emb.astype(np.float32, copy=False)
        v["se_q_valid"][ctx_i] = 1
    else:
        v["se_q"][ctx_i] = 0.0
        v["se_q_valid"][ctx_i] = 0

    K = v["c_tok"].shape[1]
    la = v["c_tok"].shape[2]
    is_v2 = v["c_feat"].shape[-1] >= 6
    chosen = np.full(K, -1, np.int64)
    chosen_masses = np.zeros(K, np.float64)

    r = 0
    for idx in range(len(donor_ids)):
        if r >= K:
            break
        d_id = int(donor_ids[idx])
        if d_id < 0 or d_id >= store.n_donors:
            continue
        a = int(store.donor_tok_off[d_id])
        b = int(store.donor_tok_off[d_id + 1])
        ln = b - a
        if ln <= 0 or ln > la:
            continue
        sim_val = float(donor_sims[idx])
        d_mass = float(store.donor_mass[d_id])

        v["c_tok"][ctx_i, r, :ln] = store.donor_tok[a:b]
        v["c_formula"][ctx_i, r] = store.donor_formula[d_id]
        v["c_feat"][ctx_i, r, 0] = sim_val
        v["c_feat"][ctx_i, r, 1] = sim_val
        if is_v2:
            v["c_feat"][ctx_i, r, 5] = slot_kind

        v["se_d"][ctx_i, r] = np.asarray(store.donor_emb[d_id], dtype=np.float32)
        v["se_sim"][ctx_i, r] = sim_val
        v["se_dm"][ctx_i, r] = float(q_mass - d_mass)
        v["se_d_valid"][ctx_i, r] = 1

        chosen[r] = d_id
        chosen_masses[r] = d_mass
        r += 1

    if not (chosen >= 0).any():
        return

    q_peaks = int((v["p_slot"][ev_i] != ABSENT).sum())
    if q_peaks <= 0:
        return

    fill_peak_analog(
        ev_i,
        ctx_i,
        q_peaks,
        v["p_slot"],
        v["p_mz"],
        v["p_w"],
        v["s_adduct"],
        store.adduct_carrier,
        q_mass,
        chosen,
        chosen_masses,
        store.cc_off,
        store.cc_mz,
        store.cc_w,
        v["p_analog"],
        v["c_feat"][:, :, 2:4],
    )
    if is_v2:
        fill_decoy_absent(
            ev_i,
            ctx_i,
            q_peaks,
            v["p_slot"],
            v["p_mz"],
            v["s_adduct"],
            store.adduct_carrier,
            q_mass,
            chosen,
            chosen_masses,
            store.cc_off,
            store.cc_mz,
            store.cc_w,
            v["c_feat"][:, :, 4],
        )
    # Populate slot 1 of c_feat with exact carrier cosine alongside SpecEmbed-ANN v2 cosine in slot 0
    for slot_r in range(K):
        d_id = int(chosen[slot_r])
        if d_id >= 0:
            v["c_feat"][ctx_i, slot_r, 1] = float(
                calc_carrier_cos(
                    ev_i,
                    q_peaks,
                    v["p_slot"],
                    v["p_mz"],
                    v["p_w"],
                    v["s_adduct"],
                    store.adduct_carrier,
                    d_id,
                    store.cc_off,
                    store.cc_mz,
                    store.cc_w,
                )
            )


def fill_se_context_chunk(
    rows: dict[str, np.ndarray],
    config: WriterConfig,
    formulas: np.ndarray,
    store: SpecEmbedDonorStore,
    q_embs: np.ndarray,
    nb_arr: np.ndarray,
    sim_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build all context + `SpecEmbedDonorAdapter` numpy arrays for an eval or RL batch of size `n`."""
    n = len(formulas)
    K = config.context
    la = context_len(config.max_len)
    ctx = {
        "c_idx": np.arange(n, dtype=np.int64),
        "c_tok": np.full((n, K, la), config.pad, dtype=np.uint8),
        "c_formula": np.zeros((n, K, formulas.shape[1]), dtype=np.int16),
        "c_feat": np.zeros((n, K, c_feat_dim(config)), dtype=np.float32),
        "p_analog": np.zeros((n, config.peaks, K, 4), dtype=np.float32),
        "se_q": np.zeros((n, store.d_emb), dtype=np.float32),
        "se_q_valid": np.zeros((n,), dtype=np.uint8),
        "se_d": np.zeros((n, K, store.d_emb), dtype=np.float32),
        "se_sim": np.zeros((n, K), dtype=np.float32),
        "se_dm": np.zeros((n, K), dtype=np.float32),
        "se_d_valid": np.zeros((n, K), dtype=np.uint8),
    }
    v = {**rows, **ctx}
    el_mass = np.asarray(ELEMENT_MASSES, dtype=np.float64)
    for i in range(n):
        q_mass = float(formulas[i].astype(np.float64) @ el_mass)
        fill_se_donor_slots(v, i, i, q_mass, q_embs[i], nb_arr[i], sim_arr[i], store)
    return ctx


def apply_se_donor_dropout(
    evidence: dict[str, torch.Tensor],
    drop_prob: float,
    pad_id: int,
    *,
    q_drop_prob: float = 0.0,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Zero-sync on-GPU donor dropout masking BOTH `Writer` context (`c_tok`, `p_analog`) and `SpecEmbed` donors.

    Keeps `se_q` intact unless `q_drop_prob > 0.0` (so zero-analog novel molecules still leverage query `z_se`).
    """
    if (drop_prob <= 0.0 and q_drop_prob <= 0.0) or "c_tok" not in evidence:
        return evidence
    c_tok = evidence["c_tok"]
    B_ctx = c_tok.shape[0]
    dev = c_tok.device
    out = dict(evidence)

    if drop_prob > 0.0:
        if drop_prob >= 1.0:
            drop_mask = torch.ones(B_ctx, dtype=torch.bool, device=dev)
        else:
            drop_mask = torch.rand((B_ctx,), device=dev, generator=generator) < float(drop_prob)
        out["c_tok"] = torch.where(drop_mask[:, None, None], pad_id, c_tok)
        if "p_analog" in out:
            out["p_analog"] = torch.where(drop_mask[:, None, None, None], 0.0, out["p_analog"])
        if "se_d" in out:
            out["se_d"] = torch.where(drop_mask[:, None, None], 0.0, out["se_d"])
        if "se_sim" in out:
            out["se_sim"] = torch.where(drop_mask[:, None], 0.0, out["se_sim"])
        if "se_dm" in out:
            out["se_dm"] = torch.where(drop_mask[:, None], 0.0, out["se_dm"])
        if "se_d_valid" in out:
            out["se_d_valid"] = torch.where(
                drop_mask[:, None], torch.zeros_like(out["se_d_valid"]), out["se_d_valid"]
            )

    if q_drop_prob > 0.0 and "se_q_valid" in out:
        if q_drop_prob >= 1.0:
            q_drop = torch.ones(B_ctx, dtype=torch.bool, device=dev)
        else:
            q_drop = torch.rand((B_ctx,), device=dev, generator=generator) < float(q_drop_prob)
        out["se_q_valid"] = torch.where(q_drop, torch.zeros_like(out["se_q_valid"]), out["se_q_valid"])
        if "se_q" in out:
            out["se_q"] = torch.where(q_drop[:, None], 0.0, out["se_q"])
    return out


class SpecEmbedDonorAdapter(nn.Module):
    """Zero-initialized residual conditioning branch for `SpecEmbed-ANN v2` query & top-K donor embeddings.

    Outputs:
      - `extra_mem`: `(B, 1 + K, d_writer)` zero-init gated memory tokens appended to `extra_memory`
        (token 0 = query `z_se`; tokens 1..K = donor `[z_d, z_q*z_d, z_q-z_d, cos_sim, margin, delta_M]`)
      - `extra_mask`: `(B, 1 + K)` bool validity mask
      - `ctx_hdr_delta`: `(B, K, d_ctx)` zero-init gated residual added to `Writer.encode_context` headers.

    Exact zero output at initialization (`gate_q = gate_d = gate_ctx = 0`) ensures step-0 parity with
    `SpecGen v2 best.pt` while preserving clean non-zero first-step gradients on all three gates.
    """

    def __init__(self, d_se: int = 256, d_writer: int = 512, d_ctx: int = 256, n_slots: int = 4, dm_bands: int = 16):
        super().__init__()
        self.d_se = int(d_se)
        self.d_writer = int(d_writer)
        self.d_ctx = int(d_ctx)
        self.n_slots = int(n_slots)

        self.dm_mass = MassFeatures(dm_bands, shortest=0.01, longest=1000.0)
        self.q_proj = nn.Linear(self.d_se, self.d_writer)
        self.q_norm = nn.LayerNorm(self.d_writer)
        self.gate_q = nn.Parameter(torch.zeros(self.d_writer))

        # Per-donor features: z_d (d_se) + z_q*z_d (d_se) + z_q-z_d (d_se) + [sim, margin, log|dm|, sign(dm)] + dm_fourier
        d_in = 3 * self.d_se + 4 + 2 * dm_bands
        self.d_mlp = nn.Sequential(
            nn.Linear(d_in, self.d_writer),
            nn.SiLU(),
            nn.Linear(self.d_writer, self.d_writer),
        )
        self.d_slot = nn.Embedding(self.n_slots, self.d_writer)
        nn.init.normal_(self.d_slot.weight, std=self.d_writer**-0.5)
        self.d_norm = nn.LayerNorm(self.d_writer)
        self.gate_d = nn.Parameter(torch.zeros(self.d_writer))

        self.ctx_proj = nn.Linear(self.d_writer, self.d_ctx)
        self.ctx_norm = nn.LayerNorm(self.d_ctx)
        self.gate_ctx = nn.Parameter(torch.zeros(self.d_ctx))

    def forward(
        self,
        se_q: torch.Tensor,
        se_q_valid: torch.Tensor,
        se_d: torch.Tensor,
        se_sim: torch.Tensor,
        se_dm: torch.Tensor,
        se_d_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, _ = se_d.shape
        q_ok = se_q_valid.bool()
        d_ok = se_d_valid.bool()

        # Query global SpecEmbed token
        q_h = self.q_norm(self.q_proj(se_q))
        q_tok = (q_h * self.gate_q.to(q_h.dtype)) * q_ok[:, None].to(q_h.dtype)

        # Per-donor interaction & edit-direction tokens
        q_exp = se_q[:, None, :].expand(B, K, self.d_se)
        q_prod = q_exp * se_d
        q_diff = q_exp - se_d
        sim_f = se_sim.float()
        top_sim = sim_f[:, :1]
        margin = sim_f - top_sim
        dm_f = se_dm.float()
        dm_abs = dm_f.abs()
        dm_log = torch.log1p(dm_abs) / 6.0
        dm_sgn = dm_f.sign()
        dm_fourier = self.dm_mass(dm_abs)

        d_in = torch.cat(
            [
                se_d,
                q_prod,
                q_diff,
                sim_f.to(se_d.dtype).unsqueeze(-1),
                margin.to(se_d.dtype).unsqueeze(-1),
                dm_log.to(se_d.dtype).unsqueeze(-1),
                dm_sgn.to(se_d.dtype).unsqueeze(-1),
                dm_fourier.to(se_d.dtype),
            ],
            dim=-1,
        )
        d_raw = self.d_mlp(d_in) + self.d_slot.weight[None, :K, :]
        d_h = self.d_norm(d_raw)
        d_mask_f = d_ok[..., None].to(d_h.dtype)
        d_tok = (d_h * self.gate_d.to(d_h.dtype)) * d_mask_f

        ctx_h = self.ctx_norm(self.ctx_proj(d_raw))
        ctx_hdr_delta = (ctx_h * self.gate_ctx.to(ctx_h.dtype)) * d_mask_f

        extra_mem = torch.cat([q_tok[:, None, :], d_tok], dim=1)  # (B, 1 + K, d_writer)
        extra_mask = torch.cat([q_ok[:, None], d_ok], dim=1)  # (B, 1 + K)
        return extra_mem, extra_mask, ctx_hdr_delta


class SpecGenWriterV4(SpecGenWriter):
    """`SpecGenWriter` extended with zero-init `SpecEmbedDonorAdapter` for `SpecEmbed-ANN v2` analog conditioning."""

    def __init__(self, config: WriterConfig, vocab: Vocab, *, d_specuni: int = 384, d_se: int = 256):
        super().__init__(config, vocab, d_specuni=d_specuni)
        self.d_se = int(d_se)
        self.se_adapter = SpecEmbedDonorAdapter(
            d_se=self.d_se,
            d_writer=config.d,
            d_ctx=max(1, self.d_ctx),
            n_slots=max(1, config.context),
        )

    def encode_v4(
        self,
        counts: torch.Tensor,
        ev_t: dict[str, torch.Tensor],
        ctx_t: dict[str, torch.Tensor] | None,
        qp: torch.Tensor | None,
        pv: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode `B` queries ONCE into `(mem_cond, mask_cond, ctx_mem, ctx_mask)` for RL or fast CUDA-graph decode."""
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
        """Teacher-forced logits for Stage-1 training (supports queries + synth + formula-only alone rows)."""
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
                se_extra_mem = F.pad(se_extra_mem, (0, 0, 0, 0, 0, pad_b))
                se_extra_mk = F.pad(se_extra_mk, (0, 0, 0, pad_b), value=False)
            memory = torch.cat((memory, se_extra_mem.to(memory.dtype)), dim=1)
            mask = torch.cat((mask, se_extra_mk.to(device=mask.device, dtype=torch.bool)), dim=1)

        if queries < tokens.shape[0]:
            alone, _ = self.encode_formula(formula[queries:])
            pad = memory.shape[1] - 1
            memory = torch.cat([memory, F.pad(alone, (0, 0, 0, pad))], 0)
            mask = torch.cat([mask, F.pad(mask.new_ones(alone.shape[0], 1), (0, pad))], 0)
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
    ) -> tuple[SpecGenWriterV4, dict]:
        """Load a `SpecGenWriterV4`, `SpecGenWriter` (v1/v2/v3), or legacy `Writer` checkpoint."""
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
            k for k in missing if not (k.startswith("specuni_adapter.") or k.startswith("se_adapter."))
        ]
        if bad_missing or unexpected:
            raise ValueError(f"Checkpoint mismatch loading {ckpt_path}: {bad_missing=} {unexpected=}")
        return model.to(device), state


@dataclass(frozen=True)
class V4AnalogShape:
    """Single flat uint8 buffer layout for `V4AnalogBatches` (100% real-query `SpecEmbed-ANN v2` context)."""

    bucket: Bucket
    config: WriterConfig
    d_se: int = 256

    def fields(self) -> dict:
        b, s, t, a = self.bucket.evidence, self.config.spectra, self.config.peaks, self.config.alts
        out = {
            "tokens": (np.uint8, (self.bucket.rows, self.bucket.length)),
            "formula": (np.int16, (self.bucket.rows, N_ELEMENTS)),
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
        }
        if self.config.lossless:
            out["p_sw"] = (np.float32, (b, t, s))
        if self.config.context > 0:
            bc = self.bucket.queries  # 100% of measured queries get SpecEmbed-ANN v2 donors!
            la = context_len(self.bucket.length)
            out |= {
                "c_idx": (np.int64, (bc,)),
                "p_analog": (np.float32, (bc, t, self.config.context, 4)),
                "c_tok": (np.uint8, (bc, self.config.context, la)),
                "c_formula": (np.int16, (bc, self.config.context, N_ELEMENTS)),
                "c_feat": (np.float32, (bc, self.config.context, c_feat_dim(self.config))),
                "se_q": (np.float32, (bc, self.d_se)),
                "se_q_valid": (np.uint8, (bc,)),
                "se_d": (np.float32, (bc, self.config.context, self.d_se)),
                "se_sim": (np.float32, (bc, self.config.context)),
                "se_dm": (np.float32, (bc, self.config.context)),
                "se_d_valid": (np.uint8, (bc, self.config.context)),
            }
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
        if "c_tok" in v:
            v["c_tok"][:] = pad
            v["c_idx"][:] = np.arange(len(v["c_idx"]), dtype=np.int64)
        return buf, v


class V4AnalogBatches(V4CleanBatches):
    """Strictly V4-clean real MS/MS + heavy-NP synth + Open-NP prior stream with `SpecEmbed-ANN v2` 380k donors.

    100% of measured real MS/MS rows receive their top-`K` `SpecEmbed-ANN v2` donors (strictly
    `ik14_donor != ik14_target` & 0 V4-forbidden overlap), with:
      - variable `k_draw` in `1..K` (weighted toward full `K=4`, 70% full K, 30% partial 1..K-1),
      - mild top-K rank jitter (`skip=0` 75%, `skip=1` 18%, `skip=2` 7%),
      - `distractor_prob` (`0.15`) per-slot near-mass (`+-30 Da`) hard-negative swap so the
        reliability gate & `SpecEmbedDonorAdapter` learn to trust high-match donors and reject bad ones.
    """

    def __init__(
        self,
        *args,
        donor_store_path: Path,
        distractor_prob: float = 0.15,
        **kwargs,
    ):
        # Disable legacy analog_store inside parent Batches (we populate SpecEmbed-v2 donors directly!)
        kwargs["analog_store"] = None
        kwargs["synth_analog"] = None
        kwargs["external_context"] = True
        super().__init__(*args, **kwargs)
        self.donor_store_path = Path(donor_store_path)
        self.distractor_prob = float(distractor_prob)
        self._donor_store: SpecEmbedDonorStore | None = None
        self.v4_shapes: tuple[V4AnalogShape, ...] = ()

    def __getstate__(self) -> dict:
        st = super().__getstate__()
        st["donor_store_path"] = self.donor_store_path
        st["distractor_prob"] = self.distractor_prob
        st["_donor_store"] = None
        st["v4_shapes"] = ()
        return st

    def _prepare(self) -> None:
        super()._prepare()
        self._donor_store = SpecEmbedDonorStore(self.donor_store_path)
        d_se = self._donor_store.d_emb
        self.v4_shapes = tuple(V4AnalogShape(b, self.config, d_se=d_se) for b in self.buckets)
        # Override parent's `shapes` so `super().batch(n)` allocates our exact flat V4 buffer!
        self.shapes = self.v4_shapes  # type: ignore[assignment]
        self._wpack_el_mass = np.asarray(ELEMENT_MASSES, dtype=np.float64)

    def batch(self, n: int) -> tuple[int, torch.Tensor]:
        # Let parent fill spectra, annotations, synth rows, and Open-NP alone rows into our V4AnalogShape buffer.
        b, raw = super().batch(n)
        assert self._donor_store is not None
        store = self._donor_store
        bucket = self.buckets[b]
        c = self.config
        if c.context <= 0 or bucket.queries <= 0:
            return b, raw

        # Recover the exact molecule indices `self.mols[js]` drawn by parent Batches for batch `n`!
        # Wait: rather than re-deriving `js`, we match directly via the deterministic RNG stream `(seed, 0, n, "queries")`
        # OR even cleaner: we look up directly from a lightweight subclass hook! Let's check how `Batches.batch` draws `js`.
        v = self.v4_shapes[b].views(raw.numpy())
        mols_q = self._last_query_mols
        ctx_rng = np.random.default_rng([self.seed, 404, n])
        la = v["c_tok"].shape[2]
        K = c.context

        for i in range(bucket.queries):
            mol = int(mols_q[i])
            se_idx = int(store.train_wpack_to_se[mol])
            q_emb = np.asarray(store.donor_emb[se_idx], dtype=np.float32) if se_idx >= 0 else None
            q_mass = float(self.m_formula[mol].astype(np.float64) @ self._wpack_el_mass)

            k_draw = K if ctx_rng.random() < 0.70 else int(ctx_rng.integers(1, K + 1))
            u_sk = ctx_rng.random()
            skip = 0 if u_sk < 0.75 else (1 if u_sk < 0.93 else 2)
            row_nb = store.train_nb[mol]
            row_sim = store.train_sim[mol]

            cand_d: list[int] = []
            cand_s: list[float] = []
            for idx in range(skip, len(row_nb)):
                d_id = int(row_nb[idx])
                if d_id < 0:
                    break
                if 0 < int(store.donor_len[d_id]) <= la:
                    cand_d.append(d_id)
                    cand_s.append(float(row_sim[idx]))
                    if len(cand_d) >= k_draw:
                        break

            sel_d = np.full(k_draw, -1, dtype=np.int64)
            sel_s = np.zeros(k_draw, dtype=np.float32)
            for r_i in range(k_draw):
                if r_i < len(cand_d) and ctx_rng.random() >= self.distractor_prob:
                    sel_d[r_i] = cand_d[r_i]
                    sel_s[r_i] = cand_s[r_i]
                else:
                    # Near-mass (+-30 Da) or uniform hard-negative distractor from clean 380k bank
                    if ctx_rng.random() < 0.50:
                        lo = int(np.searchsorted(store.donor_mass_sorted, q_mass - 30.0))
                        hi = int(np.searchsorted(store.donor_mass_sorted, q_mass + 30.0))
                        dm = (
                            int(store.donors_by_mass[ctx_rng.integers(lo, hi)])
                            if hi > lo
                            else int(ctx_rng.integers(store.n_donors))
                        )
                    else:
                        dm = int(ctx_rng.integers(store.n_donors))
                    if dm != se_idx and 0 < int(store.donor_len[dm]) <= la:
                        sel_d[r_i] = dm
                        if q_emb is not None:
                            sel_s[r_i] = float(np.dot(q_emb, np.asarray(store.donor_emb[dm], dtype=np.float32)))
                        else:
                            sel_s[r_i] = 0.0

            fill_se_donor_slots(v, i, i, q_mass, q_emb, sel_d, sel_s, store)
        return b, raw
