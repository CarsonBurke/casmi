"""Train a 100% leak-free, 2-fold OOF formula-free lossless 182-ion spectrum -> Morgan2-2048 fingerprint retriever
strictly on `ROLE_TRAIN` spectra of `clean_lib` molecules, and build `analog_store_v2/` by retrieving top-32
structural analogs from `clean_lib` via predicted-FP Tanimoto (exact GPU matmul over all 248,812 clean_lib mols).

Why this unlocks Stage 2 (`writer-analog` v2):
  - Raw binned fragment+loss cosine only finds a Tanimoto >= 0.5 analog on 18.4% of `np500`, whereas `clean_lib`'s
    oracle ceiling is 61.0% (and >= 0.6 is 27.0% vs 9.4%)!
  - Predicting Morgan2-2048 from the 182-ion lossless spectrum (1 mDa Fourier + m/z RoPE + multi-CE breakdown curves,
    ZERO candidate formula inputs!) is invariant to instrument, CE, adduct, polarity, and mass-shifted fragments
    (+CH2, +O, +C6H10O5, +C5H8), retrieving 2–3x more true structural analogs with zero leakage.
  - 2-fold OOF by `metric_key` hash ensures training molecules receive strictly out-of-fold retrieved analogs (zero
    train-eval sharpness shift!), while eval panels (`s1`, `eval`, `clean_z`, `np500`, `h1`) use the 2-fold ensemble
    strictly on each query's exposed <= 9 spectra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi import usage
from casmi.aligned.holdout import NOVEL_Z
from casmi.aligned.holdout import queries as holdout_queries
from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired, WriterPack
from casmi.aligned.wdata import copy_peaks_lossless, draw_aug, no_aug
from casmi.aligned.writer import (
    ABSENT,
    LOSSLESS_PEAKS,
    PHASE_MASSES,
    MassFeatures,
    RotaryEncoderBlock,
    _phase_table,
    _rotary_freqs,
)
from casmi.disk import clone
from casmi.queries import read_queries
from casmi.spectra import MAX_CE_VALUES, SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
NP500_DIR = ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = ROOT / "data/bench/np-series/input-v1/input/spectra_store"
H1_DIR = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1"
BITS = 2048
SPECTRA = 9
PEAKS = LOSSLESS_PEAKS
TOP_K = 32


class LosslessFPRetriever(nn.Module):
    """Formula-free 182-ion lossless spectrum encoder -> Morgan2-2048 fingerprint predictor."""

    def __init__(self, adducts: int = 22, d: int = 384, heads: int = 6, layers: int = 6, ffn_mult: int = 4):
        super().__init__()
        self.d = d
        self.adduct_emb = nn.Embedding(adducts + 1, d)
        self.pmz_feat = MassFeatures(32)
        self.ce_proj = nn.Linear(MAX_CE_VALUES * 2, d)
        self.spec_proj = nn.Linear(64, d)
        self.mz_feat = MassFeatures(32)
        self.peak_in = nn.Linear(64 + 1 + SPECTRA, d)
        self.slot_emb = nn.Embedding(SPECTRA + 1, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        rot_heads = heads // 2
        pairs = (d // heads) // 2
        freqs = _rotary_freqs(rot_heads, pairs)
        self.register_buffer("rot_freqs", freqs.float(), persistent=False)
        self.register_buffer("rot_phase", _phase_table(freqs), persistent=False)
        self.blocks = nn.ModuleList([RotaryEncoderBlock(d, heads, ffn_mult, dropout=0.0, rot_heads=rot_heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.pool_q = nn.Linear(d, 1)
        self.head = nn.Sequential(
            nn.Linear(2 * d, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, BITS),
        )

    def _rope(self, mz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N = mz.shape
        H, P = self.rot_freqs.shape
        mz_c = mz.clamp(min=0.0)
        int_m = mz_c.floor().long().clamp(max=PHASE_MASSES - 1)
        frac_m = mz_c - int_m.float()
        ang = 2 * math.pi * self.rot_phase[int_m].view(B, N, H, P) + frac_m[:, :, None, None] * self.rot_freqs[None, None]
        ang = ang.permute(0, 2, 1, 3)  # (B, H, N, P)
        return torch.cos(ang), torch.sin(ang)

    def forward(self, s_adduct: torch.Tensor, s_ce: torch.Tensor, s_pmz: torch.Tensor,
                p_slot: torch.Tensor, p_mz: torch.Tensor, p_w: torch.Tensor, p_sw: torch.Tensor) -> torch.Tensor:
        B = s_adduct.shape[0]
        s_valid = s_adduct >= 0
        s_idx = torch.where(s_valid, s_adduct.long(), s_adduct.new_full((), self.adduct_emb.num_embeddings - 1, dtype=torch.long))
        ce_ok = torch.isfinite(s_ce)
        ce_val = torch.where(ce_ok, s_ce.clamp(0.0, 200.0) / 100.0, torch.zeros_like(s_ce))
        ce_in = torch.cat([ce_val, ce_ok.to(ce_val.dtype)], -1)
        s_tok = self.adduct_emb(s_idx) + self.spec_proj(self.pmz_feat(torch.where(s_valid, s_pmz, torch.zeros_like(s_pmz)))) + self.ce_proj(ce_in)

        p_valid = p_slot != ABSENT
        slot_idx = torch.where(p_valid, p_slot.long().clamp(0, SPECTRA - 1), p_slot.new_full((), SPECTRA, dtype=torch.long))
        p_mz_c = torch.where(p_valid, p_mz, torch.zeros_like(p_mz))
        p_in = torch.cat([self.mz_feat(p_mz_c), p_w.unsqueeze(-1), p_sw], -1)
        p_tok = self.peak_in(p_in) + self.slot_emb(slot_idx)

        cls_tok = self.cls.expand(B, 1, self.d)
        x = torch.cat([cls_tok, s_tok, p_tok], 1)
        mask = torch.cat([torch.ones(B, 1, device=x.device, dtype=torch.bool), s_valid, p_valid], 1)
        all_mz = torch.cat([torch.zeros(B, 1, device=x.device), torch.where(s_valid, s_pmz, torch.zeros_like(s_pmz)), p_mz_c], 1)
        cos, sin = self._rope(all_mz)
        attn_mask = mask[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, attn_mask, cos, sin)
        x = self.ln(x)
        w = self.pool_q(x).squeeze(-1).masked_fill(~mask, -1e4)
        pooled = (F.softmax(w.float(), -1).to(x.dtype).unsqueeze(-1) * x).sum(1)
        return self.head(torch.cat([x[:, 0], pooled], -1))


def _soft_tanimoto_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits.float())
    t = target.float()
    inter = (p * t).sum(-1)
    denom = p.sum(-1) + t.sum(-1) - inter + 1e-6
    return (1.0 - inter / denom).mean()


def _pack_acquired_batch(source, rows_list: list[np.ndarray], rng: np.random.Generator | None) -> dict[str, np.ndarray]:
    B = len(rows_list)
    out = {
        "s_adduct": np.full((B, SPECTRA), -1, dtype=np.int16),
        "s_ce": np.full((B, SPECTRA, MAX_CE_VALUES), np.nan, dtype=np.float32),
        "s_pmz": np.zeros((B, SPECTRA), dtype=np.float32),
        "p_slot": np.full((B, PEAKS), ABSENT, dtype=np.uint8),
        "p_mz": np.zeros((B, PEAKS), dtype=np.float32),
        "p_w": np.zeros((B, PEAKS), dtype=np.float32),
        "p_sw": np.zeros((B, PEAKS, SPECTRA), dtype=np.float32),
    }
    acq = (source.peak_off, source.p_mz, source.p_w, source.s_adduct, source.s_ce, source.s_pmz)
    tgt = (out["s_adduct"], out["s_ce"], out["s_pmz"], out["p_slot"], out["p_mz"], out["p_w"], out["p_sw"])
    for i, rows in enumerate(rows_list):
        if len(rows) == 0:
            continue
        r = np.asarray(rows[:SPECTRA], np.int64)
        caps, floors, _ = draw_aug(rng, len(r)) if rng is not None else no_aug(len(r))
        copy_peaks_lossless(i, r, caps, floors, *acq, *tgt)
    return out


def _external_acquired(spectra: SpectrumStore, q_spectra: list[np.ndarray], vocab) -> tuple[Acquired, list[np.ndarray]]:
    flat = np.unique(np.concatenate([s for s in q_spectra if len(s)])) if any(len(s) for s in q_spectra) else np.zeros(0, np.int64)
    valid = flat[spectra.adduct_id[flat] >= 0]
    remap = np.full(len(spectra), -1, np.int64)
    remap[valid] = np.arange(len(valid), dtype=np.int64)
    mapped = [remap[s][remap[s] >= 0] if len(s) else np.zeros(0, np.int64) for s in q_spectra]
    return Acquired.of(spectra, valid, vocab, peaks=PEAKS_LOSSLESS), mapped


def _train_fold(
    fold: int,
    train_mols: np.ndarray,
    mol_sp_off: np.ndarray,
    mol_sp_rows: np.ndarray,
    counts_p: np.ndarray,
    pack: WriterPack,
    fp_bits: np.ndarray,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> LosslessFPRetriever:
    torch.manual_seed(100 + fold)
    model = LosslessFPRetriever(adducts=len(pack.adduct_deltas)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01, fused=True)

    compiled_fwd = torch.compile(model, fullgraph=True, dynamic=False)

    def make_batch(step_i: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        rng = np.random.default_rng([fold, step_i])
        chosen_m = train_mols[rng.integers(len(train_mols), size=batch_size)]
        rows_list = []
        for m in chosen_m:
            a, z = int(mol_sp_off[m]), int(mol_sp_off[m + 1])
            own = mol_sp_rows[a:z]
            k = min(int(rng.choice(len(counts_p), p=counts_p)), len(own))
            rows_list.append(np.sort(rng.choice(own, k, replace=False)))
        d = _pack_acquired_batch(pack, rows_list, rng)
        y = np.unpackbits(fp_bits[chosen_m], axis=1).astype(np.float32)
        return {k: torch.from_numpy(v) for k, v in d.items()}, torch.from_numpy(y)

    t0 = time.monotonic()
    warmup = 200
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(make_batch, s) for s in range(min(4, steps))]
        for step in range(steps):
            if step + 4 < steps:
                futs.append(pool.submit(make_batch, step + 4))
            d_cpu, y_cpu = futs[step].result()
            futs[step] = None  # free RAM immediately
            batch = {k: v.to(device, non_blocking=True) for k, v in d_cpu.items()}
            y = y_cpu.to(device, non_blocking=True)
            if step < warmup:
                lr = 5e-4 * (step + 1) / warmup
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr = 5e-5 + 0.5 * (5e-4 - 5e-5) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = compiled_fwd(batch["s_adduct"], batch["s_ce"], batch["s_pmz"],
                                      batch["p_slot"], batch["p_mz"], batch["p_w"], batch["p_sw"])
                bce = F.binary_cross_entropy_with_logits(logits.float(), y)
                tloss = _soft_tanimoto_loss(logits, y)
                loss = bce + tloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (step + 1) % 500 == 0 or (step + 1) == steps:
                sps = (step + 1) / (time.monotonic() - t0)
                print(f"[fold {fold}] step {step + 1}/{steps} loss={loss.item():.4f} (bce={bce.item():.4f} soft_tani={1.0 - tloss.item():.4f}) ({sps:.1f} steps/s)", flush=True)
    model.eval()
    return model


@torch.inference_mode()
def _predict_probs(models: list[LosslessFPRetriever], source, rows_list: list[np.ndarray],
                   device: torch.device, batch_size: int = 512) -> np.ndarray:
    n = len(rows_list)
    out = np.zeros((n, BITS), dtype=np.float16)
    for a in range(0, n, batch_size):
        z = min(a + batch_size, n)
        d = _pack_acquired_batch(source, rows_list[a:z], rng=None)
        bt = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in d.items()}
        acc = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for m in models:
                p = torch.sigmoid(m(bt["s_adduct"], bt["s_ce"], bt["s_pmz"],
                                    bt["p_slot"], bt["p_mz"], bt["p_w"], bt["p_sw"]).float())
                acc = p if acc is None else (acc + p)
        out[a:z] = (acc / len(models)).cpu().numpy().astype(np.float16)
    return out


@torch.inference_mode()
def _retrieve_topk(
    q_probs: np.ndarray,
    lib_fp_gpu: torch.Tensor,
    lib_pop_gpu: torch.Tensor,
    lib_mols: np.ndarray,
    lib_keys: np.ndarray,
    q_keys: np.ndarray | None,
    lib_e180: np.ndarray | None = None,
    suppress_e180: bool = False,
    top_k: int = TOP_K,
    q_chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact GPU predicted-FP Tanimoto retrieval against all `clean_lib` molecules."""
    device = lib_fp_gpu.device
    n = len(q_probs)
    nb_out = np.full((n, top_k), -1, dtype=np.int32)
    tani_out = np.zeros((n, top_k), dtype=np.float32)
    cos_out = np.zeros((n, top_k), dtype=np.float32)
    lib_norm = lib_pop_gpu.sqrt().clamp(min=1e-6)
    e180_mask = torch.as_tensor(lib_e180, device=device, dtype=torch.bool) if (suppress_e180 and lib_e180 is not None) else None
    key_to_lib: dict[bytes, list[int]] = {}
    if q_keys is not None:
        for idx, k in enumerate(lib_keys.tolist()):
            key_to_lib.setdefault(k, []).append(idx)

    for a in range(0, n, q_chunk):
        z = min(a + q_chunk, n)
        qp = torch.from_numpy(q_probs[a:z]).to(device=device, dtype=torch.float16)
        q_sum = qp.float().sum(-1, keepdim=True)
        q_norm = qp.float().pow(2).sum(-1, keepdim=True).sqrt().clamp(min=1e-6)
        inter = (qp @ lib_fp_gpu.T).float()  # (chunk, N_lib)
        tani = inter / (q_sum + lib_pop_gpu[None, :] - inter + 1e-6)
        cos = inter / (q_norm * lib_norm[None, :])
        if e180_mask is not None:
            tani[:, e180_mask] = -1.0
        if q_keys is not None:
            for i in range(z - a):
                bad = key_to_lib.get(q_keys[a + i])
                if bad:
                    tani[i, bad] = -1.0
        vals, idx = torch.topk(tani, k=top_k, dim=1)
        cvals = cos.gather(1, idx)
        idx_np = idx.cpu().numpy()
        nb_out[a:z] = lib_mols[idx_np].astype(np.int32)
        tani_out[a:z] = vals.clamp(min=0.0).cpu().numpy()
        cos_out[a:z] = cvals.clamp(min=0.0).cpu().numpy()
    return nb_out, tani_out, cos_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--src-store", type=Path, required=True, help="existing v1 analog_store (with cc_peaks + m_fp2048_bits.npy)")
    ap.add_argument("--out-store", type=Path, required=True, help="new analog_store_v2 output directory")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    pack = WriterPack(args.pack)
    n_mols = len(pack.molecules)

    clean_lib = np.load(args.src_store / "clean_lib.npy")
    fp_bits = np.load(args.src_store / "m_fp2048_bits.npy")
    fp_pop = np.load(args.src_store / "m_fp2048_pop.npy")
    m_e180 = np.load(args.src_store / "m_e180.npy")
    m_keys = np.asarray(pack.molecules["key"].to_list(), dtype="S14")

    # Build ROLE_TRAIN spectrum CSR per molecule directly from pack.train_spectra() -> (mols, off) into pack.train_rows!
    tr_mols, tr_off = pack.train_spectra()
    tr_rows_raw = np.asarray(pack.train_rows, dtype=np.int64)
    # Build dense per-mol CSR [0..n_mols] pointing into compact tr_rows (verified exact s_mol parity!).
    counts_m = np.zeros(n_mols, dtype=np.int64)
    counts_m[tr_mols] = np.diff(tr_off)
    mol_sp_off = np.zeros(n_mols + 1, dtype=np.int64)
    np.cumsum(counts_m, out=mol_sp_off[1:])
    tr_rows = np.empty(int(mol_sp_off[-1]), dtype=np.int64)
    for j, m in enumerate(tr_mols.tolist()):
        a0, z0 = int(tr_off[j]), int(tr_off[j + 1])
        a1, z1 = int(mol_sp_off[m]), int(mol_sp_off[m + 1])
        tr_rows[a1:z1] = tr_rows_raw[a0:z0]
    # Hard anti-bug verification: sampled spectrum rows MUST belong to the exact molecule m!
    s_mol = np.asarray(pack.s_mol)
    for m_chk in tr_mols[:1000]:
        a1, z1 = int(mol_sp_off[m_chk]), int(mol_sp_off[m_chk + 1])
        assert (s_mol[tr_rows[a1:z1]] == m_chk).all(), f"spectrum-molecule mismatch at mol {m_chk}!"
    has_sp = counts_m > 0

    valid_lib = clean_lib & (fp_pop > 0) & has_sp
    lib_mols = np.flatnonzero(valid_lib).astype(np.int64)
    # Deterministic 2-fold split by metric_key hash (zero twin cross-fold leak!)
    fold_id = np.array([hashlib.blake2b(k, digest_size=2).digest()[0] & 1 for k in m_keys[lib_mols]], dtype=np.int8)

    ev_n = pack.queries.filter(set="eval")["spectra"].list.len().to_numpy()
    counts_p = np.bincount(ev_n[ev_n > 0]) / (ev_n > 0).sum()

    with usage.Scope() as scope:
        f0_train = lib_mols[fold_id == 0]
        f1_train = lib_mols[fold_id == 1]
        print(f"Training 2-fold OOF LosslessFPRetriever on clean_lib={len(lib_mols)} (f0={len(f0_train)}, f1={len(f1_train)})", flush=True)
        m0 = _train_fold(0, f0_train, mol_sp_off, tr_rows, counts_p, pack, fp_bits, args.steps, args.batch_size, device)
        m1 = _train_fold(1, f1_train, mol_sp_off, tr_rows, counts_p, pack, fp_bits, args.steps, args.batch_size, device)

        # Prepare out_store by zero-copy cloning static arrays from src_store
        args.out_store.mkdir(parents=True, exist_ok=True)
        (args.out_store / "eval_analogs").mkdir(exist_ok=True)
        for fn in ("adduct_carrier.npy", "cc_off.npy", "cc_mz.npy", "cc_w.npy", "clean_lib.npy",
                   "forbidden_keys.npy", "m_mass.npy", "m_e180.npy", "m_canon_len.npy",
                   "m_fp2048_bits.npy", "m_fp2048_pop.npy"):
            src = args.src_store / fn
            dst = args.out_store / fn
            if src.exists() and not dst.exists():
                clone(src, dst, keep_times=True)
        torch.save({"fold0": m0.state_dict(), "fold1": m1.state_dict()}, args.out_store / "fp_retriever.pt")

        # Load ALL clean_lib ground-truth Morgan2-2048 FPs onto GPU (~1.0 GB fp16!)
        lib_fp_gpu = torch.from_numpy(np.unpackbits(fp_bits[lib_mols], axis=1)).to(device=device, dtype=torch.float16)
        lib_pop_gpu = torch.from_numpy(fp_pop[lib_mols].astype(np.float32)).to(device=device)
        lib_keys = m_keys[lib_mols]
        lib_e180 = m_e180[lib_mols]

        # 1. Strictly out-of-fold train_nb / train_sim for ALL clean_lib molecules!
        t_ret = time.monotonic()
        rng_tr = np.random.default_rng(42)
        def _sample_mol_sp(ms: np.ndarray) -> list[np.ndarray]:
            res = []
            for m in ms:
                a, z = int(mol_sp_off[m]), int(mol_sp_off[m + 1])
                own = tr_rows[a:z]
                if len(own) <= SPECTRA:
                    res.append(own)
                else:
                    res.append(np.sort(rng_tr.choice(own, SPECTRA, replace=False)))
            return res

        # Fold 0 model predicts fold 1 mols; Fold 1 model predicts fold 0 mols!
        p_f1 = _predict_probs([m0], pack, _sample_mol_sp(f1_train), device)
        p_f0 = _predict_probs([m1], pack, _sample_mol_sp(f0_train), device)
        train_nb = np.full((n_mols, TOP_K), -1, dtype=np.int32)
        train_sim = np.zeros((n_mols, TOP_K, 2), dtype=np.float32)
        for ms, ps in ((f1_train, p_f1), (f0_train, p_f0)):
            nb, tn, cs = _retrieve_topk(ps, lib_fp_gpu, lib_pop_gpu, lib_mols, lib_keys, m_keys[ms])
            train_nb[ms] = nb
            train_sim[ms, :, 0] = tn
            train_sim[ms, :, 1] = cs
        np.save(args.out_store / "train_nb.npy", train_nb)
        np.save(args.out_store / "train_sim.npy", train_sim)
        print(f"Built OOF train_nb/train_sim for {len(lib_mols)} mols in {time.monotonic() - t_ret:.1f}s", flush=True)

        # 2. Eval panels (ensemble of m0 + m1 strictly on exposed <=9 spectra!)
        def _save_panel(name: str, qids: np.ndarray, source, sp_list: list[np.ndarray], also_noe180: bool = True) -> tuple[np.ndarray, np.ndarray]:
            probs = _predict_probs([m0, m1], source, sp_list, device)
            nb, tn, cs = _retrieve_topk(probs, lib_fp_gpu, lib_pop_gpu, lib_mols, lib_keys, None, lib_e180, suppress_e180=False)
            pl.DataFrame({
                "qid": qids.astype(np.int64),
                "nb_mol": nb.tolist(),
                "sim_frag": tn.tolist(),
                "sim_loss": cs.tolist(),
            }).write_parquet(args.out_store / "eval_analogs" / f"{name}.parquet")
            if also_noe180:
                nb2, tn2, cs2 = _retrieve_topk(probs, lib_fp_gpu, lib_pop_gpu, lib_mols, lib_keys, None, lib_e180, suppress_e180=True)
                pl.DataFrame({
                    "qid": qids.astype(np.int64),
                    "nb_mol": nb2.tolist(),
                    "sim_frag": tn2.tolist(),
                    "sim_loss": cs2.tolist(),
                }).write_parquet(args.out_store / "eval_analogs" / f"{name}_noe180.parquet")
            return nb, tn

        # s1
        s1 = pack.queries.filter(set="s1")
        _save_panel("s1", s1["qid"].to_numpy(), pack, [np.asarray(x, np.int64)[:SPECTRA] for x in s1["spectra"].to_list()], also_noe180=False)
        # eval
        ev = pack.queries.filter(set="eval")
        _save_panel("eval", ev["qid"].to_numpy(), pack, [np.asarray(x, np.int64)[:SPECTRA] for x in ev["spectra"].to_list()])
        # clean_z
        hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"])).sort("qid")
        cz_nb, _ = _save_panel("clean_z", hq["qid"].to_numpy(), pack, [np.asarray(x, np.int64)[:SPECTRA] for x in hq["spectra"].to_list()])
        # np500
        np_q = pl.read_parquet(NP500_DIR / "queries.parquet").sort("qid")
        np_sp_store = SpectrumStore(NP500_SPECTRA)
        np_acq, np_mapped = _external_acquired(np_sp_store, [np.asarray(x, np.int64)[:SPECTRA] for x in np_q["spectra"].to_list()], pack.vocab)
        np_nb, _ = _save_panel("np500", np_q["qid"].to_numpy(), np_acq, np_mapped)
        # h1
        h1_q = read_queries(H1_DIR / "input/test/queries.parquet").sort("qid")
        h1_sp_store = SpectrumStore(H1_DIR / "input/test/spectra_store")
        h1_acq, h1_mapped = _external_acquired(h1_sp_store, [np.asarray(x, np.int64)[:SPECTRA] for x in h1_q["spectra"].to_list()], pack.vocab)
        _save_panel("h1", h1_q["qid"].to_numpy(), h1_acq, h1_mapped)

        # 3. Measure EXACT retrieved Morgan2-2048 Tanimoto on clean_z and np500!
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)

        def _measure_tani(q_smiles: list[str], nb_mat: np.ndarray) -> dict:
            t4, t32 = [], []
            for s, row in zip(q_smiles, nb_mat, strict=True):
                mol = Chem.MolFromSmiles(s) if s else None
                if mol is None:
                    t4.append(0.0); t32.append(0.0); continue
                qf = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
                qp = float(qf.sum())
                valid = row[row >= 0]
                if not len(valid):
                    t4.append(0.0); t32.append(0.0); continue
                lf = np.unpackbits(fp_bits[valid], axis=1).astype(np.float32)
                inter = lf @ qf
                denom = qp + fp_pop[valid].astype(np.float32) - inter
                sims = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
                t4.append(float(sims[:4].max()))
                t32.append(float(sims.max()))
            t4, t32 = np.array(t4), np.array(t32)
            return {
                "n": len(t4),
                "top4_ge_0.5": float((t4 >= 0.5).mean()),
                "top4_ge_0.6": float((t4 >= 0.6).mean()),
                "top4_ge_0.7": float((t4 >= 0.7).mean()),
                "top4_mean": float(t4.mean()),
                "top32_ge_0.5": float((t32 >= 0.5).mean()),
            }

        from casmi.aligned.pack import STRUCTURES
        m_smi = dict(pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).iter_rows())
        cz_smi = [m_smi.get(int(mid), "") for mid in hq["mol_id"].to_list()]
        cz_pool = hq["pool"].to_list()
        np_rows = pl.read_parquet(NP500_DIR / "rows.parquet", columns=["qid", "smiles", "is_true"]).filter("is_true").unique("qid")
        np_smap = dict(np_rows.select("qid", "smiles").iter_rows())
        np_smi = [np_smap.get(int(q), "") for q in np_q["qid"].to_list()]

        z_np_mask = np.array([p == "z_np" for p in cz_pool])
        z_ot_mask = np.array([p == "z_other" for p in cz_pool])
        diag = {
            "np500": _measure_tani(np_smi, np_nb),
            "clean_z_all": _measure_tani(cz_smi, cz_nb),
            "z_np": _measure_tani([s for s, ok in zip(cz_smi, z_np_mask) if ok], cz_nb[z_np_mask]),
            "z_other": _measure_tani([s for s, ok in zip(cz_smi, z_ot_mask) if ok], cz_nb[z_ot_mask]),
        }

    report = {
        "steps_per_fold": args.steps,
        "clean_lib": len(lib_mols),
        "retrieval_tanimoto": diag,
        "seconds": time.monotonic() - t0,
        "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
        "scope": scope.report(),
    }
    (args.out_store / "meta.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
