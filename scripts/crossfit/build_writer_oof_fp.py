from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from casmi.core.chem import ELECTRON, PROTON
from casmi.core.spectra import AdductVocab
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.inverse.bag.spectra import MAX_SCANS, UnitShape, units
from casmi.models.writer.data import (
    DEFAULT_WRITER_CACHE,
    WRITER_REAL_OOF_FP_SCHEMA,
    CrossfitWriterCorpus,
    _atomic_write_json,
    _fadvise_dontneed,
    _fsync_dir,
)
from casmi.models.writer.model import FP_BITS
from casmi.models.writer.train import unpack_fp_bits
from casmi.nn import batchbuf
from casmi.nn.training import EMA
from casmi.pipeline.crossfit import folds


def _make_spectra_view(corpus: CrossfitWriterCorpus) -> SimpleNamespace:
    pk = corpus.pk
    vocab = corpus.adduct_vocab
    deltas = np.stack(
        [
            np.array([c * PROTON, m - c * ELECTRON if np.isfinite(m) else np.nan])
            for c, m in zip(vocab.charge.tolist(), vocab.carrier_mass.tolist(), strict=True)
        ]
    )
    charge = np.maximum(np.abs(vocab.charge), 1).astype(np.int64)
    return SimpleNamespace(
        mz=pk["mz"],
        inten=np.asarray(pk["inten"], dtype=np.float32),
        count=np.asarray(pk["count"], dtype=np.int64),
        precursor=np.asarray(pk["precursor"], dtype=np.float64),
        adduct=np.asarray(pk["adduct"], dtype=np.int64),
        ce=np.asarray(pk["ce"], dtype=np.float32),
        has_ce=np.asarray(pk["has_ce"], dtype=np.bool_),
        names=list(vocab.names),
        deltas=deltas,
        charge=charge,
        raw_iso_table=None,
    )


def _pack_bag_indices(
    bag_idxs: np.ndarray,
    fit_scans: list[np.ndarray],
    fit_mols: np.ndarray,
    mol_mass: np.ndarray,
    mol_fp: np.ndarray,
    spectra: SimpleNamespace,
    shape: UnitShape,
    spec_fields: dict,
    total_peaks: int,
    rng: np.random.Generator | None,
    *,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    u_n = len(bag_idxs)
    scans = np.full((u_n, MAX_SCANS), -1, dtype=np.int32)
    masses = np.empty(u_n, dtype=np.float64)
    mols = fit_mols[bag_idxs]
    for i, bi in enumerate(bag_idxs.tolist()):
        arr = fit_scans[bi]
        k = min(len(arr), MAX_SCANS)
        if augment and rng is not None and len(arr) > 1:
            if len(arr) > MAX_SCANS:
                pick = rng.choice(len(arr), size=MAX_SCANS, replace=False)
                pick.sort()
                arr = arr[pick]
                k = MAX_SCANS
            elif rng.random() < 0.25:
                k_drop = int(rng.integers(1, k + 1))
                pick = rng.choice(k, size=k_drop, replace=False)
                pick.sort()
                arr = arr[pick]
                k = k_drop
        scans[i, :k] = arr[:k]
        masses[i] = float(mol_mass[mols[i]])
    buf = np.zeros(batchbuf.layout(spec_fields)[1], dtype=np.uint8)
    v = batchbuf.views(buf, batchbuf.layout(spec_fields)[0])
    units(
        spectra,
        shape,
        v,
        scans,
        masses,
        multi=True,
        total=total_peaks,
        rng=rng if augment else None,
        p_top=0.15 if augment else 0.0,
        p_floor=0.15 if augment else 0.0,
        p_ce_drop=0.15 if augment else 0.0,
        ce_jitter=0.05 if augment else 0.0,
        p_peak_drop=0.10 if augment else 0.0,
        inten_jitter=0.15 if augment else 0.0,
    )
    fp_u8 = np.ascontiguousarray(mol_fp[mols], dtype=np.uint8)
    return buf, fp_u8, u_n


def _compute_bit_prior(mol_fp: np.ndarray, mol_ids: np.ndarray) -> torch.Tensor:
    sample = mol_ids if len(mol_ids) <= 32768 else mol_ids[np.linspace(0, len(mol_ids) - 1, 32768, dtype=np.int64)]
    shifts = np.arange(8, dtype=np.uint8)
    counts = np.zeros(FP_BITS, dtype=np.float64)
    for a in range(0, len(sample), 4096):
        chunk = np.asarray(mol_fp[sample[a : a + 4096]], dtype=np.uint8)
        bits = ((chunk[..., None] >> shifts) & 1).reshape(len(chunk), FP_BITS)
        counts += bits.sum(axis=0, dtype=np.float64)
    rate = np.clip(counts / max(len(sample), 1), 1e-4, 1.0 - 1e-4)
    return torch.logit(torch.from_numpy(rate.astype(np.float32)))


def _calibration_report(probs_u8: np.ndarray, mol_fp: np.ndarray, mol_ids: np.ndarray) -> dict[str, float]:
    n = min(len(mol_ids), 2048)
    idx = np.linspace(0, len(mol_ids) - 1, n, dtype=np.int64)
    p = torch.from_numpy(probs_u8[idx].astype(np.float32) / 255.0)
    y = unpack_fp_bits(torch.from_numpy(np.ascontiguousarray(mol_fp[mol_ids[idx]])))
    pos = y > 0.5
    neg = ~pos
    eps = 1e-5
    bce = float(-(y * p.clamp(eps, 1.0 - eps).log() + (1.0 - y) * (1.0 - p.clamp(eps, 1.0 - eps)).log()).mean().item())
    l = torch.logit(p.clamp(eps, 1.0 - eps))
    out: dict[str, float] = {
        "bce": round(bce, 5),
        "p_pos": round(float(p[pos].mean().item()), 4),
        "p_neg": round(float(p[neg].mean().item()), 5),
        "l_pos_mean": round(float(l[pos].mean().item()), 3),
        "l_neg_mean": round(float(l[neg].mean().item()), 3),
        "l_neg_std": round(float(l[neg].std().item()), 3),
    }
    for thr in (0.2, 0.5, 0.8, 0.9, 0.95):
        hit = p >= thr
        tp = float((hit & pos).sum().item())
        tot = float(hit.sum().item())
        tag = f"{int(round(thr * 100)):02d}"
        out[f"prec_{tag}"] = round(tp / max(tot, 1.0), 4)
        out[f"rec_{tag}"] = round(tp / max(float(pos.sum().item()), 1.0), 4)
        out[f"fp_per_mol_{tag}"] = round((tot - tp) / max(n, 1), 2)
    return out


def _train_and_predict_half(
    name: str,
    train_bags: np.ndarray,
    pred_bags: np.ndarray,
    corpus: CrossfitWriterCorpus,
    spectra: SimpleNamespace,
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    compile_model: bool,
    out_mm: np.ndarray,
) -> dict[str, object]:
    t0 = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = BagConfig(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_mult=4,
        d_embed=d_model,
        dropout=0.10,
        bit_dropout=0.10,
        use_ret=False,
        bits=True,
        count_bits=True,
        n_pool_queries=4,
        bit_mlp_hidden=1024,
        formula=False,
        cross_layers=0,
        multi=True,
        n_adducts=len(spectra.names),
        mz_rope=True,
        attn_gate=True,
        v0_res=True,
        peak_physics=True,
    )
    model = BagModel(cfg).to(device)
    assert corpus.mol_fp is not None
    prior_init = _compute_bit_prior(corpus.mol_fp, corpus.fit_mols[train_bags])
    with torch.no_grad():
        model.bit_prior.copy_(prior_init.to(device))
    ema = EMA(list(model.parameters()), 0.995, fused=(device.type == "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=(device.type == "cuda"))

    total_peaks = 128
    row_len = 512
    rows = max(8, (batch_size * (total_peaks + MAX_SCANS + 2) + row_len - 1) // row_len + 8)
    shape = UnitShape(units=batch_size, rows=rows, row_len=row_len)
    spec_fields = shape.fields()
    spec_layout = batchbuf.layout(spec_fields)[0]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    def _run_units(m_mod: BagModel, v_in: dict[str, torch.Tensor]) -> torch.Tensor:
        u_out, _ = m_mod.units(v_in)
        return u_out["bits"]

    fwd_fn = torch.compile(_run_units, dynamic=False) if (compile_model and device.type == "cuda") else _run_units

    train_w = corpus.fit_weights[train_bags].astype(np.float64)
    train_p = train_w / train_w.sum()
    rng_main = np.random.default_rng(seed)

    def _prep_train_step(step_seed: int) -> tuple[np.ndarray, np.ndarray, int]:
        r_loc = np.random.default_rng(step_seed)
        pick = r_loc.choice(train_bags, size=batch_size, replace=True, p=train_p)
        return _pack_bag_indices(
            pick,
            corpus.fit_scans,
            corpus.fit_mols,
            corpus.mol_mass,
            corpus.mol_fp,
            spectra,
            shape,
            spec_fields,
            total_peaks,
            r_loc,
            augment=True,
        )

    warmup = max(100, steps // 15)
    loss_acc = 0.0
    loss_n = 0
    model.train()
    with ThreadPoolExecutor(max_workers=2) as pool:
        seeds = rng_main.integers(0, 2**31 - 1, size=steps, dtype=np.int64).tolist()
        futs = [pool.submit(_prep_train_step, seeds[s]) for s in range(min(3, steps))]
        next_sub = len(futs)
        for step in range(1, steps + 1):
            buf_np, fp_u8_np, u_n = futs.pop(0).result()
            if next_sub < steps:
                futs.append(pool.submit(_prep_train_step, seeds[next_sub]))
                next_sub += 1
            if step <= warmup:
                lr_scale = step / float(warmup)
            else:
                prog = (step - warmup) / float(max(steps - warmup, 1))
                lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr * lr_scale

            buf_t = torch.from_numpy(buf_np).to(device, non_blocking=True)
            v_gpu = batchbuf.views(buf_t, spec_layout)
            y_t = unpack_fp_bits(torch.from_numpy(fp_u8_np).to(device, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = fwd_fn(model, v_gpu)[:u_n]
                loss = F.binary_cross_entropy_with_logits(logits.float(), y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update()
            loss_acc += float(loss.item())
            loss_n += 1
            if step % 500 == 0 or step == steps:
                elapsed = time.monotonic() - t0
                print(
                    json.dumps(
                        {
                            "half": name,
                            "step": step,
                            "steps": steps,
                            "bce": round(loss_acc / max(loss_n, 1), 5),
                            "steps_per_s": round(step / max(elapsed, 1e-6), 2),
                        }
                    ),
                    flush=True,
                )
                loss_acc = 0.0
                loss_n = 0

    model.eval()
    t_inf = time.monotonic()
    with ema.applied(), torch.inference_mode():
        pred_chunks = [pred_bags[a : a + batch_size] for a in range(0, len(pred_bags), batch_size)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(
                    _pack_bag_indices,
                    pred_chunks[c],
                    corpus.fit_scans,
                    corpus.fit_mols,
                    corpus.mol_mass,
                    corpus.mol_fp,
                    spectra,
                    shape,
                    spec_fields,
                    total_peaks,
                    None,
                    augment=False,
                )
                for c in range(min(3, len(pred_chunks)))
            ]
            next_c = len(futs)
            for ci, chunk_idx in enumerate(pred_chunks):
                buf_np, _, u_n = futs.pop(0).result()
                if next_c < len(pred_chunks):
                    futs.append(
                        pool.submit(
                            _pack_bag_indices,
                            pred_chunks[next_c],
                            corpus.fit_scans,
                            corpus.fit_mols,
                            corpus.mol_mass,
                            corpus.mol_fp,
                            spectra,
                            shape,
                            spec_fields,
                            total_peaks,
                            None,
                            augment=False,
                        )
                    )
                    next_c += 1
                buf_t = torch.from_numpy(buf_np).to(device, non_blocking=True)
                v_gpu = batchbuf.views(buf_t, spec_layout)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = fwd_fn(model, v_gpu)[:u_n]
                probs = torch.sigmoid(logits.float()).cpu().numpy()
                out_mm[chunk_idx] = np.rint(np.clip(probs, 0.0, 1.0) * 255.0).astype(np.uint8)
    cal = _calibration_report(out_mm[pred_bags], corpus.mol_fp, corpus.fit_mols[pred_bags])
    rec = {
        "half": name,
        "n_train_bags": int(len(train_bags)),
        "n_pred_bags": int(len(pred_bags)),
        "train_s": round(t_inf - t0, 1),
        "infer_s": round(time.monotonic() - t_inf, 1),
        "oof_cal": cal,
    }
    print(json.dumps(rec), flush=True)
    del model, ema, opt
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    t_all = time.monotonic()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = CrossfitWriterCorpus(held=(args.held,), use_fp=True, use_np_prior=False, workers=4)
    assert corpus.mol_fp is not None
    n_fit_bags = len(corpus.fit_mols)
    fit_f = corpus.fold_arr[corpus.fit_mols]
    other_folds = sorted(int(x) for x in np.unique(fit_f).tolist() if int(x) != int(args.held))
    mid = len(other_folds) // 2
    grp_a = tuple(other_folds[:mid])
    grp_b = tuple(other_folds[mid:])

    train_mask_a = folds.fit_mask(corpus.fold_arr, corpus.buf_arr, (args.held, *grp_b))
    train_mask_b = folds.fit_mask(corpus.fold_arr, corpus.buf_arr, (args.held, *grp_a))
    assert not bool((train_mask_a & (~corpus.guard.fit_mask)).any())
    assert not bool((train_mask_b & (~corpus.guard.fit_mask)).any())

    pred_a = np.flatnonzero(np.isin(fit_f, grp_b))
    pred_b = np.flatnonzero(np.isin(fit_f, grp_a))
    train_a = np.flatnonzero(train_mask_a[corpus.fit_mols])
    train_b = np.flatnonzero(train_mask_b[corpus.fit_mols])

    assert len(set(corpus.fit_mols[train_a].tolist()) & set(corpus.fit_mols[pred_a].tolist())) == 0
    assert len(set(corpus.fit_mols[train_b].tolist()) & set(corpus.fit_mols[pred_b].tolist())) == 0
    assert len(pred_a) + len(pred_b) == n_fit_bags
    assert len(np.union1d(pred_a, pred_b)) == n_fit_bags

    out_p = args.out or (DEFAULT_WRITER_CACHE / f"{WRITER_REAL_OOF_FP_SCHEMA}.h{args.held}.n{n_fit_bags}.u8.npy")
    meta_p = out_p.with_suffix(".meta.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp.npy")

    spectra = _make_spectra_view(corpus)
    try:
        mm = np.lib.format.open_memmap(tmp_p, mode="w+", dtype=np.uint8, shape=(n_fit_bags, FP_BITS))
        rec_a = _train_and_predict_half(
            f"A_train_{grp_a}_pred_{grp_b}",
            train_a,
            pred_a,
            corpus,
            spectra,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            compile_model=not args.no_compile,
            out_mm=mm,
        )
        rec_b = _train_and_predict_half(
            f"B_train_{grp_b}_pred_{grp_a}",
            train_b,
            pred_b,
            corpus,
            spectra,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + 1009,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            compile_model=not args.no_compile,
            out_mm=mm,
        )
        overall_cal = _calibration_report(mm, corpus.mol_fp, corpus.fit_mols)
        mm.flush()
        _fadvise_dontneed(mm)
        del mm
        fd = os.open(tmp_p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_p, out_p)
        _fsync_dir(out_p.parent)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise

    payload = {
        "schema": WRITER_REAL_OOF_FP_SCHEMA,
        "held": [int(args.held)],
        "count": int(n_fit_bags),
        "fp_bits": int(FP_BITS),
        "steps": int(args.steps),
        "grp_a": list(grp_a),
        "grp_b": list(grp_b),
        "half_a": rec_a,
        "half_b": rec_b,
        "overall_cal": overall_cal,
        "wall_s": round(time.monotonic() - t_all, 1),
    }
    _atomic_write_json(meta_p, payload)
    print(json.dumps({"saved": str(out_p), "overall_cal": overall_cal, "wall_s": payload["wall_s"]}), flush=True)
    corpus.release_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
