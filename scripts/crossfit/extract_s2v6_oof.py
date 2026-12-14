from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.spectra import SpectrumStore
from casmi.models.s2v6.pack import save_s2v6_shard
from casmi.pipeline.crossfit import ROOT, folds, roster
from casmi.pipeline.crossfit.inference import (
    InferenceAssets,
    ReferenceMask,
    predict_dataframe,
)
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig


def _assert_ckpt_holds(ckpt_path: Path, need_folds: tuple[int, ...], kind: str) -> None:
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    held_set: set[int] = set()
    if kind == "bag":
        cfg = d.get("config", {})
        if "held" in cfg:
            held_set.add(int(cfg["held"]))
        for h in cfg.get("held_extra", ()) or ():
            held_set.add(int(h))
    else:
        if "held" in d:
            held_set.add(int(d["held"]))
        for h in d.get("held_extra", ()) or ():
            held_set.add(int(h))
    missing = [f for f in need_folds if f not in held_set]
    if missing:
        raise ValueError(f"{kind} ckpt {ckpt_path} held={sorted(held_set)} does not cover required folds {need_folds}")


def _build_strict_removed_keys(target_fold: int, outer_held: int) -> set[str]:
    f = folds.load().sort("mol_id")
    f_arr = f["fold"].to_numpy()
    b_arr = f["buffer"].to_numpy()
    blocked = f_arr == int(target_fold)
    if int(outer_held) != int(target_fold):
        blocked = blocked | (f_arr == int(outer_held)) | ((b_arr & (1 << int(outer_held))) != 0)
    blocked_mids = set(f["mol_id"].to_numpy()[blocked].tolist())
    st = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "train_ik14s"])
    out: set[str] = set()
    for mid, k, iks in zip(
        st["mol_id"].to_list(),
        st["key"].to_list(),
        st["train_ik14s"].to_list(),
        strict=True,
    ):
        if int(mid) not in blocked_mids:
            continue
        if k:
            out.add(str(k))
        if iks:
            for a in iks:
                if a:
                    out.add(str(a))
    return out


def _sample_target_bags(target_fold: int, outer_held: int, max_bags: int, seed: int) -> pl.DataFrame:
    t = roster.load().filter(
        (pl.col("fold") == int(target_fold))
        & (~pl.col("store_dropped"))
        & pl.col("mass_ok")
    )
    f = folds.load().sort("mol_id")
    buf_outer = ((f["buffer"].to_numpy() & (1 << int(outer_held))) != 0)
    ok_buf = ~buf_outer[t["mol_id"].to_numpy()]
    t = t.filter(pl.Series(ok_buf))
    if max_bags <= 0 or t.height <= max_bags:
        return t
    rng = np.random.default_rng(seed)
    is_np = t["np"].to_numpy().astype(bool) & (~t["synth"].to_numpy().astype(bool))
    is_abs = t["absent"].to_numpy().astype(bool)
    is_tims = (t["domain"] == "timstof").to_numpy().astype(bool)

    def _pick(pool: np.ndarray, k: int) -> np.ndarray:
        if k <= 0 or len(pool) == 0:
            return np.zeros(0, dtype=np.int64)
        if len(pool) <= k:
            return pool.astype(np.int64, copy=True)
        w = np.where(is_tims[pool], 2.5, 1.0)
        w = w / w.sum()
        return rng.choice(pool, size=k, replace=False, p=w).astype(np.int64)

    pres_np = np.flatnonzero((~is_abs) & is_np)
    pres_oth = np.flatnonzero((~is_abs) & (~is_np))
    abs_np = np.flatnonzero(is_abs & is_np)
    abs_oth = np.flatnonzero(is_abs & (~is_np))

    q_abs = int(round(max_bags * 0.20))
    p_abs_np = abs_np.astype(np.int64, copy=True) if len(abs_np) <= q_abs else _pick(abs_np, q_abs)
    p_abs_oth = _pick(abs_oth, max(0, q_abs - len(p_abs_np)))
    rem_pres = max_bags - len(p_abs_np) - len(p_abs_oth)
    q_pnp = int(round(rem_pres * 0.44))
    p_np = _pick(pres_np, q_pnp)
    p_oth = _pick(pres_oth, rem_pres - len(p_np))
    sel = np.concatenate([p_np, p_oth, p_abs_np, p_abs_oth])
    if len(sel) < max_bags:
        taken = np.zeros(t.height, dtype=bool)
        taken[sel] = True
        extra = _pick(np.flatnonzero(~taken), max_bags - len(sel))
        sel = np.concatenate([sel, extra])
    sel = rng.permutation(sel)
    return t[sel.tolist()]


def _bags_to_query_df(sub: pl.DataFrame, store: SpectrumStore) -> pl.DataFrame:
    add_names = list(store.adducts.names)
    meta_dom = store.meta["domain"].to_list()
    meta_mode = store.meta["mode"].to_list()
    mids: list[str] = []
    sids: list[str] = []
    mzs_l: list[list[float]] = []
    int_l: list[list[float]] = []
    bpi_l: list[float] = []
    add_l: list[str] = []
    mode_l: list[str] = []
    inst_l: list[str] = []
    pmz_l: list[float] = []
    ceo_l: list[str | None] = []
    cev_l: list[list[float] | None] = []
    ceu_l: list[str | None] = []

    for bag_id, scans in zip(sub["bag"].to_list(), sub["scans"].to_list(), strict=True):
        mid = f"b_{int(bag_id)}"
        for s in scans:
            si = int(s)
            lo = int(store.peak_off[si])
            hi = int(store.peak_off[si + 1])
            if hi <= lo:
                continue
            mz_s = store.mz[lo:hi].astype(np.float64)
            it_s = store.intensity[lo:hi].astype(np.float32)
            mx = float(it_s.max()) if len(it_s) else 1.0
            if mx > 0.0:
                it_s = it_s / mx
            mids.append(mid)
            sids.append(f"s_{si}")
            mzs_l.append(mz_s.tolist())
            int_l.append(it_s.tolist())
            bpi_l.append(1.0)
            aid = int(store.adduct_id[si])
            add_l.append(add_names[aid] if 0 <= aid < len(add_names) else "[M+H]+")
            m_str = str(meta_mode[si]).lower() if 0 <= si < len(meta_mode) else "positive"
            mode_l.append("negative" if m_str.startswith("neg") else "positive")
            inst_l.append(str(meta_dom[si]) if 0 <= si < len(meta_dom) else "unknown")
            pmz_l.append(float(store.precursor_mz[si]))
            ceo_l.append(None)
            ce_vals = [float(x) for x in store.ce[si].tolist() if np.isfinite(x) and x > 0.0]
            cev_l.append(ce_vals if ce_vals else None)
            ceu_l.append(None)

    return pl.DataFrame(
        {
            "molecule_id": pl.Series(mids, dtype=pl.String),
            "spectrum_id": pl.Series(sids, dtype=pl.String),
            "ms2_mzs": pl.Series(mzs_l, dtype=pl.List(pl.Float64)),
            "ms2_normalized_intensities": pl.Series(int_l, dtype=pl.List(pl.Float32)),
            "base_peak_intensity": pl.Series(bpi_l, dtype=pl.Float64),
            "adduct": pl.Series(add_l, dtype=pl.String),
            "ionization_mode": pl.Series(mode_l, dtype=pl.String),
            "instrument_type": pl.Series(inst_l, dtype=pl.String),
            "precursor_mz": pl.Series(pmz_l, dtype=pl.Float64),
            "collision_energy_orig": pl.Series(ceo_l, dtype=pl.String),
            "collision_energy_ev": pl.Series(cev_l, dtype=pl.List(pl.Float64)),
            "collision_energy_orig_units": pl.Series(ceu_l, dtype=pl.String),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-fold", type=int, required=True)
    ap.add_argument("--outer-held", type=int, default=0)
    ap.add_argument("--bag-ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--iso-ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--iso-analog-index", type=Path, default=None)
    ap.add_argument("--static-root", type=Path, default=ROOT / "data/tmp/eval_rehearsal/static_v2")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-bags", type=int, default=16000)
    ap.add_argument("--chunk-bags", type=int, default=512)
    ap.add_argument("--max-cands", type=int, default=96)
    ap.add_argument("--iso-topk", type=int, default=0)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    need_folds = tuple(sorted({int(a.outer_held), int(a.target_fold)}))
    for p in a.bag_ckpts:
        _assert_ckpt_holds(p, need_folds, "bag")
    for p in a.iso_ckpts:
        _assert_ckpt_holds(p, need_folds, "iso")

    removed_keys = _build_strict_removed_keys(int(a.target_fold), int(a.outer_held))
    ref_mask = ReferenceMask(removed_keys=removed_keys)
    sub_all = _sample_target_bags(a.target_fold, a.outer_held, a.max_bags, a.seed)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    work_bundle = a.out_dir / "_tmp_bundle"
    art_dir = work_bundle / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    bag_rels: list[str] = []
    for i, bp in enumerate(a.bag_ckpts):
        rel = f"bag_{i}.pt"
        dst = art_dir / rel
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(bp.resolve())
        bag_rels.append(rel)
    iso_rels: list[str] = []
    for i, ip in enumerate(a.iso_ckpts):
        rel = f"iso_{i}.pt"
        dst = art_dir / rel
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(ip.resolve())
        iso_rels.append(rel)
    if a.iso_analog_index is not None:
        src_an = a.iso_analog_index.resolve()
        for nm in ("isophys_analog_idx.npz", "isophys_analog_idx.mmap"):
            p_old = art_dir / nm
            if p_old.exists() or p_old.is_symlink():
                p_old.unlink()
        if src_an.is_dir():
            (art_dir / "isophys_analog_idx.mmap").symlink_to(src_an)
        else:
            (art_dir / "isophys_analog_idx.npz").symlink_to(src_an)
            sib_mmap = src_an.with_suffix(".mmap")
            if sib_mmap.is_dir():
                (art_dir / "isophys_analog_idx.mmap").symlink_to(sib_mmap)

    eff_iso_topk = int(a.iso_topk) if int(a.iso_topk) > 0 else int(a.max_cands)
    cfg = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=tuple(bag_rels),
        iso_ckpts=tuple(iso_rels),
        topk=max(128, eff_iso_topk, int(a.max_cands)),
        both_top=True,
        iso_topk=eff_iso_topk,
        iso_max_scans=16,
        iso_pre_frac=0.75,
        above_precursor_da=2.5,
        s2v6_max_cands=int(a.max_cands),
        s2v6_max_peaks=int(a.max_peaks),
        w_bag=0.25,
        w_cross=0.85,
        w_cross_post=0.45,
        w_iso=1.0,
        w_an=6.0,
        alpha_prior=0.0,
        use_isophys=True,
        use_c1_gate=False,
        use_analog=True,
        use_analog_extlib=True,
        analog_offload_coo=False,
        analog_withhold_own=True,
        use_c3=False,
        c3_mode="off",
        hidden_electron_shift="false",
        iso_pair_budget=400_000,
        stage_gpu_models="false",
    )
    static_root = a.static_root if a.static_root.is_absolute() else (ROOT / a.static_root)
    assets = InferenceAssets.load(work_bundle, static_root, cfg, "auto", strict=True)
    store = SpectrumStore(ROOT / "data/corpus/spectra_store")

    n_total = sub_all.height
    n_saved = 0
    n_recalled = 0
    n_absent = 0
    shard_paths: list[str] = []

    for sh_i, lo in enumerate(range(0, n_total, a.chunk_bags)):
        hi = min(lo + a.chunk_bags, n_total)
        sp = a.out_dir / f"shard_{sh_i:03d}.pt"
        if a.resume and sp.is_file() and sp.stat().st_size > 1024:
            shard_paths.append(str(sp))
            continue
        sub = sub_all[lo:hi]
        df_q = _bags_to_query_df(sub, store)
        if df_q.is_empty():
            continue
        keep_pres: dict[str, str] = {}
        for bag_id, tk, is_abs in sub.select("bag", "key", "absent").iter_rows():
            if not bool(is_abs) and tk:
                keep_pres[f"b_{int(bag_id)}"] = str(tk)
        res = predict_dataframe(
            df_q,
            assets,
            cfg,
            mask=ref_mask,
            strict=True,
            return_s2_pack=True,
            release_transient_assets=False,
            keep_present_keys_by_mid=keep_pres,
        )
        s2_map = res.s2_packs or {}
        packs: list[dict[str, np.ndarray]] = []
        meta: list[dict] = []
        for row in sub.select("bag", "key", "absent", "np", "synth", "domain", "cluster").iter_rows():
            bag_id, tk, is_abs, is_np_r, is_sy, dom, cl = row
            mid = f"b_{int(bag_id)}"
            entry = s2_map.get(mid)
            if entry is None:
                continue
            cks = entry["cand_keys"]
            t_idx = -1
            if not bool(is_abs) and tk:
                tk_s = str(tk)
                for ci, ck in enumerate(cks):
                    if ck == tk_s:
                        t_idx = ci
                        break
            if not bool(is_abs) and t_idx < 0:
                continue
            if bool(is_abs):
                n_absent += 1
            else:
                n_recalled += 1
            is_np_clean = bool(is_np_r) and (not bool(is_sy))
            w_b = 2.0 if is_np_clean else (1.5 if str(dom) == "timstof" else 1.0)
            packs.append(entry["pack"])
            meta.append(
                {
                    "bag": int(bag_id),
                    "target_idx": int(t_idx),
                    "is_absent": bool(is_abs),
                    "is_np": is_np_clean,
                    "domain": str(dom),
                    "cluster": int(cl),
                    "weight": float(w_b),
                    "fold": int(a.target_fold),
                    "outer_held": int(a.outer_held),
                }
            )
        if packs:
            save_s2v6_shard(sp, packs, meta)
            shard_paths.append(str(sp))
            n_saved += len(packs)
        del res, s2_map, packs, meta
        gc.collect()
        print(
            json.dumps(
                {
                    "shard": sh_i,
                    "done_bags": hi,
                    "total_bags": n_total,
                    "saved": n_saved,
                    "recalled": n_recalled,
                    "absent": n_absent,
                    "elapsed_s": round(time.time() - t0, 1),
                }
            ),
            flush=True,
        )

    manifest = {
        "target_fold": int(a.target_fold),
        "outer_held": int(a.outer_held),
        "n_saved": n_saved,
        "n_recalled": n_recalled,
        "n_absent": n_absent,
        "shards": shard_paths,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
