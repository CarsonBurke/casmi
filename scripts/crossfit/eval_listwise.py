from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.models.inverse.bag.molecules import Molecules
from casmi.models.inverse.bag.spectra import MAX_SCANS, Spectra
from casmi.models.listwise.model import within_group_mask
from casmi.models.listwise.serve import load_listwise_checkpoint, score_whole_bags
from casmi.pipeline.crossfit import ROOT, pack, roster


def _eval_rr(
    scores_list: list[np.ndarray],
    is_truth_list: list[np.ndarray],
    absent_flags: np.ndarray,
    only_cls_list: list[np.ndarray] | None = None,
    use_cls: bool = True,
) -> dict[str, float]:
    rrs: list[float] = []
    t1s: list[float] = []
    for i, (sc, tr) in enumerate(zip(scores_list, is_truth_list, strict=True)):
        if bool(absent_flags[i]):
            continue
        if len(sc) == 0:
            rrs.append(0.0)
            t1s.append(0.0)
            continue
        s_b = sc.copy()
        if not use_cls and only_cls_list is not None:
            s_b[only_cls_list[i]] = -1e18
        tp = np.flatnonzero(tr)
        if len(tp) == 0 or s_b[int(tp[0])] < -1e17:
            rrs.append(0.0)
            t1s.append(0.0)
            continue
        ord_b = np.argsort(-s_b, kind="stable")
        pos = int(np.flatnonzero(ord_b == int(tp[0]))[0])
        rrs.append(1.0 / (pos + 1) if pos < 25 else 0.0)
        t1s.append(1.0 if pos == 0 else 0.0)
    return {
        "rr": round(float(np.mean(rrs)), 4) if rrs else 0.0,
        "top1": round(float(np.mean(t1s)), 4) if t1s else 0.0,
        "n": len(rrs),
    }


def _fuse_within_formula(
    base_list: list[np.ndarray],
    delta_list: list[np.ndarray],
    fid_list: list[np.ndarray],
    valid_list: list[np.ndarray],
    alpha: float,
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for b, d, fid, vm in zip(base_list, delta_list, fid_list, valid_list, strict=True):
        n = len(b)
        if n == 0:
            out.append(b.copy())
            continue
        bt = torch.from_numpy(b[None, :].astype(np.float32))
        dt = torch.from_numpy((alpha * d)[None, :].astype(np.float32))
        ft = torch.from_numpy(fid[None, :])
        sf = ft[:, :, None] == ft[:, None, :]
        val = torch.from_numpy(vm[None, :].astype(np.bool_))
        fused = within_group_mask(bt, dt, sf, val)[0].numpy().astype(np.float64)
        out.append(fused)
    return out


def _dump_issued(
    mids: list[str],
    keys_list: list[list[str]],
    scores_list: list[np.ndarray],
    only_cls_list: list[np.ndarray] | None,
    use_cls: bool,
    out_path: Path,
) -> None:
    m_o: list[str] = []
    r_o: list[int] = []
    k_o: list[str] = []
    for mid, ks, sc, oc in zip(
        mids,
        keys_list,
        scores_list,
        only_cls_list if only_cls_list is not None else [None] * len(mids),
        strict=True,
    ):
        if len(sc) == 0:
            continue
        s_b = sc.copy()
        if not use_cls and oc is not None:
            s_b[oc] = -1e18
        ord_b = np.argsort(-s_b, kind="stable")
        seen: set[str] = set()
        rk = 0
        for p in ord_b.tolist():
            if s_b[p] < -1e17:
                continue
            k = ks[p]
            if k and k not in seen:
                seen.add(k)
                m_o.append(mid)
                r_o.append(rk)
                k_o.append(k)
                rk += 1
                if rk >= 25:
                    break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"molecule_id": m_o, "rank": pl.Series(r_o, dtype=pl.Int32), "key": k_o}
    ).write_parquet(out_path)


def eval_on_bundle(
    ckpt: Path,
    bundle_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "panel_f0",
    max_pairs: int = 512,
) -> dict:
    model, _, _ = load_listwise_checkpoint(ckpt, device, use_ema=True)
    bags = pl.read_parquet(bundle_dir / "bags.parquet")
    cands = pl.read_parquet(bundle_dir / "cands.parquet")
    ptr = np.load(bundle_dir / "bag_ptr.npy")
    is_t = np.load(bundle_dir / "is_truth.npy").astype(bool)
    fid_all = np.load(bundle_dir / "formula_id.npy")
    only_cls_all = np.load(bundle_dir / "only_in_class_arm.npy").astype(bool)
    bag_dec = np.load(bundle_dir / "bag_s1_decomp.npy")
    iso_sc = np.load(bundle_dir / "iso_scalars.npy")
    iso_r_cls = np.load(bundle_dir / "iso_r_slate_class.npy")
    iso_r_all = np.load(bundle_dir / "iso_r_slate_all.npy")
    iso_v = np.load(bundle_dir / "iso_valid.npy").astype(bool)

    rost = roster.load()
    p_data = pack.load()
    row_of = np.asarray(p_data["row_of"], dtype=np.int32)
    bag_to_scans: dict[int, list[int]] = {}
    for row in rost.select("bag", "scans").iter_rows():
        s_ids = np.asarray(row[1], dtype=np.int64)
        mapped = row_of[s_ids] if len(s_ids) else np.zeros(0, dtype=np.int32)
        bag_to_scans[int(row[0])] = [int(x) for x in mapped[mapped >= 0]]

    spectra = Spectra()
    spectra.ensure_iso_sidecar()
    mols = Molecules()

    nb = bags.height
    scans_arr = np.full((nb, MAX_SCANS), -1, dtype=np.int32)
    mass_arr = bags["query_mass"].to_numpy().astype(np.float64)
    bag_ids = bags["bag"].to_numpy().astype(np.int64)
    for i, bid in enumerate(bag_ids.tolist()):
        sc_l = bag_to_scans.get(bid, [])[:MAX_SCANS]
        scans_arr[i, : len(sc_l)] = sc_l

    cat_rows_all = cands["cat_row"].to_numpy().astype(np.int64)
    keys_all = cands["key"].to_list()
    cand_rows_list: list[np.ndarray] = []
    valid_pos_list: list[np.ndarray] = []
    valid_cls_list: list[np.ndarray] = []
    valid_all_list: list[np.ndarray] = []
    bag_sc_list: list[np.ndarray] = []
    bi_cls_list: list[np.ndarray] = []
    bi_all_list: list[np.ndarray] = []
    tr_list: list[np.ndarray] = []
    fid_list: list[np.ndarray] = []
    oc_list: list[np.ndarray] = []
    keys_list: list[list[str]] = []

    for i in range(nb):
        lo, hi = int(ptr[i]), int(ptr[i + 1])
        cr = cat_rows_all[lo:hi]
        oc = only_cls_all[lo:hi]
        vp = np.flatnonzero(cr >= 0)
        cand_rows_list.append(cr[vp])
        valid_pos_list.append(vp)
        valid_cls_list.append(cr >= 0)
        valid_all_list.append((cr >= 0) & ~oc)
        b_s = bag_dec[lo:hi, 0].astype(np.float64) + 0.5 * bag_dec[lo:hi, 1].astype(np.float64)
        bag_sc_list.append(b_s)
        iv = iso_v[lo:hi]
        ic = iso_sc[lo:hi, 1].astype(np.float64) + iso_sc[lo:hi, 4].astype(np.float64) + iso_r_cls[lo:hi].astype(np.float64)
        ia = iso_sc[lo:hi, 1].astype(np.float64) + iso_sc[lo:hi, 4].astype(np.float64) + iso_r_all[lo:hi].astype(np.float64)
        if iv.any():
            fc = float(np.min(ic[iv])) - 2.0
            fa = float(np.min(ia[iv])) - 2.0
            ic = np.where(iv, ic, fc)
            ia = np.where(iv, ia, fa)
        else:
            ic = np.zeros(hi - lo, dtype=np.float64)
            ia = np.zeros(hi - lo, dtype=np.float64)
        bi_cls_list.append(b_s + 4.0 * ic)
        bi_all_list.append(b_s + 4.0 * ia)
        tr_list.append(is_t[lo:hi])
        fid_list.append(fid_all[lo:hi])
        oc_list.append(oc)
        keys_list.append(keys_all[lo:hi])

    raw_s = score_whole_bags(model, mols, spectra, scans_arr, mass_arr, cand_rows_list, device, max_pairs_per_batch=max_pairs)
    list_sc_cls: list[np.ndarray] = []
    list_sc_all: list[np.ndarray] = []
    for i in range(nb):
        lo, hi = int(ptr[i]), int(ptr[i + 1])
        full = np.full(hi - lo, -20.0, dtype=np.float64)
        vp = valid_pos_list[i]
        if len(vp) > 0:
            full[vp] = raw_s[i]
        list_sc_cls.append(full)
        list_sc_all.append(full.copy())

    cls_diff_bags = [i for i in range(nb) if oc_list[i].any()]
    if cls_diff_bags:
        sub_scans = scans_arr[cls_diff_bags]
        sub_mass = mass_arr[cls_diff_bags]
        sub_rows: list[np.ndarray] = []
        sub_vps: list[np.ndarray] = []
        for bi in cls_diff_bags:
            lo, hi = int(ptr[bi]), int(ptr[bi + 1])
            cr = cat_rows_all[lo:hi]
            vp_a = np.flatnonzero((cr >= 0) & ~oc_list[bi])
            sub_rows.append(cr[vp_a])
            sub_vps.append(vp_a)
        raw_sub = score_whole_bags(model, mols, spectra, sub_scans, sub_mass, sub_rows, device, max_pairs_per_batch=max_pairs)
        for j, bi in enumerate(cls_diff_bags):
            lo, hi = int(ptr[bi]), int(ptr[bi + 1])
            full_a = np.full(hi - lo, -20.0, dtype=np.float64)
            if len(sub_vps[j]) > 0:
                full_a[sub_vps[j]] = raw_sub[j]
            list_sc_all[bi] = full_a

    abs_f = bags["truth_absent"].to_numpy().astype(bool)
    mids = bags["molecule_id"].to_list()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{tag}_listwise_scores.npy", np.concatenate(list_sc_cls) if nb else np.zeros(0, np.float64))
    np.save(out_dir / f"{tag}_listwise_scores_all.npy", np.concatenate(list_sc_all) if nb else np.zeros(0, np.float64))

    summary: dict[str, object] = {
        "ckpt": str(ckpt),
        "bundle": str(bundle_dir),
        "bag_only": _eval_rr(bag_sc_list, tr_list, abs_f),
        "bag_plus_iso": _eval_rr(bi_cls_list, tr_list, abs_f),
        "listwise_only": _eval_rr(list_sc_cls, tr_list, abs_f),
    }
    for alpha in (0.5, 1.0, 2.0, 3.0):
        fb = _fuse_within_formula(bag_sc_list, list_sc_cls, fid_list, valid_cls_list, alpha)
        fbi_c = _fuse_within_formula(bi_cls_list, list_sc_cls, fid_list, valid_cls_list, alpha)
        fbi_a = _fuse_within_formula(bi_all_list, list_sc_all, fid_list, valid_all_list, alpha)
        summary[f"bag_wg_a{alpha}"] = _eval_rr(fb, tr_list, abs_f)
        summary[f"bi_wg_a{alpha}"] = _eval_rr(fbi_c, tr_list, abs_f)
        summary[f"bi_wg_all_a{alpha}"] = _eval_rr(fbi_a, tr_list, abs_f, oc_list, False)
        if alpha == 1.0:
            _dump_issued(mids, keys_list, fbi_c, oc_list, True, out_dir / f"{tag}_bi_wg_a1__class.parquet")
            _dump_issued(mids, keys_list, fbi_a, oc_list, False, out_dir / f"{tag}_bi_wg_a1__all.parquet")
    (out_dir / f"{tag}_eval.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, default=ROOT / "runs/crossfit/s2_ranker/bundles_v5/panel_f0_v7_isov51")
    ap.add_argument("--c2-bundle", type=Path, default=ROOT / "runs/crossfit/s2_ranker/bundles_v5/c2_bench_v7_isov51")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-pairs", type=int, default=512)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {"panel_f0": eval_on_bundle(a.ckpt, a.bundle, a.out_dir, dev, tag="panel_f0", max_pairs=a.max_pairs)}
    if a.c2_bundle is not None and a.c2_bundle.is_dir():
        res["c2_bench"] = eval_on_bundle(a.ckpt, a.c2_bundle, a.out_dir, dev, tag="c2_bench", max_pairs=a.max_pairs)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
