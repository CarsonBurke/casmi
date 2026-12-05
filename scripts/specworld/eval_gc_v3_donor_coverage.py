"""Stage-1 Donor Coverage Diagnostic: Measure exact MaxTan / T60 / T70 / T85 & cosine calibration
comparing `library_open_v2` vs `library_open_v2 + 403k V4+H2-clean DistillStore COCONUT+LOTUS`
(both all-6 pooled and polarity-matched!) on `z_np (204q, 96 heavy)` and `W1 C3/np (97q)` under
BOTH strict `v4clean` AND per-query truth-masked (`0` truth copies) regimes.

ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.absent.error_map_edit import DEFAULT_SPECTRA_STORE  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, pack_morgan  # noqa: E402
from casmi.generate.modular_np import load_v4_embargo_keys  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402

RDLogger.DisableLog("rdApp.*")

PREP_EVAL_DIR = Path("data/tmp/isorefine_v2_20261204/eval/prep")
DEFAULT_SPECEMBED_V3_CKPT = Path("runs/analogs/specembed_ann_v3/best.pt")
DEFAULT_LIB_CACHE = Path("data/cache/specembed_ann_v3_library_open_v2")
DEFAULT_DISTILL_CACHE = Path("data/cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean")
DEFAULT_DISTILL_POL_DIR = Path("data/tmp/specworld_gc_v3_20261205/distill_se3_pol")


def _load_v4_h2_forbid() -> set[str]:
    forbid = set(load_v4_embargo_keys(DATA_ROOT / "data"))
    h2_mask = np.load(check_unsealed(DATA_ROOT / "data/splits/h2_embargo_mask_library_open_v2.npy"))
    lib_df = pl.read_parquet(
        check_unsealed(DATA_ROOT / "data/library_open_v2/structures.parquet"),
        columns=["key", "train_ik14s"],
    ).filter(pl.Series(h2_mask))
    for k, tiks in zip(lib_df["key"].to_list(), lib_df["train_ik14s"].to_list(), strict=True):
        if k:
            forbid.add(str(k)[:14])
        if tiks:
            for t in tiks:
                if t:
                    forbid.add(str(t)[:14])
    return forbid


def _fps_for_smiles(smis: list[str], mc: FingerprintCache) -> dict[str, np.ndarray]:
    uniq = sorted({s for s in smis if s})
    out: dict[str, np.ndarray] = {}
    if not uniq:
        return out
    idx_arr, _, off_arr = mc.arrays()
    found = mc.found(pl.Series("smiles", uniq, dtype=pl.String))
    if found.height > 0:
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        packed = pack_morgan(idx_arr, off_arr, f_rows)
        for s, fp in zip(f_smis, packed, strict=True):
            out[s] = fp
    missing = [s for s in uniq if s not in out]
    if missing:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        for s in missing:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
            out[s] = np.packbits(bits, bitorder="little").view(np.uint64)
    return out


def _tanimoto_u64(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.bitwise_count(a & b).sum()) if hasattr(np, "bitwise_count") else int(sum(int(x).bit_count() for x in (a & b)))
    pa = int(np.bitwise_count(a).sum()) if hasattr(np, "bitwise_count") else int(sum(int(x).bit_count() for x in a))
    pb = int(np.bitwise_count(b).sum()) if hasattr(np, "bitwise_count") else int(sum(int(x).bit_count() for x in b))
    denom = pa + pb - inter
    return float(inter) / float(denom) if denom > 0 else 0.0


@torch.inference_mode()
def _topk_bank(
    z_q: torch.Tensor,
    emb_np: np.ndarray,
    blocked: np.ndarray | None,
    device: torch.device,
    *,
    top_n: int = 48,
    chunk: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    n_q = z_q.shape[0]
    zq_f = z_q.float()
    best_v = torch.full((n_q, top_n), -1e9, device=device, dtype=torch.float32)
    best_i = torch.zeros((n_q, top_n), device=device, dtype=torch.long)
    for c0 in range(0, len(emb_np), chunk):
        c1 = min(c0 + chunk, len(emb_np))
        eb = torch.from_numpy(np.asarray(emb_np[c0:c1], dtype=np.float16)).to(device=device, dtype=torch.float32)
        sims = zq_f @ eb.T
        if blocked is not None:
            blk_t = torch.from_numpy(blocked[c0:c1]).to(device)
            sims.masked_fill_(blk_t[None, :], -1e9)
        kc = min(top_n, c1 - c0)
        vc, ic = torch.topk(sims, k=kc, dim=-1)
        ic = ic + c0
        cv = torch.cat((best_v, vc), dim=-1)
        ci = torch.cat((best_i, ic), dim=-1)
        tv, tp = torch.topk(cv, k=top_n, dim=-1)
        best_v = tv
        best_i = torch.gather(ci, 1, tp)
        del eb, sims
    return best_v.cpu().numpy(), best_i.cpu().numpy()


def _query_polarity_flags(records: list[dict[str, Any]], sp_store: SpectrumStore, spec_field: str) -> tuple[np.ndarray, np.ndarray]:
    q_modes = sp_store.meta["mode"].to_list()
    pos_only = np.zeros(len(records), dtype=np.bool_)
    neg_only = np.zeros(len(records), dtype=np.bool_)
    for i, r in enumerate(records):
        ms = {str(q_modes[int(s)] or "") for s in r[spec_field] if 0 <= int(s) < len(q_modes)}
        if "positive" in ms and "negative" not in ms:
            pos_only[i] = True
        elif "negative" in ms and "positive" not in ms:
            neg_only[i] = True
    return pos_only, neg_only


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "data/tmp/specworld_gc_v3_20261205/donor_coverage_report.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with usage.Scope() as sc:
        t0 = time.monotonic()
        ckpt_p = check_unsealed(DATA_ROOT / DEFAULT_SPECEMBED_V3_CKPT)
        lib_cache = check_unsealed(DATA_ROOT / DEFAULT_LIB_CACHE)
        dist_cache = check_unsealed(DATA_ROOT / DEFAULT_DISTILL_CACHE)
        pol_dir = DATA_ROOT / DEFAULT_DISTILL_POL_DIR

        validate_specembed_index_compatibility(lib_cache, se_ckpt_path=ckpt_p)
        validate_specembed_index_compatibility(dist_cache, se_ckpt_path=ckpt_p)

        sp_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        se_model, _ = load_specembed_checkpoint(ckpt_p, device)

        znp_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "znp_records.json").read_text())
        npex_records = json.loads((DATA_ROOT / PREP_EVAL_DIR / "npex_records.json").read_text())
        w1_c3_records = [r for r in npex_records if r["cls"] == "C3"]

        # Map truth SMILES for diagnostic Tanimoto calculation ONLY (from unsealed eval meta)
        z_meta_df = pl.read_parquet(
            check_unsealed(DATA_ROOT / "data/tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet"),
            columns=["qid", "smiles"],
        )
        z_qid2smi = dict(zip(z_meta_df["qid"].to_list(), z_meta_df["smiles"].to_list(), strict=True))
        for r in znp_records:
            r["truth_smiles"] = str(z_qid2smi.get(int(r["qid"]), ""))

        w1_q_df = pl.read_parquet(
            check_unsealed(DATA_ROOT / "data/splits/queries.parquet"),
            columns=["key", "smiles"],
        )
        w1_k2smi = {str(k)[:14]: str(s) for k, s in zip(w1_q_df["key"].to_list(), w1_q_df["smiles"].to_list(), strict=True) if k and s}
        for r in w1_c3_records:
            r["truth_smiles"] = w1_k2smi.get(str(r["truth_key"])[:14], w1_k2smi.get(str(r.get("truth_ik14", ""))[:14], ""))

        # Encode queries ONCE
        z_q_map: dict[str, torch.Tensor] = {}
        pol_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for pname, recs, sf in (("z_np", znp_records, "raw_spectra"), ("w1_c3np", w1_c3_records, "w1_spectra")):
            q_df = pl.DataFrame({"qid": [int(r["qid"]) for r in recs], "spectra": [[int(s) for s in r[sf]] for r in recs]})
            zq, _, _ = encode_query_bags_specembed(se_model, q_df, sp_store, device, batch_size=256, use_fp16=True)
            z_q_map[pname] = zq
            pol_map[pname] = _query_polarity_flags(recs, sp_store, sf)
        del se_model
        torch.cuda.empty_cache()

        # Load library_open_v2 bank metadata + V4+H2 embargo mask
        v4_h2_forbid = _load_v4_h2_forbid()
        for r in (*znp_records, *npex_records):
            for col in ("truth_key", "truth_ik14"):
                k = str(r.get(col, ""))[:14]
                if k:
                    v4_h2_forbid.add(k)

        emb_lib = np.load(lib_cache / "embeddings.npy", mmap_mode="r")
        l_keys_df = pl.read_parquet(lib_cache / "keys.parquet", columns=["key", "mol_id"])
        lib_keys = [str(k)[:14] for k in l_keys_df["key"].to_list()]
        lib_mids = l_keys_df["mol_id"].to_numpy()
        st_df = pl.read_parquet(
            check_unsealed(DATA_ROOT / "data/library_open_v2/structures.parquet"),
            columns=["mol_id", "smiles", "n_heavy", "train_ik14s"],
        )
        mid2smi = dict(zip(st_df["mol_id"].to_list(), st_df["smiles"].to_list(), strict=True))
        mid2nh = dict(zip(st_df["mol_id"].to_list(), st_df["n_heavy"].to_list(), strict=True))
        mid2tik = dict(zip(st_df["mol_id"].to_list(), st_df["train_ik14s"].to_list(), strict=True))
        lib_blk_v4 = np.zeros(len(lib_keys), dtype=np.bool_)
        for i, lk in enumerate(lib_keys):
            if lk in v4_h2_forbid:
                lib_blk_v4[i] = True
                continue
            tiks = mid2tik.get(int(lib_mids[i])) or []
            if any(str(t)[:14] in v4_h2_forbid for t in tiks if t):
                lib_blk_v4[i] = True
        lib_smis = [mid2smi.get(int(m), "") for m in lib_mids.tolist()]
        lib_nh = np.array([int(mid2nh.get(int(m), 0)) for m in lib_mids.tolist()], dtype=np.int16)
        del l_keys_df, st_df

        # Load DistillStore bank (already V4+H2-clean!)
        emb_dist_all6 = np.load(dist_cache / "embeddings.npy", mmap_mode="r")
        emb_dist_pos = np.load(pol_dir / "embeddings_pos.npy", mmap_mode="r") if (pol_dir / "embeddings_pos.npy").is_file() else None
        emb_dist_neg = np.load(pol_dir / "embeddings_neg.npy", mmap_mode="r") if (pol_dir / "embeddings_neg.npy").is_file() else None
        d_df = pl.read_parquet(dist_cache / "keys.parquet", columns=["key", "smiles", "n_heavy"])
        dist_keys = [str(k)[:14] for k in d_df["key"].to_list()]
        dist_smis = d_df["smiles"].to_list()
        dist_nh = d_df["n_heavy"].to_numpy().astype(np.int16)
        assert not any(k in v4_h2_forbid for k in dist_keys), "DistillStore index contains V4/H2-embargoed key!"

        mc = FingerprintCache(DATA_ROOT / "data/cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)

        report: dict[str, Any] = {
            "n_lib_keys": len(lib_keys),
            "n_lib_v4clean": int((~lib_blk_v4).sum()),
            "n_distill_v4h2clean": len(dist_keys),
            "panels": {},
        }

        for pname, recs in (("z_np", znp_records), ("w1_c3np", w1_c3_records)):
            zq = z_q_map[pname]
            pos_only, neg_only = pol_map[pname]
            lv_v4, li_v4 = _topk_bank(zq, emb_lib, lib_blk_v4, device)
            lv_mk, li_mk = _topk_bank(zq, emb_lib, None, device)
            dv_all6, di_all6 = _topk_bank(zq, emb_dist_all6, None, device)
            if emb_dist_pos is not None and emb_dist_neg is not None:
                dv_pos, di_pos = _topk_bank(zq, emb_dist_pos, None, device)
                dv_neg, di_neg = _topk_bank(zq, emb_dist_neg, None, device)
            else:
                dv_pos, di_pos, dv_neg, di_neg = dv_all6, di_all6, dv_all6, di_all6

            # Gather all candidate SMILES + truth SMILES + blind seed SMILES for fast FP lookup
            need_smis: list[str] = []
            for r in recs:
                if r.get("truth_smiles"):
                    need_smis.append(str(r["truth_smiles"]))
                for s in r.get("seed_smiles", [])[:4]:
                    need_smis.append(str(s))
            for arr_i, smi_arr in (
                (li_v4, lib_smis), (li_mk, lib_smis),
                (di_all6, dist_smis), (di_pos, dist_smis), (di_neg, dist_smis),
            ):
                for row in arr_i.tolist():
                    for idx in row[:24]:
                        need_smis.append(smi_arr[idx])
            fp_map = _fps_for_smiles(need_smis, mc)

            panel_out: dict[str, Any] = {}
            for regime in ("v4clean", "masked"):
                lv, li = (lv_v4, li_v4) if regime == "v4clean" else (lv_mk, li_mk)
                for bank_mode in ("lib_only", "lib_plus_distill_all6", "lib_plus_distill_polmatch"):
                    mt6, mt16, seed_mt, top1_sims = [], [], [], []
                    mt6_h, mt16_h = [], []
                    cos_bins: dict[str, list[float]] = {">=0.60": [], ">=0.70": [], ">=0.75": [], ">=0.80": [], "<0.70": []}
                    dist_share_top6 = 0
                    tot_top6 = 0

                    for qi, r in enumerate(recs):
                        tfp = fp_map.get(str(r.get("truth_smiles", "")))
                        if tfp is None:
                            continue
                        forbid_q = {str(r["truth_key"])[:14], str(r.get("truth_ik14", ""))[:14]}
                        for smk in r.get("seed_mks", []):
                            forbid_q.add(str(smk)[:14])

                        cands: list[tuple[float, str, str, str]] = []  # (sim, key, smi, src)
                        for s_v, idx in zip(lv[qi].tolist(), li[qi].tolist(), strict=True):
                            if s_v < -1e5 or not 4 <= int(lib_nh[idx]) <= 96:
                                continue
                            k = lib_keys[idx]
                            if k in forbid_q:
                                continue
                            smi = lib_smis[idx]
                            if smi:
                                cands.append((float(s_v), k, smi, "lib"))
                        if bank_mode != "lib_only":
                            if bank_mode == "lib_plus_distill_polmatch":
                                if pos_only[qi]:
                                    dv_q, di_q = dv_pos[qi], di_pos[qi]
                                elif neg_only[qi]:
                                    dv_q, di_q = dv_neg[qi], di_neg[qi]
                                else:
                                    dv_q, di_q = dv_all6[qi], di_all6[qi]
                            else:
                                dv_q, di_q = dv_all6[qi], di_all6[qi]
                            for s_v, idx in zip(dv_q.tolist(), di_q.tolist(), strict=True):
                                if s_v < -1e5 or not 4 <= int(dist_nh[idx]) <= 96:
                                    continue
                                k = dist_keys[idx]
                                if k in forbid_q:
                                    continue
                                smi = dist_smis[idx]
                                if smi:
                                    cands.append((float(s_v), k, smi, "distill"))

                        cands.sort(key=lambda x: -x[0])
                        dedup: list[tuple[float, str, str]] = []
                        seen_k: set[str] = set()
                        for s_v, k, smi, src in cands:
                            if k in seen_k:
                                continue
                            seen_k.add(k)
                            dedup.append((s_v, smi, src))
                            if len(dedup) >= 16:
                                break

                        tans = [_tanimoto_u64(tfp, fp_map[smi]) for _, smi, _ in dedup if smi in fp_map]
                        m6 = max(tans[:6]) if tans[:6] else 0.0
                        m16 = max(tans[:16]) if tans[:16] else 0.0
                        mt6.append(m6)
                        mt16.append(m16)
                        if r.get("is_heavy_500"):
                            mt6_h.append(m6)
                            mt16_h.append(m16)
                        s_tans = [_tanimoto_u64(tfp, fp_map[s]) for s in r.get("seed_smiles", [])[:4] if s in fp_map]
                        seed_mt.append(max(s_tans) if s_tans else 0.0)
                        if dedup:
                            top1_sims.append(dedup[0][0])
                            for s_v, smi, src in dedup[:6]:
                                tot_top6 += 1
                                if src == "distill":
                                    dist_share_top6 += 1
                                if smi in fp_map:
                                    tv = _tanimoto_u64(tfp, fp_map[smi])
                                    if s_v >= 0.80:
                                        cos_bins[">=0.80"].append(tv)
                                    if s_v >= 0.75:
                                        cos_bins[">=0.75"].append(tv)
                                    if s_v >= 0.70:
                                        cos_bins[">=0.70"].append(tv)
                                    if s_v >= 0.60:
                                        cos_bins[">=0.60"].append(tv)
                                    if s_v < 0.70:
                                        cos_bins["<0.70"].append(tv)

                    def _summ(arr: list[float]) -> dict[str, float]:
                        a = np.asarray(arr, dtype=np.float64)
                        return {
                            "n": int(len(a)),
                            "mean": round(float(a.mean()), 4) if len(a) else 0.0,
                            "ge_040": round(float((a >= 0.40).mean()), 4) if len(a) else 0.0,
                            "ge_060": round(float((a >= 0.60).mean()), 4) if len(a) else 0.0,
                            "ge_070": round(float((a >= 0.70).mean()), 4) if len(a) else 0.0,
                            "ge_085": round(float((a >= 0.85).mean()), 4) if len(a) else 0.0,
                        }

                    key_name = f"{regime}__{bank_mode}"
                    panel_out[key_name] = {
                        "all_top6": _summ(mt6),
                        "all_top16": _summ(mt16),
                        "heavy_top6": _summ(mt6_h),
                        "heavy_top16": _summ(mt16_h),
                        "distill_share_top6": round(dist_share_top6 / max(tot_top6, 1), 4),
                        "top1_cos_p50": round(float(np.median(top1_sims)), 4) if top1_sims else 0.0,
                        "top1_cos_ge070_frac": round(float((np.asarray(top1_sims) >= 0.70).mean()), 4) if top1_sims else 0.0,
                        "cos_to_mean_tan_top6": {
                            k_b: {"n": len(v_b), "mean_tan": round(float(np.mean(v_b)), 4) if v_b else 0.0, "ge060": round(float((np.asarray(v_b) >= 0.60).mean()), 4) if v_b else 0.0}
                            for k_b, v_b in cos_bins.items()
                        },
                    }
            report["panels"][pname] = panel_out

        report["wall_s"] = round(time.monotonic() - t0, 2)
    report["usage"] = sc.report()
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
