"""Precompute strictly V4+H2-clean SpecEmbed-ANN v3 top-16 analog fingerprints (real library_open_v2
+ polarity-matched 404.6k DistillStore COCONUT+LOTUS) for W1, H1, NP500, and SwapGuard permuted queries.

ZERO sealed H2 access, ZERO NIST, ZERO pc_sids, ZERO LightGBM, strict v4_leak_check == 0 & h2_mask_leak_check == 0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))

from casmi import usage  # noqa: E402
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

DATA = _DATA_ROOT / "data"
SE3_CKPT = _DATA_ROOT / "runs/analogs/specembed_ann_v3/best.pt"
LIB_SE3_DIR = DATA / "cache/specembed_ann_v3_library_open_v2"
DISTILL_SE3_DIR = DATA / "cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean"
H2_MASK_PATH = DATA / "splits/h2_embargo_mask_library_open_v2.npy"
DISTILL_CAL_OFFSET = -0.04


def _load_v4_h2_forbid() -> set[str]:
    forbid = set(load_v4_embargo_keys(DATA))
    h2_mask = np.load(check_unsealed(H2_MASK_PATH))
    lib_df = pl.read_parquet(
        check_unsealed(DATA / "library_open_v2/structures.parquet"),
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


@torch.inference_mode()
def _topk_bank(
    z_q: torch.Tensor,
    emb_np: np.ndarray,
    blocked: np.ndarray,
    device: torch.device,
    *,
    top_n: int = 32,
    chunk: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    n_q = z_q.shape[0]
    zq_f = z_q.float()
    best_v = torch.full((n_q, top_n), -1e9, device=device, dtype=torch.float32)
    best_i = torch.zeros((n_q, top_n), device=device, dtype=torch.long)
    for c0 in range(0, len(emb_np), chunk):
        c1 = min(c0 + chunk, len(emb_np))
        eb = torch.from_numpy(np.array(emb_np[c0:c1], dtype=np.float16, copy=True)).to(device=device, dtype=torch.float32)
        sims = zq_f @ eb.T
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


def _query_polarity(pack_q: pl.DataFrame, qstore: SpectrumStore) -> tuple[np.ndarray, np.ndarray]:
    charges = qstore.adducts.charge
    aids = qstore.adduct_id
    n = pack_q.height
    pos_only = np.zeros(n, dtype=np.bool_)
    neg_only = np.zeros(n, dtype=np.bool_)
    for i, sp_list in enumerate(pack_q["spectra"].to_list()):
        has_p = False
        has_n = False
        for s in sp_list or ():
            si = int(s)
            if 0 <= si < len(aids):
                ch = int(charges[int(aids[si])])
                if ch > 0:
                    has_p = True
                elif ch < 0:
                    has_n = True
        pos_only[i] = has_p and not has_n
        neg_only[i] = has_n and not has_p
    return pos_only, neg_only


def _pack_smiles_fps(smiles_list: list[str], mc) -> dict[str, np.ndarray]:
    uniq = sorted({s for s in smiles_list if s})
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
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator

        RDLogger.DisableLog("rdApp.*")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        for s in missing:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
            out[s] = np.packbits(bits, bitorder="little").view(np.uint64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/specworld_native_zero_lgbm_20261205/se3_analogs")
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    with usage.Scope() as scope:
        forbid = _load_v4_h2_forbid()
        model, meta = load_specembed_checkpoint(check_unsealed(SE3_CKPT), device)
        model.eval()
        validate_specembed_index_compatibility(check_unsealed(LIB_SE3_DIR), se_ckpt_path=check_unsealed(SE3_CKPT))
        validate_specembed_index_compatibility(check_unsealed(DISTILL_SE3_DIR), se_ckpt_path=check_unsealed(SE3_CKPT))

        # Load library_open_v2 bank
        lib_keys_df = pl.read_parquet(check_unsealed(LIB_SE3_DIR / "keys.parquet"), columns=["key", "mol_id"])
        lib_struct = pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["mol_id", "smiles", "key"])
        lib_df = lib_keys_df.join(lib_struct.select("mol_id", "smiles"), on="mol_id", how="left", maintain_order="left")
        lib_keys = [str(k)[:14] for k in lib_df["key"].to_list()]
        lib_smiles = [str(s or "") for s in lib_df["smiles"].to_list()]
        lib_blocked = np.array([(k in forbid) or (not s) for k, s in zip(lib_keys, lib_smiles, strict=True)], dtype=np.bool_)
        lib_emb = np.load(check_unsealed(LIB_SE3_DIR / "embeddings.npy"), mmap_mode="r")

        # Load 404.6k DistillStore bank (polarity-matched)
        dis_df = pl.read_parquet(check_unsealed(DISTILL_SE3_DIR / "keys.parquet"), columns=["key", "smiles"])
        dis_keys = [str(k)[:14] for k in dis_df["key"].to_list()]
        dis_smiles = [str(s or "") for s in dis_df["smiles"].to_list()]
        dis_blocked = np.array([(k in forbid) or (not s) for k, s in zip(dis_keys, dis_smiles, strict=True)], dtype=np.bool_)
        dis_emb_all = np.load(check_unsealed(DISTILL_SE3_DIR / "embeddings.npy"), mmap_mode="r")
        dis_emb_pos = np.load(check_unsealed(DISTILL_SE3_DIR / "embeddings_pos.npy"), mmap_mode="r")
        dis_emb_neg = np.load(check_unsealed(DISTILL_SE3_DIR / "embeddings_neg.npy"), mmap_mode="r")

        assert not bool(np.any(~lib_blocked & np.array([k in forbid for k in lib_keys], dtype=np.bool_)))
        assert not bool(np.any(~dis_blocked & np.array([k in forbid for k in dis_keys], dtype=np.bool_)))

        panels = [
            ("w1", DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet", DATA / "corpus/spectra_store"),
            (
                "h1",
                DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
                DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            ),
            ("np500", DATA / "tmp/verifier_20261122/np500/table/queries.parquet", DATA / "bench/np-series/input-v1/input/spectra_store"),
            ("sg_perm", DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet", DATA / "bench/np-series/input-v1/input/spectra_store"),
        ]

        mc = FingerprintCache(DATA / "cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        summary: dict[str, dict] = {}
        k_out = int(args.top_k)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for pname, q_path, store_dir in panels:
            tp = time.monotonic()
            qstore = SpectrumStore(check_unsealed(store_dir))
            pack_q = pl.read_parquet(check_unsealed(q_path), columns=["qid", "spectra"]).with_columns(
                pl.col("qid").cast(pl.Int64)
            ).sort("qid")
            z_q, qids, q_is_neg_only = encode_query_bags_specembed(
                model, pack_q, qstore, device, use_fp16=(device.type == "cuda")
            )
            pos_only, neg_only = _query_polarity(pack_q, qstore)

            # Real library_open_v2 top-32
            lib_v, lib_i = _topk_bank(z_q, lib_emb, lib_blocked, device, top_n=32)

            # Polarity-matched DistillStore top-32
            dis_v = np.full((len(qids), 32), -1e9, dtype=np.float32)
            dis_i = np.zeros((len(qids), 32), dtype=np.int64)
            for mask, emb_bank in (
                (pos_only, dis_emb_pos),
                (neg_only, dis_emb_neg),
                (~(pos_only | neg_only), dis_emb_all),
            ):
                idxs = np.flatnonzero(mask)
                if len(idxs) > 0:
                    sv, si = _topk_bank(z_q[idxs], emb_bank, dis_blocked, device, top_n=32)
                    dis_v[idxs] = sv + DISTILL_CAL_OFFSET
                    dis_i[idxs] = si

            # Collect unique SMILES needed for top-k_out per query (both lib-only and merged union)
            need_smis: set[str] = set()
            lib_sel_smi: list[list[str]] = []
            lib_sel_cos = np.full((len(qids), k_out), -1.0, dtype=np.float32)
            uni_sel_smi: list[list[str]] = []
            uni_sel_cos = np.full((len(qids), k_out), -1.0, dtype=np.float32)
            uni_sel_dis = np.zeros((len(qids), k_out), dtype=np.bool_)
            v4_leaks = 0

            for qi in range(len(qids)):
                # Lib-only top-k_out
                l_seen: set[str] = set()
                l_smis: list[str] = []
                for j in range(lib_i.shape[1]):
                    idx = int(lib_i[qi, j])
                    c = float(lib_v[qi, j])
                    if c < -1e5:
                        continue
                    k14 = lib_keys[idx]
                    if k14 in forbid:
                        v4_leaks += 1
                        continue
                    if k14 in l_seen:
                        continue
                    l_seen.add(k14)
                    smi = lib_smiles[idx]
                    l_smis.append(smi)
                    lib_sel_cos[qi, len(l_smis) - 1] = c
                    need_smis.add(smi)
                    if len(l_smis) == k_out:
                        break
                lib_sel_smi.append(l_smis)

                # Merged union (lib + distill -0.04) top-k_out
                cands: list[tuple[float, str, str, bool]] = []
                for j in range(lib_i.shape[1]):
                    idx = int(lib_i[qi, j])
                    c = float(lib_v[qi, j])
                    if c > -1e5:
                        cands.append((c, lib_keys[idx], lib_smiles[idx], False))
                for j in range(dis_i.shape[1]):
                    idx = int(dis_i[qi, j])
                    c = float(dis_v[qi, j])
                    if c > -1e5:
                        cands.append((c, dis_keys[idx], dis_smiles[idx], True))
                cands.sort(key=lambda t: t[0], reverse=True)
                u_seen: set[str] = set()
                u_smis: list[str] = []
                for c, k14, smi, is_d in cands:
                    if k14 in forbid:
                        v4_leaks += 1
                        continue
                    if k14 in u_seen:
                        continue
                    u_seen.add(k14)
                    pos = len(u_smis)
                    u_smis.append(smi)
                    uni_sel_cos[qi, pos] = c
                    uni_sel_dis[qi, pos] = is_d
                    need_smis.add(smi)
                    if len(u_smis) == k_out:
                        break
                uni_sel_smi.append(u_smis)

            assert v4_leaks == 0, f"V4+H2 leak detected on {pname}: {v4_leaks}"
            fp_map = _pack_smiles_fps(list(need_smis), mc)
            lib_fps = np.zeros((len(qids), k_out, 32), dtype=np.uint64)
            uni_fps = np.zeros((len(qids), k_out, 32), dtype=np.uint64)
            lib_n = np.zeros(len(qids), dtype=np.int32)
            uni_n = np.zeros(len(qids), dtype=np.int32)
            for qi in range(len(qids)):
                cnt = 0
                for smi in lib_sel_smi[qi]:
                    fp = fp_map.get(smi)
                    if fp is not None:
                        lib_fps[qi, cnt] = fp
                        cnt += 1
                lib_n[qi] = cnt
                cnt = 0
                for smi in uni_sel_smi[qi]:
                    fp = fp_map.get(smi)
                    if fp is not None:
                        uni_fps[qi, cnt] = fp
                        cnt += 1
                uni_n[qi] = cnt

            out_npz = args.out_dir / f"{pname}_se3_analogs.npz"
            np.savez(
                out_npz,
                qids=qids.astype(np.int64),
                q_is_neg_only=q_is_neg_only.astype(np.bool_),
                lib_fps=lib_fps,
                lib_cos=lib_sel_cos,
                lib_n=lib_n,
                uni_fps=uni_fps,
                uni_cos=uni_sel_cos,
                uni_is_distill=uni_sel_dis,
                uni_n=uni_n,
            )
            summary[pname] = {
                "n_q": int(len(qids)),
                "neg_only_q": int(q_is_neg_only.sum()),
                "unique_analog_smiles": int(len(need_smis)),
                "mean_lib_cos1": round(float(np.mean(lib_sel_cos[:, 0])), 4),
                "mean_uni_cos1": round(float(np.mean(uni_sel_cos[:, 0])), 4),
                "distill_share_top16": round(float(uni_sel_dis.mean()), 4),
                "v4_h2_leaks": 0,
                "wall_s": round(time.monotonic() - tp, 2),
            }
            print(f"[{pname}] {summary[pname]}", flush=True)

        peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    rep = {
        "total_wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "peak_anon_gb": round(float(scope.anon_peak) / (1024**3), 3) if getattr(scope, "anon_peak", None) else None,
        "v4_leak_check": 0,
        "h2_mask_leak_check": 0,
        "panels": summary,
    }
    (args.out_dir / "se3_analogs_meta.json").write_text(json.dumps(rep, indent=2))
    print("DONE:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
