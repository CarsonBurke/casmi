from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap

from casmi.core.chem import formula_vector, metric_keys, morgan_fingerprints, parse_formula
from casmi.pipeline.crossfit import OUT, ROOT, catalogue

CAT_V2 = OUT / "catalogue_v2"
CAT_V3 = OUT / "catalogue_v3"
PROTON = 1.007276466812
LIB_OPEN_V2_ST = ROOT / "data/library_open_v2/structures.parquet"
ENVEDA180_PQ = ROOT / "data/raw/enveda180_zenodo/enveda-180-filtered.parquet"
COCONUT_11_ZIP = ROOT / "data/raw/coconut/coconut_csv_lite-11-2026.zip"


def _canon_chunk(smis: list[str]) -> list[tuple[str, str, str, int, float, int]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, str, int, float, int]] = []
    for s in smis:
        if not s:
            out.append(("", "", "", 0, float("nan"), 0))
            continue
        s_use = s
        if "." in s_use:
            parts = [p for p in s_use.split(".") if p]
            best_m = None
            best_n = -1
            for p in parts:
                mp_mol = Chem.MolFromSmiles(p)
                if mp_mol is not None and mp_mol.GetNumHeavyAtoms() > best_n:
                    best_n = mp_mol.GetNumHeavyAtoms()
                    best_m = mp_mol
            mol = best_m
        else:
            mol = Chem.MolFromSmiles(s_use)
        if mol is None:
            out.append(("", "", "", 0, float("nan"), 0))
            continue
        n_heavy = int(mol.GetNumHeavyAtoms())
        if n_heavy <= 0 or n_heavy > 96:
            out.append(("", "", "", 0, float("nan"), 0))
            continue
        chg = int(Chem.GetFormalCharge(mol))
        mass = float(Descriptors.ExactMolWt(mol)) - float(chg) * PROTON
        if not np.isfinite(mass) or mass <= 0.0:
            out.append(("", "", "", 0, float("nan"), 0))
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=False)
        ik = Chem.MolToInchiKey(mol)
        ik14 = ik[:14] if ik and len(ik) >= 14 else ""
        out.append((can_smi, ik14, form, chg, mass, n_heavy))
    return out


def _featurize_smiles(smis: list[str], workers: int) -> list[tuple[str, str, str, int, float, int]]:
    if not smis:
        return []
    if workers <= 1 or len(smis) <= 4096:
        return _canon_chunk(smis)
    chunk = max(1024, (len(smis) + workers * 4 - 1) // (workers * 4))
    parts = [smis[i : i + chunk] for i in range(0, len(smis), chunk)]
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as ex:
        res = []
        for p in ex.map(_canon_chunk, parts):
            res.extend(p)
        return res


def _find_existing_keys(query_keys: set[str], store_dir: Path, cat_v2_dir: Path) -> set[str]:
    if not query_keys:
        return set()
    ext_v2 = pl.read_parquet(cat_v2_dir / "ext.parquet", columns=["metric_key", "ik14"])
    ext_set = set(ext_v2["metric_key"].drop_nulls().to_list()) | set(ext_v2["ik14"].drop_nulls().to_list())
    found = query_keys & ext_set
    rem = query_keys - found
    if not rem:
        return found
    rem_b = np.sort(np.fromiter((k.encode("ascii", "ignore") for k in rem), dtype="S14", count=len(rem)))
    hit_mask = np.zeros(len(rem_b), dtype=np.bool_)
    for fname in ("ik14.npy", "key.npy"):
        fp = store_dir / fname
        if not fp.is_file():
            continue
        arr = np.load(fp, mmap_mode="r")
        step = 4_000_000
        for lo in range(0, len(arr), step):
            chunk = np.asarray(arr[lo : lo + step], dtype="S14")
            idx = np.searchsorted(rem_b, chunk)
            valid = idx < len(rem_b)
            if valid.any():
                vi = idx[valid]
                eq = rem_b[vi] == chunk[valid]
                if eq.any():
                    hit_mask[vi[eq]] = True
            if hit_mask.all():
                break
        if hit_mask.all():
            break
    if hit_mask.any():
        found.update(b.decode("ascii", "ignore") for b in rem_b[hit_mask].tolist())
    return found


def build_catalogue_v3(
    out_dir: Path = CAT_V3,
    *,
    cat_v2_dir: Path = CAT_V2,
    store_dir: Path = catalogue.STORE,
    workers: int = 8,
    extra_ms2_parquet: Path | None = None,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_manifest = json.loads((cat_v2_dir / "manifest.json").read_text())
    n_base = int(v2_manifest["store_rows"])
    x_v2 = int(v2_manifest["extension_rows"])
    prior_cols = list(v2_manifest["prior"])
    col_idx = {name: i for i, name in enumerate(prior_cols)}

    ext_v2_df = pl.read_parquet(cat_v2_dir / "ext.parquet")
    ext_v2_mass = np.load(cat_v2_dir / "ext_mass.npy")
    ext_v2_ok = np.load(cat_v2_dir / "ext_ok.npy").copy()
    ext_v2_fp = np.load(cat_v2_dir / "ext_fp.npy").copy()
    ext_v2_form = np.load(cat_v2_dir / "ext_formula.npy").copy()
    v2_prior = np.load(cat_v2_dir / "prior.npy", mmap_mode="r")
    ext_v2_prior = np.array(v2_prior[n_base : n_base + x_v2], dtype=np.float16, copy=True)

    bad_idx = np.flatnonzero(~ext_v2_ok)
    n_repaired = 0
    if len(bad_idx):
        bad_smis = [str(ext_v2_df["smiles"][int(i)] or "") for i in bad_idx.tolist()]
        rep_feats = _featurize_smiles(bad_smis, workers)
        rep_ok_pos: list[int] = []
        rep_smis_ok: list[str] = []
        rep_forms_ok: list[str] = []
        rep_heavy_ok: list[int] = []
        for idx_local, (can_smi, _ik14, form, _chg, _m, nh) in enumerate(rep_feats):
            if can_smi and form:
                try:
                    fv = formula_vector(parse_formula(form.split("+")[0].split("-")[0]))
                    rep_ok_pos.append(int(bad_idx[idx_local]))
                    rep_smis_ok.append(can_smi)
                    rep_forms_ok.append(form)
                    rep_heavy_ok.append(nh)
                    ext_v2_form[int(bad_idx[idx_local])] = fv
                except Exception:
                    pass
        if rep_ok_pos:
            rep_fp = morgan_fingerprints(rep_smis_ok, workers)
            for j, pos in enumerate(rep_ok_pos):
                if rep_fp[j].any():
                    ext_v2_fp[pos] = rep_fp[j]
                    ext_v2_ok[pos] = True
                    ext_v2_prior[pos, col_idx["atoms"]] = np.float16(rep_heavy_ok[j] / 32.0)
                    n_repaired += 1
    print(f"[catalogue_v3] repaired {n_repaired}/{len(bad_idx)} ext_ok=False rows in {time.time() - t0:.1f}s", flush=True)

    raw_cand_rows: list[tuple[str, str, str, bool]] = []
    seen_new: set[str] = set()

    if COCONUT_11_ZIP.is_file():
        with zipfile.ZipFile(COCONUT_11_ZIP) as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as fh:
                c11 = pl.read_csv(fh, columns=["standard_inchi_key", "canonical_smiles"], infer_schema_length=1000)
        c11 = (
            c11.with_columns(ik14=pl.col("standard_inchi_key").str.slice(0, 14))
            .drop_nulls(["ik14", "canonical_smiles"])
            .unique("ik14", keep="first")
        )
        for k, s in zip(c11["ik14"].to_list(), c11["canonical_smiles"].to_list(), strict=True):
            if k and s and k not in seen_new:
                seen_new.add(k)
                raw_cand_rows.append((str(k), str(s), "coconut_2026_11", True))

    if LIB_OPEN_V2_ST.is_file():
        st = pl.read_parquet(LIB_OPEN_V2_ST, columns=["key", "smiles"])
        for k, s in zip(st["key"].to_list(), st["smiles"].to_list(), strict=True):
            if k and s and k not in seen_new:
                seen_new.add(k)
                raw_cand_rows.append((str(k), str(s), "library_open_v2", False))

    if ENVEDA180_PQ.is_file():
        e180 = (
            pl.scan_parquet(ENVEDA180_PQ)
            .select(ik14=pl.col("inchikey").str.slice(0, 14), smiles=pl.col("smiles"))
            .drop_nulls()
            .unique("ik14", keep="first")
            .collect(engine="streaming")
        )
        for k, s in zip(e180["ik14"].to_list(), e180["smiles"].to_list(), strict=True):
            if k and s and k not in seen_new:
                seen_new.add(k)
                raw_cand_rows.append((str(k), str(s), "enveda180", False))

    if extra_ms2_parquet is not None and extra_ms2_parquet.is_file():
        ex = pl.read_parquet(extra_ms2_parquet)
        kc = "metric_key" if "metric_key" in ex.columns else ("key" if "key" in ex.columns else "inchikey14")
        sc = "normalized_smiles" if "normalized_smiles" in ex.columns else "smiles"
        ex_u = ex.select(k=pl.col(kc).cast(pl.String), s=pl.col(sc).cast(pl.String)).drop_nulls().unique("k", keep="first")
        for k, s in zip(ex_u["k"].to_list(), ex_u["s"].to_list(), strict=True):
            if k and s and k not in seen_new:
                seen_new.add(k)
                raw_cand_rows.append((str(k), str(s), "open_ext_v3", False))

    existing_raw = _find_existing_keys(seen_new, store_dir, cat_v2_dir)
    cand_rows = [r for r in raw_cand_rows if r[0] not in existing_raw]
    del raw_cand_rows, seen_new, existing_raw
    print(f"[catalogue_v3] collected {len(cand_rows):,} candidate new structures in {time.time() - t0:.1f}s", flush=True)

    raw_smis = [r[1] for r in cand_rows]
    feats = _featurize_smiles(raw_smis, workers)
    valid_smis: list[str] = []
    valid_meta: list[tuple[str, str, str, int, float, int, str, bool]] = []
    for (raw_k, _raw_s, src, is_coco), (can_smi, ik14, form, chg, mass, nh) in zip(cand_rows, feats, strict=True):
        if not can_smi or not form or not np.isfinite(mass) or mass <= 0.0:
            continue
        valid_smis.append(can_smi)
        valid_meta.append((can_smi, ik14 or raw_k, form, chg, mass, nh, src, is_coco))

    mks = [k.decode() if k else "" for k in metric_keys(valid_smis, workers)]
    existing_mk = _find_existing_keys({mk for mk in mks if mk}, store_dir, cat_v2_dir)
    new_dedup: dict[str, tuple[str, str, str, int, float, int, str, bool]] = {}
    for mk, rec in zip(mks, valid_meta, strict=True):
        if not mk or mk in existing_mk:
            continue
        prev = new_dedup.get(mk)
        if prev is None:
            new_dedup[mk] = rec
        elif rec[7] and not prev[7]:
            new_dedup[mk] = (prev[0], prev[1], prev[2], prev[3], prev[4], prev[5], rec[6], True)

    new_mks = list(new_dedup.keys())
    new_recs = [new_dedup[k] for k in new_mks]
    n_new = len(new_mks)
    print(f"[catalogue_v3] canonicalized {n_new:,} net-new unique metric_keys in {time.time() - t0:.1f}s", flush=True)

    new_smis = [r[0] for r in new_recs]
    new_fp = morgan_fingerprints(new_smis, workers) if n_new else np.zeros((0, 32), dtype=np.uint64)
    new_ok = new_fp.any(axis=1)
    new_form = np.zeros((n_new, 16), dtype=np.int16)
    for i, r in enumerate(new_recs):
        try:
            new_form[i] = formula_vector(parse_formula(r[2].split("+")[0].split("-")[0]))
        except Exception:
            new_ok[i] = False
    new_mass = np.array([r[4] for r in new_recs], dtype=np.float64)
    new_prior = np.zeros((n_new, len(prior_cols)), dtype=np.float16)
    if n_new:
        coco_mask = np.array([r[7] for r in new_recs], dtype=np.bool_)
        new_prior[:, col_idx["in_coconut"]] = coco_mask.astype(np.float16)
        new_prior[:, col_idx["atoms"]] = np.array([r[5] / 32.0 for r in new_recs], dtype=np.float16)
        coco_idx = np.flatnonzero(coco_mask & new_ok)
        if len(coco_idx):
            npl = catalogue.compute_np_likeness([new_smis[i] for i in coco_idx.tolist()], workers)
            fin = np.isfinite(npl)
            new_prior[coco_idx[fin], col_idx["np_likeness"]] = npl[fin].astype(np.float16)
            new_prior[coco_idx[fin], col_idx["has_np_likeness"]] = np.float16(1.0)

    new_ext_df = pl.DataFrame(
        {
            "metric_key": new_mks,
            "ik14": [r[1] for r in new_recs],
            "smiles": new_smis,
            "formula": [r[2] for r in new_recs],
            "charge": pl.Series([r[3] for r in new_recs], dtype=pl.Int32),
            "primary_source": [r[6] for r in new_recs],
        }
    )

    all_ext_df = pl.concat([ext_v2_df, new_ext_df], how="vertical_relaxed")
    all_mass = np.concatenate([ext_v2_mass, new_mass])
    all_fp = np.concatenate([ext_v2_fp, new_fp], axis=0)
    all_form = np.concatenate([ext_v2_form, new_form], axis=0)
    all_ok = np.concatenate([ext_v2_ok, new_ok])
    all_ext_prior = np.concatenate([ext_v2_prior, new_prior], axis=0)

    ord_idx = np.lexsort((np.asarray(all_ext_df["metric_key"].to_list(), dtype=object), all_mass))
    all_ext_df = all_ext_df[ord_idx.tolist()]
    all_mass = np.ascontiguousarray(all_mass[ord_idx], dtype=np.float64)
    all_fp = np.ascontiguousarray(all_fp[ord_idx], dtype=np.uint64)
    all_form = np.ascontiguousarray(all_form[ord_idx], dtype=np.int16)
    all_ok = np.ascontiguousarray(all_ok[ord_idx], dtype=np.bool_)
    all_ext_prior = np.ascontiguousarray(all_ext_prior[ord_idx], dtype=np.float16)

    x_tot = int(all_ext_df.height)
    prior_path = out_dir / "prior.npy"
    prior_tmp = prior_path.with_name(f".{prior_path.name}.{os.getpid()}.tmp")
    out_prior = open_memmap(prior_tmp, mode="w+", dtype=np.float16, shape=(n_base + x_tot, len(prior_cols)))
    chunk_rows = 4_000_000
    for lo in range(0, n_base, chunk_rows):
        hi = min(lo + chunk_rows, n_base)
        out_prior[lo:hi] = v2_prior[lo:hi]
    out_prior[n_base : n_base + x_tot] = all_ext_prior
    out_prior.flush()
    del out_prior, v2_prior
    os.replace(prior_tmp, prior_path)

    catalogue._atomic_save_npy(out_dir / "ext_fp.npy", all_fp)
    catalogue._atomic_save_npy(out_dir / "ext_formula.npy", all_form)
    catalogue._atomic_save_npy(out_dir / "ext_mass.npy", all_mass)
    catalogue._atomic_save_npy(out_dir / "ext_ok.npy", all_ok)
    all_ext_df.write_parquet(out_dir / "ext.parquet")

    src_counts = dict(all_ext_df.group_by("primary_source").len().sort("len", descending=True).iter_rows())
    manifest = {
        "schema": "catalogue-v3",
        "store_build": v2_manifest["store_build"],
        "store_rows": n_base,
        "extension_rows": x_tot,
        "extension_unreadable": int((~all_ok).sum()),
        "extension_repaired_from_v2": n_repaired,
        "extension_net_new_v3": n_new,
        "prior": prior_cols,
        "sources": list(src_counts.keys()),
        "source_counts": src_counts,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[catalogue_v3] done in {time.time() - t0:.1f}s: ext={x_tot:,} (+{n_new:,}), unreadable={(~all_ok).sum()}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=CAT_V3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--extra-ms2", type=Path, default=None)
    args = ap.parse_args()
    m = build_catalogue_v3(args.out_dir, workers=args.workers, extra_ms2_parquet=args.extra_ms2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
