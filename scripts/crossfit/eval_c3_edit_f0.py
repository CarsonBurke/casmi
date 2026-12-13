from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import casmi.models
import casmi.models.inverse
from casmi.core.chem import formula_vector, parse_formula
from casmi.pipeline.crossfit import ROOT, catalogue, lb_calibrate, panel, roster

OUT = panel.RUNS / "c3_edit_reach"
BAG_CKPT = ROOT / "runs/inverse_base/v3-s2-f0/last.pt"
ISO_CKPT = ROOT / "runs/isophys/f0_p2/last.pt"
SHARD_ROOT = ROOT / "data/kaggle/casmi-inverse-catalogue-v1"
CAT_PANEL_ISO = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"


def _attach_worktrees() -> None:
    inv_models = ROOT / ".worktrees/inverse-base/src/casmi/models/inverse"
    if inv_models.is_dir() and str(inv_models) not in casmi.models.inverse.__path__:
        casmi.models.inverse.__path__.append(str(inv_models))
    iso_models = ROOT / ".worktrees/isophys/src/casmi/models"
    if iso_models.is_dir() and str(iso_models) not in casmi.models.__path__:
        casmi.models.__path__.append(str(iso_models))


def _featurize_smiles_batch(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    _attach_worktrees()
    from casmi.models.inverse.bag.molecules import WORDS, bit_words
    from casmi.models.inverse.fingerprint import fingerprint

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles_list)
    morgan = np.zeros((n, 32), dtype=np.uint64)
    idx_parts: list[np.ndarray] = []
    lens = np.zeros(n, dtype=np.int64)
    forms = np.zeros((n, 16), dtype=np.int16)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            idx_parts.append(np.zeros(0, dtype=np.uint16))
            continue
        arr = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8), bitorder="little").view(np.uint64)
        morgan[i] = arr
        fi, _ = fingerprint(smi)
        fi_a = np.asarray(fi, dtype=np.uint16)
        idx_parts.append(fi_a)
        lens[i] = len(fi_a)
        try:
            f_str = Chem.rdMolDescriptors.CalcMolFormula(mol)
            forms[i] = formula_vector(parse_formula(f_str))
        except Exception:
            pass
    off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    idx = np.concatenate(idx_parts) if off[-1] else np.zeros(0, dtype=np.uint16)
    words = np.zeros((n, WORDS), dtype=np.uint64)
    bit_words(morgan, off, idx, words)
    return words.view(np.int64), forms


def _unpack_morgan_only(fp_u64: np.ndarray, dev: torch.device) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(fp_u64, dtype=np.uint64).view(np.int64)).to(dev)
    shifts = torch.arange(64, device=dev, dtype=torch.int64)
    bits = ((t[:, :, None] >> shifts[None, None, :]) & 1).reshape(len(fp_u64), 2048).float()
    return F.normalize(bits, dim=-1)


def main() -> None:
    _attach_worktrees()
    from casmi.models.inverse.bag.model import unpack_bits
    from casmi.models.inverse.bag.serve import (
        ServeEngine,
        ShardMolecules,
        _pack_test_spectra,
        load_bag_checkpoint,
    )
    from casmi.models.inverse.bag.spectra import MAX_SCANS
    from casmi.models.isophys.score import load_isophys_checkpoint, score_raw_bags_candidates

    t0 = time.time()
    dev = torch.device("cuda")
    table = roster.load()
    ann = lb_calibrate.annotate_panel(table=table)
    c3_f0 = ann.filter((pl.col("fold") == 0) & (pl.col("class") == 3) & (pl.col("kind") == "np"))
    f0_mids = set(c3_f0["molecule_id"].to_list())

    batches = sorted(c3_f0["batch"].unique().to_list())
    q_df = pl.concat([pl.read_parquet(panel.QUERIES / f"batch{b:02d}/test.parquet").filter(pl.col("molecule_id").is_in(list(f0_mids))) for b in batches])

    bag_model, _, adduct_names, _ = load_bag_checkpoint(BAG_CKPT, dev)
    cat = catalogue.Catalogue()
    mols = ShardMolecules(cat, catalogue.STORE / "db_row.npy", SHARD_ROOT)
    spectra, neutral, mol_ids, scan_groups = _pack_test_spectra(q_df, adduct_names)
    n_q = len(mol_ids)
    scans = np.full((n_q, MAX_SCANS), -1, dtype=np.int32)
    mass = np.zeros(n_q, dtype=np.float64)
    for i, grp in enumerate(scan_groups):
        use = grp[:MAX_SCANS]
        scans[i, : len(use)] = use
        ms = neutral[np.asarray(use, dtype=np.int64)]
        ms = ms[np.isfinite(ms)]
        mass[i] = float(np.median(ms)) if len(ms) else 0.0

    engine = ServeEngine(bag_model, mols, spectra, dev)
    u = engine.encode_units(scans, mass)
    bit_q = F.normalize(u.get("bit_query", u.get("bits")), dim=-1).float()
    bit_q_m2 = F.normalize(bit_q[:, :2048], dim=-1)
    mid_to_qi = {m: i for i, m in enumerate(mol_ids)}

    cand_df = pl.read_parquet(OUT / "absent_np_f0_candidates.parquet").unique(["qid", "ik14"], keep="first")
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
    truth_iks = (
        c3_f0.select(qid=pl.col("molecule_id"), truth=pl.col("key"))
        .join(struct, left_on="truth", right_on="key", how="left")
        .select("qid", ik14=pl.concat_list("truth", "train_ik14s"))
        .explode("ik14")
        .drop_nulls("ik14")
        .filter(pl.col("ik14") != "")
        .unique()
    )
    truth_set = set(zip(truth_iks["qid"].to_list(), truth_iks["ik14"].to_list(), strict=True))

    db_seeds = pl.scan_parquet(ROOT / "data/db/structures.parquet").select("ik14").with_row_index("db_row").filter(
        pl.col("ik14").is_in(cand_df["seed_ik14"].unique().to_list())
    ).collect()
    db_to_cat = np.load(catalogue.STORE / "db_row.npy", mmap_mode="r")
    inv_map: dict[int, int] = {}
    need_db = set(db_seeds["db_row"].to_list())
    hits_idx = np.flatnonzero(np.isin(db_to_cat, np.fromiter(need_db, dtype=np.int64)))
    for cat_r in hits_idx.tolist():
        inv_map.setdefault(int(db_to_cat[cat_r]), cat_r)
    seed_to_cat = {}
    for ik, dr in zip(db_seeds["ik14"].to_list(), db_seeds["db_row"].to_list(), strict=True):
        if dr in inv_map and ik not in seed_to_cat:
            seed_to_cat[ik] = inv_map[dr]

    u_seed_iks = sorted(seed_to_cat.keys())
    u_seed_rows = np.array([seed_to_cat[k] for k in u_seed_iks], dtype=np.int64)
    order_r = np.argsort(u_seed_rows)
    fp_sorted = np.asarray(cat.fp[u_seed_rows[order_r]])
    fp_u = np.empty_like(fp_sorted)
    fp_u[order_r] = fp_sorted
    seed_m2 = _unpack_morgan_only(fp_u, dev)
    seed_scores_all = (bit_q_m2 @ seed_m2.T).cpu().numpy()
    seed_pos = {k: i for i, k in enumerate(u_seed_iks)}

    seed_pairs = cand_df.select("qid", "seed_ik14").unique()
    sc_vals = [float(seed_scores_all[mid_to_qi[q], seed_pos[s]]) if (q in mid_to_qi and s in seed_pos) else -1.0 for q, s in zip(seed_pairs["qid"].to_list(), seed_pairs["seed_ik14"].to_list(), strict=True)]
    seed_ranked = seed_pairs.with_columns(seed_sc=pl.Series(sc_vals, dtype=pl.Float64)).sort(["qid", "seed_sc"], descending=[False, True]).with_columns(
        seed_rank=pl.int_range(pl.len()).over("qid")
    )
    cand_r = cand_df.join(seed_ranked.select("qid", "seed_ik14", "seed_rank", "seed_sc"), on=["qid", "seed_ik14"], how="left")

    seed_cap_report = {}
    for cap in (25, 50, 100, 200, 10000):
        sub = cand_r.filter(pl.col("seed_rank") < cap)
        reached = len({q for q, ik in zip(sub["qid"].to_list(), sub["ik14"].to_list(), strict=True) if (q, ik) in truth_set})
        med_c = float(sub.group_by("qid").len()["len"].median()) if sub.height else 0.0
        seed_cap_report[str(cap)] = {"reached": reached, "total_cands": sub.height, "median_per_q": med_c}
    print("Seed-prescoring recall:", json.dumps(seed_cap_report, indent=2), flush=True)

    sub100 = cand_r.filter(pl.col("seed_rank") < 100)
    u_smis = sub100["smiles"].unique().to_list()
    chunks = [u_smis[i : i + 256] for i in range(0, len(u_smis), 256)]
    t1 = time.time()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("forkserver")) as ex:
        parts = list(ex.map(_featurize_smiles_batch, chunks))
    words_u = np.concatenate([p[0] for p in parts], axis=0)
    forms_u = np.concatenate([p[1] for p in parts], axis=0)
    smi_idx = {s: i for i, s in enumerate(u_smis)}
    print(f"Featurized {len(u_smis)} generated SMILES in {time.time() - t1:.1f}s", flush=True)

    words_t = torch.from_numpy(words_u).to(dev)
    scale = bag_model.bit_scale.clamp(max=float(bag_model.cfg.bit_scale_max)).float() if hasattr(bag_model, "bit_scale") else torch.tensor(50.0, device=dev)
    b_scores = np.empty((n_q, len(u_smis)), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(u_smis), 4096):
            z = min(a + 4096, len(u_smis))
            fb = F.normalize(unpack_bits(words_t[a:z]), dim=-1)
            b_scores[:, a:z] = (scale * (bit_q @ fb.T)).cpu().numpy()

    uniq_f, f_inv = np.unique(forms_u, axis=0, return_inverse=True)
    with torch.no_grad():
        f_ll = bag_model.formula.loglik(u["formula"][:, None], torch.from_numpy(uniq_f).to(dev)[None]).float().cpu().numpy() if bag_model.cfg.formula else np.zeros((n_q, len(uniq_f)), dtype=np.float32)

    top64_smis: list[list[str]] = []
    top64_iks: list[list[str]] = []
    top64_s1: list[np.ndarray] = []
    stage1_rec64 = 0
    for qi, mid in enumerate(mol_ids):
        sub_q = sub100.filter(pl.col("qid") == mid)
        if not sub_q.height:
            top64_smis.append([])
            top64_iks.append([])
            top64_s1.append(np.zeros(0, dtype=np.float64))
            continue
        pos = np.array([smi_idx[s] for s in sub_q["smiles"].to_list()], dtype=np.int64)
        s1_vals = b_scores[qi, pos] + f_ll[qi, f_inv[pos]]
        ord_c = np.argsort(-s1_vals)[:64]
        smis_q = [sub_q["smiles"][int(k)] for k in ord_c]
        iks_q = [sub_q["ik14"][int(k)] for k in ord_c]
        if any((mid, ik) in truth_set for ik in iks_q):
            stage1_rec64 += 1
        top64_smis.append(smis_q)
        top64_iks.append(iks_q)
        top64_s1.append(s1_vals[ord_c].astype(np.float64))
    print(f"BagModel v3 Stage-1 Recall@64 on generated C3: {stage1_rec64}/{n_q}", flush=True)

    raw_scans_list: list[list[dict]] = []
    q_by_mid: dict[str, list[dict]] = {}
    for row in q_df.iter_rows(named=True):
        q_by_mid.setdefault(str(row["molecule_id"]), []).append({
            "mz": np.asarray(row["ms2_mzs"] or [], dtype=np.float32),
            "intensity": np.asarray(row["ms2_normalized_intensities"] or [], dtype=np.float32),
            "precursor_mz": float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan"),
            "adduct": str(row["adduct"] or "[M+H]+"),
            "ce": row.get("collision_energy_ev"),
        })
    for mid in mol_ids:
        raw_scans_list.append(q_by_mid.get(mid, []))

    iso_model = load_isophys_checkpoint(ISO_CKPT, dev, use_ema=True)
    iso_out = score_raw_bags_candidates(iso_model, raw_scans_list, top64_smis, dev, use_cache=False, workers=4, use_bilateral=True)

    cat_iso = pl.read_parquet(CAT_PANEL_ISO).filter(pl.col("molecule_id").is_in(list(f0_mids)))
    cat_top = cat_iso.group_by("molecule_id").agg(
        cat_max_iso=pl.col("isophys_score").max(),
        cat_iso_scores=pl.col("isophys_score"),
        cat_bag_scores=(pl.col("s1") + pl.col("cross")),
    )
    cat_iso_map = {r["molecule_id"]: np.asarray(r["cat_iso_scores"], dtype=np.float64) for r in cat_top.iter_rows(named=True)}

    gen_rr_iso, gen_top1_iso, gen_top5_iso = [], [], []
    joint_rr_by_offset: dict[str, list[float]] = {str(off_v): [] for off_v in (0.0, -1.0, -2.0, -3.0)}
    for qi, mid in enumerate(mol_ids):
        iks_q = top64_iks[qi]
        if not iks_q:
            gen_rr_iso.append(0.0)
            gen_top1_iso.append(0.0)
            gen_top5_iso.append(0.0)
            for k_o in joint_rr_by_offset:
                joint_rr_by_offset[k_o].append(0.0)
            continue
        iso_sc = np.asarray(iso_out[qi]["score"], dtype=np.float64)
        ord_i = np.argsort(-iso_sc)
        rank_hit = next((rnk for rnk, idx_c in enumerate(ord_i.tolist()) if (mid, iks_q[idx_c]) in truth_set), None)
        gen_rr_iso.append(1.0 / (rank_hit + 1) if (rank_hit is not None and rank_hit < 25) else 0.0)
        gen_top1_iso.append(1.0 if rank_hit == 0 else 0.0)
        gen_top5_iso.append(1.0 if (rank_hit is not None and rank_hit < 5) else 0.0)

        cat_sc = cat_iso_map.get(mid, np.zeros(0, dtype=np.float64))
        for off_s, off_v in ((str(v), v) for v in (0.0, -1.0, -2.0, -3.0)):
            if rank_hit is None:
                joint_rr_by_offset[off_s].append(0.0)
            else:
                truth_sc = float(iso_sc[ord_i[rank_hit]]) + off_v
                n_better_gen = int(np.sum((iso_sc + off_v) > truth_sc))
                n_better_cat = int(np.sum(cat_sc > truth_sc))
                tot_rank = n_better_gen + n_better_cat
                joint_rr_by_offset[off_s].append(1.0 / (tot_rank + 1) if tot_rank < 25 else 0.0)

    rep = {
        "n_f0_absent_np": n_q,
        "seed_cap_report": seed_cap_report,
        "stage1_recall_at_64": stage1_rec64 / max(n_q, 1),
        "gen_only_isophys_rr25": float(np.mean(gen_rr_iso)),
        "gen_only_isophys_top1": float(np.mean(gen_top1_iso)),
        "gen_only_isophys_top5": float(np.mean(gen_top5_iso)),
        "joint_cat_plus_gen_rr25_by_offset": {k: float(np.mean(v)) for k, v in joint_rr_by_offset.items()},
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT / "eval_c3_f0_summary.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
