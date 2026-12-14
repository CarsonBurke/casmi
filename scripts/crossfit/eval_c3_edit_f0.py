from __future__ import annotations

import contextlib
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

import casmi.core
import casmi.models
import casmi.models.inverse
import casmi.nn
from casmi.core.chem import formula_vector, parse_formula
from casmi.pipeline.crossfit import ROOT, catalogue, lb_calibrate, panel, roster

OUT = panel.RUNS / "c3_edit_reach"
BAG_CKPT = ROOT / "runs/inverse_base/v3-s2-f0/last.pt"
ISO_CKPT = ROOT / "runs/isophys/f0_p2/last.pt"
SHARD_ROOT = ROOT / "data/kaggle/casmi-inverse-catalogue-v1"
CAT_PANEL_ISO = ROOT / "runs/isophys/f0_p2/panel_s2_v3_raw_top_f0.parquet"


def _attach_worktrees() -> None:
    inv_src = ROOT / ".worktrees/inverse-base/src/casmi"
    for pkg, sub in (
        (casmi.core, inv_src / "core"),
        (casmi.nn, inv_src / "nn"),
        (casmi.models.inverse, inv_src / "models/inverse"),
    ):
        if sub.is_dir() and str(sub) not in pkg.__path__:
            pkg.__path__.insert(0, str(sub))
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
        arr = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)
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


def main() -> None:
    _attach_worktrees()
    from casmi.models.inverse.bag.model import unpack_bits
    from casmi.models.inverse.bag.serve import (
        ServeEngine,
        ShardMolecules,
        _pack_test_spectra,
        _raw_ce_list,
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
    mid_to_qi = {m: i for i, m in enumerate(mol_ids)}

    cand_df = pl.read_parquet(OUT / "absent_np_f0_candidates.parquet").unique(["qid", "ik14"], keep="first")
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
    truth_iks = (
        c3_f0.select(qid=pl.col("molecule_id"), truth=pl.col("key"))
        .join(struct, left_on="truth", right_on="key", how="left")
        .select("qid", ik14=pl.concat_list("truth", "train_ik14s"))
        .explode("ik14", empty_as_null=True)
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
    _, seed_words = engine.embed_rows(u_seed_rows)
    scale_t = bag_model.bit_scale().float()
    fw_t = bag_model.formula_w().float() if bag_model.cfg.formula else torch.tensor(0.0, device=dev)
    seed_scores_9216 = np.empty((n_q, len(u_seed_iks)), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(u_seed_iks), 4096):
            z = min(a + 4096, len(u_seed_iks))
            fb = F.normalize(unpack_bits(seed_words[a:z]).float(), dim=-1)
            seed_scores_9216[:, a:z] = (scale_t * (bit_q @ fb.T)).cpu().numpy()
    seed_pos = {k: i for i, k in enumerate(u_seed_iks)}

    u_pforms_str = cand_df["formula"].unique().to_list()
    pform_vecs = np.zeros((len(u_pforms_str), 16), dtype=np.int16)
    for i, f_s in enumerate(u_pforms_str):
        if f_s:
            with contextlib.suppress(Exception):
                pform_vecs[i] = formula_vector(parse_formula(f_s))
    pform_pos = {f: i for i, f in enumerate(u_pforms_str)}
    with torch.no_grad():
        pf_ll = (
            (fw_t * bag_model.formula.loglik(u["formula"][:, None], torch.from_numpy(pform_vecs).to(dev)[None]).float()).cpu().numpy()
            if bag_model.cfg.formula
            else np.zeros((n_q, len(u_pforms_str)), dtype=np.float32)
        )

    sf_pairs = cand_df.group_by("qid", "seed_ik14", "formula").agg(
        mono=pl.col("mono").first(),
        seed_org=pl.col("seed_organisms").max(),
        seed_lit=pl.col("seed_literature").max(),
        max_routes=pl.col("n_routes").max(),
    )
    sf_sc = np.full(sf_pairs.height, -1e9, dtype=np.float64)
    sf_bio_sc = np.full(sf_pairs.height, -1e9, dtype=np.float64)
    for i, (q, s, f_s, mo, so, sl, nr) in enumerate(
        zip(
            sf_pairs["qid"].to_list(),
            sf_pairs["seed_ik14"].to_list(),
            sf_pairs["formula"].to_list(),
            sf_pairs["mono"].to_list(),
            sf_pairs["seed_org"].to_list(),
            sf_pairs["seed_lit"].to_list(),
            sf_pairs["max_routes"].to_list(),
            strict=True,
        )
    ):
        qi = mid_to_qi[q]
        b_v = float(seed_scores_9216[qi, seed_pos[s]]) if s in seed_pos else -50.0
        f_v = float(pf_ll[qi, pform_pos[f_s]]) if f_s in pform_pos else 0.0
        pp = (mass[qi] - float(mo)) / max(float(mo), 1.0) * 1e6 if mo else 0.0
        m_v = float(bag_model.mass_term(torch.tensor(pp, device=dev)).item()) if bag_model.cfg.formula else 0.0
        bio_v = 1.5 * float(np.log1p(max(float(nr or 0), 0.0))) + 1.0 * float(np.log1p(max(float(so or 0), 0.0))) + 0.5 * float(np.log1p(max(float(sl or 0), 0.0)))
        sf_sc[i] = b_v + f_v + m_v
        sf_bio_sc[i] = b_v + f_v + m_v + 1.5 * bio_v
    sf_ranked = (
        sf_pairs.with_columns(sf_sc=pl.Series(sf_sc, dtype=pl.Float64), sf_bio_sc=pl.Series(sf_bio_sc, dtype=pl.Float64))
        .sort(["qid", "sf_bio_sc"], descending=[False, True])
        .with_columns(sf_rank=pl.int_range(pl.len()).over("qid"))
    )
    cand_r = cand_df.join(sf_ranked.select("qid", "seed_ik14", "formula", "sf_rank", "sf_sc", "sf_bio_sc"), on=["qid", "seed_ik14", "formula"], how="left")

    seed_cap_report = {}
    for cap in (25, 50, 100, 200, 500, 10000):
        sub = cand_r.filter(pl.col("sf_rank") < cap)
        reached = len({q for q, ik in zip(sub["qid"].to_list(), sub["ik14"].to_list(), strict=True) if (q, ik) in truth_set})
        med_c = float(sub.group_by("qid").len()["len"].median()) if sub.height else 0.0
        seed_cap_report[str(cap)] = {"reached": reached, "total_cands": sub.height, "median_per_q": med_c}
    print("Seed9216+Formula+Bio prescoring recall:", json.dumps(seed_cap_report, indent=2), flush=True)

    sub_sel = cand_r.filter(pl.col("sf_rank") < 300)
    u_smis = sub_sel["smiles"].unique().to_list()
    chunks = [u_smis[i : i + 256] for i in range(0, len(u_smis), 256)]
    t1 = time.time()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("forkserver")) as ex:
        parts = list(ex.map(_featurize_smiles_batch, chunks))
    words_u = np.concatenate([p[0] for p in parts], axis=0)
    forms_u = np.concatenate([p[1] for p in parts], axis=0)
    smi_idx = {s: i for i, s in enumerate(u_smis)}
    print(f"Featurized {len(u_smis)} generated SMILES in {time.time() - t1:.1f}s", flush=True)

    words_t = torch.from_numpy(words_u).to(dev)
    b_scores = np.empty((n_q, len(u_smis)), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(u_smis), 4096):
            z = min(a + 4096, len(u_smis))
            fb = F.normalize(unpack_bits(words_t[a:z]).float(), dim=-1)
            b_scores[:, a:z] = (scale_t * (bit_q @ fb.T)).cpu().numpy()

    uniq_f, f_inv = np.unique(forms_u, axis=0, return_inverse=True)
    with torch.no_grad():
        f_ll = (
            (fw_t * bag_model.formula.loglik(u["formula"][:, None], torch.from_numpy(uniq_f).to(dev)[None]).float()).cpu().numpy()
            if bag_model.cfg.formula
            else np.zeros((n_q, len(uniq_f)), dtype=np.float32)
        )

    top_smis: list[list[str]] = []
    top_iks: list[list[str]] = []
    top_s1: list[np.ndarray] = []
    top_bio: list[np.ndarray] = []
    stage1_rec64 = 0
    stage1_bio_rec64 = 0
    stage1_bio_rec128 = 0
    for qi, mid in enumerate(mol_ids):
        sub_q = sub_sel.filter(pl.col("qid") == mid)
        if not sub_q.height:
            top_smis.append([])
            top_iks.append([])
            top_s1.append(np.zeros(0, dtype=np.float64))
            top_bio.append(np.zeros(0, dtype=np.float64))
            continue
        pos = np.array([smi_idx[s] for s in sub_q["smiles"].to_list()], dtype=np.int64)
        mo_q = sub_q["mono"].to_numpy().astype(np.float64)
        pp_q = (mass[qi] - mo_q) / np.maximum(mo_q, 1.0) * 1e6
        with torch.no_grad():
            m_q = bag_model.mass_term(torch.from_numpy(pp_q).to(dev)).float().cpu().numpy() if bag_model.cfg.formula else np.zeros_like(pp_q)
        s1_vals = b_scores[qi, pos] + f_ll[qi, f_inv[pos]] + m_q
        nr_q = np.log1p(np.maximum(sub_q["n_routes"].fill_null(0).to_numpy().astype(np.float64), 0.0))
        so_q = np.log1p(np.maximum(sub_q["seed_organisms"].fill_null(0).to_numpy().astype(np.float64), 0.0))
        sl_q = np.log1p(np.maximum(sub_q["seed_literature"].fill_null(0).to_numpy().astype(np.float64), 0.0))
        bio_vals = 1.5 * nr_q + 1.0 * so_q + 0.5 * sl_q
        comb_vals = s1_vals + 1.2 * bio_vals

        ord_s1 = np.argsort(-s1_vals)[:64]
        if any((mid, sub_q["ik14"][int(k)]) in truth_set for k in ord_s1):
            stage1_rec64 += 1
        ord_c = np.argsort(-comb_vals)[:128]
        smis_q = [sub_q["smiles"][int(k)] for k in ord_c]
        iks_q = [sub_q["ik14"][int(k)] for k in ord_c]
        if any((mid, ik) in truth_set for ik in iks_q[:64]):
            stage1_bio_rec64 += 1
        if any((mid, ik) in truth_set for ik in iks_q):
            stage1_bio_rec128 += 1
        top_smis.append(smis_q)
        top_iks.append(iks_q)
        top_s1.append(s1_vals[ord_c].astype(np.float64))
        top_bio.append(bio_vals[ord_c].astype(np.float64))
    print(f"Stage-1 Recall@64: pure={stage1_rec64}/{n_q}, +bio@64={stage1_bio_rec64}/{n_q}, +bio@128={stage1_bio_rec128}/{n_q}", flush=True)

    raw_scans_list: list[list[dict]] = []
    q_by_mid: dict[str, list[dict]] = {}
    for row in q_df.iter_rows(named=True):
        q_by_mid.setdefault(str(row["molecule_id"]), []).append({
            "mz": np.asarray(row["ms2_mzs"] or [], dtype=np.float64),
            "intensity": np.asarray(row["ms2_normalized_intensities"] or [], dtype=np.float32),
            "precursor_mz": float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan"),
            "adduct": str(row["adduct"] or "[M+H]+"),
            "ce": _raw_ce_list(row.get("collision_energy_ev")),
        })
    for mid in mol_ids:
        raw_scans_list.append(q_by_mid.get(mid, []))

    del engine, bag_model, words_t, seed_words
    torch.cuda.empty_cache()
    iso_model = load_isophys_checkpoint(ISO_CKPT, dev, use_ema=True)
    iso_out = score_raw_bags_candidates(iso_model, raw_scans_list, top_smis, dev, use_cache=False, workers=4, use_bilateral=True)

    cat_iso = pl.read_parquet(CAT_PANEL_ISO).filter(pl.col("molecule_id").is_in(list(f0_mids)))
    cat_top = cat_iso.group_by("molecule_id").agg(
        cat_iso_scores=pl.col("isophys_score"),
        cat_full_scores=(0.25 * (pl.col("s1") + pl.col("cross")) + pl.col("isophys_score") + 0.35 * pl.col("prior")),
    )
    cat_iso_map = {r["molecule_id"]: np.asarray(r["cat_iso_scores"], dtype=np.float64) for r in cat_top.iter_rows(named=True)}

    gen_rr_iso, gen_top1_iso, gen_top5_iso = [], [], []
    gen_rr_comb, gen_top1_comb, gen_top5_comb = [], [], []
    joint_rr_by_offset: dict[str, list[float]] = {str(off_v): [] for off_v in (0.0, -1.0, -2.0, -3.0)}
    for qi, mid in enumerate(mol_ids):
        iks_q = top_iks[qi]
        if not iks_q:
            gen_rr_iso.append(0.0)
            gen_top1_iso.append(0.0)
            gen_top5_iso.append(0.0)
            gen_rr_comb.append(0.0)
            gen_top1_comb.append(0.0)
            gen_top5_comb.append(0.0)
            for k_o in joint_rr_by_offset:
                joint_rr_by_offset[k_o].append(0.0)
            continue
        iso_sc = np.asarray(iso_out[qi]["score"], dtype=np.float64)
        comb_sc = iso_sc + 0.15 * top_s1[qi] + 0.35 * top_bio[qi]

        ord_i = np.argsort(-iso_sc)
        rank_hit = next((rnk for rnk, idx_c in enumerate(ord_i.tolist()) if (mid, iks_q[idx_c]) in truth_set), None)
        gen_rr_iso.append(1.0 / (rank_hit + 1) if (rank_hit is not None and rank_hit < 25) else 0.0)
        gen_top1_iso.append(1.0 if rank_hit == 0 else 0.0)
        gen_top5_iso.append(1.0 if (rank_hit is not None and rank_hit < 5) else 0.0)

        ord_b = np.argsort(-comb_sc)
        rank_b = next((rnk for rnk, idx_c in enumerate(ord_b.tolist()) if (mid, iks_q[idx_c]) in truth_set), None)
        gen_rr_comb.append(1.0 / (rank_b + 1) if (rank_b is not None and rank_b < 25) else 0.0)
        gen_top1_comb.append(1.0 if rank_b == 0 else 0.0)
        gen_top5_comb.append(1.0 if (rank_b is not None and rank_b < 5) else 0.0)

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
        "stage1_pure_recall_at_64": stage1_rec64 / max(n_q, 1),
        "stage1_bio_recall_at_64": stage1_bio_rec64 / max(n_q, 1),
        "stage1_bio_recall_at_128": stage1_bio_rec128 / max(n_q, 1),
        "gen_only_isophys_rr25": float(np.mean(gen_rr_iso)),
        "gen_only_isophys_top1": float(np.mean(gen_top1_iso)),
        "gen_only_isophys_top5": float(np.mean(gen_top5_iso)),
        "gen_only_iso_s1_bio_rr25": float(np.mean(gen_rr_comb)),
        "gen_only_iso_s1_bio_top1": float(np.mean(gen_top1_comb)),
        "gen_only_iso_s1_bio_top5": float(np.mean(gen_top5_comb)),
        "joint_cat_plus_gen_rr25_by_offset": {k: float(np.mean(v)) for k, v in joint_rr_by_offset.items()},
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT / "eval_c3_f0_summary.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
