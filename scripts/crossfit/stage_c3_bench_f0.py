from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.models.generate.edits import EDITS
from casmi.pipeline.crossfit import OUT as CROSSFIT_OUT
from casmi.pipeline.crossfit import ROOT, folds, panel, roster

RDLogger.DisableLog("rdApp.*")

OUT = panel.RUNS / "c3_bench_f0"
DB_STRUCT = ROOT / "data/db/structures.parquet"
POP_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def compute_bit_counts(bits: np.ndarray) -> np.ndarray:
    return POP_LUT[bits.view(np.uint8)].sum(axis=1, dtype=np.int32)


def _tanimoto_row(q_bits: np.ndarray, q_cnt: int, all_bits: np.ndarray, all_cnt: np.ndarray) -> np.ndarray:
    inter = POP_LUT[(all_bits & q_bits).view(np.uint8)].sum(axis=1, dtype=np.int32)
    denom = q_cnt + all_cnt - inter
    return np.where(denom > 0, inter / np.maximum(denom, 1), 0.0).astype(np.float32)


def _fp_and_skel_smi(smiles: str) -> tuple[np.ndarray | None, str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, ""
    bv = MORGAN_GEN.GetFingerprintAsNumPy(mol)
    packed = np.packbits(bv, bitorder="little").view(np.uint64)
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        sk = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc), canonical=True) if sc is not None and sc.GetNumAtoms() > 0 else ""
    except ValueError:
        sk = ""
    return packed, sk


def _db_seed_exclusions(
    query_rows: list[dict],
    db_df: pl.DataFrame,
    corpus_ik_set: set[str],
    ppm: float = 15.0,
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    edit_masses = sorted({0.0, *[float(e.mass) for e in EDITS]})
    db_non_corpus = db_df.filter(~pl.col("ik14").is_in(list(corpus_ik_set)))
    db_mono = db_non_corpus["mono"].to_numpy()
    order = np.argsort(db_mono, kind="stable")
    db_mono_s = db_mono[order]
    db_ik = db_non_corpus["ik14"].to_list()
    db_smi = db_non_corpus["smiles"].to_list()

    cand_by_bag: dict[int, np.ndarray] = {}
    need_idx: set[int] = set()
    for row in query_rows:
        qm = float(row["mass"])
        tol = max(0.015, qm * ppm * 1e-6)
        found: list[np.ndarray] = []
        for dm in edit_masses:
            target = qm - dm
            if target <= 0.0:
                continue
            lo = int(np.searchsorted(db_mono_s, target - tol, "left"))
            hi = int(np.searchsorted(db_mono_s, target + tol, "right"))
            if hi > lo:
                found.append(order[lo:hi])
        if found:
            u = np.unique(np.concatenate(found))
            cand_by_bag[int(row["bag"])] = u
            need_idx.update(u.tolist())
        else:
            cand_by_bag[int(row["bag"])] = np.zeros(0, dtype=np.int64)

    fp_cache: dict[int, tuple[np.ndarray | None, int, str]] = {}
    for idx in sorted(need_idx):
        p, sk = _fp_and_skel_smi(db_smi[idx])
        cnt = int(POP_LUT[p.view(np.uint8)].sum()) if p is not None else 0
        fp_cache[idx] = (p, cnt, sk)

    out85: dict[int, list[str]] = {}
    out65: dict[int, list[str]] = {}
    for row in query_rows:
        bag = int(row["bag"])
        qp, qsk = _fp_and_skel_smi(str(row["smiles"]))
        qcnt = int(POP_LUT[qp.view(np.uint8)].sum()) if qp is not None else 0
        cands = cand_by_bag[bag]
        e85: set[str] = set()
        e65: set[str] = set()
        if qp is not None and len(cands):
            valid_c = [i for i in cands.tolist() if fp_cache[i][0] is not None]
            if valid_c:
                mat = np.vstack([fp_cache[i][0] for i in valid_c])
                cnts = np.array([fp_cache[i][1] for i in valid_c], dtype=np.int32)
                tans = _tanimoto_row(qp, qcnt, mat, cnts)
                for i, t in zip(valid_c, tans.tolist(), strict=True):
                    same_s = bool(qsk and fp_cache[i][2] == qsk)
                    if same_s or t >= 0.85:
                        e85.add(db_ik[i])
                    if same_s or t >= 0.65:
                        e65.add(db_ik[i])
        out85[bag] = sorted(e85)
        out65[bag] = sorted(e65)
    return out85, out65


def stage_c3_bench(out_dir: Path = OUT) -> dict:
    t0 = time.time()
    table = roster.load()
    fl = folds.load().sort("mol_id")
    p_bags = panel.bags(table).join(table.select("bag", "source", "gnps_sub", "mass_ok", "mass"), on="bag", how="left")
    rel = np.load(CROSSFIT_OUT / "relations.npz")
    bits = np.asarray(rel["bits"], dtype=np.uint64)
    skeleton = np.asarray(rel["skeleton"], dtype=np.int64)
    bit_cnt = compute_bit_counts(bits)

    struct = pl.read_parquet(folds.CORPUS, columns=["mol_id", "key", "smiles", "train_ik14s", "libs"]).sort("mol_id")
    assert struct.height == bits.shape[0]
    assert fl.height == struct.height
    assert np.array_equal(struct["mol_id"].to_numpy(), np.arange(struct.height))
    assert np.array_equal(fl["mol_id"].to_numpy(), np.arange(struct.height))

    cluster_by_mol = fl["cluster"].to_numpy().astype(np.int64)
    smiles_by_mol = struct["smiles"].to_list()
    libs_list = struct["libs"].to_list()
    is_enveda_only = np.array([bool(lbs) and all(str(lb).startswith("enveda") for lb in lbs) for lbs in libs_list], dtype=bool)
    is_e180_only = np.array([bool(lbs) and all(str(lb) == "enveda-180" for lb in lbs) for lbs in libs_list], dtype=bool)
    has_non_enveda = ~is_enveda_only

    ik_lists: list[list[str]] = []
    corpus_ik_set: set[str] = set()
    for k, tiks in zip(struct["key"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        s = {str(k)} if k else set()
        for t in tiks or []:
            if t:
                s.add(str(t))
        corpus_ik_set.update(s)
        ik_lists.append(sorted(s))

    sub_to_mols: dict[str, set[int]] = {}
    for mid, gs in table.select("mol_id", "gnps_sub").drop_nulls("gnps_sub").iter_rows():
        m_int = int(mid)
        if 0 <= m_int < struct.height:
            for g in gs or []:
                if g:
                    sub_to_mols.setdefault(str(g), set()).add(m_int)
    sub_masks = {g: np.array(sorted(ms), dtype=np.int64) for g, ms in sub_to_mols.items()}

    f0_panel_mols = np.array(
        sorted(int(m) for m in p_bags.filter(pl.col("fold") == 0)["mol_id"].unique().to_list() if 0 <= int(m) < struct.height),
        dtype=np.int64,
    )
    f0_panel_mask = np.zeros(struct.height, dtype=bool)
    f0_panel_mask[f0_panel_mols] = True

    def _iks_for_idx(idx: np.ndarray) -> list[str]:
        out_set: set[str] = set()
        for i in idx.tolist():
            out_set.update(ik_lists[i])
        return sorted(out_set)

    c3b_df = p_bags.filter(
        (pl.col("fold") == 0)
        & (pl.col("source") == "enveda-np-examples")
        & (pl.col("domain") == "timstof")
        & pl.col("mass_ok").fill_null(False)
    ).sort("bag")
    c3a_df = p_bags.filter(
        (pl.col("fold") == 0)
        & (pl.col("class") == 3)
        & pl.col("cell").str.contains("|np|", literal=True)
        & pl.col("mass_ok").fill_null(False)
    ).sort("bag")
    assert (c3b_df["fold"] == 0).all()
    assert (c3a_df["fold"] == 0).all()

    db_df = (
        pl.scan_parquet(DB_STRUCT)
        .filter(pl.col("in_coconut") | pl.col("in_lotus"))
        .select("ik14", "smiles", "mono")
        .collect()
    )
    all_q_meta = [
        {"bag": int(r["bag"]), "mass": float(r["mass"]), "smiles": str(smiles_by_mol[int(r["mol_id"])])}
        for r in pl.concat([c3b_df.select("bag", "mol_id", "mass"), c3a_df.select("bag", "mol_id", "mass")]).iter_rows(named=True)
    ]
    db_ex85, db_ex65 = _db_seed_exclusions(all_q_meta, db_df, corpus_ik_set)

    c3b_rows: list[dict] = []
    for row in c3b_df.iter_rows(named=True):
        m = int(row["mol_id"])
        bag = int(row["bag"])
        cl = int(cluster_by_mol[m])
        tans = _tanimoto_row(bits[m], int(bit_cnt[m]), bits, bit_cnt)
        same_skel = (skeleton == skeleton[m]) if skeleton[m] != 0 else np.zeros(struct.height, dtype=bool)
        same_clu = cluster_by_mol == cl
        struct85 = same_skel | (tans >= 0.85)
        struct85[m] = True
        struct65 = struct85 | same_clu | (tans >= 0.65)
        ex85 = is_enveda_only | struct85
        ex65 = is_enveda_only | struct65
        surv85 = tans[~ex85]
        surv65 = tans[~ex65]
        max85 = float(surv85.max()) if surv85.size else 0.0
        max65 = float(surv65.max()) if surv65.size else 0.0
        assert max85 < 0.85 + 1e-6
        assert max65 < 0.65 + 1e-6
        assert not (same_skel & (~ex85)).any()
        assert not (same_clu & (~ex65)).any()
        idx85 = np.flatnonzero(struct85 & has_non_enveda).astype(np.int64)
        idx65 = np.flatnonzero(struct65 & has_non_enveda).astype(np.int64)
        assert m in idx85
        assert m in idx65
        iks85 = _iks_for_idx(idx85)
        iks65 = _iks_for_idx(idx65)
        assert str(row["key"]) in iks85
        db85 = sorted(set(iks85) | set(db_ex85[bag]))
        db65 = sorted(set(iks65) | set(db_ex65[bag]))
        c3b_rows.append({
            "bag": bag,
            "mol_id": m,
            "molecule_id": str(row["molecule_id"]),
            "key": str(row["key"]),
            "cluster": cl,
            "fold": int(row["fold"]),
            "remove_mol_ids_tan85": idx85.tolist(),
            "remove_mol_ids_tan65": idx65.tolist(),
            "remove_ik14s_tan85": iks85,
            "remove_ik14s_tan65": iks65,
            "remove_db_ik14s_tan85": db85,
            "remove_db_ik14s_tan65": db65,
            "max_surv_tan85": max85,
            "max_surv_tan65": max65,
        })

    c3a_rows: list[dict] = []
    for row in c3a_df.iter_rows(named=True):
        m = int(row["mol_id"])
        bag = int(row["bag"])
        cl = int(cluster_by_mol[m])
        q_subs = sorted({str(g) for g in (row["gnps_sub"] or []) if g})
        tans = _tanimoto_row(bits[m], int(bit_cnt[m]), bits, bit_cnt)
        same_skel = (skeleton == skeleton[m]) if skeleton[m] != 0 else np.zeros(struct.height, dtype=bool)
        same_clu = cluster_by_mol == cl
        struct85 = same_skel | (tans >= 0.85)
        struct85[m] = True
        struct65 = struct85 | same_clu | (tans >= 0.65)
        ex85 = f0_panel_mask | is_e180_only | struct85
        ex65 = f0_panel_mask | is_e180_only | struct65
        for g in q_subs:
            if g in sub_masks:
                ex85[sub_masks[g]] = True
                ex65[sub_masks[g]] = True
        surv85 = tans[~ex85]
        surv65 = tans[~ex65]
        max85 = float(surv85.max()) if surv85.size else 0.0
        max65 = float(surv65.max()) if surv65.size else 0.0
        assert max85 < 0.85 + 1e-6
        assert max65 < 0.65 + 1e-6
        assert not (same_skel & (~ex85)).any()
        assert not (same_clu & (~ex65)).any()
        idx85 = np.flatnonzero(struct85 & (~is_e180_only)).astype(np.int64)
        idx65 = np.flatnonzero(struct65 & (~is_e180_only)).astype(np.int64)
        iks85 = _iks_for_idx(idx85)
        iks65 = _iks_for_idx(idx65)
        db85 = sorted(set(iks85) | set(db_ex85[bag]))
        db65 = sorted(set(iks65) | set(db_ex65[bag]))
        c3a_rows.append({
            "bag": bag,
            "mol_id": m,
            "molecule_id": str(row["molecule_id"]),
            "key": str(row["key"]),
            "cluster": cl,
            "fold": int(row["fold"]),
            "source": str(row["source"]),
            "gnps_sub": q_subs,
            "remove_mol_ids_tan85": idx85.tolist(),
            "remove_mol_ids_fold_disjoint": idx65.tolist(),
            "remove_ik14s_tan85": iks85,
            "remove_ik14s_fold_disjoint": iks65,
            "remove_db_ik14s_tan85": db85,
            "remove_db_ik14s_fold_disjoint": db65,
            "max_surv_tan85": max85,
            "max_surv_tan_fold_disjoint": max65,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    df_c3b = pl.DataFrame(c3b_rows)
    df_c3a = pl.DataFrame(c3a_rows)
    df_c3b.write_parquet(out_dir / "c3b_timstof_f0_masks.parquet")
    df_c3a.write_parquet(out_dir / "c3a_absent_np_f0_masks.parquet")
    np.save(out_dir / "exclude_enveda_only_mol_ids.npy", np.flatnonzero(is_enveda_only).astype(np.int64))
    np.save(out_dir / "exclude_e180_only_mol_ids.npy", np.flatnonzero(is_e180_only).astype(np.int64))
    np.save(out_dir / "exclude_f0_panel_mol_ids.npy", f0_panel_mols)
    old_env = out_dir / "exclude_enveda_mol_ids.npy"
    if old_env.exists():
        old_env.unlink()
    old_e180 = out_dir / "exclude_e180_mol_ids.npy"
    if old_e180.exists():
        old_e180.unlink()
    pl.DataFrame({
        "gnps_sub": sorted(sub_masks.keys()),
        "mol_ids": [sub_masks[g].tolist() for g in sorted(sub_masks.keys())],
    }).write_parquet(out_dir / "gnps_sub_mol_ids.parquet")

    t85 = df_c3b["max_surv_tan85"].to_numpy()
    t65 = df_c3b["max_surv_tan65"].to_numpy()
    ta85 = df_c3a["max_surv_tan85"].to_numpy()
    ta65 = df_c3a["max_surv_tan_fold_disjoint"].to_numpy()
    summary = {
        "fold_generation": folds.generation(),
        "fold": 0,
        "global_exclusions": {
            "c3b_exclude_ingest_libs": ["enveda-180", "enveda-np-examples"],
            "c3a_exclude_ingest_libs": ["enveda-180"],
            "c3a_exclude_f0_panel_mols": int(len(f0_panel_mols)),
        },
        "c3b_timstof_f0": {
            "bags": df_c3b.height,
            "clusters": int(df_c3b["cluster"].n_unique()),
            "tan85_median": float(np.median(t85)),
            "tan85_ge65": int((t85 >= 0.65).sum()),
            "tan85_lt65": int((t85 < 0.65).sum()),
            "tan65_median": float(np.median(t65)),
            "tan65_50_65": int(((t65 >= 0.50) & (t65 < 0.65)).sum()),
            "tan65_lt50": int((t65 < 0.50).sum()),
            "med_remove_ik14s_tan85": float(np.median([len(x) for x in df_c3b["remove_ik14s_tan85"].to_list()])),
            "med_remove_db_ik14s_tan85": float(np.median([len(x) for x in df_c3b["remove_db_ik14s_tan85"].to_list()])),
        },
        "c3a_absent_np_f0": {
            "bags": df_c3a.height,
            "clusters": int(df_c3a["cluster"].n_unique()),
            "tan85_median": float(np.median(ta85)),
            "tan85_ge65": int((ta85 >= 0.65).sum()),
            "fold_disjoint_median": float(np.median(ta65)),
            "fold_disjoint_50_65": int(((ta65 >= 0.50) & (ta65 < 0.65)).sum()),
            "fold_disjoint_lt50": int((ta65 < 0.50).sum()),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    rep = stage_c3_bench()
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
