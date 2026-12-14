from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import OUT as CROSSFIT_OUT
from casmi.pipeline.crossfit import folds, panel, roster

OUT = panel.RUNS / "c3_bench_f0"
POP_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def compute_bit_counts(bits: np.ndarray) -> np.ndarray:
    return POP_LUT[bits.view(np.uint8)].sum(axis=1).astype(np.int32)


def _tanimoto_row(q_bits: np.ndarray, q_cnt: int, all_bits: np.ndarray, all_cnt: np.ndarray) -> np.ndarray:
    inter = POP_LUT[(all_bits & q_bits).view(np.uint8)].sum(axis=1, dtype=np.int32)
    denom = q_cnt + all_cnt - inter
    return np.where(denom > 0, inter / np.maximum(denom, 1), 0.0).astype(np.float32)


def stage_c3_bench(out_dir: Path = OUT) -> dict:
    t0 = time.time()
    table = roster.load()
    p_bags = panel.bags(table).join(table.select("bag", "source", "gnps_sub", "mass_ok"), on="bag", how="left")
    rel = np.load(CROSSFIT_OUT / "relations.npz")
    bits = np.asarray(rel["bits"], dtype=np.uint64)
    skeleton = np.asarray(rel["skeleton"], dtype=np.int64)
    bit_cnt = compute_bit_counts(bits)

    struct = pl.read_parquet(folds.CORPUS, columns=["mol_id", "key", "train_ik14s", "libs"]).sort("mol_id")
    assert struct.height == bits.shape[0]
    mol_ids_all = struct["mol_id"].to_numpy()
    assert np.array_equal(mol_ids_all, np.arange(struct.height))

    libs_list = struct["libs"].to_list()
    is_enveda = np.array([any(str(lb).startswith("enveda") for lb in (lbs or [])) for lbs in libs_list], dtype=bool)
    is_e180_only = np.array([bool(lbs) and all(str(lb) == "enveda-180" for lb in lbs) for lbs in libs_list], dtype=bool)

    ik_lists: list[list[str]] = []
    for k, tiks in zip(struct["key"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        s = {str(k)} if k else set()
        for t in tiks or []:
            if t:
                s.add(str(t))
        ik_lists.append(sorted(s))

    mol_gnps_sub: dict[int, set[str]] = {}
    for mid, gs in table.select("mol_id", "gnps_sub").drop_nulls("gnps_sub").iter_rows():
        cur = mol_gnps_sub.setdefault(int(mid), set())
        for g in gs or []:
            if g:
                cur.add(str(g))

    f0_panel_mols = set(p_bags.filter(pl.col("fold") == 0)["mol_id"].to_list())
    f0_panel_mask = np.zeros(struct.height, dtype=bool)
    for m in f0_panel_mols:
        if 0 <= int(m) < struct.height:
            f0_panel_mask[int(m)] = True

    f0_cluster_by_mol = np.full(struct.height, -1, dtype=np.int64)
    for m, cl in table.select("mol_id", "cluster").unique("mol_id").iter_rows():
        if 0 <= int(m) < struct.height:
            f0_cluster_by_mol[int(m)] = int(cl)

    def _iks_for_mask(mask: np.ndarray) -> list[str]:
        idx = np.flatnonzero(mask)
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
    assert (c3b_df["fold"] == 0).all()

    c3b_rows: list[dict] = []
    for row in c3b_df.iter_rows(named=True):
        m = int(row["mol_id"])
        cl = int(row["cluster"])
        tans = _tanimoto_row(bits[m], int(bit_cnt[m]), bits, bit_cnt)
        same_skel = (skeleton == skeleton[m]) if skeleton[m] >= 0 else np.zeros(struct.height, dtype=bool)
        same_clu = f0_cluster_by_mol == cl
        base_ex = is_enveda | same_skel
        base_ex[m] = True
        ex85 = base_ex | (tans >= 0.85)
        ex65 = base_ex | same_clu | (tans >= 0.65)
        surv85 = tans[~ex85]
        surv65 = tans[~ex65]
        max85 = float(surv85.max()) if surv85.size else 0.0
        max65 = float(surv65.max()) if surv65.size else 0.0
        assert max85 < 0.85 + 1e-6
        assert max65 < 0.65 + 1e-6
        specific85 = ex85 & (~is_enveda)
        specific65 = ex65 & (~is_enveda)
        c3b_rows.append({
            "bag": int(row["bag"]),
            "mol_id": m,
            "molecule_id": str(row["molecule_id"]),
            "key": str(row["key"]),
            "cluster": cl,
            "fold": int(row["fold"]),
            "remove_mol_ids_tan85": np.flatnonzero(specific85).astype(np.int64).tolist(),
            "remove_mol_ids_tan65": np.flatnonzero(specific65).astype(np.int64).tolist(),
            "remove_ik14s_tan85": _iks_for_mask(specific85),
            "remove_ik14s_tan65": _iks_for_mask(specific65),
            "max_surv_tan85": max85,
            "max_surv_tan65": max65,
        })

    c3a_df = p_bags.filter(
        (pl.col("fold") == 0)
        & (pl.col("class") == 3)
        & pl.col("cell").str.contains("|np|", literal=True)
        & pl.col("mass_ok").fill_null(False)
    ).sort("bag")
    assert (c3a_df["fold"] == 0).all()

    c3a_rows: list[dict] = []
    for row in c3a_df.iter_rows(named=True):
        m = int(row["mol_id"])
        q_subs = {str(g) for g in (row["gnps_sub"] or []) if g}
        tans = _tanimoto_row(bits[m], int(bit_cnt[m]), bits, bit_cnt)
        same_skel = (skeleton == skeleton[m]) if skeleton[m] >= 0 else np.zeros(struct.height, dtype=bool)
        same_sub = np.zeros(struct.height, dtype=bool)
        if q_subs:
            for mid_k, subs_k in mol_gnps_sub.items():
                if subs_k & q_subs:
                    same_sub[mid_k] = True
        ex = f0_panel_mask | is_e180_only | same_sub | same_skel | (tans >= 0.85)
        ex[m] = True
        surv = tans[~ex]
        max_surv = float(surv.max()) if surv.size else 0.0
        assert max_surv < 0.85 + 1e-6
        specific = ex & (~is_e180_only)
        c3a_rows.append({
            "bag": int(row["bag"]),
            "mol_id": m,
            "molecule_id": str(row["molecule_id"]),
            "key": str(row["key"]),
            "cluster": int(row["cluster"]),
            "fold": int(row["fold"]),
            "source": str(row["source"]),
            "gnps_sub": sorted(q_subs),
            "remove_mol_ids": np.flatnonzero(specific).astype(np.int64).tolist(),
            "remove_ik14s": _iks_for_mask(specific),
            "max_surv_tan": max_surv,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    df_c3b = pl.DataFrame(c3b_rows)
    df_c3a = pl.DataFrame(c3a_rows)
    df_c3b.write_parquet(out_dir / "c3b_timstof_f0_masks.parquet")
    df_c3a.write_parquet(out_dir / "c3a_absent_np_f0_masks.parquet")

    t85 = df_c3b["max_surv_tan85"].to_numpy()
    t65 = df_c3b["max_surv_tan65"].to_numpy()
    ta = df_c3a["max_surv_tan"].to_numpy()
    summary = {
        "fold_generation": folds.generation(),
        "fold": 0,
        "global_exclusions": {
            "c3b_exclude_ingest_libs": ["enveda-180", "enveda-np-examples"],
            "c3a_exclude_ingest_libs": ["enveda-180"],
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
        },
        "c3a_absent_np_f0": {
            "bags": df_c3a.height,
            "clusters": int(df_c3a["cluster"].n_unique()),
            "median_surv_tan": float(np.median(ta)),
            "ge65": int((ta >= 0.65).sum()),
            "50_65": int(((ta >= 0.50) & (ta < 0.65)).sum()),
            "lt50": int((ta < 0.50).sum()),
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
