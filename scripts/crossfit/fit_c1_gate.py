from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.chem import metric_keys
from casmi.pipeline.crossfit import ROOT, c1_gate, catalogue, folds, lb_calibrate, panel, roster

TRAIN = ROOT / "data/raw/competition/train.parquet"
OUT = panel.RUNS / "c1_gate"
FEATURES_SCHEMA = "c1_lib_features_v2"


def _load_own_map() -> dict[str, str]:
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
    own = (
        struct.select(pl.concat_list("key", "train_ik14s").alias("ik14"), "key")
        .explode("ik14", empty_as_null=True)
        .drop_nulls("ik14")
        .filter(pl.col("ik14") != "")
        .unique(["ik14", "key"])
    )
    return dict(zip(own["ik14"].to_list(), own["key"].to_list(), strict=True))


def extract_panel_features(out_dir: Path, *, force: bool = False, top_k: int = 10) -> tuple[pl.DataFrame, pl.DataFrame]:
    p_cls = out_dir / "lib_features_class.parquet"
    p_all = out_dir / "lib_features_all.parquet"
    meta_p = out_dir / "lib_features_meta.json"
    if not force and p_cls.exists() and p_all.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get("schema") == FEATURES_SCHEMA and meta.get("panel") == panel.PANEL.name:
            return pl.read_parquet(p_cls), pl.read_parquet(p_all)

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = c1_gate.LibraryIndex(TRAIN)
    own_map = _load_own_map()
    rem = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet")
    rem_cls = {int(b): np.asarray(r, dtype=np.int64) for b, r in zip(rem["batch"].to_list(), rem["remove_rows"].to_list(), strict=True)}
    rem_all = {int(b): np.asarray(r, dtype=np.int64) for b, r in zip(rem["batch"].to_list(), rem["remove_rows_all"].to_list(), strict=True)}

    rows_cls: list[dict] = []
    rows_all: list[dict] = []
    batches = sorted(rem_cls.keys())
    for b_id in batches:
        q_path = panel.QUERIES / f"batch{b_id:02d}/test.parquet"
        if not q_path.exists():
            continue
        q_df = pl.read_parquet(q_path)
        is_tims = pl.col("instrument_type").eq_missing(panel.TIMSTOF)
        q_parts = [
            (q_df.filter(is_tims), True),
            (q_df.filter(~is_tims), False),
        ]
        peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for rmap, target in ((rem_cls, rows_cls), (rem_all, rows_all)):
            for q_sub, use_shift in q_parts:
                if q_sub.is_empty():
                    continue
                hits_map = c1_gate.search_library(
                    q_sub,
                    lib,
                    removed_rows=rmap[b_id],
                    own_map=own_map,
                    top_k=top_k,
                    hidden_electron_shift=use_shift,
                    peaks_cache=peaks_cache,
                )
                for mid, hits in hits_map.items():
                    for rank_i, h in enumerate(hits):
                        target.append({
                            "batch": b_id,
                            "molecule_id": mid,
                            "rank": rank_i,
                            "key": h["key"],
                            "ik14": h["ik14"],
                            "s1": h["s1"],
                            "s2": h["s2"],
                            "margin": h["margin"],
                            "s_noprec": h["s_noprec"],
                            "n_matched_frag": h["n_matched_frag"],
                            "same_adduct": h["same_adduct"],
                            "pmz_err_ppm": h["pmz_err_ppm"],
                            "n_ge50": h["n_ge50"],
                            "n_ge70": h["n_ge70"],
                            "n_ge80": h["n_ge80"],
                        })
        print(f"batch{b_id:02d} done in {time.time() - t0:.1f}s (cls={len(rows_cls)}, all={len(rows_all)})", flush=True)

    df_cls = pl.DataFrame(rows_cls)
    df_all = pl.DataFrame(rows_all)
    df_cls.write_parquet(p_cls)
    df_all.write_parquet(p_all)
    meta_p.write_text(json.dumps({"schema": FEATURES_SCHEMA, "panel": panel.PANEL.name, "elapsed_s": round(time.time() - t0, 2)}, indent=2) + "\n")
    return df_cls, df_all


def fit_gate_on_fit_folds(
    annotated: pl.DataFrame,
    df_cls: pl.DataFrame,
    df_all: pl.DataFrame,
    *,
    held_fold: int = 0,
    target_c1_prior: float = 0.17,
    l2: float = 2.0,
    timstof_only: bool = True,
) -> tuple[c1_gate.C1Gate, dict]:
    fit_m = folds.fit_mask(annotated["fold"].to_numpy(), annotated["buffer"].to_numpy(), (held_fold,))
    flt = pl.Series(fit_m) & pl.col("population").is_null()
    if timstof_only:
        flt = flt & pl.col("tims")
    fit_bags = annotated.filter(flt).select(
        "bag", "molecule_id", "class", "kind", "tims", truth=pl.col("key")
    )
    top1_cls = df_cls.filter(pl.col("rank") == 0)
    top1_all = df_all.filter(pl.col("rank") == 0)

    c1_all_fit = fit_bags.filter(pl.col("class") == 1)
    c1_fit = c1_all_fit.join(top1_cls, on="molecule_id", how="inner")
    c23_fit = fit_bags.join(top1_all, on="molecule_id", how="inner")

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    w_rows: list[float] = []

    c1_pos = c1_fit.filter((pl.col("key") == pl.col("truth")) & (pl.col("s1") >= 0.45))
    c1_neg = c1_fit.filter((pl.col("key") != pl.col("truth")) & (pl.col("s1") >= 0.45))
    all_neg = c23_fit.filter(pl.col("s1") >= 0.45)

    n_c1_tot = max(c1_all_fit.height, 1)
    n_all_tot = max(fit_bags.height, 1)
    r_tp = c1_pos.height / n_c1_tot
    r_c1_fp = c1_neg.height / n_c1_tot
    r_nonc1_fp = all_neg.height / n_all_tot
    mass_pos = target_c1_prior * r_tp
    mass_neg_c1 = target_c1_prior * r_c1_fp
    mass_neg_nonc1 = (1.0 - target_c1_prior) * r_nonc1_fp
    mass_tot = max(mass_pos + mass_neg_c1 + mass_neg_nonc1, 1e-12)
    w_pos = (mass_pos / mass_tot) / max(c1_pos.height, 1)
    w_neg_c1 = (mass_neg_c1 / mass_tot) / max(c1_neg.height, 1)
    w_neg_nonc1 = (mass_neg_nonc1 / mass_tot) / max(all_neg.height, 1)

    for row in c1_pos.iter_rows(named=True):
        x_rows.append(c1_gate.hit_features(row))
        y_rows.append(1.0)
        w_rows.append(w_pos * (2.0 if row["tims"] else 1.0))
    for row in c1_neg.iter_rows(named=True):
        x_rows.append(c1_gate.hit_features(row))
        y_rows.append(0.0)
        w_rows.append(w_neg_c1 * (2.0 if row["tims"] else 1.0))
    for row in all_neg.iter_rows(named=True):
        x_rows.append(c1_gate.hit_features(row))
        y_rows.append(0.0)
        w_rows.append(w_neg_nonc1 * (2.0 if row["tims"] else 1.0))

    x_arr = np.vstack(x_rows)
    y_arr = np.array(y_rows, dtype=np.float64)
    w_arr = np.array(w_rows, dtype=np.float64)
    gate = c1_gate.fit_c1_gate(
        x_arr,
        y_arr,
        sample_weights=w_arr,
        l2=l2,
        held_fold=held_fold,
        fold_generation=folds.generation(),
        min_s1=0.45,
    )

    val_bags = annotated.filter((pl.col("fold") == held_fold) & pl.col("population").is_null()).select(
        "bag", "molecule_id", "class", "kind", "tims", truth=pl.col("key")
    )
    v_c1 = val_bags.filter((pl.col("class") == 1) & pl.col("tims")).join(top1_cls, on="molecule_id", how="inner")
    v_fp = val_bags.filter(pl.col("tims")).join(top1_all, on="molecule_id", how="inner")
    tp_probs = [gate.predict_prob(r) for r in v_c1.filter(pl.col("key") == pl.col("truth")).iter_rows(named=True)]
    fp_probs = [gate.predict_prob(r) for r in v_fp.iter_rows(named=True)]
    diag = {
        "fit_pos": c1_pos.height,
        "fit_neg": c1_neg.height + all_neg.height,
        "val_tims_c1_tp_n": len(tp_probs),
        "val_tims_c1_tp_med_p": float(np.median(tp_probs)) if tp_probs else float("nan"),
        "val_tims_c1_tp_ge50": float(np.mean([p >= 0.5 for p in tp_probs])) if tp_probs else float("nan"),
        "val_tims_all_fp_n": len(fp_probs),
        "val_tims_all_fp_med_p": float(np.median(fp_probs)) if fp_probs else float("nan"),
        "val_tims_all_fp_ge50": float(np.mean([p >= 0.5 for p in fp_probs])) if fp_probs else float("nan"),
        "val_tims_all_fp_ge25": float(np.mean([p >= 0.25 for p in fp_probs])) if fp_probs else float("nan"),
    }
    return gate, diag


def eval_gate_on_raw_top(
    raw_top_path: Path,
    out_prefix: Path,
    gate: c1_gate.C1Gate,
    df_cls: pl.DataFrame,
    df_all: pl.DataFrame,
    *,
    alpha_prior: float = 0.75,
    mode: str = "mixture",
) -> None:
    raw = pl.read_parquet(raw_top_path)
    cat = catalogue.Catalogue()
    store_dir = catalogue.STORE
    heap = np.load(store_dir / "smiles_heap.npy", mmap_mode="r")
    off = np.load(store_dir / "smiles_off.npy", mmap_mode="r")
    ext_smi = cat.ext["smiles"].to_list() if cat.x else []
    urows = raw["row"].unique().to_numpy()
    smis = [bytes(heap[int(off[r]) : int(off[r + 1])]).decode() if r < cat.n else ext_smi[r - cat.n] for r in urows.tolist()]
    keys = [k.decode() if k else "" for k in metric_keys(smis, 4)]
    rmap = dict(zip(urows.tolist(), keys, strict=True))

    by_mol: dict[str, tuple[list[str], np.ndarray]] = {}
    raw_sc = (raw["s1"] + raw["cross"] + alpha_prior * raw["prior"]).to_numpy()
    raw_r = raw["row"].to_numpy()
    raw_m = raw["molecule_id"].to_list()
    buckets: dict[str, tuple[list[str], list[float]]] = {}
    for mid, r, sc in zip(raw_m, raw_r.tolist(), raw_sc.tolist(), strict=True):
        ks, scs = buckets.setdefault(mid, ([], []))
        ks.append(rmap[r])
        scs.append(sc)
    for mid, (ks, scs) in buckets.items():
        by_mol[mid] = (ks, np.asarray(scs, dtype=np.float64))

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for arm, df_lib in (("class", df_cls), ("all", df_all)):
        lib_by_mol: dict[str, list[dict]] = {}
        for row in df_lib.filter(pl.col("molecule_id").is_in(list(by_mol.keys()))).sort(["molecule_id", "rank"]).iter_rows(named=True):
            lib_by_mol.setdefault(row["molecule_id"], []).append(row)
        mids_o, ranks_o, keys_o = [], [], []
        for mid, (ks, scs) in by_mol.items():
            fused = c1_gate.fuse_bayes(ks, scs, lib_by_mol.get(mid), gate, max_rank=25, mode=mode)
            for rnk, (k, _, _) in enumerate(fused):
                mids_o.append(mid)
                ranks_o.append(rnk)
                keys_o.append(k)
        pl.DataFrame({"molecule_id": mids_o, "rank": pl.Series(ranks_o, dtype=pl.Int32), "key": keys_o}).write_parquet(
            out_prefix.parent / f"{out_prefix.name}__{arm}.parquet"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--held-fold", type=int, default=0)
    ap.add_argument("--target-c1-prior", type=float, default=0.17)
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--neural-temp", type=float, default=1.0)
    ap.add_argument("--absent-floor", type=float, default=0.15)
    ap.add_argument("--fusion-mode", choices=("mixture", "bayes_odds"), default="mixture")
    args = ap.parse_args()

    df_cls, df_all = extract_panel_features(args.out, force=args.force)
    table = roster.load()
    annotated = lb_calibrate.annotate_panel(table=table)
    gate, diag = fit_gate_on_fit_folds(
        annotated,
        df_cls,
        df_all,
        held_fold=args.held_fold,
        target_c1_prior=args.target_c1_prior,
        l2=args.l2,
    )
    gate = c1_gate.C1Gate(
        **{**gate.to_dict(), "feature_names": gate.feature_names, "mean": gate.mean, "spread": gate.spread, "weight": gate.weight, "neural_temp": args.neural_temp, "absent_floor": args.absent_floor}
    )
    gate.save(args.out / f"c1_gate_f{args.held_fold}.json")
    (args.out / f"c1_gate_f{args.held_fold}_diag.json").write_text(json.dumps(diag, indent=2) + "\n")
    print("Fitted C1Gate:", json.dumps(gate.to_dict(), indent=2), flush=True)
    print("Fold-0 diag:", json.dumps(diag, indent=2), flush=True)

    for tag, raw_p in (
        ("inverse_bag_f0", panel.RUNS / "inverse_bag_f0/raw_top_f0.parquet"),
        ("inverse_bag_v3_f0", panel.RUNS / "inverse_bag_v3_f0/raw_top_f0.parquet"),
    ):
        if raw_p.exists():
            eval_gate_on_raw_top(raw_p, args.out / f"{tag}_gated", gate, df_cls, df_all, mode=args.fusion_mode)
            print(f"Wrote gated ({args.fusion_mode}) rankings for {tag}", flush=True)


if __name__ == "__main__":
    main()
