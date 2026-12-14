from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.cache import random_access
from casmi.core.chem import metric_keys
from casmi.core.metric import MAX_RANK
from casmi.models.inverse.bag import listpack
from casmi.models.inverse.bag.molecules import Molecules
from casmi.models.inverse.bag.serve import (
    ServeEngine,
    ShardMolecules,
    _pack_test_spectra,
    _smiles_of_rows,
    load_bag_checkpoint,
    score_queries,
)
from casmi.models.inverse.bag.spectra import MAX_SCANS
from casmi.pipeline.crossfit import ROOT, catalogue, folds, lists, roster

PANEL_DIR = ROOT / "data/tmp/crossfit_20261212/panel_s2"
QUERIES_DIR = ROOT / "data/tmp/crossfit_20261212/panel_s2_queries"
PANEL_RUNS = ROOT / "runs/crossfit/panel_s2"
OUT_DIR = PANEL_RUNS / "inverse_bag_f0"
CKPT_DEFAULT = ROOT / "runs/inverse_base/full-s2-f0/last.pt"
PRIOR_OUT = ROOT / "runs/inverse_base/full-s2-f0/prior_f0.json"
SHARD_ROOT = ROOT / "data/kaggle/casmi-inverse-catalogue-v1"
ARMS = ("all", "class", "served", "keep_timstof", "keep_other")


def fit_fold0_prior(n_bags: int = 6000, negatives: int = 255, decay: float = 1e-3) -> dict:
    table = roster.load()
    f = folds.load().sort("mol_id")
    fit_mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (0,))
    t_fit = table.filter(pl.col("mass_ok") & (pl.col("truth_row") >= 0) & pl.Series(fit_mask[table["mol_id"].to_numpy()]))
    assert not t_fit["fold"].is_in([0]).any()
    fit_bags = t_fit["bag"].to_numpy()
    source = lists.Lists(lists.instrument_ppm(table, fit_bags), table)
    fit_bags = fit_bags[source.usable[fit_bags]]
    rng = np.random.default_rng(20261212)
    if len(fit_bags) > n_bags:
        fit_bags = np.sort(rng.choice(fit_bags, n_bags, replace=False))
    scans, _ = source.view(fit_bags, None)
    mass = np.array([np.median(source.neutral[source.judged_scans[b]]) for b in fit_bags.tolist()])
    x_list, m_list = [], []
    for part in source.plan(fit_bags, mass, 128, 300_000):
        b = source.batch(fit_bags[part], scans[part], mass[part])
        for i in range(len(b.bag)):
            at = np.concatenate([np.arange(b.lo[i, 0], b.hi[i, 0]), np.arange(b.lo[i, 1], b.hi[i, 1])])
            at = at[b.valid[at]]
            others = at[at != b.target[i]]
            if b.target[i] < 0 or len(others) == len(at) or not len(others):
                continue
            pick = np.sort(rng.choice(others, min(negatives, len(others)), replace=False))
            row = np.zeros((negatives + 1, b.prior.shape[1]), np.float32)
            row[: len(pick) + 1] = b.prior[np.concatenate([[b.target[i]], pick])]
            x_list.append(row)
            m_list.append(np.arange(negatives + 1) <= len(pick))
    x = np.stack(x_list)
    mask = np.stack(m_list)
    flat = x[mask]
    mean, spread = flat.mean(0), np.maximum(flat.std(0), 1e-6)
    z = torch.from_numpy((x - mean) / spread)
    keep = torch.from_numpy(mask)
    w = torch.zeros(x.shape[2], requires_grad=True)
    solver = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def loss_fn() -> torch.Tensor:
        solver.zero_grad()
        logits = (z @ w).masked_fill(~keep, -torch.inf)
        val = -torch.log_softmax(logits, 1)[:, 0].mean() + decay * (w * w).sum()
        val.backward()
        return val

    solver.step(loss_fn)
    return {
        "fold_generation": folds.generation(),
        "held": 0,
        "prior_names": list(source.cat.manifest["prior"]),
        "mean": mean.tolist(),
        "spread": spread.tolist(),
        "weight": w.detach().numpy().astype(np.float64).tolist(),
        "loss": float(loss_fn()),
        "alpha": 0.75,
        "w_lib": 12.0,
        "lib_floor": 0.50,
        "lib_absent_thr": 0.75,
    }


def load_libsearch_map(arm: str, mol_ids_set: set[str], own_map: dict[str, str]) -> dict[str, list[tuple[str, float]]]:
    p = PANEL_RUNS / "libsearch" / f"{arm}.parquet"
    if not p.exists():
        return {}
    df = pl.read_parquet(p).filter(pl.col("molecule_id").is_in(list(mol_ids_set)))
    out: dict[str, list[tuple[str, float]]] = {}
    for mid, ik14, sc in zip(df["molecule_id"].to_list(), df["ik14"].to_list(), df["score"].to_list(), strict=True):
        if ik14 is None or sc is None:
            continue
        k = own_map.get(ik14, ik14)
        out.setdefault(str(mid), []).append((k, float(sc)))
    return out


def rank_top25(keys: list[str], scores: np.ndarray, lib_hits: list[tuple[str, float]] | None,
               w_lib: float, lib_floor: float, lib_absent_thr: float) -> list[str]:
    best: dict[str, float] = {}
    for k, s in zip(keys, scores.tolist(), strict=True):
        if not k:
            continue
        prev = best.get(k)
        if prev is None or s > prev:
            best[k] = s
    if lib_hits:
        top_cat = max(best.values()) if best else 0.0
        seen_lib: dict[str, float] = {}
        for k, ls in lib_hits:
            prev = seen_lib.get(k)
            if prev is None or ls > prev:
                seen_lib[k] = ls
        for k, ls in seen_lib.items():
            if k in best:
                if ls > lib_floor:
                    best[k] += w_lib * (ls - lib_floor)
            elif ls >= lib_absent_thr:
                best[k] = top_cat - 1.0 + w_lib * (ls - lib_absent_thr)
    ordered = sorted(best.items(), key=lambda kv: -kv[1])
    return [k for k, _ in ordered[:MAX_RANK]]


def rr_of_issued(issued: pl.DataFrame, sb: pl.DataFrame) -> pl.DataFrame:
    truth = sb.select("bag", "molecule_id", pl.col("key").alias("truth"))
    hit = (
        issued.filter(pl.col("rank") < MAX_RANK)
        .join(truth, on="molecule_id")
        .filter(pl.col("key") == pl.col("truth"))
        .group_by("bag")
        .agg(pl.col("rank").min().alias("place"))
    )
    return truth.join(hit, on="bag", how="left").select(
        "bag", "molecule_id",
        rr=pl.when(pl.col("place").is_null()).then(0.0).otherwise(1.0 / (pl.col("place") + 1)),
    )


def print_breakdown(label: str, rr_df: pl.DataFrame, sb: pl.DataFrame) -> None:
    j = sb.join(rr_df.select("bag", "rr"), on="bag", how="left").with_columns(pl.col("rr").fill_null(0.0))
    print(f"\n=== {label} (n={j.height}) ===", flush=True)
    slices = [
        ("present|np|timstof class1 (paired)", (pl.col("cell") == "present|np|timstof") & pl.col("paired")),
        ("present|np|timstof class2 (unpaired)", (pl.col("cell") == "present|np|timstof") & ~pl.col("paired")),
        ("present|np|public base (70)", pl.col("cell").is_in(["present|np|itft", "present|np|orbitrap", "present|np|qtof"]) & (pl.col("stratum") == "0")),
        ("present|np|public np_not_pubchem (26)", pl.col("cell").is_in(["present|np|orbitrap", "present|np|qtof"]) & (pl.col("stratum") == "np_not_pubchem")),
        ("present|np|public paired (138)", pl.col("cell").is_in(["present|np|itft", "present|np|orbitrap", "present|np|qtof"]) & (pl.col("stratum") == "timstof_np_other")),
        ("present|other|timstof paired", (pl.col("cell") == "present|other|timstof") & pl.col("paired")),
        ("present|other|timstof unpaired", (pl.col("cell") == "present|other|timstof") & ~pl.col("paired")),
        ("present|other|public", pl.col("cell").is_in(["present|other|itft", "present|other|orbitrap", "present|other|qtof"])),
        ("absent|np|public", pl.col("cell").is_in(["absent|np|orbitrap", "absent|np|qtof"])),
        ("absent|other|timstof paired", (pl.col("cell") == "absent|other|timstof") & pl.col("paired")),
        ("absent|other|timstof unpaired", (pl.col("cell") == "absent|other|timstof") & ~pl.col("paired")),
    ]
    for name, expr in slices:
        sub = j.filter(expr)
        if sub.height:
            print(f"  {name:42s} n={sub.height:3d}  RR@25={sub['rr'].mean():.4f}  top1={(sub['rr'] == 1.0).mean():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--alpha-prior", type=float, default=0.75)
    ap.add_argument("--w-lib", type=float, default=12.0)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--ppm", type=float, default=lists.WINDOW_PPM)
    ap.add_argument("--use-shards", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    if PRIOR_OUT.exists():
        prior_model = json.loads(PRIOR_OUT.read_text())
        assert prior_model.get("fold_generation") == folds.generation()
    else:
        print("Fitting s2 fold-0 linear prior strictly on fit folds...", flush=True)
        prior_model = fit_fold0_prior()
        PRIOR_OUT.write_text(json.dumps(prior_model, indent=2) + "\n")
    print(f"Prior ready in {time.time() - t0:.1f}s (loss={prior_model['loss']:.4f})", flush=True)

    sb = pl.read_parquet(PANEL_DIR / "staged_bags.parquet").filter(pl.col("fold") == 0)
    f0_mids = set(sb["molecule_id"].to_list())
    batches = sorted(sb["batch"].unique().to_list())
    q_parts = []
    for b_id in batches:
        q = pl.read_parquet(QUERIES_DIR / f"batch{b_id:02d}/test.parquet")
        q_parts.append(q.filter(pl.col("molecule_id").is_in(list(f0_mids))))
    q_df = pl.concat(q_parts)
    print(f"Loaded {q_df.height} scans across {q_df['molecule_id'].n_unique()} fold-0 panel_s2 bags", flush=True)

    dev = torch.device("cuda")
    ckpt_meta = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ckpt_gen = ckpt_meta.get("info", {}).get("fold_generation")
    assert ckpt_meta["config"].get("held") == 0, f"expected held=0 checkpoint, got {ckpt_meta['config'].get('held')}"
    assert ckpt_gen is None or ckpt_gen == folds.generation(), f"fold_generation mismatch: {ckpt_gen!r} != {folds.generation()!r}"
    del ckpt_meta
    model, rec, adduct_names, _ = load_bag_checkpoint(a.ckpt, dev)
    held = rec.get("held")
    if held is None or int(held) != 0:
        raise ValueError(f"checkpoint held fold {held!r} != 0")
    cat = catalogue.Catalogue()
    store_dir = catalogue.STORE
    if a.use_shards:
        mols = ShardMolecules(cat, store_dir / "db_row.npy", SHARD_ROOT)
    else:
        mols = Molecules(cat)
        if listpack.is_current(0):
            mols.use_pack(listpack.ListPack(0), fallback=True)
    heap = np.load(store_dir / "smiles_heap.npy", mmap_mode="r")
    off = np.load(store_dir / "smiles_off.npy", mmap_mode="r")
    random_access(heap)
    random_access(off)
    ext_smi = cat.ext["smiles"].to_list() if cat.x else []

    spectra, neutral, mol_ids, scan_groups = _pack_test_spectra(q_df, adduct_names)
    N = len(mol_ids)
    scans = np.full((N, MAX_SCANS), -1, np.int32)
    mass = np.zeros(N, np.float64)
    for i, grp in enumerate(scan_groups):
        use = grp[:MAX_SCANS]
        scans[i, : len(use)] = use
        ms = neutral[np.asarray(use, np.int64)]
        ms = ms[np.isfinite(ms)]
        mass[i] = float(np.median(ms)) if len(ms) else 0.0

    t1 = time.time()
    engine = ServeEngine(model, mols, spectra, dev)
    r_rows, r_s1, r_x, r_pr = score_queries(
        engine, cat, scans, mass, ppm=a.ppm, prior_model=prior_model, alpha_prior=a.alpha_prior,
        both_top=True, topk=a.topk,
    )
    print(f"Scored {N} bags on GPU in {time.time() - t1:.1f}s", flush=True)

    all_rows_u = np.unique(np.concatenate([r for r in r_rows if len(r)]))
    smis_u = _smiles_of_rows(all_rows_u, cat, heap, off, ext_smi)
    keys_u = [k.decode() if k else "" for k in metric_keys(smis_u, 8)]
    row_to_key = dict(zip(all_rows_u.tolist(), keys_u, strict=True))

    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
    own_df = struct.select(pl.concat_list("key", "train_ik14s").alias("ik14"), "key").explode("ik14", empty_as_null=True).unique(["ik14", "key"])
    own_map = dict(zip(own_df["ik14"].to_list(), own_df["key"].to_list(), strict=True))

    spec_mids, spec_ranks, spec_keys = [], [], []
    for mid, rows, s1, x in zip(mol_ids, r_rows, r_s1, r_x, strict=True):
        if len(rows) > a.topk:
            sp_idx = np.argsort(-s1, kind="stable")[: a.topk]
            rows_s, s1_s, x_s = rows[sp_idx], s1[sp_idx], x[sp_idx]
        else:
            rows_s, s1_s, x_s = rows, s1, x
        ks = [row_to_key[int(r)] for r in rows_s.tolist()]
        top = rank_top25(ks, s1_s + x_s, None, 0.0, 0.5, 1.0)
        for rnk, k in enumerate(top):
            spec_mids.append(mid)
            spec_ranks.append(rnk)
            spec_keys.append(k)
    spec_df = pl.DataFrame({"molecule_id": spec_mids, "rank": pl.Series(spec_ranks, dtype=pl.Int32), "key": spec_keys})
    for arm in ARMS:
        spec_df.write_parquet(a.out / f"spectral__{arm}.parquet")
    print_breakdown("spectral (pure full-s2-f0, zero prior, zero libsearch)", rr_of_issued(spec_df, sb), sb)

    pnames = list(cat.manifest["prior"])
    np_cols = [pnames.index(c) for c in ("in_coconut", "in_lotus", "in_npatlas") if c in pnames]
    bio_cols = [pnames.index(c) for c in ("in_chebi", "in_hmdb", "in_lipidmaps") if c in pnames]
    bio_mids, bio_ranks, bio_keys = [], [], []
    for mid, rows, s1, x in zip(mol_ids, r_rows, r_s1, r_x, strict=True):
        if len(rows) == 0:
            continue
        if len(rows) > a.topk:
            sp_idx = np.argsort(-s1, kind="stable")[: a.topk]
            rows_b, s1_b, x_b = rows[sp_idx], s1[sp_idx], x[sp_idx]
        else:
            rows_b, s1_b, x_b = rows, s1, x
        pr_mat = np.asarray(cat.prior[rows_b], np.float32)
        in_npdb = (pr_mat[:, np_cols] > 0.5).any(axis=1).astype(np.float64) if np_cols else np.zeros(len(rows_b))
        in_bio = (pr_mat[:, bio_cols] > 0.5).any(axis=1).astype(np.float64) if bio_cols else np.zeros(len(rows_b))
        bio_sc = s1_b + x_b + 1.5 * in_npdb + 0.8 * in_bio
        ks = [row_to_key[int(r)] for r in rows_b.tolist()]
        top = rank_top25(ks, bio_sc, None, 0.0, 0.5, 1.0)
        for rnk, k in enumerate(top):
            bio_mids.append(mid)
            bio_ranks.append(rnk)
            bio_keys.append(k)
    bio_df = pl.DataFrame({"molecule_id": bio_mids, "rank": pl.Series(bio_ranks, dtype=pl.Int32), "key": bio_keys})
    for arm in ARMS:
        bio_df.write_parquet(a.out / f"bio_occ__{arm}.parquet")
    print_breakdown("bio_occ (zero-fame NP/bio DB membership prior)", rr_of_issued(bio_df, sb), sb)

    mirror_mids = set(sb.filter(pl.col("batch").is_in([8, 9, 10]))["molecule_id"].to_list())
    w_lib = a.w_lib
    lib_floor = float(prior_model["lib_floor"])
    lib_absent_thr = float(prior_model["lib_absent_thr"])
    for arm in ARMS:
        lib_map = load_libsearch_map(arm, f0_mids, own_map)
        mids_sub = mirror_mids if arm in ("keep_timstof", "keep_other") else f0_mids
        fm, fr, fk = [], [], []
        for mid, rows, s1, x, pr in zip(mol_ids, r_rows, r_s1, r_x, r_pr, strict=True):
            if mid not in mids_sub:
                continue
            ks = [row_to_key[int(r)] for r in rows.tolist()]
            top = rank_top25(ks, s1 + x + a.alpha_prior * pr, lib_map.get(mid), w_lib, lib_floor, lib_absent_thr)
            for rnk, k in enumerate(top):
                fm.append(mid)
                fr.append(rnk)
                fk.append(k)
        full_df = pl.DataFrame({"molecule_id": fm, "rank": pl.Series(fr, dtype=pl.Int32), "key": fk})
        full_df.write_parquet(a.out / f"full__{arm}.parquet")
        if arm in ("class", "all"):
            print_breakdown(f"full__{arm} (full-s2-f0 + s2-prior + libsearch[{arm}])", rr_of_issued(full_df, sb), sb)

    raw_m, raw_r, raw_s1, raw_x, raw_pr = [], [], [], [], []
    for mid, rows, s1, x, pr in zip(mol_ids, r_rows, r_s1, r_x, r_pr, strict=True):
        if not len(rows):
            continue
        raw_m.append(np.full(len(rows), mid, dtype=object))
        raw_r.append(rows)
        raw_s1.append(s1.astype(np.float32))
        raw_x.append(x.astype(np.float32))
        raw_pr.append(pr.astype(np.float32))
    pl.DataFrame({
        "molecule_id": np.concatenate(raw_m).tolist(),
        "row": np.concatenate(raw_r),
        "s1": np.concatenate(raw_s1),
        "cross": np.concatenate(raw_x),
        "prior": np.concatenate(raw_pr),
    }).write_parquet(a.out / "raw_top_f0.parquet")
    print(f"\nDone in {time.time() - t0:.1f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
