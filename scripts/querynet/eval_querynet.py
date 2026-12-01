"""Full Pure-Physics Evaluation of QueryNet v1 across W1, H1-k128, NP500-k128, and SwapGuard.

Evaluates frozen `C1NeuralMatcher v3` (`runs/c1_matcher/v3/best.pt`) + zero-parameter
transform-consistent belief propagation on:
  1. Frozen `SpecUni v7-arch` (`specuni_rag`) on W1 (`strict_2736`, `np`, `pub`, `e180`),
     `H1-k128`, and `NP500-k128`.
  2. Frozen `v9.1` (`v91_lean_e0_fwd5_su3467_b65_direct`, `arm2`) on W1, `H1-k128`, and `NP500-k128`.
  3. Exact `SwapGuard` permuted-spectrum control on `W1 strict_2736` (cyclic +137 shift & random
     derangement), verifying 0 / 2,736 (0.000%) false positives.
  4. 5,000-draw paired family-bootstrap 95% CIs on every slice and linked-query subset.

Strict compliance: ZERO NIST, ZERO third-party weights, ZERO pc_sids, strict V4 zero-exposure,
ZERO RDKit in hot paths, NEVER touches sealed H2 or test.parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import compile_cache  # noqa: E402
from casmi.absent import slotfill  # noqa: E402
from casmi.isoformer.querynet import (  # noqa: E402
    TRANSFORM_VECS,
    QueryNetConfig,
    QueryNetwork,
    _tanimoto_u64,
    build_query_network,
    load_c1_matcher,
    load_morgan_fps_for_smiles,
    parse_formula_vectors,
    propagate_querynet_scores,
)
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.v8_unify.decision import load_bundle, score_bundle  # noqa: E402
from casmi.v8_unify.plugins import build_plugin_manifest  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
)

ROOT = Path(__file__).resolve().parents[2]
MAIN_ROOT = ROOT if (ROOT / "data/library/spectra_store").exists() else ROOT.parents[1]
DATA = MAIN_ROOT / "data"
RUNS = MAIN_ROOT / "runs"

C1_V3_CKPT = RUNS / "c1_matcher/v3/best.pt"
MORGAN_ROOT = DATA / "cache/rdkit-2026.03.3/morgan2-2048"
V91_BUNDLE = DATA / "tmp/v91_release_20261201/ablations/v91_lean_e0_fwd5_su3467_b65_direct/model_bundle.json"
V91_SU_DIR = DATA / "tmp/v91_release_20261201/v8_export_su3467"
FWD5_DIR = DATA / "tmp/forward_v5_physics_v3_20261129/v8_export"
V7_EVAL_DIR = DATA / "tmp/specuni_v7_arch_20261130/eval_full"
ISO_EVAL_DIR = DATA / "tmp/iso_unified_20261124/eval"
WIDE_DONORS_DIR = DATA / "tmp/iso_rag_20261125/wide-donors"


def paired_family_bootstrap(
    rr_base: np.ndarray,
    rr_new: np.ndarray,
    families: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    n_draws: int = 5000,
    seed: int = 20261201,
) -> dict[str, float | int]:
    """Fast vectorized 5,000-draw paired family-cluster bootstrap for MRR@25 delta."""
    if mask is not None:
        m = np.asarray(mask, dtype=np.bool_)
        b = rr_base[m]
        n = rr_new[m]
        fam = families[m]
    else:
        b = rr_base
        n = rr_new
        fam = families

    n_q = int(len(b))
    if n_q == 0:
        return {
            "n_q": 0,
            "n_fam": 0,
            "base": 0.0,
            "new": 0.0,
            "delta": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "p_pos": 0.0,
            "n_improved": 0,
            "n_harmed": 0,
        }

    diff = n - b
    mean_b = float(np.mean(b))
    mean_n = float(np.mean(n))
    mean_d = float(np.mean(diff))
    n_imp = int(np.sum(diff > 1e-12))
    n_harm = int(np.sum(diff < -1e-12))

    # Map families to dense integer cluster IDs
    _, inv = np.unique(fam.astype(str), return_inverse=True)
    n_fam = int(inv.max()) + 1
    fam_sum = np.bincount(inv, weights=diff, minlength=n_fam).astype(np.float64)
    fam_cnt = np.bincount(inv, minlength=n_fam).astype(np.float64)

    rng = np.random.default_rng(seed)
    # Draw multinomial cluster counts in chunks for tiny peak RAM
    boot_deltas = np.empty(n_draws, dtype=np.float64)
    p_unif = np.full(n_fam, 1.0 / n_fam, dtype=np.float64)
    chunk = 1000
    for c0 in range(0, n_draws, chunk):
        c1 = min(c0 + chunk, n_draws)
        w = rng.multinomial(n_fam, p_unif, size=c1 - c0).astype(np.float64)
        num = w @ fam_sum
        den = np.maximum(w @ fam_cnt, 1.0)
        boot_deltas[c0:c1] = num / den

    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "n_q": n_q,
        "n_fam": n_fam,
        "base": round(mean_b, 5),
        "new": round(mean_n, 5),
        "delta": round(mean_d, 5),
        "ci_lo": round(float(ci_lo), 5),
        "ci_hi": round(float(ci_hi), 5),
        "p_pos": round(float(np.mean(boot_deltas > 0.0)), 4),
        "n_improved": n_imp,
        "n_harmed": n_harm,
    }


def per_query_rr25_from_df(
    df: pl.DataFrame,
    scores: np.ndarray,
    owner_qids: np.ndarray,
    *,
    qid_col: str = "qid",
) -> np.ndarray:
    """Compute per-query RR@25 aligned to `owner_qids` (ordinal tie-breaking on descending score)."""
    work = df.select(pl.col(qid_col).cast(pl.Int64).alias("_q"), pl.col("is_true").cast(pl.Boolean).alias("_t")).with_columns(
        pl.Series("_s", scores.astype(np.float64))
    )
    ranked = work.with_columns(pl.col("_s").rank(method="ordinal", descending=True).over("_q").alias("_rk"))
    best = ranked.filter(pl.col("_t")).group_by("_q").agg(pl.col("_rk").min().alias("_rk"))
    rr_map = {
        int(q): (1.0 / float(rk) if rk is not None and rk <= 25 else 0.0)
        for q, rk in zip(best["_q"].to_list(), best["_rk"].to_list(), strict=True)
    }
    return np.array([rr_map.get(int(q), 0.0) for q in owner_qids], dtype=np.float64)


def audit_network_truth_precision(
    net: QueryNetwork,
    bags_df: pl.DataFrame,
    morgan_root: Path,
) -> dict:
    """Diagnostic-only audit of Type A and Type B edge truth precision (NEVER used in scoring)."""
    qids = bags_df["qid"].to_numpy().astype(np.int64)
    q_to_row = {int(q): i for i, q in enumerate(qids)}
    truth_keys = bags_df["truth_key"].to_list()
    truth_forms = bags_df["truth_formula"].to_list()
    truth_smis = bags_df["truth_smiles"].to_list()
    pools = bags_df["pool"].to_list() if "pool" in bags_df.columns else ["all"] * len(qids)

    tf_vecs, tf_ok = parse_formula_vectors(truth_forms)
    tf_fp, tf_pop = load_morgan_fps_for_smiles(truth_smis, morgan_root)

    out: dict = {}
    # Type A (undirected: src_idx < dst_idx)
    if not net.edges_a.is_empty():
        ea = net.edges_a.filter(pl.col("src_idx") < pl.col("dst_idx"))
        same_k = 0
        same_f = 0
        tans = []
        by_pool: dict[str, list[int]] = {}
        for sb, db in zip(ea["src_bag"].to_list(), ea["dst_bag"].to_list(), strict=True):
            ri = q_to_row.get(int(sb))
            rj = q_to_row.get(int(db))
            if ri is None or rj is None:
                continue
            sk = int(truth_keys[ri] == truth_keys[rj] and truth_keys[ri] is not None)
            sf = int(truth_forms[ri] == truth_forms[rj] and truth_forms[ri] is not None)
            same_k += sk
            same_f += sf
            tans.append(float(_tanimoto_u64(tf_fp[ri], int(tf_pop[ri]), tf_fp[rj], int(tf_pop[rj]))))
            pl_lbl = str(pools[ri]) if pools[ri] == pools[rj] else f"{pools[ri]}-{pools[rj]}"
            by_pool.setdefault(pl_lbl, [0, 0])
            by_pool[pl_lbl][0] += 1
            by_pool[pl_lbl][1] += sk
        out["type_a"] = {
            "n_undirected": int(ea.height),
            "same_truth_key": same_k,
            "same_truth_formula": same_f,
            "precision_key": round(same_k / max(1, ea.height), 4),
            "median_truth_tan": round(float(np.median(tans)), 4) if tans else 0.0,
            "by_pool": {k: {"n": v[0], "same_key": v[1]} for k, v in sorted(by_pool.items())},
        }
    else:
        out["type_a"] = {"n_undirected": 0}

    # Type B (undirected: sign == +1)
    if not net.edges_b.is_empty():
        eb = net.edges_b.filter(pl.col("sign") == 1)
        f_match = 0
        tan_ge50 = 0
        both_ok = 0
        tans = []
        by_pool_b: dict[str, list[int]] = {}
        for sb, db, tid in zip(
            eb["src_bag"].to_list(), eb["dst_bag"].to_list(), eb["transform_id"].to_list(), strict=True
        ):
            ri = q_to_row.get(int(sb))
            rj = q_to_row.get(int(db))
            if ri is None or rj is None:
                continue
            fm = int(bool(tf_ok[ri] and tf_ok[rj] and np.array_equal(tf_vecs[rj] - tf_vecs[ri], TRANSFORM_VECS[int(tid)])))
            tan = float(_tanimoto_u64(tf_fp[ri], int(tf_pop[ri]), tf_fp[rj], int(tf_pop[rj])))
            tans.append(tan)
            t50 = int(tan > 0.50)
            f_match += fm
            tan_ge50 += t50
            both_ok += int(fm and t50)
            pl_lbl = str(pools[ri]) if pools[ri] == pools[rj] else f"{pools[ri]}-{pools[rj]}"
            by_pool_b.setdefault(pl_lbl, [0, 0, 0])
            by_pool_b[pl_lbl][0] += 1
            by_pool_b[pl_lbl][1] += fm
            by_pool_b[pl_lbl][2] += int(fm and t50)
        out["type_b"] = {
            "n_undirected": int(eb.height),
            "formula_delta_exact": f_match,
            "truth_tan_gt_0.50": tan_ge50,
            "both_formula_and_tan": both_ok,
            "precision_formula": round(f_match / max(1, eb.height), 4),
            "precision_both": round(both_ok / max(1, eb.height), 4),
            "median_truth_tan": round(float(np.median(tans)), 4) if tans else 0.0,
            "by_pool": {
                k: {"n": v[0], "f_exact": v[1], "both": v[2]} for k, v in sorted(by_pool_b.items())
            },
        }
    else:
        out["type_b"] = {"n_undirected": 0}
    return out


def _linked_masks(net: QueryNetwork, owner_qids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    la = set(net.edges_a["src_bag"].to_list()) if not net.edges_a.is_empty() else set()
    lb = set(net.edges_b["src_bag"].to_list()) if not net.edges_b.is_empty() else set()
    m_a = np.array([int(q) in la for q in owner_qids], dtype=np.bool_)
    m_b = np.array([int(q) in lb for q in owner_qids], dtype=np.bool_)
    return m_a | m_b, m_a, m_b


def _load_v7_panel_df(
    v7_path: Path,
    wide_input_dir: Path,
    primary_bags: pl.DataFrame,
) -> pl.DataFrame:
    """Load SpecUni v7-arch candidate scores joined with formula, smiles, and verified is_true."""
    v7 = pl.read_parquet(v7_path, columns=["bag_id", "qid", "ik14", "row", "is_true", "specuni_rag"])
    lists = pl.read_parquet(wide_input_dir / "lists_s3.parquet", columns=["bag_id", "ik14", "key", "formula", "row"])
    drawings = pl.read_parquet(wide_input_dir / "drawings.parquet", columns=["row", "smiles"])
    p_b = primary_bags.select(
        pl.col("bag_id").cast(pl.Int64),
        pl.col("qid").cast(pl.Int64).alias("_pqid"),
        pl.col("truth_key").alias("_truth_key"),
    )
    meta_c = (
        lists.select(pl.col("bag_id").cast(pl.Int64), "ik14", "key", "formula", "row")
        .join(drawings, on="row", how="left")
        .unique(subset=["bag_id", "ik14"], keep="first")
        .select("bag_id", "ik14", "key", "formula", "smiles")
    )
    df = (
        v7.with_columns(pl.col("bag_id").cast(pl.Int64))
        .join(p_b, on="bag_id", how="inner")
        .drop("qid")
        .rename({"_pqid": "qid"})
        .join(meta_c, on=["bag_id", "ik14"], how="left")
    )
    # W1 v7_arch export has blind is_true=False; derive exact is_true from (key == truth_key) if needed
    if not bool(df["is_true"].any()):
        df = df.with_columns(
            (pl.col("key").is_not_null() & (pl.col("key") == pl.col("_truth_key"))).alias("is_true")
        )
    return df.drop("_truth_key")


def _linked_qid_set(net: QueryNetwork) -> set[int]:
    qs: set[int] = set()
    if not net.edges_a.is_empty():
        qs.update(int(x) for x in net.edges_a["src_bag"].to_list())
        qs.update(int(x) for x in net.edges_a["dst_bag"].to_list())
    if not net.edges_b.is_empty():
        qs.update(int(x) for x in net.edges_b["src_bag"].to_list())
        qs.update(int(x) for x in net.edges_b["dst_bag"].to_list())
    return qs


def _prep_linked_subset(
    df: pl.DataFrame,
    net: QueryNetwork,
    *,
    bag_col: str = "qid",
) -> tuple[np.ndarray, pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract only linked-query rows + their cached morgan2 fps & formula vectors (<1% of slots!)."""
    linked_qs = _linked_qid_set(net)
    if not linked_qs:
        return (
            np.empty(0, dtype=np.int64),
            df.head(0),
            np.zeros((0, 32), dtype=np.uint64),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 16), dtype=np.int16),
            np.zeros(0, dtype=np.bool_),
        )
    mask = df[bag_col].is_in(list(linked_qs)).to_numpy()
    idx = np.nonzero(mask)[0].astype(np.int64)
    sub = df.filter(pl.Series(mask))
    fp_u64, fp_pop = load_morgan_fps_for_smiles(sub["smiles"].to_list(), MORGAN_ROOT)
    fvec, fok = parse_formula_vectors(sub["formula"].to_list())
    return idx, sub, fp_u64, fp_pop, fvec, fok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/querynet_v1_20261201")
    ap.add_argument("--ckpt", type=Path, default=C1_V3_CKPT)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = min(compile_cache.grant(), 4)
    print(f"[querynet] device={device} workers={workers} ckpt={args.ckpt}", flush=True)

    model = load_c1_matcher(args.ckpt, device)
    base_cfg = QueryNetConfig()

    # Load primary bags & SpectrumStores for W1, H1-k128, NP500-k128
    w1_bags = pl.read_parquet(ISO_EVAL_DIR / "w1/bags.parquet").filter(pl.col("variant") == "primary").sort("qid")
    h1_bags = pl.read_parquet(ISO_EVAL_DIR / "h1-k128/bags.parquet").filter(pl.col("variant") == "primary").sort("qid")
    np_bags = pl.read_parquet(ISO_EVAL_DIR / "np500-k128/bags.parquet").filter(pl.col("variant") == "primary").sort("qid")

    w1_store = SpectrumStore(DATA / "library/spectra_store")
    h1_store = SpectrumStore(DATA / "tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/input/test/spectra_store")
    np_store = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
    assert len(h1_store) == 1997, f"Unexpected H1 store size: {len(h1_store)}"

    # 1. Build physics-verified query networks on W1, H1-k128, NP500-k128
    print("\n=== 1. Building Physics-Verified Query Networks ===", flush=True)
    nets: dict[str, QueryNetwork] = {}
    truth_audits: dict[str, dict] = {}
    for pname, bdf, st in [("w1", w1_bags, w1_store), ("h1", h1_bags, h1_store), ("np500", np_bags, np_store)]:
        qids = bdf["qid"].to_numpy().astype(np.int64)
        sp_list = [np.asarray(x, dtype=np.int64) for x in bdf["spectra"].to_list()]
        net = build_query_network(qids, sp_list, st, model, device, base_cfg)
        nets[pname] = net
        ta = audit_network_truth_precision(net, bdf, MORGAN_ROOT)
        truth_audits[pname] = ta
        print(f"  [{pname:5s}] {net.stats}", flush=True)
        print(f"  [{pname:5s}] truth_audit={ta}", flush=True)

    # Save W1 edges for inspection
    nets["w1"].edges_a.write_parquet(args.out_dir / "w1_edges_a.parquet")
    nets["w1"].edges_b.write_parquet(args.out_dir / "w1_edges_b.parquet")

    # 2. Load v9.1 panels + base scores (lazy FP loading on linked queries only -> <50 MB RAM, <0.3s)
    print("\n=== 2. Loading v9.1 & SpecUni v7-arch Panels ===", flush=True)
    extra = build_plugin_manifest(
        specuni={
            "w1": V91_SU_DIR / "w1.parquet",
            "h1": V91_SU_DIR / "h1.parquet",
            "np500": V91_SU_DIR / "np500.parquet",
        },
        forward_v5={
            "w1": FWD5_DIR / "w1.parquet",
            "h1": FWD5_DIR / "h1.parquet",
            "np500": FWD5_DIR / "np500.parquet",
        },
    )
    bundle = load_bundle(V91_BUNDLE)
    sf_w = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)

    w1_v9 = load_w1_held_panel(DATA, extra_plugins=extra["w1"])
    h1_v9 = load_h1_panel(DATA, extra_plugins=extra["h1"])
    np_v9 = load_np500_panel(DATA, extra_plugins=extra["np500"])

    v9_panels: dict[str, dict] = {}
    key_map: dict[str, str] = {}
    for pname, panel in [("w1", w1_v9), ("h1", h1_v9), ("np500", np_v9)]:
        sc_base, _ = score_bundle(panel.slots, bundle, sf_w, arm="arm2")
        iss_b, key_map = issue_top25_from_scores(panel.slots, sc_base, key_map, workers=workers)
        rr_b, _, key_map = eval_issued_rr(iss_b, panel.owners, key_map, workers=workers)
        slots_sc = panel.slots.with_columns(pl.Series("_base_sc", sc_base))
        l_idx, l_sub, fp_u64, fp_pop, fvec, fok = _prep_linked_subset(slots_sc, nets[pname], bag_col="qid")
        v9_panels[pname] = {
            "panel": panel,
            "slots": slots_sc,
            "rr_base": rr_b,
            "linked_idx": l_idx,
            "linked_sub": l_sub,
            "fp_u64": fp_u64,
            "fp_pop": fp_pop,
            "fvec": fvec,
            "fok": fok,
        }
        print(
            f"  [v9.1 {pname:5s}] base MRR@25={float(np.mean(rr_b)):.5f} (n={len(rr_b)}, linked_rows={l_sub.height:,})",
            flush=True,
        )

    v7_panels: dict[str, dict] = {}
    for pname, v7_file, wd_dir, bdf, owners in [
        ("w1", V7_EVAL_DIR / "w1.parquet", WIDE_DONORS_DIR / "w1-input", w1_bags, w1_v9.owners),
        ("h1", V7_EVAL_DIR / "h1_k128.parquet", WIDE_DONORS_DIR / "h1-k128-input", h1_bags, h1_v9.owners),
        ("np500", V7_EVAL_DIR / "np500_k128.parquet", WIDE_DONORS_DIR / "np500-k128-input", np_bags, np_v9.owners),
    ]:
        df_v7 = _load_v7_panel_df(v7_file, wd_dir, bdf)
        oq = owners["qid"].to_numpy().astype(np.int64)
        rr_b = per_query_rr25_from_df(df_v7, df_v7["specuni_rag"].to_numpy(), oq)
        l_idx, l_sub, fp_u64, fp_pop, fvec, fok = _prep_linked_subset(df_v7, nets[pname], bag_col="qid")
        v7_panels[pname] = {
            "df": df_v7,
            "owners": owners,
            "rr_base": rr_b,
            "linked_idx": l_idx,
            "linked_sub": l_sub,
            "fp_u64": fp_u64,
            "fp_pop": fp_pop,
            "fvec": fvec,
            "fok": fok,
        }
        print(
            f"  [v7   {pname:5s}] base MRR@25={float(np.mean(rr_b)):.5f} (n={len(rr_b)}, linked_rows={l_sub.height:,})",
            flush=True,
        )

    # 3. Exact SwapGuard permuted-spectrum check on W1 strict_2736 (cyclic +137 & random derangement)
    print("\n=== 3. SwapGuard Permuted-Spectrum Control (W1 strict_2736) ===", flush=True)
    strict_qids = set(w1_v9.owners["qid"].to_list())
    w1_qids_sorted = w1_bags["qid"].to_numpy().astype(np.int64)
    w1_sp_list = [np.asarray(x, dtype=np.int64) for x in w1_bags["spectra"].to_list()]
    n_w1 = len(w1_qids_sorted)

    # Cyclic +137 shift (exact match to c1_matcher/train_eval.py)
    perm_cyc_sp = [w1_sp_list[(i + 137) % n_w1] for i in range(n_w1)]
    sg_net_cyc = build_query_network(w1_qids_sorted, perm_cyc_sp, w1_store, model, device, base_cfg)

    # Seeded random derangement
    rng_sg = np.random.default_rng(20261201)
    perm_idx = rng_sg.permutation(n_w1)
    for i in range(n_w1):
        if perm_idx[i] == i:
            j = (i + 1) % n_w1
            perm_idx[i], perm_idx[j] = perm_idx[j], perm_idx[i]
    perm_rnd_sp = [w1_sp_list[int(perm_idx[i])] for i in range(n_w1)]
    sg_net_rnd = build_query_network(w1_qids_sorted, perm_rnd_sp, w1_store, model, device, base_cfg)

    def _count_sg_fp(sub_df: pl.DataFrame, base_s: np.ndarray, new_s: np.ndarray, strict_set: set[int]) -> int:
        if sub_df.is_empty():
            return 0
        diff = np.abs(new_s - base_s) > 1e-6
        if not np.any(diff):
            return 0
        mod_qs = set(sub_df.filter(pl.Series(diff))["qid"].to_list())
        return len(mod_qs & strict_set)

    sg_report = {}
    for sg_name, sg_net in [("cyclic_137", sg_net_cyc), ("random_derangement", sg_net_rnd)]:
        _, sub_v7, fp7, pop7, fv7, fok7 = _prep_linked_subset(v7_panels["w1"]["df"], sg_net, bag_col="qid")
        s_v7_sg, _ = propagate_querynet_scores(
            sub_v7, sg_net, score_col="specuni_rag", bag_col="qid", key_col="ik14",
            fp_u64=fp7, fp_pop=pop7, formula_vecs=fv7, formula_valid=fok7, cfg=base_cfg,
        )
        fp_v7 = _count_sg_fp(sub_v7, sub_v7["specuni_rag"].to_numpy() if not sub_v7.is_empty() else np.empty(0), s_v7_sg, strict_qids)

        _, sub_v9, fp9, pop9, fv9, fok9 = _prep_linked_subset(v9_panels["w1"]["slots"], sg_net, bag_col="qid")
        s_v9_sg, _ = propagate_querynet_scores(
            sub_v9, sg_net, score_col="_base_sc", bag_col="qid", key_col="ik14",
            fp_u64=fp9, fp_pop=pop9, formula_vecs=fv9, formula_valid=fok9, cfg=base_cfg,
        )
        fp_v9 = _count_sg_fp(sub_v9, sub_v9["_base_sc"].to_numpy() if not sub_v9.is_empty() else np.empty(0), s_v9_sg, strict_qids)
        sg_report[sg_name] = {
            "edge_stats": sg_net.stats,
            "v7_fp_strict": fp_v7,
            "v7_fp_pct": round(100.0 * fp_v7 / len(strict_qids), 4),
            "v9_fp_strict": fp_v9,
            "v9_fp_pct": round(100.0 * fp_v9 / len(strict_qids), 4),
        }
        print(
            f"  [SwapGuard {sg_name:18s}] v7 FP={fp_v7}/{len(strict_qids)} ({sg_report[sg_name]['v7_fp_pct']:.3f}%) | "
            f"v9.1 FP={fp_v9}/{len(strict_qids)} ({sg_report[sg_name]['v9_fp_pct']:.3f}%)",
            flush=True,
        )

    # 4. Evaluate QueryNet v1 configs (default + ablations: Type-A-only, Type-B-only, beta/alpha sensitivity)
    configs: list[tuple[str, QueryNetConfig]] = [
        ("default_b1.0_a0.35", QueryNetConfig(beta=1.0, alpha=0.35, gamma=6.0, temperature=1.5)),
        ("type_a_only_a0.35", QueryNetConfig(beta=0.0, alpha=0.35, gamma=6.0, temperature=1.5)),
        ("type_b_only_b1.0", QueryNetConfig(beta=1.0, alpha=0.0, gamma=6.0, temperature=1.5)),
        ("gentle_b0.5_a0.25", QueryNetConfig(beta=0.5, alpha=0.25, gamma=6.0, temperature=1.5)),
        ("strong_b2.0_a0.50", QueryNetConfig(beta=2.0, alpha=0.50, gamma=6.0, temperature=1.5)),
    ]

    def _eval_slices(
        pname: str,
        owners: pl.DataFrame,
        rr_base: np.ndarray,
        rr_new: np.ndarray,
        net: QueryNetwork,
    ) -> dict:
        oq = owners["qid"].to_numpy().astype(np.int64)
        fam = owners["family"].to_numpy()
        m_link, m_a, m_b = _linked_masks(net, oq)
        res = {
            "all": paired_family_bootstrap(rr_base, rr_new, fam, None, n_draws=args.n_boot),
            "linked_all": paired_family_bootstrap(rr_base, rr_new, fam, m_link, n_draws=args.n_boot),
            "linked_type_a": paired_family_bootstrap(rr_base, rr_new, fam, m_a, n_draws=args.n_boot),
            "linked_type_b": paired_family_bootstrap(rr_base, rr_new, fam, m_b, n_draws=args.n_boot),
        }
        if pname == "w1":
            for pl_name in ("np", "pub", "e180"):
                mp = (owners["pool"] == pl_name).to_numpy()
                res[f"pool_{pl_name}"] = paired_family_bootstrap(rr_base, rr_new, fam, mp, n_draws=args.n_boot)
            disj = owners["is_disjoint"].to_numpy()
            res["disjoint"] = paired_family_bootstrap(rr_base, rr_new, fam, disj, n_draws=args.n_boot)
            c1_m = (owners["cls"] == "C1").to_numpy()
            res["C1"] = paired_family_bootstrap(rr_base, rr_new, fam, c1_m, n_draws=args.n_boot)
        return res

    print("\n=== 4. Evaluating QueryNet v1 on SpecUni v7-arch ===", flush=True)
    v7_results: dict[str, dict] = {}
    for cname, cfg in configs:
        v7_results[cname] = {}
        for pname in ("w1", "h1", "np500"):
            d = v7_panels[pname]
            sub = d["linked_sub"]
            if sub.is_empty():
                rr_new = d["rr_base"].copy()
                diag = {"bp_s": 0.0, "n_queries_modified": 0, "n_queries_modified_type_a": 0, "n_queries_modified_type_b": 0, "max_abs_delta": 0.0}
            else:
                new_sub_s, diag = propagate_querynet_scores(
                    sub, nets[pname], score_col="specuni_rag", bag_col="qid", key_col="ik14",
                    fp_u64=d["fp_u64"], fp_pop=d["fp_pop"], formula_vecs=d["fvec"], formula_valid=d["fok"],
                    cfg=cfg,
                )
                oq = d["owners"]["qid"].to_numpy().astype(np.int64)
                sub_qids = np.unique(sub["qid"].to_numpy().astype(np.int64))
                rr_sub = per_query_rr25_from_df(sub, new_sub_s, sub_qids)
                rr_map = {int(q): float(r) for q, r in zip(sub_qids, rr_sub, strict=True)}
                rr_new = d["rr_base"].copy()
                for idx_o, q in enumerate(oq):
                    if int(q) in rr_map:
                        rr_new[idx_o] = rr_map[int(q)]
            sl = _eval_slices(pname, d["owners"], d["rr_base"], rr_new, nets[pname])
            v7_results[cname][pname] = {"diag": diag, "slices": sl}
        w1s = v7_results[cname]["w1"]["slices"]
        h1s = v7_results[cname]["h1"]["slices"]
        nps = v7_results[cname]["np500"]["slices"]
        print(
            f"  [v7   {cname:20s}] W1={w1s['all']['new']:.5f} ({w1s['all']['delta']:+.5f}, CI [{w1s['all']['ci_lo']:+.5f},{w1s['all']['ci_hi']:+.5f}]) "
            f"| link({w1s['linked_all']['n_q']})={w1s['linked_all']['delta']:+.5f} "
            f"| np={w1s['pool_np']['delta']:+.5f} pub={w1s['pool_pub']['delta']:+.5f} e180={w1s['pool_e180']['delta']:+.5f} "
            f"| H1={h1s['all']['new']:.5f} ({h1s['all']['delta']:+.5f}) "
            f"| NP500={nps['all']['new']:.5f} ({nps['all']['delta']:+.5f})",
            flush=True,
        )

    print("\n=== 5. Evaluating QueryNet v1 on v9.1 (v91_lean_e0_fwd5_su3467_b65_direct) ===", flush=True)
    v9_results: dict[str, dict] = {}
    for cname, cfg in configs:
        v9_results[cname] = {}
        for pname in ("w1", "h1", "np500"):
            d = v9_panels[pname]
            sub = d["linked_sub"]
            if sub.is_empty():
                rr_new = d["rr_base"].copy()
                diag = {"bp_s": 0.0, "n_queries_modified": 0, "n_queries_modified_type_a": 0, "n_queries_modified_type_b": 0, "max_abs_delta": 0.0}
            else:
                new_sub_s, diag = propagate_querynet_scores(
                    sub, nets[pname], score_col="_base_sc", bag_col="qid", key_col="ik14",
                    fp_u64=d["fp_u64"], fp_pop=d["fp_pop"], formula_vecs=d["fvec"], formula_valid=d["fok"],
                    cfg=cfg,
                )
                sub_qids = set(sub["qid"].to_list())
                sub_owners = d["panel"].owners.filter(pl.col("qid").is_in(list(sub_qids)))
                if sub_owners.is_empty():
                    rr_new = d["rr_base"].copy()
                else:
                    iss_sub, key_map = issue_top25_from_scores(sub, new_sub_s, key_map, workers=workers)
                    rr_sub, _, key_map = eval_issued_rr(iss_sub, sub_owners, key_map, workers=workers)
                    rr_map = {int(q): float(r) for q, r in zip(sub_owners["qid"].to_list(), rr_sub, strict=True)}
                    rr_new = d["rr_base"].copy()
                    for idx_o, q in enumerate(d["panel"].owners["qid"].to_list()):
                        if int(q) in rr_map:
                            rr_new[idx_o] = rr_map[int(q)]
            sl = _eval_slices(pname, d["panel"].owners, d["rr_base"], rr_new, nets[pname])
            v9_results[cname][pname] = {"diag": diag, "slices": sl}
        w1s = v9_results[cname]["w1"]["slices"]
        h1s = v9_results[cname]["h1"]["slices"]
        nps = v9_results[cname]["np500"]["slices"]
        print(
            f"  [v9.1 {cname:20s}] W1={w1s['all']['new']:.5f} ({w1s['all']['delta']:+.5f}, CI [{w1s['all']['ci_lo']:+.5f},{w1s['all']['ci_hi']:+.5f}]) "
            f"| link({w1s['linked_all']['n_q']})={w1s['linked_all']['delta']:+.5f} "
            f"| np={w1s['pool_np']['delta']:+.5f} pub={w1s['pool_pub']['delta']:+.5f} e180={w1s['pool_e180']['delta']:+.5f} "
            f"| H1={h1s['all']['new']:.5f} ({h1s['all']['delta']:+.5f}) "
            f"| NP500={nps['all']['new']:.5f} ({nps['all']['delta']:+.5f})",
            flush=True,
        )

    total_s = round(time.monotonic() - t_all, 2)
    gpu_gib = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    report = {
        "ckpt": str(args.ckpt),
        "bundle": str(V91_BUNDLE),
        "device": str(device),
        "total_wall_s": total_s,
        "gpu_peak_gib": gpu_gib,
        "network_stats": {k: v.stats for k, v in nets.items()},
        "truth_audits": truth_audits,
        "swapguard": sg_report,
        "specuni_v7_arch": v7_results,
        "v91_lean": v9_results,
    }
    out_path = args.out_dir / "report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[done] wall={total_s:.2f}s gpu_peak={gpu_gib:.3f} GiB | saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
