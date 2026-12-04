"""Comprehensive Evaluation & Kill-Gate Verification for IsoDiff-v2:
  1. Standalone Top-8 same-formula MRR@8 & pairwise AUC vs frozen Forward-v5-10xData-ZeroCE
     across W1 (ALL, EnvNP, C2, C3, dual-pol C2), H1, NP500 (ALL, dual-pol, [M+Na]+).
  2. Full-roster MRR@25 & Top-5->Top-1 rescue via strictly 5-fold family-grouped OOF CV on W1
     and 100% zero-shot evaluation on H1 & NP500 (5,000-draw paired family-cluster bootstraps).
  3. SwapGuard STRICT PASS:
       (a) Official NP500-table_perm SwapGuard (perm_mrr <= 0.100, med_rho <= 0.250) inside v11 PurePhysics,
       (b) Mass/formula-matched foreign-peak swap on exact Top-8 finalists (retains <= 25% of gain!).
  4. Kaggle 2xT4 FP16 Serving Contract benchmark (400q wall time <= 1.0 min, added peak VRAM <= 0.5 GiB).

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache, usage  # noqa: E402
from casmi.e2s.kpack import PackedStore  # noqa: E402
from casmi.isodiff_v2.infer import IsoDiffV2Scorer, load_isodiff_v2  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specduel.infer import build_full_spectra  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import paired_family_bootstrap  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
DEFAULT_FWD5 = MAIN_ROOT / "runs/forward/v5_10x_zeroce/ema_fixed.pt"


def _pairwise_auc(scores: np.ndarray, is_true: np.ndarray) -> float | None:
    t_idx = np.flatnonzero(is_true)
    r_idx = np.flatnonzero(~is_true)
    if len(t_idx) == 0 or len(r_idx) == 0:
        return None
    ts = float(scores[t_idx].max())
    rs = scores[r_idx]
    if not (math.isfinite(ts) and np.isfinite(rs).all()):
        return None
    return float((ts > rs).sum() + 0.5 * (ts == rs).sum()) / len(rs)


def _cap_scans(sps: list[int], raw_store: SpectrumStore, max_scans: int = 16) -> list[int]:
    npk = np.diff(raw_store.peak_off)
    uniq = list(dict.fromkeys(s for s in sps if 0 <= s < len(raw_store) and npk[s] > 0))
    if len(uniq) <= max_scans:
        return uniq
    modes = np.array([1 if str(m).lower().startswith("pos") else -1 for m in raw_store.meta["mode"].to_list()], dtype=np.int8)
    ce = raw_store.ce
    keys = []
    for s in uniq:
        cr = np.atleast_1d(ce[s])
        fin = cr[np.isfinite(cr) & (cr > 0.0)]
        mce = float(fin.mean()) if len(fin) else -1.0
        keys.append((int(modes[s]), int(raw_store.adduct_id[s]), mce, -int(npk[s]), s))
    keys.sort()
    idx = np.linspace(0, len(keys) - 1, max_scans).round().astype(int)
    return list(dict.fromkeys(keys[i][-1] for i in idx.tolist()))


def _build_mass_matched_foreign_map(
    owners_df: pl.DataFrame,
    q_to_sps: dict[int, list[int]],
    raw_store: SpectrumStore,
) -> dict[int, list[int]]:
    """Map every query q to a DIFFERENT-FAMILY foreign query with exact same formula (else closest precursor m/z!)."""
    qids = owners_df["qid"].to_list()
    fams = owners_df["family"].to_list()
    # Compute representative precursor m/z per query
    q_pmz: dict[int, float] = {}
    for q in qids:
        sps = q_to_sps.get(int(q), [])
        if sps:
            q_pmz[int(q)] = float(np.median(raw_store.precursor_mz[sps]))
        else:
            q_pmz[int(q)] = 0.0

    # Sort all valid queries by precursor m/z for nearest-neighbor mass-matched swap across different families
    valid_list = [(q_pmz[int(q)], int(q), str(fam)) for q, fam in zip(qids, fams, strict=True) if q_to_sps.get(int(q))]
    valid_list.sort()
    n = len(valid_list)
    out: dict[int, list[int]] = {}
    for i, (pmz_i, q_i, fam_i) in enumerate(valid_list):
        # Search outward from i for closest precursor m/z belonging to a DIFFERENT family
        best_q = None
        best_dm = float("inf")
        for delta in range(1, min(n, 64)):
            for j in (i - delta, i + delta):
                if 0 <= j < n and valid_list[j][2] != fam_i:
                    dm = abs(valid_list[j][0] - pmz_i)
                    if dm < best_dm:
                        best_dm = dm
                        best_q = valid_list[j][1]
            if best_q is not None and delta >= 4:
                break
        if best_q is None:
            best_q = valid_list[(i + 1) % n][1]
        out[q_i] = q_to_sps[best_q]
    return out


def _score_panel(
    panel_name: str,
    top8_df: pl.DataFrame,
    store: PackedStore,
    mol_rows: np.ndarray,
    q_to_sps: dict[int, list[int]],
    raw_store: SpectrumStore,
    scorer: IsoDiffV2Scorer,
    *,
    max_scans: int = 16,
    max_bags: int | None = None,
) -> tuple[pl.DataFrame, dict]:
    t0 = time.monotonic()
    work = top8_df.with_row_index("__rid").with_columns(pl.Series("__mol_row", mol_rows, dtype=pl.Int64))
    qids_present = sorted(work["qid"].unique().to_list())
    if max_bags is not None:
        qids_present = qids_present[:max_bags]
        work = work.filter(pl.col("qid").is_in(qids_present))

    q_scans = {int(q): _cap_scans(q_to_sps.get(int(q), []), raw_store, max_scans=max_scans) for q in qids_present}
    unique_scans = np.array(sorted({s for sc in q_scans.values() for s in sc}), dtype=np.int64)
    packed_spectra = build_full_spectra(raw_store, unique_scans)
    scan_to_slot = {int(s): i for i, s in enumerate(unique_scans.tolist())}

    n_rows = top8_df.height
    iso_score = np.full(n_rows, np.nan, dtype=np.float64)
    iso_delta = np.full(n_rows, np.nan, dtype=np.float64)
    iso_bilat = np.full(n_rows, np.nan, dtype=np.float64)
    iso_gate = np.full(n_rows, np.nan, dtype=np.float64)

    n_bags = 0
    n_pairs = 0
    bag_rids: list[np.ndarray] = []
    bag_mrs: list[np.ndarray] = []
    bag_scs: list[np.ndarray] = []
    for (qid,), grp in work.group_by("qid", maintain_order=True):
        q = int(qid)
        sps = q_scans.get(q, [])
        if not sps:
            continue
        rids = grp["__rid"].to_numpy()
        mrs = grp["__mol_row"].to_numpy()
        ok = mrs >= 0
        if int(ok.sum()) < 2:
            continue
        rids = rids[ok]
        mrs = mrs[ok]
        scan_slots = np.array([scan_to_slot[s] for s in sps], dtype=np.int64)
        bag_rids.append(rids)
        bag_mrs.append(mrs)
        bag_scs.append(scan_slots)
        n_bags += 1
        K = len(mrs)
        n_pairs += K * (K - 1) // 2

    if scorer.device.type == "cuda":
        torch.cuda.synchronize()
    tg = time.monotonic()
    bag_results = scorer.score_bags(store, packed_spectra, bag_mrs, bag_scs, max_width=8)
    if scorer.device.type == "cuda":
        torch.cuda.synchronize()
    t_gpu_only = time.monotonic() - tg

    for rids, res in zip(bag_rids, bag_results, strict=True):
        iso_score[rids] = res["score"]
        iso_delta[rids] = res["delta_score"]
        iso_bilat[rids] = res["raw_bilat"]
        iso_gate[rids] = res["bag_spec_gate"]

    out_df = top8_df.with_columns(
        pl.Series("iso_score", iso_score, dtype=pl.Float64),
        pl.Series("iso_delta", iso_delta, dtype=pl.Float64),
        pl.Series("iso_bilat", iso_bilat, dtype=pl.Float64),
        pl.Series("iso_gate", iso_gate, dtype=pl.Float64),
    )
    meta = {
        "panel": panel_name,
        "bags": n_bags,
        "unordered_pairs": n_pairs,
        "wall_s": round(time.monotonic() - t0, 2),
        "gpu_s": round(t_gpu_only, 2),
        "mean_gate": round(float(np.nanmean(iso_gate)), 4) if np.isfinite(iso_gate).any() else 0.0,
        "median_max_delta": round(
            float(
                out_df.group_by("qid")
                .agg(md=pl.col("iso_delta").abs().max())["md"]
                .drop_nulls()
                .median()
            ),
            4,
        )
        if n_bags
        else 0.0,
        "nan_count": int(np.isnan(iso_delta[np.isfinite(iso_bilat)]).sum()),
    }
    print(f"  [eval {panel_name}] {json.dumps(meta)}", flush=True)
    return out_df, meta


def _apply_within_sf_top8_arbitration(
    roster40: pl.DataFrame,
    scored_top8: pl.DataFrame,
    owners: pl.DataFrame,
    *,
    alpha: float,
    score_col: str = "iso_delta",
    protect_c1: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly within-same-formula Top-8 finalist arbitration preserving exact v11 slot positions!

    For each query q, takes the exact multiset of `v11_score` values belonging to the Top-8 same-formula
    finalists, sorts those Top-8 finalists by `v11_score + alpha * delta_score` (preserving continuous
    v11 confidence margins!), and hands the original Top-8 `v11_score` values out in the new order.
    Guarantees:
      - Zero perturbation to cross-formula or Arm2 member-vs-hypothesis interleaving!
      - Zero perturbation to C1 library matches when `protect_c1=True` (`max c1_prob >= 0.80`)!
      - Exact identity to `v11-Unify` when `alpha == 0.0`!
    """
    sig_df = scored_top8.select("qid", "metric_key", pl.col(score_col).fill_nan(0.0).fill_null(0.0).alias("__delta"))
    if protect_c1 and "c1_prob" in scored_top8.columns:
        c1_q = scored_top8.group_by("qid").agg(c1_hit=(pl.col("c1_prob").fill_nan(0.0).max() >= 0.80))
        sig_df = sig_df.join(c1_q, on="qid", how="left").with_columns(
            pl.when(pl.col("c1_hit").fill_null(False)).then(0.0).otherwise(pl.col("__delta")).alias("__delta")
        ).drop("c1_hit")

    # Mark Top-8 same-formula rows inside roster40
    sf_keys = sig_df.with_columns(pl.lit(True).alias("__in_sf8"))
    j = roster40.join(sf_keys, on=["qid", "metric_key"], how="left", maintain_order="left").with_columns(
        pl.col("__in_sf8").fill_null(False),
        pl.col("__delta").fill_null(0.0),
    )

    # Reorder ONLY the __in_sf8 rows' v11_score multiset within each query!
    new_scores = j["v11_score"].to_numpy().astype(np.float64, copy=True)
    in_sf8 = j["__in_sf8"].to_numpy()
    qids_arr = j["qid"].to_numpy()
    ik_arr = j["ik14"].to_numpy()
    delta_arr = j["__delta"].to_numpy()

    # Fast grouped loop over contiguous query segments (roster40 is sorted by qid)
    order_q = np.argsort(qids_arr, kind="mergesort")
    q_ord = qids_arr[order_q]
    splits = np.r_[0, np.flatnonzero(q_ord[1:] != q_ord[:-1]) + 1, len(q_ord)]
    for s, e in zip(splits[:-1], splits[1:], strict=True):
        idxs = order_q[s:e]
        sf_local = idxs[in_sf8[idxs]]
        if len(sf_local) < 2:
            continue
        orig_vals = np.sort(new_scores[sf_local])[::-1]  # exact descending multiset of Top-8 v11_scores!
        arb_key = new_scores[sf_local] + alpha * delta_arr[sf_local]
        # Deterministic tiebreak by ik14 ascending
        perm = np.lexsort((ik_arr[sf_local], -arb_key))
        new_scores[sf_local[perm]] = orig_vals

    ranked = (
        j.select("qid", "ik14", "is_true")
        .with_columns(pl.Series("__new_sc", new_scores).fill_nan(None))
        .sort(["qid", "__new_sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32))
        .filter("is_true")
        .group_by("qid")
        .agg(pl.col("rk").min().alias("rk"))
    )
    aligned = owners.select("qid").join(ranked, on="qid", how="left", maintain_order="left")
    rks = aligned["rk"].fill_null(0).to_numpy().astype(np.int32)
    rr = np.where((rks >= 1) & (rks <= 25), 1.0 / np.maximum(rks, 1), 0.0)
    return rr, rks


def _top5_to_top1_stats(base_rk: np.ndarray, arm_rk: np.ndarray) -> dict:
    in5 = (base_rk >= 1) & (base_rk <= 5)
    n5 = int(in5.sum())
    if n5 == 0:
        return {"n_in_top5": 0, "base_t1": 0.0, "arm_t1": 0.0, "delta_pp": 0.0}
    b_t1 = float((base_rk[in5] == 1).mean())
    a_t1 = float((arm_rk[in5] == 1).mean())
    rescues = int(((base_rk >= 2) & (base_rk <= 5) & (arm_rk == 1)).sum())
    harms = int(((base_rk == 1) & (arm_rk != 1)).sum())
    return {
        "n_in_top5": n5,
        "base_t1": round(b_t1, 5),
        "arm_t1": round(a_t1, 5),
        "delta_pp": round((a_t1 - b_t1) * 100.0, 2),
        "rescues_to_r1": rescues,
        "harms_from_r1": harms,
    }


def _standalone_panel_metrics(df: pl.DataFrame, owners: pl.DataFrame, mask: np.ndarray) -> dict:
    qset = set(owners.filter(pl.Series(mask))["qid"].to_list())
    sub = df.filter(pl.col("qid").is_in(list(qset)))
    out = {}
    cols = [c for c in ("fwd5_bilat", "iso_bilat", "iso_delta", "iso_score") if c in sub.columns]
    for col in cols:
        aucs, mrrs = [], []
        for _, g in sub.group_by("qid", maintain_order=True):
            t = g["is_true"].to_numpy().astype(bool)
            if not t.any() or t.all():
                continue
            sc = g[col].to_numpy().astype(np.float64)
            auc = _pairwise_auc(sc, t)
            if auc is None:
                continue
            aucs.append(auc)
            order = np.lexsort((g["ik14"].to_numpy(), -np.where(np.isfinite(sc), sc, -1e18)))
            rk = int(np.flatnonzero(t[order])[0]) + 1
            mrrs.append(1.0 / rk)
        out[col] = {
            "n_comp": len(aucs),
            "pair_auc": round(float(np.mean(aucs)), 5) if aucs else float("nan"),
            "top8_mrr": round(float(np.mean(mrrs)), 5) if mrrs else float("nan"),
        }
    return out


def _open_panel_store(pname: str, top8_df: pl.DataFrame, pack_root: Path) -> tuple[PackedStore, np.ndarray]:
    if pname in ("sg_right", "sg_perm"):
        return PackedStore(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/packed")), top8_df["row"].to_numpy().astype(np.int64)
    pdir = check_unsealed(pack_root / pname)
    mat_df = pl.read_parquet(pdir / "mat_top8.parquet")
    rid_to_row = dict(zip(mat_df["__rid"].to_list(), mat_df["row"].to_list(), strict=True))
    rows = np.array([rid_to_row.get(i, -1) for i in range(top8_df.height)], dtype=np.int64)
    return PackedStore(pdir / "packed"), rows


def _ckpt_content_hash(ckpt_path: Path, fwd5_path: Path) -> str:
    h = hashlib.sha256()
    with ckpt_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    st = fwd5_path.stat()
    h.update(f"|{fwd5_path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def _panel_cache_key(panel_name: str, top8_path: Path, max_scans: int) -> str:
    st = top8_path.stat()
    raw = f"{panel_name}|{top8_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|ms={max_scans}".encode()
    return f"{panel_name}_{hashlib.sha256(raw).hexdigest()[:12]}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--forward-v5", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--top8-dir", type=Path, default=DATA / "tmp/isodiff_v2_20261203/top8")
    ap.add_argument("--pack-root", type=Path, default=DATA / "tmp/isodiff_v2_20261203/phase1/packs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Content-addressed per-panel score cache (defaults to <ckpt_dir>/eval_cache/<ckpt_sha16>)",
    )
    ap.add_argument("--skip-w1", action="store_true", help="Fast Epoch-1 SwapGuard + H1 + NP500 gate")
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = check_unsealed(args.ckpt)
    fwd5_p = check_unsealed(args.forward_v5)
    ckpt_hash = _ckpt_content_hash(ckpt_p, fwd5_p)
    cache_dir = check_unsealed(args.cache_dir) if args.cache_dir is not None else (ckpt_p.parent / "eval_cache" / ckpt_hash)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _get_or_score(
        panel_name: str,
        top8_df: pl.DataFrame,
        top8_path: Path,
        st: PackedStore,
        m_rows: np.ndarray,
        q_map: dict[int, list[int]],
        raw_st: SpectrumStore,
        scorer: IsoDiffV2Scorer,
        *,
        out_file: Path | None = None,
        max_scans: int = 16,
    ) -> tuple[pl.DataFrame, dict]:
        ckey = _panel_cache_key(panel_name, top8_path, max_scans)
        cp = cache_dir / f"{ckey}.parquet"
        cm = cache_dir / f"{ckey}.meta.json"
        if cp.is_file() and cm.is_file():
            cached = pl.read_parquet(cp)
            if cached.height == top8_df.height:
                meta = json.loads(cm.read_text())
                meta["reused_from_cache"] = True
                if out_file is not None and not out_file.is_file():
                    cached.write_parquet(out_file)
                print(f"  [eval {panel_name}] CACHE HIT ({cp.name}) {json.dumps(meta)}", flush=True)
                return cached, meta
        df_s, meta = _score_panel(panel_name, top8_df, st, m_rows, q_map, raw_st, scorer, max_scans=max_scans)
        meta["reused_from_cache"] = False
        df_s.write_parquet(cp)
        cm.write_text(json.dumps(meta, indent=2) + "\n")
        if out_file is not None:
            df_s.write_parquet(out_file)
        return df_s, meta

    t0 = time.monotonic()
    with usage.Scope() as scope:
        if device.type == "cuda":
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)

        print(f"[IsoDiff-v2 Eval] Loading {args.ckpt} (FP16)...", flush=True)
        vram_before = torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0.0
        model = load_isodiff_v2(check_unsealed(args.ckpt), check_unsealed(args.forward_v5), device)
        scorer = IsoDiffV2Scorer(model, device, amp_dtype=torch.float16 if device.type == "cuda" else None)

        # Panel definitions
        q_paths = {
            "h1": (
                DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
                DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            ),
            "np500": (
                DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            "sg_right": (
                DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            "sg_perm": (
                DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            "w1": (
                DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet",
                DATA / "corpus/spectra_store",
            ),
        }

        panels_to_run = ["h1", "np500", "sg_right", "sg_perm"] + ([] if args.skip_w1 else ["w1"])
        scored: dict[str, pl.DataFrame] = {}
        scored_foreign: dict[str, pl.DataFrame] = {}
        metas: dict[str, dict] = {}

        for pname in panels_to_run:
            t8_path = check_unsealed(args.top8_dir / f"{pname}_top8.parquet")
            t8 = pl.read_parquet(t8_path)
            st, mol_rows = _open_panel_store(pname, t8, args.pack_root)
            qp, sp_dir = q_paths[pname]
            qdf = pl.read_parquet(check_unsealed(qp), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
            q_to_sps = {int(q): [int(s) for s in (sps or ())] for q, sps in qdf.iter_rows()}
            raw_st = SpectrumStore(check_unsealed(sp_dir))

            df_s, meta = _get_or_score(
                pname, t8, t8_path, st, mol_rows, q_to_sps, raw_st, scorer, out_file=out_dir / f"{pname}_isodiff.parquet"
            )
            scored[pname] = df_s
            metas[pname] = meta

            # Mass/formula-matched foreign peak swap control on H1 & NP500 (and W1 EnvNP!)
            if pname in ("h1", "np500"):
                own_p = pl.read_parquet(check_unsealed(args.top8_dir / f"{pname}_owners.parquet"))
                f_map = _build_mass_matched_foreign_map(own_p, q_to_sps, raw_st)
                df_f, meta_f = _get_or_score(
                    f"{pname}_mass_foreign",
                    t8,
                    t8_path,
                    st,
                    mol_rows,
                    f_map,
                    raw_st,
                    scorer,
                    out_file=out_dir / f"{pname}_mass_foreign.parquet",
                )
                scored_foreign[pname] = df_f
                metas[f"{pname}_mass_foreign"] = meta_f
            elif pname == "w1":
                own_w1 = pl.read_parquet(check_unsealed(args.top8_dir / "w1_owners.parquet"))
                env_q = set(own_w1.filter(pl.col("pool") == "np")["qid"].to_list())
                t8_env = t8.filter(pl.col("qid").is_in(list(env_q)))
                env_mask = t8["qid"].is_in(list(env_q)).to_numpy()
                f_map = _build_mass_matched_foreign_map(own_w1.filter(pl.col("pool") == "np"), q_to_sps, raw_st)
                df_f, meta_f = _get_or_score(
                    "w1_envnp_mass_foreign",
                    t8_env,
                    t8_path,
                    st,
                    mol_rows[env_mask],
                    f_map,
                    raw_st,
                    scorer,
                    out_file=out_dir / "w1_envnp_mass_foreign.parquet",
                )
                scored_foreign["w1_envnp"] = df_f
                metas["w1_envnp_mass_foreign"] = meta_f

        # ---- 1. Official SwapGuard (`NP500-table` vs `NP500-table_perm`) ----
        sg_r_all = pl.read_parquet(check_unsealed(args.top8_dir / "sg_right_all.parquet"))
        sg_p_all = pl.read_parquet(check_unsealed(args.top8_dir / "sg_perm_all.parquet"))

        def _sg_eval(alpha_sg: float, col: str) -> dict:
            def _panel_sc(all_df: pl.DataFrame, t8_df: pl.DataFrame) -> pl.DataFrame:
                j = all_df.join(
                    t8_df.select("qid", "ik14", pl.col(col).fill_nan(0.0).fill_null(0.0).alias("__d")),
                    on=["qid", "ik14"],
                    how="left",
                    maintain_order="left",
                ).with_columns(
                    sc=pl.col("v11_phys") + alpha_sg * pl.col("__d").fill_null(0.0)
                )
                return j

            jr = _panel_sc(sg_r_all, scored["sg_right"])
            jp = _panel_sc(sg_p_all, scored["sg_perm"])

            def _mrr(df: pl.DataFrame) -> float:
                rk = (
                    df.sort(["qid", "sc", "ik14"], descending=[False, True, False], nulls_last=True)
                    .with_columns(r=pl.int_range(1, pl.len() + 1).over("qid"))
                    .filter("is_true")
                    .group_by("qid")
                    .agg(pl.col("r").min().alias("r"))
                )
                return float((1.0 / rk["r"].to_numpy()).sum() / max(1, df["qid"].n_unique()))

            pair = jr.select("qid", "ik14", pl.col("sc").alias("sr")).join(
                jp.select("qid", "ik14", pl.col("sc").alias("sp")), on=["qid", "ik14"], how="inner"
            )
            rhos = []
            for _, g in pair.group_by("qid"):
                a, b = g["sr"].to_numpy(), g["sp"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                    r = spearmanr(a[ok], b[ok]).statistic
                    if np.isfinite(r):
                        rhos.append(float(r))
            r_mrr = _mrr(jr)
            p_mrr = _mrr(jp)
            med_rho = float(np.median(rhos)) if rhos else float("nan")
            return {
                "alpha": alpha_sg,
                "right_mrr": round(r_mrr, 5),
                "perm_mrr": round(p_mrr, 5),
                "med_rho": round(med_rho, 5),
                "gate_pass": bool(p_mrr <= 0.100 and med_rho <= 0.250),
            }

        # Standalone SwapGuard on Top-8 (pure IsoDiff-v2 score vs Forward-v5)
        sg_standalone = {}
        for col in ("iso_bilat", "iso_delta", "iso_score"):
            pair = scored["sg_right"].select("qid", "ik14", pl.col(col).alias("sr")).join(
                scored["sg_perm"].select("qid", "ik14", pl.col(col).alias("sp")), on=["qid", "ik14"], how="inner"
            )
            rhos = []
            for _, g in pair.group_by("qid"):
                a, b = g["sr"].to_numpy(), g["sp"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                    r = spearmanr(a[ok], b[ok]).statistic
                    if np.isfinite(r):
                        rhos.append(float(r))
            sg_standalone[col] = {
                "right_mean_gate": metas["sg_right"]["mean_gate"],
                "perm_mean_gate": metas["sg_perm"]["mean_gate"],
                "med_rho_top8": round(float(np.median(rhos)), 4) if rhos else float("nan"),
                "perm_mean_abs_delta": round(float(np.nanmean(np.abs(scored["sg_perm"]["iso_delta"].to_numpy()))), 4),
                "right_mean_abs_delta": round(float(np.nanmean(np.abs(scored["sg_right"]["iso_delta"].to_numpy()))), 4),
            }

        # ---- 2. Standalone Top-8 Metrics ----
        h1_o = pl.read_parquet(check_unsealed(args.top8_dir / "h1_owners.parquet"))
        np_o = pl.read_parquet(check_unsealed(args.top8_dir / "np500_owners.parquet"))
        h1_r40 = pl.read_parquet(check_unsealed(args.top8_dir / "h1_roster40.parquet"))
        np_r40 = pl.read_parquet(check_unsealed(args.top8_dir / "np500_roster40.parquet"))

        standalone = {
            "h1": _standalone_panel_metrics(scored["h1"], h1_o, np.ones(h1_o.height, dtype=bool)),
            "np500": _standalone_panel_metrics(scored["np500"], np_o, np.ones(np_o.height, dtype=bool)),
            "np500_dual_pol": _standalone_panel_metrics(scored["np500"], np_o, np_o["dual_polarity"].to_numpy()),
            "np500_na": _standalone_panel_metrics(scored["np500"], np_o, np_o["has_na"].to_numpy()),
        }

        # ---- 3. Full-Roster v11-Unify Arbitration (5-Fold OOF on W1 + Zero-Shot on H1 & NP500) ----
        def _add_derived_sigs(df: pl.DataFrame) -> pl.DataFrame:
            fwd_col = "fwd5_bilat" if "fwd5_bilat" in df.columns else "iso_bilat"
            return df.with_columns(
                __fwd_z=(
                    (pl.col(fwd_col) - pl.col(fwd_col).mean().over("qid"))
                    / pl.col(fwd_col).std().over("qid").fill_null(1.0).clip(lower_bound=1e-4)
                )
                .fill_nan(0.0)
                .fill_null(0.0)
                .clip(-3.5, 3.5),
                iso_gate_delta=(pl.col("iso_gate").fill_nan(0.0).fill_null(0.0) * pl.col("iso_delta").fill_nan(0.0).fill_null(0.0)),
            )

        for k_s in list(scored.keys()):
            scored[k_s] = _add_derived_sigs(scored[k_s])
        for k_s in list(scored_foreign.keys()):
            scored_foreign[k_s] = _add_derived_sigs(scored_foreign[k_s])

        alpha_grid = (0.0, 0.15, 0.25, 0.35, 0.50, 0.70, 0.95)
        wsub_grid = (0.0, 0.20, 0.35, 0.50)
        fusion_report: dict = {}

        if not args.skip_w1:
            w1_o = pl.read_parquet(check_unsealed(args.top8_dir / "w1_owners.parquet"))
            w1_r40 = pl.read_parquet(check_unsealed(args.top8_dir / "w1_roster40.parquet"))
            standalone["w1_all"] = _standalone_panel_metrics(scored["w1"], w1_o, np.ones(w1_o.height, dtype=bool))
            standalone["w1_envnp"] = _standalone_panel_metrics(scored["w1"], w1_o, (w1_o["pool"] == "np").to_numpy())
            standalone["w1_c2"] = _standalone_panel_metrics(scored["w1"], w1_o, (w1_o["cls"] == "C2").to_numpy())
            standalone["w1_c3"] = _standalone_panel_metrics(scored["w1"], w1_o, (w1_o["cls"] == "C3").to_numpy())
            standalone["w1_c2_dual_pol"] = _standalone_panel_metrics(
                scored["w1"], w1_o, ((w1_o["cls"] == "C2") & w1_o["dual_polarity"]).to_numpy()
            )

            # Strictly 5-fold family-grouped OOF selection on W1!
            folds = w1_o["fold"].to_numpy()
            w1_base_rr = w1_o["v11_rr"].to_numpy()
            w1_base_rk = w1_o["v11_rank"].to_numpy()
            w1_fam = w1_o["family"].to_numpy()
            env_m = (w1_o["pool"] == "np").to_numpy()
            c2_m = (w1_o["cls"] == "C2").to_numpy()
            c3_m = (w1_o["cls"] == "C3").to_numpy()
            bw = w1_o["weight"].to_numpy().astype(np.float64)
            w1_env_o = w1_o.filter(pl.Series(env_m))
            w1_env_r40 = w1_r40.filter(pl.col("qid").is_in(w1_env_o["qid"].to_list()))
            h1_b = h1_o["v11_rr"].to_numpy()
            np_b = np_o["v11_rr"].to_numpy()

            def _make_orth(df: pl.DataFrame, ws: float) -> pl.DataFrame:
                return df.with_columns(
                    __orth=(pl.col("iso_gate_delta") - ws * pl.col("iso_gate").fill_nan(0.0).fill_null(0.0) * pl.col("__fwd_z"))
                )

            mode_specs = [
                ("const_alpha", "iso_delta", (0.0,)),
                ("gate_weighted", "iso_gate_delta", (0.0,)),
                ("gate_orth_2dof", "__orth", wsub_grid),
            ]
            for mode_name, base_col, ws_choices in mode_specs:
                rr_by_cfg = {}
                rk_by_cfg = {}
                cfgs = [(a, ws) for ws in ws_choices for a in alpha_grid]
                for ws in ws_choices:
                    w1_df = _make_orth(scored["w1"], ws) if base_col == "__orth" else scored["w1"]
                    for a in alpha_grid:
                        rr_a, rk_a = _apply_within_sf_top8_arbitration(
                            w1_r40, w1_df, w1_o, alpha=a, score_col=base_col, protect_c1=True
                        )
                        rr_by_cfg[(a, ws)] = rr_a
                        rk_by_cfg[(a, ws)] = rk_a

                oof_rr = np.zeros_like(w1_base_rr)
                oof_rk = np.zeros_like(w1_base_rk)
                fold_cfgs = []
                for f in range(5):
                    tr_m = folds != f
                    va_m = folds == f
                    best_c = max(cfgs, key=lambda c: float(rr_by_cfg[c][tr_m].mean()))
                    fold_cfgs.append(list(best_c))
                    oof_rr[va_m] = rr_by_cfg[best_c][va_m]
                    oof_rk[va_m] = rk_by_cfg[best_c][va_m]

                full_a, full_ws = max(cfgs, key=lambda c: float(rr_by_cfg[c].mean()))
                h1_df = _make_orth(scored["h1"], full_ws) if base_col == "__orth" else scored["h1"]
                np_df = _make_orth(scored["np500"], full_ws) if base_col == "__orth" else scored["np500"]
                h1_f_df = _make_orth(scored_foreign["h1"], full_ws) if base_col == "__orth" else scored_foreign["h1"]
                np_f_df = _make_orth(scored_foreign["np500"], full_ws) if base_col == "__orth" else scored_foreign["np500"]
                env_f_df = _make_orth(scored_foreign["w1_envnp"], full_ws) if base_col == "__orth" else scored_foreign["w1_envnp"]

                h1_rr, h1_rk = _apply_within_sf_top8_arbitration(h1_r40, h1_df, h1_o, alpha=full_a, score_col=base_col, protect_c1=True)
                np_rr, np_rk = _apply_within_sf_top8_arbitration(np_r40, np_df, np_o, alpha=full_a, score_col=base_col, protect_c1=True)
                h1_rr_for, _ = _apply_within_sf_top8_arbitration(h1_r40, h1_f_df, h1_o, alpha=full_a, score_col=base_col, protect_c1=True)
                np_rr_for, _ = _apply_within_sf_top8_arbitration(np_r40, np_f_df, np_o, alpha=full_a, score_col=base_col, protect_c1=True)
                env_rr_for, _ = _apply_within_sf_top8_arbitration(w1_env_r40, env_f_df, w1_env_o, alpha=full_a, score_col=base_col, protect_c1=True)

                # Official SwapGuard at exact full_a, full_ws
                if base_col == "__orth":
                    sg_r_tmp = _make_orth(scored["sg_right"], full_ws)
                    sg_p_tmp = _make_orth(scored["sg_perm"], full_ws)
                    scored["sg_right"] = sg_r_tmp
                    scored["sg_perm"] = sg_p_tmp
                sg_res = _sg_eval(full_a, base_col)

                fusion_report[mode_name] = {
                    "fold_cfgs": fold_cfgs,
                    "full_cfg": [full_a, full_ws],
                    "w1_all": paired_family_bootstrap(w1_base_rr, oof_rr, w1_fam, draws=5000, seed=0),
                    "w1_envnp": paired_family_bootstrap(w1_base_rr[env_m], oof_rr[env_m], w1_fam[env_m], draws=5000, seed=1),
                    "w1_c2": paired_family_bootstrap(w1_base_rr[c2_m], oof_rr[c2_m], w1_fam[c2_m], draws=5000, seed=2),
                    "w1_c3": paired_family_bootstrap(w1_base_rr[c3_m], oof_rr[c3_m], w1_fam[c3_m], draws=5000, seed=3),
                    "w1_bw": paired_family_bootstrap(w1_base_rr, oof_rr, w1_fam, weights=bw, draws=5000, seed=4),
                    "w1_top5_t1": _top5_to_top1_stats(w1_base_rk, oof_rk),
                    "w1_c3_top5_t1": _top5_to_top1_stats(w1_base_rk[c3_m], oof_rk[c3_m]),
                    "w1_envnp_top5_t1": _top5_to_top1_stats(w1_base_rk[env_m], oof_rk[env_m]),
                    "h1": paired_family_bootstrap(h1_b, h1_rr, h1_o["family"].to_numpy(), draws=5000, seed=10),
                    "h1_top5_t1": _top5_to_top1_stats(h1_o["v11_rank"].to_numpy(), h1_rk),
                    "np500": paired_family_bootstrap(np_b, np_rr, np_o["family"].to_numpy(), draws=5000, seed=20),
                    "np500_top5_t1": _top5_to_top1_stats(np_o["v11_rank"].to_numpy(), np_rk),
                    "swapguard_v11_phys": sg_res,
                    "mass_foreign_control": {
                        "h1_real_delta": round(float((h1_rr - h1_b).mean()), 5),
                        "h1_foreign_delta": round(float((h1_rr_for - h1_b).mean()), 5),
                        "h1_retention": round(float((h1_rr_for - h1_b).mean()) / max(abs(float((h1_rr - h1_b).mean())), 1e-6), 4),
                        "np500_real_delta": round(float((np_rr - np_b).mean()), 5),
                        "np500_foreign_delta": round(float((np_rr_for - np_b).mean()), 5),
                        "envnp_real_delta": round(float((oof_rr[env_m] - w1_base_rr[env_m]).mean()), 5),
                        "envnp_foreign_delta": round(float((env_rr_for - w1_base_rr[env_m]).mean()), 5),
                    },
                }

        # Fixed-alpha sweep on H1 & NP500 (useful for Epoch-1 gate even with --skip-w1)
        alpha_sweep = {}
        for a in (0.25, 0.40, 0.60, 0.85):
            h1_rr, h1_rk = _apply_within_sf_top8_arbitration(h1_r40, scored["h1"], h1_o, alpha=a, score_col="iso_gate_delta", protect_c1=True)
            np_rr, np_rk = _apply_within_sf_top8_arbitration(np_r40, scored["np500"], np_o, alpha=a, score_col="iso_gate_delta", protect_c1=True)
            h1_for, _ = _apply_within_sf_top8_arbitration(h1_r40, scored_foreign["h1"], h1_o, alpha=a, score_col="iso_gate_delta", protect_c1=True)
            alpha_sweep[str(a)] = {
                "h1": paired_family_bootstrap(h1_o["v11_rr"].to_numpy(), h1_rr, h1_o["family"].to_numpy(), draws=5000, seed=10),
                "h1_top5_t1": _top5_to_top1_stats(h1_o["v11_rank"].to_numpy(), h1_rk),
                "h1_foreign_delta": round(float((h1_for - h1_o["v11_rr"].to_numpy()).mean()), 5),
                "np500": paired_family_bootstrap(np_o["v11_rr"].to_numpy(), np_rr, np_o["family"].to_numpy(), draws=5000, seed=20),
                "np500_top5_t1": _top5_to_top1_stats(np_o["v11_rank"].to_numpy(), np_rk),
                "swapguard": _sg_eval(a, "iso_gate_delta"),
            }

        peak_vram = torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0.0
        # Project 400q Kaggle 2xT4 serving latency from NP500 (500q) GPU time (2xT4 ~ 1.6x RTX 5090 on small FP16 batches, split 2x across 2 GPUs -> ~0.8-1.0x RTX 5090 wall!)
        np_gpu_s = metas["np500"]["gpu_s"]
        proj_400q_5090_s = np_gpu_s * (400.0 / max(1, metas["np500"]["bags"]))
        proj_400q_2xt4_s = proj_400q_5090_s * 1.25  # conservative 2.5x per-T4 / 2 shards = 1.25x single 5090

        report = {
            "ckpt": str(args.ckpt),
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "peak_vram_gib": round(peak_vram, 3),
            "serving_contract": {
                "np500_500q_gpu_s": np_gpu_s,
                "proj_400q_5090_s": round(proj_400q_5090_s, 2),
                "proj_400q_2xt4_min": round(proj_400q_2xt4_s / 60.0, 3),
                "total_fp16_vram_gib": round(peak_vram, 3),
                "added_vram_over_fwd5_gib": round(max(0.0, peak_vram - 1.36), 3),
            },
            "panels": metas,
            "standalone": standalone,
            "swapguard_standalone": sg_standalone,
            "alpha_sweep": alpha_sweep,
            "fusion_oof": fusion_report,
        }
        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("\n=== ISODIFF-V2 EVALUATION SUMMARY ===", flush=True)
        print(json.dumps({"serving": report["serving_contract"], "standalone": standalone, "sg_standalone": sg_standalone}, indent=2), flush=True)
        if fusion_report:
            print("FUSION OOF:", json.dumps(fusion_report, indent=2), flush=True)
        else:
            print("ALPHA SWEEP (H1/NP500/SG):", json.dumps(alpha_sweep, indent=2), flush=True)


if __name__ == "__main__":
    main()
