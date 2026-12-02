"""Single-job pipeline for SpecUni-10xData (`v7-arch` + `SpecDenoise ABC` + 235k V4-clean owners).

Runs in ONE combined GPU job (~55 min on 5090):
  1. Stage 2a (`16,000` steps, `B=5, K=24, S=6`, `v7-arch`, `SpecDenoise ABC`,
     `80%` V4ExpandedBagSource [235,183 V4-clean owners, 1.58M scans, 2.98M unblocked rivals] / `20%` S3,
     domain-rebalanced sampling).
  2. Stage 2b (`SpecUni-C1-Unified v3` readout on frozen Stage-2a trunk + `SpecDenoise ABC` parity,
     reusing V4-clean C1 score cache from `data/tmp/specuni_c1_unified_20261201/c1_cache`).
  3. Full 5-Panel Eval (`SwapGuard NP500-k64`, `NP500-k128`, `H1-k128`, `W1 strict`, `W1 disj`,
     `W1 EnvNP`, `SpecUni-TTA`, `v8-unify` export) with automatic `SpecDenoise ABC` parity.
  4. Paired 5,000-draw family-cluster bootstrap vs `v7-arch` (`20k S3` control) & `v7-arch C1-Unified v3`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import polars as pl
import torch

from casmi.specuni.data import ROOT
from casmi.specuni.eval import main as eval_main
from casmi.specuni.eval import mrr25_per_query, paired_family_bootstrap
from casmi.specuni.train import main as train_main

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _paired_vs(
    new_eval: Path,
    base_eval: Path,
    label: str,
) -> dict:
    """5,000-draw paired family-cluster bootstrap on NP500-k128, H1-k128, and W1 strict/disj/EnvNP."""
    out: dict = {"vs": label}
    def _align_mrr(df: pl.DataFrame, ids: list[int], col: str) -> list[float]:
        mp = dict(mrr25_per_query(df, "bag_id", "is_true", col).iter_rows())
        return [float(mp.get(i, 0.0)) for i in ids]

    # 1. NP500-k128
    np_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
    np_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_fams = np_b["truth_key"].to_list() if "truth_key" in np_b.columns else [str(x) for x in np_b["bag_id"].to_list()]
    np_ids = np_b["bag_id"].to_list()
    if (new_eval / "np500_k128.parquet").is_file() and (base_eval / "np500_k128.parquet").is_file():
        df_n = pl.read_parquet(new_eval / "np500_k128.parquet")
        df_b = pl.read_parquet(base_eval / "np500_k128.parquet")
        for col in ("specuni_score", "specuni_rag", "specuni_ll_fwd"):
            if col in df_n.columns and col in df_b.columns:
                mn = _align_mrr(df_n, np_ids, col)
                mb = _align_mrr(df_b, np_ids, col)
                out[f"np500_{col}"] = paired_family_bootstrap(mn, mb, np_fams)

    # 2. H1-k128
    h1_ev = DATA / "tmp/iso_unified_20261124/eval/h1-k128"
    h1_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_fams = h1_b["truth_key"].to_list() if "truth_key" in h1_b.columns else [str(x) for x in h1_b["bag_id"].to_list()]
    h1_ids = h1_b["bag_id"].to_list()
    if (new_eval / "h1_k128.parquet").is_file() and (base_eval / "h1_k128.parquet").is_file():
        df_n = pl.read_parquet(new_eval / "h1_k128.parquet")
        df_b = pl.read_parquet(base_eval / "h1_k128.parquet")
        for col in ("specuni_score", "specuni_rag", "specuni_ll_fwd"):
            if col in df_n.columns and col in df_b.columns:
                mn = _align_mrr(df_n, h1_ids, col)
                mb = _align_mrr(df_b, h1_ids, col)
                out[f"h1_{col}"] = paired_family_bootstrap(mn, mb, h1_fams)

    # 3. W1 strict / disjoint / EnvNP
    if (new_eval / "w1.parquet").is_file() and (base_eval / "w1.parquet").is_file():
        import sys

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.w1_autopsy.inputs import load
        from scripts.w1_autopsy.report import rank

        pack = load(DATA, include_v3=True)
        w1_n = pl.read_parquet(new_eval / "w1.parquet")
        w1_b = pl.read_parquet(base_eval / "w1.parquet")
        for col in ("specuni_score", "specuni_rag", "specuni_ll_fwd"):
            if col not in w1_n.columns or col not in w1_b.columns:
                continue
            an = w1_n.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_n"))
            ab = w1_b.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_b"))
            df = (
                pack.rows.join(an, on=["bag_id", "ik14"], how="left")
                .join(ab, on=["bag_id", "ik14"], how="left")
                .with_columns(pl.col("_n").fill_null(-10.0), pl.col("_b").fill_null(-10.0))
            )
            per = rank(pack.queries, df, ("_n", "_b"))
            strict = per.filter("guarded")
            disj = strict.filter(~pl.col("any_candidate_identity_donor"))
            np_sub = strict.filter(pl.col("pool") == "np")
            for sname, sub in (("strict", strict), ("disj", disj), ("envnp", np_sub)):
                if sub.height == 0:
                    continue
                fams = sub["truth_key"].to_list() if "truth_key" in sub.columns else [str(x) for x in sub["bag_id"].to_list()]
                out[f"w1_{sname}_{col}"] = paired_family_bootstrap(
                    sub["_n"].to_numpy(), sub["_b"].to_numpy(), fams
                )
    return out


def _per_head_breakdown(eval_dir: Path, fname: str = "h1_k128.parquet") -> dict:
    """Compute per-head MRR@25 and std on a panel (ll_fwd, r_cross, s_duel, score, rag)."""
    p = eval_dir / fname
    if not p.is_file():
        return {}
    df = pl.read_parquet(p)
    out: dict = {}
    for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score", "specuni_rag"):
        if col in df.columns:
            mrr = float(mrr25_per_query(df, "bag_id", "is_true", col)["mrr25"].mean())
            std = float(df[col].std() or 0.0)
            out[col] = {"mrr25": round(mrr, 5), "std": round(std, 4)}
    return out


def _ensemble_check(eval_dir: Path, refs: dict[str, Path]) -> dict:
    """Evaluate equal-weight ensembles on H1-k128 and NP500-k128."""
    out: dict = {}

    def _blend_panel(fname: str, dirs: list[Path], col: str = "specuni_rag") -> float | None:
        dfs = []
        for d in dirs:
            fp = d / fname
            if not fp.is_file():
                return None
            df = pl.read_parquet(fp)
            if col not in df.columns:
                return None
            dfs.append(df)
        base = dfs[0].select("bag_id", "row", "is_true", pl.col(col).alias("_s0"))
        for i, df in enumerate(dfs[1:], start=1):
            base = base.join(
                df.select("bag_id", "row", pl.col(col).alias(f"_s{i}")),
                on=["bag_id", "row"],
                how="inner",
            )
        expr = sum(pl.col(f"_s{i}") for i in range(len(dfs))) / float(len(dfs))
        base = base.with_columns(expr.alias("_ens"))
        return round(float(mrr25_per_query(base, "bag_id", "is_true", "_ens")["mrr25"].mean()), 5)

    combos: list[tuple[str, list[Path]]] = [
        ("new+v7_base", [eval_dir, refs["v7_base"]]),
        ("new+v7_c1v3", [eval_dir, refs["v7_c1v3"]]),
        ("new+data10x_v1", [eval_dir, refs["data10x_v1"]]),
        ("new+v7_base+data10x_v1", [eval_dir, refs["v7_base"], refs["data10x_v1"]]),
    ]
    if "data10x_v4" in refs:
        combos.append(("new+data10x_v4", [eval_dir, refs["data10x_v4"]]))
        combos.append(("new+v7_base+data10x_v1+data10x_v4", [eval_dir, refs["v7_base"], refs["data10x_v1"], refs["data10x_v4"]]))
    if "v19" in refs:
        combos.append(("new+v19", [eval_dir, refs["v19"]]))
        combos.append(("new+v7_base+data10x_v1+v19", [eval_dir, refs["v7_base"], refs["data10x_v1"], refs["v19"]]))
    if "data10x_v4" in refs and "v19" in refs:
        combos.append(("new+v7_base+data10x_v4+v19", [eval_dir, refs["v7_base"], refs["data10x_v4"], refs["v19"]]))

    for name, ref_dirs in combos:
        if not all(d.is_dir() for d in ref_dirs):
            continue
        rec: dict = {}
        for pname, fname in (("h1_rag", "h1_k128.parquet"), ("np500_rag", "np500_k128.parquet")):
            v = _blend_panel(fname, ref_dirs, "specuni_rag")
            if v is not None:
                rec[pname] = v
        if rec:
            out[name] = rec
    return out


def _run_zeroce_diagnostic(
    new_ckpt: Path,
    new_eval_dir: Path,
    ref_ckpt: Path,
    ref_eval_dir: Path,
    c1_cache_dir: Path,
    out_dir: Path,
    ref_c1_cache_dir: Path | None = None,
) -> dict:
    """Evaluate H1-ZeroCE and NP500-ZeroCE (query CE masked to NaN) for new + ref models."""
    from casmi.isoformer.c1_sidecar import C1CandidateStore
    from casmi.specuni.config import SpecUniConfig
    from casmi.specuni.eval import mrr25_denom, score_specuni_panel
    from casmi.specuni.model import SpecUni
    from casmi.treecross.rag import LibrarySidecar

    t_z0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flash_root = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars"
    ref_c1_dir = ref_c1_cache_dir if ref_c1_cache_dir is not None else c1_cache_dir

    # Load H1-k128 and NP500-k128 panel metadata once
    panels: dict[str, dict] = {}
    for pname, in_sub, ev_sub, sc_name, c1_name, bq in (
        (
            "h1_zeroce",
            "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input",
            "data/tmp/iso_unified_20261124/eval/h1-k128",
            "h1-k128-r25",
            "h1_c1_scores.parquet",
            1,
        ),
        (
            "np500_zeroce",
            "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input",
            "data/tmp/iso_unified_20261124/eval/np500-k128",
            "np500-k128-r25",
            "np500_c1_scores.parquet",
            2,
        ),
    ):
        p_in = ROOT / in_sub
        p_ev = ROOT / ev_sub
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = (
            pl.read_parquet(p_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        lib = LibrarySidecar.open(
            flash_root / sc_name, p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
            donor_readout=True, flash_analog=True,
        )
        c1_fp = c1_cache_dir / c1_name
        c1_store = C1CandidateStore.load(c1_fp) if c1_fp.is_file() else None
        ref_c1_fp = ref_c1_dir / c1_name
        ref_c1_store = (
            c1_store
            if ref_c1_fp.resolve() == c1_fp.resolve()
            else (C1CandidateStore.load(ref_c1_fp) if ref_c1_fp.is_file() else None)
        )
        fams = lbl_b["truth_key"].to_list() if "truth_key" in lbl_b.columns else [str(x) for x in lbl_b["bag_id"].to_list()]
        panels[pname] = {
            "in_dir": p_in,
            "qdf": qdf,
            "cdf": cdf,
            "lbl_b": lbl_b,
            "ids": lbl_b["bag_id"].to_list(),
            "fams": fams,
            "lib": lib,
            "c1_new": c1_store,
            "c1_ref": ref_c1_store,
            "bq": bq,
            "norm_fname": "h1_k128.parquet" if pname == "h1_zeroce" else "np500_k128.parquet",
        }

    def _load_model(ckpt_path: Path) -> tuple[SpecUni, str]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        m = SpecUni(cfg)
        m.load_state_dict(ck["model"], strict=True)
        m.to(device).eval()
        return m, str(getattr(cfg, "denoise_mode", "raw"))

    def _align_mrr(df: pl.DataFrame, ids: list[int], col: str) -> list[float]:
        mp = dict(mrr25_per_query(df, "bag_id", "is_true", col).iter_rows())
        return [float(mp.get(i, 0.0)) for i in ids]

    scored: dict[str, dict[str, pl.DataFrame]] = {"new": {}, "ref": {}}
    report: dict = {"models": {}}
    for tag, ck_p, norm_dir in (("new", new_ckpt, new_eval_dir), ("ref", ref_ckpt, ref_eval_dir)):
        if not ck_p.is_file():
            continue
        m, dmode = _load_model(ck_p)
        m_rep: dict = {"ckpt": str(ck_p), "denoise_mode": dmode, "use_latent_ce": bool(m.cfg.use_latent_ce)}
        for pname, pinfo in panels.items():
            df_z = score_specuni_panel(
                m,
                pinfo["qdf"],
                pinfo["cdf"],
                pinfo["in_dir"] / "read-table/spectra",
                pinfo["in_dir"] / "read-table/packed",
                device,
                id_col="bag_id",
                batch_queries=pinfo["bq"],
                library_sidecar=pinfo["lib"],
                c1_store=pinfo["c1_new"] if tag == "new" else pinfo["c1_ref"],
                use_tta=False,
                denoise_mode=dmode,
                mask_zero_ce=True,
            )
            df_z.write_parquet(out_dir / f"{tag}_{pname}.parquet")
            scored[tag][pname] = df_z
            n_nan = sum(
                int(df_z[c].is_nan().sum() + df_z[c].is_null().sum())
                for c in ("specuni_score", "specuni_rag", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel")
                if c in df_z.columns
            )
            n_q = pinfo["lbl_b"].height
            p_rep: dict = {"n_nan": n_nan}
            for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                if col in df_z.columns:
                    p_rep[col] = round(mrr25_denom(df_z, "bag_id", "is_true", col, n_q), 5)
            norm_fp = norm_dir / pinfo["norm_fname"]
            if norm_fp.is_file():
                df_norm = pl.read_parquet(norm_fp)
                p_rep["delta_vs_normal_ce"] = {}
                for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd"):
                    if col in df_z.columns and col in df_norm.columns:
                        mz = _align_mrr(df_z, pinfo["ids"], col)
                        mn = _align_mrr(df_norm, pinfo["ids"], col)
                        p_rep["delta_vs_normal_ce"][col] = paired_family_bootstrap(mz, mn, pinfo["fams"])
            m_rep[pname] = p_rep
        report["models"][tag] = m_rep
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "new" in scored and "ref" in scored:
        report["new_vs_ref_zeroce"] = {}
        for pname, pinfo in panels.items():
            if pname in scored["new"] and pname in scored["ref"]:
                dn = scored["new"][pname]
                dr = scored["ref"][pname]
                comp_p: dict = {}
                for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                    if col in dn.columns and col in dr.columns:
                        comp_p[col] = paired_family_bootstrap(
                            _align_mrr(dn, pinfo["ids"], col),
                            _align_mrr(dr, pinfo["ids"], col),
                            pinfo["fams"],
                        )
                report["new_vs_ref_zeroce"][pname] = comp_p

    report["elapsed_s"] = round(time.monotonic() - t_z0, 1)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SpecUni-10xData single-job Stage-2a + Stage-2b + 5-Panel Eval")
    p.add_argument("--out-2a", type=Path, default=RUNS / "specuni/data10x_v1")
    p.add_argument("--out-2b", type=Path, default=RUNS / "specuni/data10x_v1_c1rag")
    p.add_argument("--work-dir", type=Path, default=DATA / "tmp/specuni_data10x_v1_20261201")
    p.add_argument("--c1-cache-dir", type=Path, default=DATA / "tmp/specuni_c1_unified_20261201/c1_cache")
    p.add_argument("--c1-ckpt", type=Path, default=None)
    p.add_argument("--c1-gate-scale", type=float, default=24.0)
    p.add_argument("--c1-lr-scale", type=float, default=3.0)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=16000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=-1.0)
    p.add_argument("--warmup-steps", type=int, default=-1)
    p.add_argument("--perm-ramp-start", type=int, default=400)
    p.add_argument("--perm-ramp-steps", type=int, default=800)
    p.add_argument("--batch-bags", type=int, default=5)
    p.add_argument("--cands", type=int, default=20)
    p.add_argument("--train-s-max", type=int, default=4)
    p.add_argument("--cache-batch-bags", type=int, default=24)
    p.add_argument("--expanded-v4-frac", type=float, default=0.80)
    p.add_argument("--expanded-absent-frac", type=float, default=0.15)
    p.add_argument("--expanded-min-same-formula", type=int, default=0)
    p.add_argument("--expanded-sf-weight-target", type=int, default=0)
    p.add_argument("--expanded-min-mass", type=float, default=0.0)
    p.add_argument("--expanded-cross-formula-prob", type=float, default=0.50)
    p.add_argument("--expanded-tanimoto-hard", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--expanded-tanimoto-hard-frac", type=float, default=0.50)
    p.add_argument("--use-atom-peak", action="store_true")
    p.add_argument("--atom-peak-gate-init", type=float, default=0.0)
    p.add_argument("--use-peak-duel", action="store_true")
    p.add_argument("--use-mass-self-cal", action="store_true")
    p.add_argument("--use-latent-ce", action="store_true")
    p.add_argument("--ce-drop-prob", type=float, default=0.0)
    p.add_argument("--ce-aux-weight", type=float, default=0.0)
    p.add_argument("--zeroce-diag", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--zeroce-ref-ckpt", type=Path, default=RUNS / "specuni/v19_peakduel_s3_c1rag/ema_stage2b.pt")
    p.add_argument("--zeroce-ref-eval", type=Path, default=DATA / "tmp/specuni_v19_peakduel_s3_20261201/eval_full")
    p.add_argument("--zeroce-ref-c1-cache-dir", type=Path, default=None)
    p.add_argument("--head-lr-scale", type=float, default=1.0)
    p.add_argument("--domain-weights", type=str, default=None)
    p.add_argument("--denoise-mode", type=str, default="ABC")
    p.add_argument("--freeze-head1", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--init-head1-only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--init-head1-and-duel", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--l2sp-weight", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    t0 = time.monotonic()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    eval_dir = work / "eval_full"
    export_dir = work / "v8_export"

    # 0. Optional C1PeakFormer cache build/reuse
    if args.c1_ckpt is not None:
        import sys as _sys

        _tree_root = str(Path(__file__).resolve().parents[2])
        if _tree_root not in _sys.path:
            _sys.path.insert(0, _tree_root)
        from scripts.specuni.run_stage2b_pf2 import _build_pf2_c1_caches

        print(f"[data10x] === Step 0: Build/Reuse C1 Cache ({args.c1_ckpt} -> {args.c1_cache_dir}) ===", flush=True)
        _dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        c1_stats = _build_pf2_c1_caches(Path(args.c1_ckpt), Path(args.c1_cache_dir), _dev)
        (work / "c1_cache_stats.json").write_text(json.dumps(c1_stats, indent=2) + "\n")

    # 1. Stage 2a: 16k steps v7-arch + SpecDenoise ABC + 80% V4ExpandedBagSource (235k owners) / 20% S3
    ckpt_2a = Path(args.out_2a) / "ema_stage2a.pt"
    if not ckpt_2a.is_file():
        print(f"[data10x] === Step 1: Stage-2a ({args.total_steps} steps, B={args.batch_bags}, K={args.cands}, S={args.train_s_max}, denoise={args.denoise_mode}) ===", flush=True)
        s2a_argv = [
            "stage2a",
            "--out-dir", str(args.out_2a),
            "--v7-arch",
            "--cross-layers", "4",
            "--duel-axial-layers", "3",
            "--layerscale-init", "0.28",
            "--freeze-bottom-gnn", "0",
            "--bottom-gnn-lr-scale", "0.05",
            "--backbone-lr-scale", "0.10",
            "--bottom-gnn-layers", "3",
            "--domain-rebalance",
            "--expanded-v4-data",
            "--expanded-v4-frac", str(args.expanded_v4_frac),
            "--expanded-absent-frac", str(args.expanded_absent_frac),
            "--expanded-min-same-formula", str(args.expanded_min_same_formula),
            "--expanded-sf-weight-target", str(args.expanded_sf_weight_target),
            "--expanded-min-mass", str(args.expanded_min_mass),
            "--expanded-cross-formula-prob", str(args.expanded_cross_formula_prob),
            "--denoise-mode", str(args.denoise_mode),
            "--batch-bags", str(args.batch_bags),
            "--cands", str(args.cands),
            "--train-s-max", str(args.train_s_max),
            "--total-steps", str(args.total_steps),
            "--wall-budget-s", "0",
            "--lr", str(args.lr),
            "--min-lr", str(args.min_lr),
            "--warmup-steps", str(args.warmup_steps),
            "--s3-perm-weight", "0.25",
            "--perm-ramp-start", str(args.perm_ramp_start),
            "--perm-ramp-steps", str(args.perm_ramp_steps),
            "--l2sp-weight", str(args.l2sp_weight),
            "--seed", str(args.seed),
        ]
        if args.freeze_head1:
            s2a_argv.append("--freeze-head1")
        if args.init_head1_and_duel:
            s2a_argv.append("--init-head1-and-duel")
        elif args.init_head1_only:
            s2a_argv.append("--init-head1-only")
        if args.init_ckpt is not None:
            s2a_argv.extend(["--init-ckpt", str(args.init_ckpt)])
        if args.domain_weights:
            s2a_argv.extend(["--domain-weights", str(args.domain_weights)])
        if args.expanded_tanimoto_hard:
            s2a_argv.extend(["--expanded-tanimoto-hard", "--expanded-tanimoto-hard-frac", str(args.expanded_tanimoto_hard_frac)])
        if args.use_atom_peak:
            s2a_argv.append("--use-atom-peak")
            if args.atom_peak_gate_init != 0.0:
                s2a_argv.extend(["--atom-peak-gate-init", str(args.atom_peak_gate_init)])
        if args.use_peak_duel:
            s2a_argv.append("--use-peak-duel")
        if args.use_mass_self_cal:
            s2a_argv.append("--use-mass-self-cal")
        if args.use_latent_ce:
            s2a_argv.append("--use-latent-ce")
        if args.ce_drop_prob > 0.0:
            s2a_argv.extend(["--ce-drop-prob", str(args.ce_drop_prob)])
        if args.ce_aux_weight > 0.0:
            s2a_argv.extend(["--ce-aux-weight", str(args.ce_aux_weight)])
        if args.head_lr_scale != 1.0:
            s2a_argv.extend(["--head-lr-scale", str(args.head_lr_scale)])
        train_main(s2a_argv)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print(f"[data10x] reusing existing Stage-2a checkpoint: {ckpt_2a}", flush=True)

    # 2. Stage 2b: SpecUni-C1-Unified v3 readout on frozen Stage-2a trunk + SpecDenoise ABC parity
    ckpt_2b = Path(args.out_2b) / "ema_stage2b.pt"
    c1_s3_path = Path(args.c1_cache_dir) / "s3_fit_c1_scores.parquet"
    if not ckpt_2b.is_file():
        print(f"[data10x] === Step 2: Stage-2b SpecUni-C1-Unified v3 (c1_scores={c1_s3_path}) ===", flush=True)
        s2b_argv = [
            "stage2b",
            "--out-dir", str(args.out_2b),
            "--init-ckpt", str(ckpt_2a),
            "--cache-batch-bags", str(args.cache_batch_bags),
            "--rag-batch-bags", "32",
            "--cands", "24",
            "--epochs", "6",
            "--lr", "3e-4",
            "--weight-decay", "0.03",
            "--rag-dropout", "0.35",
            "--use-exact-flash-feat",
            "--use-c1-readout",
            "--c1-dropout", "0.45",
            "--c1-gate-scale", str(args.c1_gate_scale),
            "--c1-lr-scale", str(args.c1_lr_scale),
            "--c1-oos-weight", "1.0",
            "--sg-perm-bags", "0",
            "--sg-perm-weight", "0.0",
            "--seed", str(args.seed),
        ]
        if c1_s3_path.is_file():
            s2b_argv.extend(["--c1-scores-path", str(c1_s3_path)])
        train_main(s2b_argv)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print(f"[data10x] reusing existing Stage-2b checkpoint: {ckpt_2b}", flush=True)

    # 3. Full 5-Panel Eval + TTA + Export (denoise_mode automatically read from ckpt cfg!)
    print(f"[data10x] === Step 3: Full 5-Panel Eval -> {eval_dir} ===", flush=True)
    ev_argv = [
        "--ckpt", str(ckpt_2b),
        "--out-dir", str(eval_dir),
        "--mode", "full",
        "--batch-queries", "2",
        "--rag-eval",
        "--tta",
        "--no-compile",
        "--export-dir", str(export_dir),
    ]
    if Path(args.c1_cache_dir).is_dir():
        ev_argv.extend(["--c1-cache-dir", str(args.c1_cache_dir)])
    eval_main(ev_argv)

    # 4. Paired 5,000-draw family-cluster bootstrap vs v7-arch controls
    print("[data10x] === Step 4: Paired 5,000-Draw Family-Cluster Bootstrap ===", flush=True)
    comp: dict = {"elapsed_total_s": round(time.monotonic() - t0, 1)}
    v7_eval = DATA / "tmp/specuni_v7_arch_20261130/eval_full"
    if v7_eval.is_dir():
        comp["vs_v7_arch_base"] = _paired_vs(eval_dir, v7_eval, "v7_arch_base_20kS3")
    v7_c1_eval = DATA / "tmp/specuni_c1_unified_20261201/eval_full"
    if v7_c1_eval.is_dir():
        comp["vs_v7_arch_c1_v3"] = _paired_vs(eval_dir, v7_c1_eval, "v7_arch_c1_unified_v3")
    d10x_v1_eval = DATA / "tmp/specuni_data10x_v1_20261201/eval_full"
    if d10x_v1_eval.is_dir() and d10x_v1_eval.resolve() != eval_dir.resolve():
        comp["vs_data10x_v1"] = _paired_vs(eval_dir, d10x_v1_eval, "data10x_v1")
    d10x_v4_eval = DATA / "tmp/specuni_data10x_v4_20261201/eval_full"
    if d10x_v4_eval.is_dir() and d10x_v4_eval.resolve() != eval_dir.resolve():
        comp["vs_data10x_v4"] = _paired_vs(eval_dir, d10x_v4_eval, "data10x_v4")
    v19_eval = DATA / "tmp/specuni_v19_peakduel_s3_20261201/eval_full"
    if v19_eval.is_dir() and v19_eval.resolve() != eval_dir.resolve():
        comp["vs_v19_peakduel_s3"] = _paired_vs(eval_dir, v19_eval, "v19_peakduel_s3")
    comp["h1_per_head"] = _per_head_breakdown(eval_dir, "h1_k128.parquet")
    comp["np500_per_head"] = _per_head_breakdown(eval_dir, "np500_k128.parquet")
    comp["ensembles"] = _ensemble_check(
        eval_dir,
        {
            "v7_base": v7_eval,
            "v7_c1v3": v7_c1_eval,
            "data10x_v1": d10x_v1_eval,
            "data10x_v4": d10x_v4_eval,
            "v19": v19_eval,
        },
    )
    if ckpt_2a.is_file():
        ck2a = torch.load(ckpt_2a, map_location="cpu", weights_only=False)
        sd2a = ck2a.get("model", ck2a)
        gates: dict = {}
        for gkey in ("atom_peak.res_gate", "duel_head.peak_duel.res_gate"):
            if gkey in sd2a:
                t = sd2a[gkey].float()
                gates[gkey] = {
                    "norm": round(float(t.norm().item()), 5),
                    "abs_mean": round(float(t.abs().mean().item()), 5),
                    "abs_max": round(float(t.abs().max().item()), 5),
                }
        if gates:
            comp["gate_norms"] = gates
    (work / "bootstrap_comparison.json").write_text(json.dumps(comp, indent=2) + "\n")
    print("BOOTSTRAP COMPARISON:", json.dumps(comp, indent=2), flush=True)

    # 5. Optional Unsealed Zero-CE Diagnostic (H1-ZeroCE + NP500-ZeroCE for new vs ref)
    if args.zeroce_diag:
        print("[data10x] === Step 5: Unsealed Zero-CE Diagnostic (H1-ZeroCE & NP500-ZeroCE) ===", flush=True)
        z_rep = _run_zeroce_diagnostic(
            new_ckpt=ckpt_2b,
            new_eval_dir=eval_dir,
            ref_ckpt=args.zeroce_ref_ckpt,
            ref_eval_dir=args.zeroce_ref_eval,
            c1_cache_dir=Path(args.c1_cache_dir),
            out_dir=work / "zeroce_diag",
            ref_c1_cache_dir=args.zeroce_ref_c1_cache_dir,
        )
        (work / "zeroce_diagnostic.json").write_text(json.dumps(z_rep, indent=2) + "\n")
        print("ZEROCE DIAGNOSTIC:", json.dumps(z_rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
