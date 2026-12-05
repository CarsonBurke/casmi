"""Arm A GPU Scorer: C1BagGraphMatcher v4 on `data/corpus` + SwapGuard C1 FP + Live 400q `enveda-np-examples` Proxy-Lib Audit.

Compares `data/corpus` vs `library_open_v2` for `C1BagGraphMatcher v4` (`runs/c1_matcher/bag_graph_v4/best.pt`)
with `c1_gate_exact_eligible=True` under strict V4 zero-exposure and ZERO sealed H2 access.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _REPO_ROOT if (_REPO_ROOT / "data/library_open_v2").exists() else _REPO_ROOT.parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi.isoformer.library_live import live_donors  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import (  # noqa: E402
    _open_mol_store_for_c1,
    build_live_c1_pairs,
    load_c1_matcher_checkpoint,
    score_live_c1_pairs,
)
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402

DATA = _DATA_ROOT / "data"
C1V4_CKPT = _DATA_ROOT / "runs/c1_matcher/bag_graph_v4/best.pt"


def _score_panel_c1(
    *,
    name: str,
    slots: pl.DataFrame,
    qdf: pl.DataFrame,
    qstore: SpectrumStore,
    ref_store: SpectrumStore,
    ref_structs: pl.DataFrame,
    model: torch.nn.Module,
    device: torch.device,
    ms_obj: object | None,
    mc_obj: object | None,
    exclude_keys: set[str] | None,
    allow_cross_polarity: bool = True,
) -> tuple[pl.DataFrame, dict]:
    t0 = time.monotonic()
    cands = (
        slots.filter(pl.col("member") & ~pl.col("written"))
        .select("qid", "ik14")
        .unique(["qid", "ik14"])
        .sort(["qid", "ik14"])
    )
    pairs, pstats = build_live_c1_pairs(
        cands,
        qdf,
        qstore,
        ref_store,
        ref_structs,
        precursor_da=0.02,
        quarantine=True,
        exclude_same_lib=True,
        exclude_keys=exclude_keys,
        allow_cross_polarity=allow_cross_polarity,
        id_col="qid",
    )
    if pairs.is_empty():
        empty = pl.DataFrame(
            schema={
                "bag_id": pl.Int64,
                "row": pl.Int64,
                "key": pl.String,
                "c1_logit": pl.Float64,
                "c1_prob": pl.Float64,
                "c1_max_n_matched": pl.Int32,
            }
        )
        return empty, {"name": name, "wall_s": round(time.monotonic() - t0, 2), **pstats, "n_scored": 0}

    df = score_live_c1_pairs(
        pairs,
        qstore,
        ref_store,
        model,
        device,
        use_fp16=True,
        ref_structures=ref_structs,
        mol_store=ms_obj,
        mol_cache_obj=mc_obj,
    )
    stats = {
        "name": name,
        "wall_s": round(time.monotonic() - t0, 2),
        **pstats,
        "n_scored": int(df.height),
        "q_ge_050": int(df.filter((pl.col("c1_prob") >= 0.50) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique()),
        "q_ge_065": int(df.filter((pl.col("c1_prob") >= 0.65) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique()),
        "q_ge_080": int(df.filter((pl.col("c1_prob") >= 0.80) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique()),
        "q_ge_090": int(df.filter((pl.col("c1_prob") >= 0.90) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique()),
    }
    return df, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_a")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with Scope() as scope:
        v4_blocked = _load_v4_blocked_keys(DATA)
        model, meta = load_c1_matcher_checkpoint(C1V4_CKPT, device)
        ms_obj, mc_obj, _ = _open_mol_store_for_c1(None, None, use_mol_cache_fallback=True)
        print(f"[Arm A GPU] Loaded C1BagGraphMatcher v4: {meta}", flush=True)

        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1 = load_h1_panel(DATA, include_archived_plugins=False)
        np500 = load_np500_panel(DATA, include_archived_plugins=False)

        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))

        w1_qst = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        h1_qst = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        np_qst = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))

        # 1. Score C1v4 against `data/corpus` on W1, H1, NP500
        corp_store = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        corp_structs = pl.read_parquet(check_unsealed(DATA / "corpus/structures.parquet"))
        h1_excl = v4_blocked | set(h1.owners["truth_key"].drop_nulls().to_list())
        np_excl = v4_blocked | set(np500.owners["truth_key"].drop_nulls().to_list())

        report: dict = {"model": meta, "corpus_panels": {}, "swapguard_c1_fp": {}, "proxy400_enveda_audit": {}}

        for pname, sl, qdf, qst, excl in (
            ("w1_corpus_xpol", w1.slots, w1_qdf, w1_qst, None),
            ("h1_corpus", h1.slots, h1_qdf, h1_qst, h1_excl),
            ("np500_corpus", np500.slots, np_qdf, np_qst, np_excl),
        ):
            df_c1, st_c1 = _score_panel_c1(
                name=pname,
                slots=sl,
                qdf=qdf,
                qstore=qst,
                ref_store=corp_store,
                ref_structs=corp_structs,
                model=model,
                device=device,
                ms_obj=ms_obj,
                mc_obj=mc_obj,
                exclude_keys=excl,
                allow_cross_polarity=True,
            )
            df_c1.write_parquet(args.out_dir / f"{pname}_v4_c1_scores.parquet")
            report["corpus_panels"][pname] = st_c1
            print(f"  [{pname}] {st_c1}", flush=True)

        # 2. Hard SwapGuard C1 FP check on permuted NP500-k64 spectra against BOTH `data/corpus` and `library_open_v2`
        open_store = SpectrumStore(check_unsealed(DATA / "library_open_v2/spectra_store"))
        open_structs = pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"))
        rng = np.random.default_rng(20261205)
        np_q_ord = np_qdf.sort("qid")
        perm_idx = rng.permutation(np_q_ord.height)
        for i in range(len(perm_idx)):
            if perm_idx[i] == i:
                j = (i + 1) % len(perm_idx)
                perm_idx[i], perm_idx[j] = perm_idx[j], perm_idx[i]
        np_q_perm = pl.DataFrame(
            {
                "qid": np_q_ord["qid"],
                "spectra": pl.Series([np_q_ord["spectra"][int(k)] for k in perm_idx]),
            }
        )
        for rname, rst, rstr in (("data_corpus", corp_store, corp_structs), ("library_open_v2", open_store, open_structs)):
            df_sg, st_sg = _score_panel_c1(
                name=f"sg_np500_perm_{rname}",
                slots=np500.slots,
                qdf=np_q_perm,
                qstore=np_qst,
                ref_store=rst,
                ref_structs=rstr,
                model=model,
                device=device,
                ms_obj=ms_obj,
                mc_obj=mc_obj,
                exclude_keys=None,
                allow_cross_polarity=True,
            )
            report["swapguard_c1_fp"][rname] = st_sg
            print(f"  [SwapGuard NP500-perm {rname}] {st_sg}", flush=True)

        # 3. Live-Parity 400q `enveda-np-examples` Proxy-Lib False-Decoy Stress Test
        #    Compares `data/corpus` vs `library_open_v2` (incl. 822k enveda-180 scans) with and without `c1_gate_exact_eligible=True`
        #    on 400 held-out W1 C2/C3 queries stamped lib="enveda-np-examples" (exact Kaggle 400q regime!)
        c23_qids = (
            w1.owners.filter(pl.col("cls").is_in(["C2", "C3"]))["qid"].sort().head(400).to_list()
        )
        sub_q = w1_qdf.filter(pl.col("qid").is_in(c23_qids)).sort("qid")
        sub_cands = (
            w1.slots.filter(pl.col("qid").is_in(c23_qids) & pl.col("member") & ~pl.col("written"))
            .select("qid", "ik14")
            .unique(["qid", "ik14"])
        )
        with TemporaryDirectory(prefix="v14-proxy400-", dir=args.out_dir) as tmpd:
            proxy_dir = Path(tmpd) / "proxy_qstore"
            proxy_dir.mkdir(parents=True, exist_ok=True)
            for item in w1_qst.path.iterdir():
                if item.name == "meta.parquet":
                    continue
                (proxy_dir / item.name).symlink_to(item.resolve())
            w1_qst.meta.with_columns(pl.lit("enveda-np-examples").alias("lib")).write_parquet(proxy_dir / "meta.parquet")
            proxy_qst = SpectrumStore(proxy_dir)

            for rname, rst, rstr in (("data_corpus", corp_store, corp_structs), ("library_open_v2", open_store, open_structs)):
                kcol = "key" if "key" in rstr.columns else "metric_key"
                pairs_p, _ = build_live_c1_pairs(
                    sub_cands,
                    sub_q,
                    proxy_qst,
                    rst,
                    rstr,
                    precursor_da=0.02,
                    quarantine=True,
                    exclude_same_lib=True,
                    allow_cross_polarity=False,
                    id_col="qid",
                )
                if pairs_p.is_empty():
                    report["proxy400_enveda_audit"][rname] = {"n_queries": len(c23_qids), "n_pairs": 0}
                    continue
                rm_meta = rst.meta.with_row_index("lib_row").select(
                    pl.col("lib_row").cast(pl.Int64),
                    pl.col("mol_id").cast(pl.Int64),
                    pl.col("lib").cast(pl.String) if "lib" in rst.meta.columns else pl.lit("unknown").alias("lib"),
                )
                hits_df = (
                    pairs_p.select(pl.col("bag_id").alias("qid"), "lib_row")
                    .unique()
                    .join(rm_meta, on="lib_row", how="inner")
                    .with_columns(
                        sim=pl.when(pl.col("lib") == "enveda-180").then(0.85).otherwise(0.75)
                    )
                    .sort(["qid", "sim", "lib_row"], descending=[False, True, False])
                    .unique(["qid", "mol_id"], keep="first", maintain_order=True)
                    .group_by("qid", maintain_order=True)
                    .head(4)
                    .select("qid", "mol_id", "lib_row", "sim")
                )
                owners_live = rstr.select(
                    pl.col("mol_id").cast(pl.Int64),
                    "formula",
                    pl.col(kcol).cast(pl.String).alias("metric_key"),
                )
                _, rep_raw = live_donors(sub_q, sub_q, hits_df, proxy_qst, rst, owners_live, quarantine=False)

                p_v4 = score_live_c1_pairs(
                    pairs_p,
                    proxy_qst,
                    rst,
                    model,
                    device,
                    use_fp16=True,
                    ref_structures=rstr,
                    mol_store=ms_obj,
                    mol_cache_obj=mc_obj,
                )
                res_r: dict = {
                    "n_queries": len(c23_qids),
                    "n_pairs": int(pairs_p.height),
                    "raw_exact_eligible_slots": int(rep_raw["exact_eligible_slots"]),
                }
                for thr in (0.65, 0.70, 0.80, 0.85):
                    conf_k = {
                        (int(q), str(k))
                        for q, k in p_v4.filter(
                            (pl.col("c1_prob") >= thr) & (pl.col("c1_max_n_matched") >= 2)
                        )
                        .select("bag_id", "key")
                        .iter_rows()
                    }
                    _, rep_g = live_donors(
                        sub_q, sub_q, hits_df, proxy_qst, rst, owners_live, quarantine=False, c1_confirmed_keys=conf_k
                    )
                    res_r[f"c1_gated_p{thr:.2f}_exact_eligible_slots"] = int(rep_g["exact_eligible_slots"])
                    res_r[f"c1_gated_p{thr:.2f}_rejected"] = int(rep_g["exact_eligible_rejected_unconfirmed"])
                    res_r[f"c1_gated_p{thr:.2f}_block_pct"] = round(
                        100.0 * rep_g["exact_eligible_rejected_unconfirmed"] / max(1, rep_raw["exact_eligible_slots"]), 2
                    )
                report["proxy400_enveda_audit"][rname] = res_r
                print(f"  [Proxy-400q {rname}] {res_r}", flush=True)

        peak_vram = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        report["peak_vram_gib"] = peak_vram
        report["wall_s"] = round(time.monotonic() - t0, 2)
        report["usage"] = scope.report()
        out_p = args.out_dir / "arm_a_gpu_report.json"
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n[Arm A GPU COMPLETE] saved {out_p} in {report['wall_s']}s (peak_vram={peak_vram} GiB)", flush=True)


if __name__ == "__main__":
    main()
