"""Paired H2H evaluation of `inject_specembed_c1_candidates` with `SpecEmbed-ANN v3` vs `SpecEmbed-ANN v2`.

Evaluates on strictly unsealed panels ONLY:
  1. `W1 C1` (`175q`, exact `W1 K=96` slate, `exclude_same_lib=True`, rescue of missing truths + extra cands/q + V4 exclude zero-leak check).
  2. `H1` (`154q`, zero-C1 `0%-CE` Orbitrap, `exclude_keys = v4_blocked | h1_truth`, FP injection rate + zero-leak check).
  3. `NP500` (`500q`, zero-C1 QTOF, `exclude_keys = v4_blocked | np500_truth`, FP injection rate + zero-leak check).

Pre-encodes query bags ONCE per model (`SEv2`, `SEv3`) via `encode_query_bags_specembed` and sweeps
`min_cos in (0.45, 0.50, 0.55, 0.60, 0.65)` through the exact live `inject_specembed_c1_candidates` path.
ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi.analogs_embed import (  # noqa: E402
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    resolve_metric_keys,
)
from casmi.v8_unify.serve_c1_matcher import inject_specembed_c1_candidates  # noqa: E402
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
DEFAULT_OUT = DATA / "tmp/v13_sev3_fullstack_20261204/sev3_c1_injection_h2h.json"

THRESHOLDS: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60, 0.65)


def _encode_once(
    ckpt: Path,
    idx_dir: Path,
    qdf: pl.DataFrame,
    qstore: SpectrumStore,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    t0 = time.monotonic()
    model, meta = load_specembed_checkpoint(check_unsealed(ckpt), device)
    validate_specembed_index_compatibility(check_unsealed(idx_dir), se_ckpt_path=ckpt, se_model_meta=meta)
    z_t, qids, _ = encode_query_bags_specembed(model, qdf, qstore, device, use_fp16=(device.type == "cuda"))
    z_np = z_t.float().cpu().numpy()
    nan_count = int((~np.isfinite(z_np)).sum())
    if nan_count > 0:
        raise RuntimeError(f"Non-finite query embeddings for {ckpt}: {nan_count}")
    del model, z_t
    return z_np, qids, {"model": meta, "encode_s": round(time.monotonic() - t0, 3), "nan_count": nan_count}


def _eval_zero_c1_panel(
    name: str,
    slate: pl.DataFrame,
    qdf: pl.DataFrame,
    qstore: SpectrumStore,
    lib_structs: pl.DataFrame,
    idx_dir: Path,
    z_q: np.ndarray,
    qids: np.ndarray,
    exclude_keys: set[str],
    thresholds: tuple[float, ...],
) -> dict[str, object]:
    n_q = int(slate["qid"].n_unique())
    per_t: dict[str, dict[str, object]] = {}
    for thr in thresholds:
        aug, tel = inject_specembed_c1_candidates(
            slate,
            qdf,
            qstore,
            lib_structs,
            idx_dir,
            query_embeddings=z_q,
            query_qids=qids,
            max_inject=5,
            min_cos=float(thr),
            mass_ppm=20.0,
            mass_min_da=0.01,
            exclude_keys=exclude_keys,
            exclude_same_lib=False,
            use_fp16=False,
        )
        n_inj = int(tel["n_injected_rows"])
        n_inj_q = int(tel["n_injected_qids"])
        if int(tel["v4_leak_check"]) != 0:
            raise RuntimeError(f"V4 leak on {name} @ {thr}: {tel}")
        inj_cos = (
            aug.filter(pl.col("c1_se_cos").is_finite() & (pl.col("c1_se_cos") >= float(thr)))
            .group_by("qid")
            .agg(pl.col("c1_se_cos").max().alias("m"))["m"]
            .to_numpy()
        )
        per_t[f"{thr:.2f}"] = {
            "n_queries": n_q,
            "n_injected_rows": n_inj,
            "n_injected_qids": n_inj_q,
            "fp_query_rate": round(n_inj_q / max(1, n_q), 5),
            "mean_inj_per_q": round(n_inj / max(1, n_q), 4),
            "max_cos_p50": round(float(np.median(inj_cos)), 4) if len(inj_cos) else 0.0,
            "v4_leak_check": int(tel["v4_leak_check"]),
            "wall_s": tel["wall_s"],
        }
    return per_t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with Scope() as scope:
        v4_blocked = _load_v4_blocked_keys(DATA)
        lib_structs = pl.read_parquet(
            check_unsealed(DATA / "library_open_v2/structures.parquet"),
            columns=["mol_id", "key", "smiles", "formula", "mass", "libs"],
        )
        lib_key_set = set(lib_structs["key"].drop_nulls().to_list())

        # 1. W1 C1 (175q, exact W1 K=96 slate)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        c1_ow = w1.owners.filter(pl.col("cls") == "C1").select(
            pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String)
        )
        c1_qids = sorted(c1_ow["qid"].to_list())
        truth_by_q = {int(q): str(k) for q, k in c1_ow.iter_rows()}

        # Exact K=96 rows from V11_CACHE/tcv3_w1_k96.parquet joined with w1.slots
        k96_pairs = (
            pl.read_parquet(check_unsealed(V11_CACHE / "su7m_w1_k96/cands_keys.parquet"))
            .filter(pl.col("qid").cast(pl.Int64).is_in(c1_qids))
            .select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .unique()
        )
        w1_c1_slate = (
            w1.slots.filter(pl.col("qid").cast(pl.Int64).is_in(c1_qids))
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .join(k96_pairs, on=["qid", "ik14"], how="inner")
        )
        km = resolve_metric_keys(w1_c1_slate["smiles"].drop_nulls().unique().to_list(), workers=args.workers)
        w1_c1_slate = w1_c1_slate.with_columns(
            pl.col("smiles").replace_strict(km, default=None).fill_null(pl.col("ik14")).alias("metric_key"),
            pl.lit(False).alias("hyp"),
        ).select("qid", "smiles", "ik14", "metric_key", "formula", "member", "written", "generated", "hyp")

        k96_keys_by_q: dict[int, set[str]] = {}
        for q_v, mk_v, ik_v in w1_c1_slate.select("qid", "metric_key", "ik14").iter_rows():
            s = k96_keys_by_q.setdefault(int(q_v), set())
            if mk_v:
                s.add(str(mk_v))
            if ik_v:
                s.add(str(ik_v))
        missing_c1 = [q for q in c1_qids if truth_by_q[q] not in k96_keys_by_q.get(q, set())]
        # Blind truth-masked W1 C1 slate (remove truth row from all 175 C1 slates to measure true cross-lib rescue recall!)
        truth_df = pl.DataFrame(
            {"qid": list(truth_by_q.keys()), "__tk": list(truth_by_q.values())},
            schema={"qid": pl.Int64, "__tk": pl.String},
        )
        w1_c1_masked_slate = (
            w1_c1_slate.join(truth_df, on="qid", how="left")
            .filter((pl.col("metric_key") != pl.col("__tk")) & (pl.col("ik14") != pl.col("__tk")))
            .drop("__tk")
        )
        # Also track the 13 tautomer-ik14-missing queries (where truth_key != any raw ik14 in K=96)
        k96_ik14_by_q: dict[int, set[str]] = {}
        for q_v, ik_v in w1_c1_slate.select("qid", "ik14").iter_rows():
            if ik_v:
                k96_ik14_by_q.setdefault(int(q_v), set()).add(str(ik_v))
        taut_missing_qids = [q for q in c1_qids if truth_by_q[q] not in k96_ik14_by_q.get(q, set())]
        print(
            f"[W1 C1] total={len(c1_qids)} missing_mk={len(missing_c1)} taut_missing_ik14={len(taut_missing_qids)} "
            f"truth_in_lib={sum(truth_by_q[q] in lib_key_set for q in c1_qids)}",
            flush=True,
        )

        w1_qdf = (
            pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(c1_qids))
            .sort("qid")
        )
        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))

        # 2. H1 (154q, zero-C1 0%-CE Orbitrap)
        h1_own = load_h1_panel(DATA, include_archived_plugins=False).owners
        h1_excl = v4_blocked | set(h1_own["truth_key"].drop_nulls().to_list())
        h1_slate_raw = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_h1/h1/scored_slate.parquet"))
        h1_km = resolve_metric_keys(h1_slate_raw["smiles"].drop_nulls().unique().to_list(), workers=args.workers)
        h1_slate = h1_slate_raw.with_columns(
            pl.col("qid").cast(pl.Int64),
            pl.col("smiles").replace_strict(h1_km, default=None).fill_null(pl.col("ik14")).alias("metric_key"),
            (~pl.col("member").fill_null(False)).alias("hyp"),
        ).select("qid", "smiles", "ik14", "metric_key", "formula", "member", "written", "generated", "hyp")
        h1_qdf = (
            pl.read_parquet(
                check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
                columns=["qid", "spectra"],
            )
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(h1_slate["qid"].unique().implode()))
            .sort("qid")
        )
        h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))

        # 3. NP500 (500q, zero-C1 QTOF)
        np_own = load_np500_panel(DATA, include_archived_plugins=False).owners
        np_excl = v4_blocked | set(np_own["truth_key"].drop_nulls().to_list())
        np_slate_raw = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_np500/np500/scored_slate.parquet"))
        np_km = resolve_metric_keys(np_slate_raw["smiles"].drop_nulls().unique().to_list(), workers=args.workers)
        np_slate = np_slate_raw.with_columns(
            pl.col("qid").cast(pl.Int64),
            pl.col("smiles").replace_strict(np_km, default=None).fill_null(pl.col("ik14")).alias("metric_key"),
            (~pl.col("member").fill_null(False)).alias("hyp"),
        ).select("qid", "smiles", "ik14", "metric_key", "formula", "member", "written", "generated", "hyp")
        np_qdf = (
            pl.read_parquet(
                check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"),
                columns=["qid", "spectra"],
            )
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(np_slate["qid"].unique().implode()))
            .sort("qid")
        )
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))

        models = {
            "sev2": (
                MAIN_ROOT / "runs/analogs/specembed_ann_v2/best.pt",
                DATA / "cache/specembed_ann_v2_library_open_v2",
            ),
            "sev3": (
                MAIN_ROOT / "runs/analogs/specembed_ann_v3/best.pt",
                DATA / "cache/specembed_ann_v3_library_open_v2",
            ),
        }

        out_arms: dict[str, dict[str, object]] = {}
        for tag, (ckpt, idx_dir) in models.items():
            z_w1, q_w1, m_w1 = _encode_once(ckpt, idx_dir, w1_qdf, w1_st, device)
            z_h1, q_h1, m_h1 = _encode_once(ckpt, idx_dir, h1_qdf, h1_st, device)
            z_np, q_np, m_np = _encode_once(ckpt, idx_dir, np_qdf, np_st, device)

            # W1 C1 sweep (both unmasked extra-inj overhead AND blind truth-masked cross-lib rescue across all 175 C1 queries)
            w1_sweep: dict[str, dict[str, object]] = {}
            for thr in THRESHOLDS:
                aug, tel = inject_specembed_c1_candidates(
                    w1_c1_slate,
                    w1_qdf,
                    w1_st,
                    lib_structs,
                    idx_dir,
                    query_embeddings=z_w1,
                    query_qids=q_w1,
                    max_inject=5,
                    min_cos=float(thr),
                    mass_ppm=20.0,
                    mass_min_da=0.01,
                    exclude_keys=None,
                    exclude_same_lib=True,
                    use_fp16=False,
                )
                aug_m, tel_m = inject_specembed_c1_candidates(
                    w1_c1_masked_slate,
                    w1_qdf,
                    w1_st,
                    lib_structs,
                    idx_dir,
                    query_embeddings=z_w1,
                    query_qids=q_w1,
                    max_inject=5,
                    min_cos=float(thr),
                    mass_ppm=20.0,
                    mass_min_da=0.01,
                    exclude_keys=None,
                    exclude_same_lib=True,
                    use_fp16=False,
                )
                aug_m_keys: dict[int, set[str]] = {}
                for q_v, mk_v, ik_v in aug_m.select("qid", "metric_key", "ik14").iter_rows():
                    s = aug_m_keys.setdefault(int(q_v), set())
                    if mk_v:
                        s.add(str(mk_v))
                    if ik_v:
                        s.add(str(ik_v))
                res_blind_all = [q for q in c1_qids if truth_by_q[q] in aug_m_keys.get(q, set())]
                res_taut = [q for q in taut_missing_qids if truth_by_q[q] in aug_m_keys.get(q, set())]
                w1_sweep[f"{thr:.2f}"] = {
                    "n_c1_total": len(c1_qids),
                    "n_taut_missing_ik14": len(taut_missing_qids),
                    "n_rescued_blind_all": len(res_blind_all),
                    "blind_rescue_rate_all": round(len(res_blind_all) / max(1, len(c1_qids)), 4),
                    "n_rescued_taut13": len(res_taut),
                    "taut13_rescue_rate": round(len(res_taut) / max(1, len(taut_missing_qids)), 4),
                    "n_injected_rows_unmasked": int(tel["n_injected_rows"]),
                    "mean_inj_per_q_unmasked": round(int(tel["n_injected_rows"]) / max(1, len(c1_qids)), 4),
                    "n_injected_rows_masked": int(tel_m["n_injected_rows"]),
                    "mean_inj_per_q_masked": round(int(tel_m["n_injected_rows"]) / max(1, len(c1_qids)), 4),
                    "wall_s": tel_m["wall_s"],
                }

            # V4 exclude_keys hard leak test on all 175 W1 C1 truth keys
            excl_test = set(truth_by_q.values())
            aug_excl, tel_excl = inject_specembed_c1_candidates(
                w1_c1_masked_slate,
                w1_qdf,
                w1_st,
                lib_structs,
                idx_dir,
                query_embeddings=z_w1,
                query_qids=q_w1,
                max_inject=5,
                min_cos=0.45,
                mass_ppm=20.0,
                mass_min_da=0.01,
                exclude_keys=excl_test,
                exclude_same_lib=True,
                use_fp16=False,
            )
            inj_only = aug_excl.slice(w1_c1_masked_slate.height)
            leaked_excl = int(inj_only.filter(pl.col("metric_key").is_in(sorted(excl_test))).height) if excl_test else 0
            if leaked_excl != 0 or int(tel_excl["v4_leak_check"]) != 0:
                raise RuntimeError(f"V4 exclude_keys leak on {tag}: leaked={leaked_excl}, tel={tel_excl}")

            h1_sweep = _eval_zero_c1_panel("h1", h1_slate, h1_qdf, h1_st, lib_structs, idx_dir, z_h1, q_h1, h1_excl, THRESHOLDS)
            np_sweep = _eval_zero_c1_panel("np500", np_slate, np_qdf, np_st, lib_structs, idx_dir, z_np, q_np, np_excl, THRESHOLDS)

            out_arms[tag] = {
                "encode": {"w1_c1": m_w1, "h1": m_h1, "np500": m_np},
                "w1_c1": w1_sweep,
                "w1_c1_v4_exclude_leaks": leaked_excl,
                "h1_zero_c1_fp": h1_sweep,
                "np500_zero_c1_fp": np_sweep,
            }
            for thr_k in (f"{t:.2f}" for t in THRESHOLDS):
                w = w1_sweep[thr_k]
                h = h1_sweep[thr_k]
                n = np_sweep[thr_k]
                print(
                    f"[{tag} cos>={thr_k}] W1_C1 blind_rescue={w['n_rescued_blind_all']}/{w['n_c1_total']} "
                    f"({100*w['blind_rescue_rate_all']:.1f}%, taut13={w['n_rescued_taut13']}/{w['n_taut_missing_ik14']}, "
                    f"inj/q={w['mean_inj_per_q_unmasked']:.2f}) | "
                    f"H1 FP_q={h['n_injected_qids']}/{h['n_queries']} ({100*h['fp_query_rate']:.1f}%, inj/q={h['mean_inj_per_q']:.2f}) | "
                    f"NP500 FP_q={n['n_injected_qids']}/{n['n_queries']} ({100*n['fp_query_rate']:.1f}%, inj/q={n['mean_inj_per_q']:.2f})",
                    flush=True,
                )

        res = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "thresholds": list(THRESHOLDS),
            "arms": out_arms,
        }
        args.out.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Wrote {args.out} in {res['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
