"""Score TreeCross-v4.2c on exact W1 K=96 and SwapGuard (sg_right, sg_perm) using exact live protocol.

Uses the exact same live RAG + NoRAG protocol as `tcv3_{w1_k96,sg_right,sg_perm}.parquet`:
- V4-clean `quarantine=True`, `exclude_keys = v4_blocked | w1_truth` (via `w1_k96_pack`),
- `c1_min_prob=0.80` (`C1CandidateStore`),
- `score_treecross_tta_live(..., tta_enabled=False)`.

ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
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

from casmi.isoformer.c1_sidecar import C1CandidateStore  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.serve_engines import score_treecross_tta_live  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
DEFAULT_TC42_CKPT = MAIN_ROOT / "runs/treecross/v4p2_zerobias_rag/ema_best.pt"
DEFAULT_OUT_DIR = DATA / "tmp/v13_tc42_isorefine_20261204"


def _open_w1_lib(pack_dir: Path) -> LibrarySidecar:
    meta = json.loads((pack_dir / "pack_lib_meta.json").read_text())
    return LibrarySidecar.open(
        Path(meta["library_sidecar"]),
        Path(meta["library_inputs"]),
        pack_dir / "spectra",
        pack_dir / "packed",
        donor_readout=True,
        flash_analog=True,
        topology=False,
    )


def _open_w1_c1_store(pack_dir: Path, min_prob: float = 0.80) -> C1CandidateStore | None:
    p = pack_dir / "w1_c1_mapped.parquet"
    if not p.is_file():
        return None
    df = pl.read_parquet(p)
    if df.is_empty():
        return None
    return C1CandidateStore.from_dataframe(df, id_col="qid", min_prob=min_prob)


def _score_w1_k96(
    ckpt: Path,
    pack_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    c1_min_prob: float = 0.80,
) -> dict:
    out_p = out_dir / "tcv42c_w1_k96.parquet"
    if out_p.is_file():
        df = pl.read_parquet(out_p)
        return {"skipped": True, "rows": int(df.height), "path": str(out_p)}

    t0 = time.monotonic()
    mat_slate = pl.read_parquet(pack_dir / "mat_slate.parquet")
    q_sub = pl.read_parquet(pack_dir / "queries.parquet")
    lib_sc = _open_w1_lib(pack_dir)
    c1_store = _open_w1_c1_store(pack_dir, min_prob=c1_min_prob)

    c1_df = pl.read_parquet(pack_dir / "w1_c1_mapped.parquet")
    if not c1_df.is_empty() and "c1_prob" in c1_df.columns:
        c1_j = c1_df.group_by(["qid", "row"]).agg(pl.col("c1_prob").cast(pl.Float64).max())
        c1_prob_row = (
            mat_slate.select("qid", "row")
            .join(c1_j, on=["qid", "row"], how="left", maintain_order="left")["c1_prob"]
            .fill_null(0.0)
            .fill_nan(0.0)
            .to_numpy()
        )
    else:
        c1_prob_row = np.zeros(mat_slate.height, dtype=np.float64)

    adducts_p = check_unsealed(DATA / "corpus/spectra_store/adducts.txt")
    tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
        check_unsealed(ckpt),
        pack_dir / "packed",
        pack_dir / "spectra",
        pack_dir / "fp_sidecar",
        adducts_p,
        mat_slate.select("qid", "row", "formula"),
        q_sub.select("qid", "spectra"),
        lib_sc,
        device,
        tta_enabled=False,
        c1_store=c1_store,
    )
    nan_nr = int((~np.isfinite(tc_nr)).sum())
    nan_rg = int((~np.isfinite(tc_rg)).sum())
    if nan_nr or nan_rg:
        raise RuntimeError(f"Non-finite TreeCross-v4.2c W1 K=96 scores: norag={nan_nr} rag={nan_rg}")

    mat_slate.select("qid", "ik14").with_columns(
        pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
        pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
        pl.Series("tc_v3_bi", np.asarray(tc_bi, dtype=np.float64)),
        pl.Series("c1_prob", c1_prob_row),
    ).write_parquet(out_p)
    del lib_sc, c1_store
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "wall_s": round(time.monotonic() - t0, 2),
        "rows": int(mat_slate.height),
        "nan_norag": nan_nr,
        "nan_rag": nan_rg,
        "rep": rep,
        "path": str(out_p),
    }
    print(f"[tc42c w1_k96] {json.dumps(res)}", flush=True)
    return res


def _score_swapguard(ckpt: Path, out_dir: Path, device: torch.device) -> dict:
    arch = check_unsealed(DATA / "tmp/verifier_20261122/np500")
    fp_dir = check_unsealed(DATA / "tmp/gemini_20261125/fp_sidecars/np500")
    adducts_p = check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt")
    out_tel: dict = {}

    for split, out_name in (("table", "tcv42c_sg_right.parquet"), ("table_perm", "tcv42c_sg_perm.parquet")):
        out_p = out_dir / out_name
        if out_p.is_file():
            df = pl.read_parquet(out_p)
            out_tel[split] = {"skipped": True, "rows": int(df.height), "path": str(out_p)}
            continue

        t0 = time.monotonic()
        tdir = arch / split
        qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db").with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        prop = pl.read_parquet(tdir / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        sc_col = (
            "score"
            if "score" in prop.columns
            else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        )
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
        sub = (
            tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
            .filter(pl.col("_prk") <= 64)
        )
        tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
            check_unsealed(ckpt),
            tdir / "packed",
            tdir / "spectra",
            fp_dir,
            adducts_p,
            sub.select("qid", "row", "formula"),
            qdf.select("qid", "spectra"),
            None,
            device,
            tta_enabled=False,
            c1_store=None,
        )
        nan_nr = int((~np.isfinite(tc_nr)).sum())
        nan_rg = int((~np.isfinite(tc_rg)).sum())
        if nan_nr or nan_rg:
            raise RuntimeError(f"Non-finite TreeCross-v4.2c SG {split}: norag={nan_nr} rag={nan_rg}")

        sub.select("qid", "ik14").with_columns(
            pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
            pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
            pl.Series("tc_v3_bi", np.asarray(tc_bi, dtype=np.float64)),
        ).write_parquet(out_p)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        out_tel[split] = {
            "wall_s": round(time.monotonic() - t0, 2),
            "rows": int(sub.height),
            "nan_norag": nan_nr,
            "nan_rag": nan_rg,
            "rep": rep,
            "path": str(out_p),
        }
        print(f"[tc42c sg_{split}] {json.dumps(out_tel[split])}", flush=True)

    return out_tel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_TC42_CKPT)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_OUT_DIR / "w1_k96_pack")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--c1-min-prob", type=float, default=0.80)
    ap.add_argument("--only-sg", action="store_true")
    ap.add_argument("--only-w1", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    with Scope() as scope:
        stats: dict[str, object] = {"ckpt": str(args.ckpt), "device": str(device)}
        if not args.only_sg:
            stats["w1_k96"] = _score_w1_k96(
                args.ckpt, args.pack_dir, args.out_dir, device, c1_min_prob=args.c1_min_prob
            )
        if not args.only_w1:
            stats["swapguard"] = _score_swapguard(args.ckpt, args.out_dir, device)
        stats["total_wall_s"] = round(time.monotonic() - t0, 2)
        stats["usage"] = scope.report()
        tel_p = args.out_dir / "tcv42c_w1_sg_telemetry.json"
        tel_p.write_text(json.dumps(stats, indent=2) + "\n")
        print(f"[tc42c] ALL DONE in {stats['total_wall_s']}s -> {tel_p}", flush=True)


if __name__ == "__main__":
    main()
