from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path

import polars as pl

from casmi.pipeline.crossfit.inference import InferenceAssets, predict_dataframe
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig
from casmi.pipeline.crossfit.serve import _atomic_write_text


def serve(
    bundle: Path,
    static_root: Path,
    test_path: Path,
    out_csv: Path,
    report_path: Path,
    *,
    strict: bool = False,
    device_name: str = "auto",
) -> dict:
    t0 = time.monotonic()
    bundle = Path(bundle)
    cfg = PipelineConfig.load(bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    assets = InferenceAssets.load(bundle, Path(static_root), cfg, device_name=device_name, strict=strict)
    load_s = time.monotonic() - t0
    df = pl.read_parquet(test_path)
    t_pred = time.monotonic()
    res = predict_dataframe(df, assets, cfg, mask=None, strict=strict)
    pred_s = time.monotonic() - t_pred
    res.report["load_elapsed_s"] = round(load_s, 3)
    res.report["predict_elapsed_s"] = round(pred_s, 3)
    res.report["elapsed_s"] = round(time.monotonic() - t0, 3)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["molecule_id", "smiles"])
    for mid, smis in res.ranked_smiles.items():
        writer.writerow([mid, ";".join(smis)])
    _atomic_write_text(Path(out_csv), buf.getvalue())
    _atomic_write_text(Path(report_path), json.dumps(res.report, indent=2) + "\n")
    return res.report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--static-root", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    serve(
        a.bundle,
        a.static_root,
        a.test,
        a.out,
        a.report,
        strict=a.strict,
        device_name=a.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
