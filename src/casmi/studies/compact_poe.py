"""Fixed four-column compact arm and matched-ridge controls; launch through mlq.

The historical filename says ortho, but the blend is dependent on two inputs.
This is a compact feature experiment, not an orthogonalization experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.poe import KNOTS, SHORT
from casmi.studies.refactor_eval import BASE, ROOT, ROUTE_DROP, paired, query_table, validate_extra

SOURCE = ROOT / "data/tmp/refactor_20261106"
OUT = ROOT / "data/tmp/refactor_iter2_20261107"
RIDGES = (1e-5, 1e-3, 3e-3)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compact_table(keys: pl.DataFrame, sources: list[pl.DataFrame]) -> pl.DataFrame:
    """Join complete inputs; no label, rank or top-K selection enters the blend."""
    t = keys
    for frame, col in zip(sources, ["gf_ll_80", "v3_ll", "inv_csls_top32_scaled"], strict=True):
        if frame.unique(["qid", "ik14"]).height != frame.height or frame.height != keys.height:
            raise ValueError(f"{col}: incomplete or duplicate keys")
        t = t.join(frame.select("qid", "ik14", col), on=["qid", "ik14"], how="left", validate="1:1")
        if t[col].null_count() or not t[col].is_finite().all():
            raise ValueError(f"{col}: missing or nonfinite values")

    def z(name: str) -> pl.Expr:
        x = pl.col(name)
        value = (x - x.mean().over("qid")) / x.std().over("qid")
        return pl.when(value.is_finite()).then(value).otherwise(0.0)

    return t.with_columns((0.6 * z("gf_ll_80") + 0.4 * z("v3_ll")).alias("fwd_v3_gf80_blend")).select(
        "qid", "ik14", "gf_ll_80", "v3_ll", "fwd_v3_gf80_blend", "inv_csls_top32_scaled")


def tag_for(arm: str, protocol: str, ridge: float) -> str:
    if ridge not in RIDGES or (arm == "baseline" and ridge == RIDGES[0]):
        raise ValueError("default baseline is frozen; supported new fits are six compact and four stronger-ridge controls")
    return f"{arm}_{protocol}_r{ridge:g}"


def fit_command(out: Path, arm: str, protocol: str, ridge: float) -> list[str]:
    command = [sys.executable, "-m", "casmi.studies.poe", "--resume", "--smooth", "0.03", "--ridge", str(ridge),
               "--out", str(out), "--tag", tag_for(arm, protocol, ridge)]
    if arm == "compact":
        command += ["--extra", str(out / "compact_ortho_extra.parquet")]
    if protocol == "route_free":
        command += ["--drop", *ROUTE_DROP]
    return command


def reference(protocol: str) -> Path:
    return BASE / ("poe_v2_oof_0.03.npy" if protocol == "full" else "abl_gen_oof_0.03.npy")


def fold_diagnostics(out: Path, tag: str) -> list[dict]:
    """Report all fold coordinate norms and unregularized training loss from saved coordinates."""
    meta = json.loads((out / f"{tag}.json").read_text())
    count = len(meta["continuous"])
    result = []
    for k in range(5):
        saved = json.loads((out / f"{tag}_resume_f{k}_p0_0.03.json").read_text())
        u = np.asarray(saved["u"], dtype=np.float64)
        continuous = u[:count * (KNOTS - 1)].reshape(count, KNOTS - 1)
        linear, curvature, flags = continuous[:, 0], continuous[:, 1:], u[count * (KNOTS - 1):]
        smooth_penalty = 0.03 * float(np.square(curvature).sum())
        ridge_penalty = meta["ridge"] * float(u @ u)
        result.append({"fold": k, "fit": saved["fit"], "linear_l2": float(np.linalg.norm(linear)),
                       "curvature_l2": float(np.linalg.norm(curvature)), "flag_l2": float(np.linalg.norm(flags)),
                       "smooth_penalty": smooth_penalty, "ridge_penalty": ridge_penalty,
                       "train_nll": saved["fit"]["loss"] - smooth_penalty - ridge_penalty,
                       "features": {name: {"linear": float(linear[j]),
                                           "curvature_l2": float(np.linalg.norm(curvature[j]))}
                                    for j, name in enumerate(meta["continuous"])}})
    return result


def readouts(out: Path, arm: str, protocol: str, ridge: float) -> dict:
    tag = tag_for(arm, protocol, ridge)
    rr = np.load(out / f"{tag}_oof_0.03.npy")
    q = query_table()
    matched = reference(protocol) if ridge == RIDGES[0] else out / f"baseline_{protocol}_r{ridge:g}_oof_0.03.npy"
    result = {"arm": arm, "protocol": protocol, "ridge": ridge, "label": "compact, not orthogonal",
              "mandatory_reference": str(reference(protocol)),
              "vs_mandatory": paired(q, rr, np.load(reference(protocol))), "matched_reference": str(matched),
              "folds": fold_diagnostics(out, tag)}
    if matched.exists():
        result["vs_matched_ridge"] = paired(q, rr, np.load(matched))
    else:
        result["matched_pending"] = True
    (out / f"{tag}_paired.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def correlation_geometry(frame: pl.DataFrame, rows: np.ndarray, clip: bool) -> dict:
    """Full-training-row input correlations; this is not a spline Hessian diagnostic."""
    from casmi.studies.poe_score_replay import train_stats

    names = frame.columns
    stats = train_stats(frame, names, rows)
    train = frame.filter(rows).select([
        ((pl.col(name).cast(pl.Float64).fill_nan(None).fill_null(stats[name][0]) - stats[name][0])
         / stats[name][1]).alias(name) for name in names])
    if clip:
        train = train.with_columns(pl.all().clip(-5, 5))
    correlations = train.select([pl.corr(a, b).alias(f"c{i}_{j}")
                                  for i, a in enumerate(names) for j, b in enumerate(names)]).row(0)
    matrix = np.asarray(correlations, dtype=np.float64).reshape(len(names), len(names))
    # Constants have undefined correlation, not evidence of a correlated direction.
    variable = np.isfinite(np.diag(matrix))
    sub = matrix[np.ix_(variable, variable)]
    if not np.isfinite(sub).all():
        raise ValueError("nonfinite correlation between nonconstant inputs")
    eigenvalues = np.linalg.eigvalsh(sub)
    return {"features": names, "rows": train.height, "clip": clip,
            "correlation": [[float(x) if np.isfinite(x) else None for x in row] for row in matrix],
            "constant_features": [name for name, valid in zip(names, variable, strict=True) if not valid],
            "eigenvalues": eigenvalues.tolist(), "rank_tolerance": 1e-10,
            "rank": int((eigenvalues > 1e-10).sum())}


def geometry(out: Path) -> dict:
    from casmi.studies import poe

    path = out / "compact_ortho_extra.parquet"
    binding = validate_extra(path)
    t = pl.read_parquet(SHORT).sort("qid", "ik14").join(pl.read_parquet(path), on=["qid", "ik14"], how="left", validate="1:1").sort("qid", "ik14")
    names = binding["columns"]
    feats = poe.features(t, names).select([f"{name}.{suffix}" for name in names for suffix in ("z", "fgap", "pct")])
    q = query_table()
    folds = []
    for k in range(5):
        train_q = q.filter((pl.col("fold") != k) & (pl.col("wh") > 0))["qid"].to_numpy()
        rows = np.isin(t["qid"].to_numpy(), train_q)
        folds.append({"fold": k, "raw_compact": correlation_geometry(t.select(names), rows, False),
                      "design_continuous_input": correlation_geometry(feats, rows, True)})
        print(f"collinearity fold {k}", flush=True)
    result = {"label": "compact, not orthogonal", "scope": "all training rows per fold; four raw inputs and twelve imputed, standardized, clipped continuous inputs; not a spline Hessian or causal diagnosis",
              "extra": binding, "shortlist_sha256": digest(SHORT), "folds": folds}
    (out / "compact_geometry.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["produce", "fit", "readout", "geometry"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--arm", choices=["compact", "baseline"], default="compact")
    ap.add_argument("--protocol", choices=["full", "route_free"], default="full")
    ap.add_argument("--ridge", type=float, choices=RIDGES, default=1e-5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "geometry":
        geometry(args.out)
        return
    if args.action == "produce":
        paths = [args.source / name for name in ["fwd_gate_profile.parquet", "v3_set_extra.parquet", "csls_scaled_extra.parquet"]]
        keys = pl.read_parquet(SHORT, columns=["qid", "ik14"])
        cols = ["gf_ll_80", "v3_ll", "inv_csls_top32_scaled"]
        result = compact_table(keys, [pl.read_parquet(path, columns=["qid", "ik14", col])
                                      for path, col in zip(paths, cols, strict=True)])
        path = args.out / "compact_ortho_extra.parquet"
        result.write_parquet(path)
        receipt = validate_extra(path, keys) | {"label": "compact, not orthogonal", "recipe": "0.6 z(gf_ll_80) + 0.4 z(v3_ll); query sample SD; constants zero",
                                               "inputs": {str(p): digest(p) for p in [SHORT, *paths]}}
        path.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
        return
    if args.action == "fit":
        command = fit_command(args.out, args.arm, args.protocol, args.ridge)
        if args.arm == "compact":
            validate_extra(args.out / "compact_ortho_extra.parquet")
        tag = tag_for(args.arm, args.protocol, args.ridge)
        started = time.perf_counter()
        with (args.out / f"{tag}.log").open("a") as log:
            log.write(json.dumps({"command": command, "started_unix": time.time(), "poe_sha256": digest(Path(__file__).with_name("poe.py"))}) + "\n")
            log.flush()
            subprocess.run(command, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        with (args.out / f"{tag}_attempts.jsonl").open("a") as stream:
            stream.write(json.dumps({"command": command, "elapsed_seconds": time.perf_counter() - started}) + "\n")
    result = readouts(args.out, args.arm, args.protocol, args.ridge)
    print(json.dumps({k: result[k] for k in ["arm", "protocol", "ridge", "vs_mandatory"]}))


if __name__ == "__main__":
    main()
