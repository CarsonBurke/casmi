"""Modular unified 4-engine frontier evaluator (`E2E` + `TreeCross` + `Forward` + `Writer`).

Reuses `scripts.four_engine_regime.{inputs,fusion,read}` (exact family-held 5-fold CV, shared `spread_floor` on
`NP500` `table`/`table_perm`, `SwapGuard`, `W1 disjoint_1713` `full`/`full_2q`/`noprov`, and `H1-154` `stage2_score`)
so any new engine release (`TreeCross-v6b`, `Forward-v4-cascade`, `Forward-v4.2-physics`, `Omni-v5-Cascade`,
`analog_v5_24k`) can be substituted via CLI flags with zero duplicate ranking code.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.four_engine_regime import inputs, read
from scripts.frontier_autopsy.ranking import ENGINES, Layout, values
from scripts.subspec.panels import DRAW, MODEL_ROW, _require_same

TC_LANE_FILES = {
    "np500-table": "gate/np500_table_k64.parquet",
    "np500-table_perm": "gate/np500_table_perm_k64.parquet",
    "h1-k128": "gate/h1_k128.parquet",
    "w1-disjoint": "gate_w1/w1.parquet",
}
FWD_LANE_FILES = {
    "np500-table": "np500-table.parquet",
    "np500-table_perm": "np500-table_perm.parquet",
    "h1-k128": "h1-k128.parquet",
    "w1-disjoint": "w1.parquet",
}


def _sub_forward(panel, fwd_dir: Path, col: str = "forward_v3_ll"):
    path = fwd_dir / FWD_LANE_FILES[panel.name]
    src = pl.read_parquet(path)
    keys = DRAW if panel.name.startswith("np500-") else MODEL_ROW
    cols = [pl.col(col).alias("forward")]
    if "mean_explained" in src.columns:
        cols.append(pl.col("mean_explained").alias("forward_explained"))
    keep = panel.rows.select(*keys)
    upd = src.select(*keys, *cols).join(keep, on=keys, how="semi")
    _require_same(keep, upd, keys, f"{panel.name} forward substitution ({path})")
    drop_c = [c for c in ("forward", "forward_explained") if c in panel.rows.columns and c in upd.columns]
    rows = panel.rows.drop(drop_c).join(upd, on=keys, validate="1:1")
    return replace(
        panel,
        rows=rows,
        inputs=[*panel.inputs, path],
        provenance=panel.provenance | {"forward_override": f"{path} ({col})"},
    )


def _sub_treecross(panel, tc_dir: Path, col: str = "tc_rag_score"):
    path = tc_dir / TC_LANE_FILES[panel.name]
    src = pl.read_parquet(path)
    is_np = panel.name.startswith("np500-")
    keys = DRAW if is_np else MODEL_ROW
    use_col = "tc_score" if (is_np or col not in src.columns) else col
    if not is_np:
        src = src.join(panel.queries.select("bag_id"), on="bag_id", how="semi")
    keep = panel.rows.select(*keys)
    upd = src.select(*keys, pl.col(use_col).alias("treecross"), pl.col("tc_bi").alias("treecross_bi")).join(
        keep, on=keys, how="semi"
    )
    _require_same(keep, upd, keys, f"{panel.name} TreeCross substitution ({path}, col={use_col})")
    rows = panel.rows.drop("treecross", "treecross_bi").join(upd, on=keys, validate="1:1")
    return replace(
        panel,
        rows=rows,
        inputs=[*panel.inputs, path],
        provenance=panel.provenance | {"treecross_override": f"{path} ({use_col})"},
    )


def _sub_generic(panel, score_dir: Path, engine_name: str, col: str = "score"):
    """Drop-in substitution for future `e2e` (`Omni-v5`) or `writer` (`analog_v5_24k`) score parquets."""
    lane_map = {
        "np500-table": ("np500-table-k64.parquet", "np500-table.parquet"),
        "np500-table_perm": ("np500-table_perm-k64.parquet", "np500-table_perm.parquet"),
        "h1-k128": ("h1-k128.parquet", "h1_k128.parquet"),
        "w1-disjoint": ("w1.parquet", "w1-disjoint.parquet"),
    }
    path = next((score_dir / fn for fn in lane_map[panel.name] if (score_dir / fn).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"No {engine_name} parquet found in {score_dir} for {panel.name}")
    src = pl.read_parquet(path)
    is_np = panel.name.startswith("np500-")
    keys = DRAW if is_np else MODEL_ROW
    keep = panel.rows.select(*keys)
    upd = src.select(*keys, pl.col(col).alias(engine_name)).unique(subset=keys).join(keep, on=keys, how="semi")
    _require_same(keep, upd, keys, f"{panel.name} {engine_name} substitution ({path})")
    rows = panel.rows.drop(engine_name).join(upd, on=keys, validate="1:1")
    return replace(
        panel,
        rows=rows,
        inputs=[*panel.inputs, path],
        provenance=panel.provenance | {f"{engine_name}_override": f"{path} ({col})"},
    )


def _standalone_summary(panel) -> dict[str, float]:
    rows = panel.rows.sort("qid", "ik14")
    queries = panel.queries.sort("qid")
    layout = Layout.from_rows(rows, queries)
    out = {e: round(float(layout.rr(values(rows, e)).mean()), 5) for e in ENGINES}
    if "physical_neutral_mass" in queries.columns:
        heavy = (queries["physical_neutral_mass"].fill_null(0.0).to_numpy() >= 550.0)
        if heavy.any():
            for e in ENGINES:
                out[f"{e}_heavy550"] = round(float(layout.rr(values(rows, e))[heavy].mean()), 5)
    return out


def run_eval(
    data: Path,
    out: Path,
    *,
    forward_dir: Path | None = None,
    forward_col: str = "forward_v3_ll",
    treecross_dir: Path | None = None,
    treecross_col: str = "tc_rag_score",
    e2e_dir: Path | None = None,
    e2e_col: str = "score",
    writer_dir: Path | None = None,
    writer_col: str = "score",
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        raw_panels = list(inputs.panels(data))
        sub_panels = []
        for p in raw_panels:
            if forward_dir is not None:
                p = _sub_forward(p, forward_dir, forward_col)
            if treecross_dir is not None:
                p = _sub_treecross(p, treecross_dir, treecross_col)
            if e2e_dir is not None:
                p = _sub_generic(p, e2e_dir, "e2e", e2e_col)
            if writer_dir is not None:
                p = _sub_generic(p, writer_dir, "writer", writer_col)
            sub_panels.append(p)

        right, swap = sub_panels[0], sub_panels[1]
        if (right.name, swap.name) != ("np500-table", "np500-table_perm"):
            raise ValueError("expected NP500 primary and permutation tapes first")

        results = {}
        for panel, permutation in chain(((right, swap),), ((p, None) for p in sub_panels[2:])):
            rep, _per, _ranked = read.evaluate(panel, permutation)
            st = _standalone_summary(panel)
            s_all = rep["slices"]["all"]["mrr"]
            summary = {
                "standalone": st,
                "all": {k: round(float(v), 5) for k, v in s_all.items()},
                "heavy_550": (
                    {k: round(float(v), 5) for k, v in rep["slices"]["heavy_550"]["mrr"].items()}
                    if "heavy_550" in rep["slices"]
                    else None
                ),
                "mean_global_weights": {
                    e: round(float(np.mean([f["global"]["global"][e] for f in rep["fit"]])), 4) for e in ENGINES
                },
            }
            for extra_s in ("pool/pub", "pool/np", "cell/C2", "cell/pub_C2", "cell/np_C2"):
                if extra_s in rep["slices"]:
                    summary[extra_s] = {k: round(float(v), 5) for k, v in rep["slices"][extra_s]["mrr"].items()}
            if permutation is not None:
                summary["swap_standalone"] = _standalone_summary(permutation)
                summary["swap"] = {
                    arm: {
                        "mrr": round(float(v["mrr"]), 5),
                        "median_rho": round(float(v["median_rho"]), 5) if v["median_rho"] is not None else None,
                        "passed": bool(v["passed"]),
                    }
                    for arm, v in rep["swap"].items()
                    if isinstance(v, dict)
                }
                summary["spread_floors_mean"] = [
                    round(float(x), 4) for x in np.mean([f["spread_floors"] for f in rep["fit"]], axis=0)
                ]
            results[panel.name] = summary
            print(f"=== {panel.name} ===\n{json.dumps(summary, indent=2)}", flush=True)

        payload = {
            "overrides": {
                "forward": None if forward_dir is None else f"{forward_dir} ({forward_col})",
                "treecross": None if treecross_dir is None else f"{treecross_dir} ({treecross_col})",
                "e2e": None if e2e_dir is None else f"{e2e_dir} ({e2e_col})",
                "writer": None if writer_dir is None else f"{writer_dir} ({writer_col})",
            },
            "results": results,
            "usage": scope.report(),
        }
        receipt.write(out / "frontier_eval.json", payload)
        return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--forward-dir", type=Path, default=None)
    p.add_argument("--forward-col", type=str, default="forward_v3_ll")
    p.add_argument("--treecross-dir", type=Path, default=None)
    p.add_argument("--treecross-col", type=str, default="tc_rag_score")
    p.add_argument("--e2e-dir", type=Path, default=None)
    p.add_argument("--e2e-col", type=str, default="score")
    p.add_argument("--writer-dir", type=Path, default=None)
    p.add_argument("--writer-col", type=str, default="score")
    args = p.parse_args()
    run_eval(
        args.data.resolve(),
        args.out.resolve(),
        forward_dir=args.forward_dir.resolve() if args.forward_dir else None,
        forward_col=args.forward_col,
        treecross_dir=args.treecross_dir.resolve() if args.treecross_dir else None,
        treecross_col=args.treecross_col,
        e2e_dir=args.e2e_dir.resolve() if args.e2e_dir else None,
        e2e_col=args.e2e_col,
        writer_dir=args.writer_dir.resolve() if args.writer_dir else None,
        writer_col=args.writer_col,
    )


if __name__ == "__main__":
    main()
