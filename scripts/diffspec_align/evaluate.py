"""Replay the learned aligner on the signed native slates and the original W1 shelf."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.diffspec_align.prepare import PREVIOUS
from scripts.modifinder_align.panels import panels
from scripts.modifinder_align.read import IDENTITY, permutation, read_panel

PREVIOUS_SHA = "da6e24d1aeee14c484e1f0fe5b70dba42fbe1fdad453210eb3b3e58dba2da883"


def checked(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"derived file changed: {path}")
    return path


def aggregate_scores(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if values.shape != valid.shape or not np.array_equal(np.isfinite(values), valid):
        raise ValueError("held logits and physical evidence support disagree")
    count = valid.sum(axis=1)
    total = np.where(valid, values, 0.).sum(axis=1, dtype=np.float64)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def campaign(data: Path, staged: Path, scores: Path, output: Path) -> dict:
    previous = data / PREVIOUS / "report.json"
    if receipt.file_digest(previous)["sha256"] != PREVIOUS_SHA:
        raise ValueError("the published analog comparator report was replaced")
    older = json.loads(previous.read_text())
    score_path = scores / "score.json"
    bank = json.loads(score_path.read_text())
    inputs = [previous, score_path]
    result, np_panels = {}, {}
    for panel in panels(data):
        name = panel.name
        score = bank["panels"][name]
        tape = staged / name
        binder = tape / "pack.json"
        seal = json.loads(binder.read_text())
        if receipt.file_digest(binder) != score["pack"]["manifest"]:
            raise ValueError("held score addresses another staged interaction tape")
        schema = seal["outputs"]
        bindings = {f: checked(tape / f, schema[f]) for f in ("rows.parquet", "coverage.parquet", "valid.npy")}
        frozen = pl.read_parquet(bindings["rows.parquet"])
        if not frozen.select(*IDENTITY, "key", "is_true").equals(panel.rows.sort(IDENTITY).select(*IDENTITY, "key", "is_true")):
            raise ValueError("physical candidate order differs between inference and the issued slate")
        model_path = checked(scores / score["path"], score["scores"])
        pred = aggregate_scores(np.load(model_path), np.load(bindings["valid.npy"]))
        feature = data / PREVIOUS / f"{name}-site-scores.parquet"
        if receipt.file_digest(feature) not in older["inputs"]["readouts"]:
            raise ValueError("the archived analog and exact-edit control differs from the signed read")
        control = pl.read_parquet(feature).select(*IDENTITY, "neighbor_analog", "ref_tani", "ref_ordinal",
                                                 "edit_descriptor", "edit_signature")
        evidence = (frozen.select(IDENTITY).with_columns(
            pl.Series("localization", pred), pl.Series("mapped", np.isfinite(pred)))
            .join(control, on=IDENTITY, how="left", validate="1:1"))
        coverage = pl.read_parquet(bindings["coverage.parquet"]).with_columns(covered=pl.col("candidate_support"))
        report, queries, rows = read_panel(panel, evidence, coverage)
        result[name] = report
        queries.write_parquet(output / f"{name}-rr.parquet")
        evidence.write_parquet(output / f"{name}-logits.parquet")
        inputs.extend([binder, feature, model_path, *bindings.values(), *panel.inputs])
        if name.startswith("np500-"):
            np_panels[name] = panel, rows
        print(json.dumps({"panel": name, "mrr": report["scopes"]["all"]["mrr_at_25"]["localization"]}), flush=True)
    test = permutation(*np_panels["np500-table"], *np_panels["np500-table_perm"],
                       right_fit=result["np500-table"]["fusion"]["localization"])
    gates = test["gates"] | {
        "np500_stack_lift": result["np500-table"]["oof_positive_lift"]["e2e_kin2_s1p_xe"],
        "w1_full_lift": result["w1-disjoint"]["full_shelf"]["oof_positive_lift"]["full"],
        "w1_noprov_lift": result["w1-disjoint"]["full_shelf"]["oof_positive_lift"]["noprov"],
    }
    return receipt.receipt({"inputs": sorted(set(inputs)), "outputs": sorted(output.glob("*.parquet"))},
                           {"panels": result, "swap": test, "gates": gates, "pass": all(gates.values())})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    with usage.Scope() as scope:
        result = campaign(a.data.resolve(), a.pack, a.scores, a.out)
    receipt.write(a.out / "report.json", result | {"usage": scope.report()})
    print(json.dumps(result["config"]["gates"]), flush=True)


if __name__ == "__main__":
    main()
