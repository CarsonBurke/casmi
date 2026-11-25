"""Compare native Stage 3 ABSENT routing on a fixed W1 roster without rescoring proposals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_w1_gate_replay import (
    BASE_SETTINGS,
    GATE,
    N_W1,
    _baseline,
    baseline_predictions,
)
from scripts.editsearch.c3_w1_gate_replay import (
    FORMAT as V2_REPLAY,
)
from scripts.editsearch.c3_w1_inject import ID
from scripts.iso_unified.evaluate import paired

FORMAT = "c3-w1-v3-absent-routing-v1"
V2_GATE = Path("tmp/c3_w1_absent_replay_20261125")
V3 = Path("tmp/gemini_20261125/stage3_v3/eval")
V3_CKPT = Path("runs/isoformer/stage3-v3-v2clean-rag/ema_fixed.pt")
LIBRARY = Path("tmp/iso_rag_20261124/eval-w1-sidecar/manifest.json")
BUDGETS = (5, 10, 15, 20)
ARMS = ("v2_norag", "v2_rag", "v3_norag", "v3_rag")


def score_probabilities(scores: Path, bindings: dict, *, rag: bool, native: pl.DataFrame,
                        bags: pl.DataFrame) -> pl.Series:
    meta = read_json(scores.with_suffix(".receipt.json"))
    if meta["inputs"] != bindings or meta["config"] != (BASE_SETTINGS | {"library_ablated": not rag}):
        raise ValueError("score receipt differs from the frozen W1 roster, model or evidence mode")
    rows = pl.read_parquet(require_digest(scores, meta["output"]), columns=[*ID, "p_absent", "score"])
    return (baseline_predictions(rows, native, bags).join(bags.select("bag_id", "qid"), on="bag_id", validate="1:1")
            .sort("qid")["p_absent"])


def stage(data: Path, out: Path) -> Path:
    gate = data / V2_GATE / "gate/gate.json"
    meta = read_json(gate)
    gate_rows = require_digest(gate.with_name("queries.parquet"), meta["outputs"]["queries.parquet"])
    with usage.Scope() as measured:
        bags, native, _, v2, paths = _baseline(data)
        if (meta["config"]["format"] != GATE or meta["config"]["label_free"] is not True
                or meta["inputs"] != {k: receipt.file_digest(p) for k, p in paths.items()}
                or not v2.equals(pl.read_parquet(gate_rows))):
            raise ValueError("v2 reference differs from its frozen label-free routing receipt")
        checkpoint = data.parent / V3_CKPT
        endpoint = checkpoint.with_name("result.json")
        result = read_json(endpoint)
        if (result["step"] != 9576 or result["selection"] != "fixed_steps" or result["checkpoint"] != checkpoint.name):
            raise ValueError("expected the preregistered fixed Stage 3 v3 endpoint")
        common = read_json(paths["baseline_receipt"])["inputs"]
        library = data / LIBRARY
        rag_binding = {"default/library": receipt.file_digest(library)}
        v3_binding = common | {"checkpoint": receipt.file_digest(checkpoint)}
        if v3_binding["checkpoint"] == common["checkpoint"]:
            raise ValueError("Stage 3 v3 must have a distinct checkpoint")
        scores = {"v2_rag": paths["baseline"].with_name("w1_rag.parquet"),
                  "v3_norag": data / V3 / "w1_norag.parquet", "v3_rag": data / V3 / "w1_rag.parquet"}
        probabilities = {"v2_norag": v2["p_absent"]}
        for name, score in scores.items():
            rag = name.endswith("_rag")
            binding = v3_binding if name.startswith("v3_") else common
            probabilities[name] = score_probabilities(score, binding | rag_binding if rag else binding,
                                                       rag=rag, native=native, bags=bags)
        q = pl.DataFrame({"qid": v2["qid"], **probabilities})
    inputs = {"v2_gate": gate, "v2_gate_rows": gate_rows, "v3_checkpoint": checkpoint,
              "v3_endpoint": endpoint, "archival_library": library, **scores}
    inputs |= {f"{name}_receipt": path.with_suffix(".receipt.json") for name, path in scores.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        target = dest / "probabilities.parquet"
        q.write_parquet(target)
        seal = receipt.receipt(inputs, {"format": FORMAT, "label_free": True, "budgets_pct": BUDGETS,
                                        "queries": len(q), "usage": measured.report()})
        seal["outputs"] = {target.name: receipt.file_digest(target)}
        receipt.write(dest / "routing.json", seal)
    return out / "routing.json"


def compare(q: pl.DataFrame) -> list[dict]:
    """Use the same archived v2 intervention as a measure of routing capture for each arm."""
    absence = ~q["control_hit"].to_numpy()
    archived = q["in_470"].to_numpy()
    delta = q["rr_delta"].to_numpy()
    families = q["family"].to_numpy()
    ranks = {}
    for arm in ARMS:
        p = q[arm].to_numpy()
        valid = np.flatnonzero(np.isfinite(p))
        ranks[arm] = valid[np.lexsort((q["qid"].to_numpy()[valid], -p[valid]))]
    rows = []
    for pct in BUDGETS:
        count = len(q) * pct // 100
        selected, stats = {}, {}
        for arm, order in ranks.items():
            mask = np.zeros(len(q), bool)
            mask[order[:count]] = True
            if int(mask.sum()) != count or count == 0:
                raise ValueError("every arm needs the entire fixed request budget")
            selected[arm] = mask
            hits = int((mask & absence).sum())
            stats[arm] = {"requests": count, "truth_absent": hits, "absence_precision": hits / count,
                          "known_rescues": int((mask & (delta > 0)).sum()),
                          "off_cohort": int((mask & ~archived).sum()),
                          "off_cohort_truth_present": int((mask & ~archived & ~absence).sum()),
                          "archived_v2_mrr25_capture": float(delta[mask].sum() / len(q))}
        changes = {}
        for context in ("norag", "rag"):
            gain = selected[f"v3_{context}"].astype(np.int8) - selected[f"v2_{context}"]
            changes[context] = {"absent_truths_delta": int(gain[absence].sum()),
                                "known_rescues_delta": int(gain[delta > 0].sum()),
                                "archived_v2_mrr25_capture_delta": paired(delta * gain, families)}
        rows.append({"budget_pct": pct, "arms": stats, "v3_minus_v2": changes})
    return rows


def late_read(data: Path, routing: Path, out: Path) -> list[dict]:
    seal = read_json(routing)
    path = data / V2_GATE / "read/replay.json"
    replay = read_json(path)
    if (seal["config"]["format"] != FORMAT or seal["config"]["label_free"] is not True
            or replay["config"]["format"] != V2_REPLAY
            or replay["inputs"]["gate_stage"] != seal["inputs"]["v2_gate"]
            or replay["inputs"]["gate_queries"] != seal["inputs"]["v2_gate_rows"]):
        raise ValueError("archived labels must bind the same v2 routing and intervention")
    with usage.Scope() as measured:
        q = pl.read_parquet(require_digest(routing.with_name("probabilities.parquet"), seal["outputs"]["probabilities.parquet"]))
        fields = ["qid", "family", "control_hit", "in_470", "rr_delta", "p_absent"]
        held = pl.read_parquet(require_digest(path.with_name("per-query.parquet"), replay["outputs"]["per-query.parquet"]),
                               columns=fields).sort("qid")
        if len(q) != N_W1 or not q["qid"].equals(held["qid"]) or not q["v2_norag"].equals(held["p_absent"]):
            raise ValueError("late W1 outcomes do not match the pre-injection query probabilities")
        full = q.join(held.drop("p_absent"), on="qid", validate="1:1")
        summaries = compare(full)
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, receipt.receipt({"routing": routing, "archived_v2_read": path}, {
        "format": FORMAT, "w1_queries": len(full), "archived_positive_rescues": held.filter(pl.col("rr_delta") > 0).height,
        "archival_library": True, "v3_rescoring_performed": False, "usage": measured.report(), "budgets": summaries,
    }))
    return summaries


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    routing = stage(data, out / "routing")
    print(late_read(data, routing, out / "read.json"), flush=True)


if __name__ == "__main__":
    main()
