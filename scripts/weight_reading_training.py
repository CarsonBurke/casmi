"""Read saved scalar telemetry only; no torch import, model load, or forward pass.

Run from the repository root with .venv/bin/python <this file>.
Event counts are telemetry records, not evaluation-population sizes. The reader
disables TensorBoard's orphan purge and reports repeated steps before retaining
the last wall-time record for trajectory summaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

RUNS = {
    "inverse/v3_frag": {
        "selected_step": 5130,
        "selection_tag": "val/ema_val_mrr",
        "reference_steps": [5130, 6156, 7182],
    },
    "inverse/v3_mined8x": {
        "selected_step": 6156,
        "selection_tag": "mrr_val_hard/inv",
        "reference_steps": [4104, 5130, 6156, 7182],
    },
    "forward/v2": {
        "selected_step": 5180,
        "selection_tag": "val/ema_val_ll",
        "reference_steps": [5032, 5180, 5328, 6364],
    },
}


def fingerprint(path: Path) -> dict:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def record(event) -> dict:
    return {"step": event.step, "value": event.value, "wall_time": event.wall_time}


def analyse_run(name: str, spec: dict) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    root = Path("runs") / name
    files = sorted((root / "tb").rglob("events*"))
    accumulated = {}
    duplicate_summary = {}
    file_inventory = []
    for path in files:
        loader = EventAccumulator(str(path), size_guidance={"scalars": 0}, purge_orphaned_data=False)
        loader.Reload()
        file_inventory.append({**fingerprint(path), "tags": loader.Tags()["scalars"]})
        for tag in loader.Tags()["scalars"]:
            accumulated.setdefault(tag, []).extend(loader.Scalars(tag))

    series = {}
    summaries = {}
    for tag, records in sorted(accumulated.items()):
        counts = Counter(event.step for event in records)
        duplicates = {str(step): count for step, count in counts.items() if count > 1}
        duplicate_summary[tag] = {
            "record_count": len(records),
            "unique_step_count": len(counts),
            "repeated_steps": duplicates,
            "conflicting_repeated_steps": [
                step for step in counts if len({event.value for event in records if event.step == step}) > 1
            ],
        }
        last_by_step = {}
        for event in sorted(records, key=lambda event: event.wall_time):
            last_by_step[event.step] = event
        events = [last_by_step[step] for step in sorted(last_by_step)]
        points = [record(event) for event in events]
        series[tag] = points
        selected = next((point for point in points if point["step"] == spec["selected_step"]), None)
        references = {}
        for step in spec["reference_steps"]:
            prior = [point for point in points if point["step"] <= step]
            references[str(step)] = prior[-1] if prior else None
        summaries[tag] = {
            "n_events": len(points),
            "first": points[0],
            "last": points[-1],
            "maximum": max(points, key=lambda point: point["value"]),
            "minimum": min(points, key=lambda point: point["value"]),
            "at_selected_step": selected,
            "last_minus_selected": None if selected is None else points[-1]["value"] - selected["value"],
            "at_or_preceding_reference_steps": references,
        }
    return {
        "config": fingerprint(root / "config.json"),
        "event_files": file_inventory,
        "selected_checkpoint_step_declared": spec["selected_step"],
        "selection_tag": spec["selection_tag"],
        "selection_tag_event_argmax": summaries[spec["selection_tag"]]["maximum"],
        "scalar_duplicates": duplicate_summary,
        "summaries": summaries,
        "series": series,
        "checkpoint_inventory_no_loading": [
            {"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in sorted(root.rglob("*.pt"))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("data/tmp/weight_reading_20261107/training_controls.json")
    )
    args = parser.parse_args()
    destination = args.out
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "analysis": "Saved training/validation scalar controls; no model loading or inference",
        "reader": fingerprint(Path(__file__)),
        "limits": [
            "Evaluation population sizes and per-example errors are not stored in these scalar events.",
            "Train values precede evaluation when steps differ; no same-step train value is invented.",
            "Training scalars describe the raw online model, not an independently evaluated EMA training set.",
            "Selected versus final development differences include checkpoint-selection optimism.",
            "CE and likelihood drift do not on their own establish worsening ranking or lost recursive generalization.",
            "No tensor lineage, component causality, or initializer alignment follows from scalar trajectories.",
        ],
        "runs": {name: analyse_run(name, spec) for name, spec in RUNS.items()},
    }
    temporary = destination.with_suffix(".json.new")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
