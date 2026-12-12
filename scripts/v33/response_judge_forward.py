"""Post-hoc FoldA controls on the already graded V34 response roster."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import response_judge as judge

MODEL = Path("data/tmp/v34_model_20261211")
PHYSICAL = Path("data/tmp/v34_physics_20261211")
FIT = "f4040f1ba813abeaa82ed96d7c60a2093d41ae226789d8a7d9d9fefb3626af2f"
PRIMARY = "1d79e10760ec1ce6d2daee7bda375d3e90f090b28d76ac039a17ec261695df71"
FOLDA = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
RAW = ("ll_fwd", "ll_obs")
CONTRASTS = [(a, b) for a in ("full", "physics") for b in RAW] + [("no_edit", "paths")]


def raw_margins(global_values, held):
    """Order s then t with the same X-minus-Y orientation on both scans."""
    require(
        held.ndim == 1
        and held.dtype == bool
        and global_values.dtype == np.float32
        and global_values.shape == (2 * len(held), 2, 4),
        "wrong physical dimensions",
    )
    kept = global_values[np.repeat(held, 2), :, :2].astype(float)
    require(np.isfinite(kept).all(), "nonfinite held Forward score")
    signed = (kept[:, 0] - kept[:, 1]).reshape(-1, 2, len(RAW))
    return {name: signed[:, :, i] for i, name in enumerate(RAW)}


def load():
    from scripts.v33.ion_pairs import OUT as PAIR_ROOT

    fit = json.loads(checked(MODEL / "receipt.json", FIT).read_bytes())
    digest = fit["files"]["predictions.npz"]
    primary = json.loads(checked(judge.OUT / (digest + ".json"), PRIMARY).read_bytes())
    checked(Path(judge.__file__), primary["judge_sha256"])
    physics = json.loads(checked(PHYSICAL / "receipt.json", fit["physics_sha256"]).read_bytes())
    require(
        primary["predictions_sha256"] == digest
        and primary["roster_sha256"] == judge.ROSTER == fit["roster_sha256"]
        and primary["pairs_sha256"] == judge.PAIRS == physics["pairs"]
        and primary["projection_sha256"] == judge.PROJECTION == fit["input_sha256"] == physics["response"]
        and physics["inputs"]["checkpoint"] == FOLDA
        and physics["forward"] == "FoldA stage1 EMA BF16"
        and physics["candidate_order"] == ["x", "y"]
        and physics["scan_order"] == "s,t interleaved in pairs.parquet, obs follows off.npy"
        and physics["global_channels"] == [*RAW, "unmatched_mass", "smooth_log_m"],
        "wrong FoldA control or axes",
    )
    tape = judge.read_tape(MODEL / "predictions.npz", digest, 3204)
    groups, masks, error = judge.inputs(tape)
    require(error == primary["control_max_abs_error"], "changed primary reference")
    frames = pl.read_parquet(
        checked(PAIR_ROOT / "pairs.parquet", judge.PAIRS), columns=[*judge.KEYS, "component", "fold"]
    )
    held = frames["fold"].to_numpy() == 0
    ordered = frames.filter(held)
    require(
        len(held) == 16850
        and judge.roster_sha256(ordered) == judge.ROSTER
        and np.array_equal(groups, ordered["component"].to_numpy()),
        "changed physical order",
    )
    file = checked(PHYSICAL / "global.npy", physics["files"]["global.npy"])
    tape.update(raw_margins(np.load(file, mmap_mode="r", allow_pickle=False), held))
    info = {
        "primary_sha256": PRIMARY,
        "predictions_sha256": digest,
        "roster_sha256": judge.ROSTER,
        "fit_receipt_sha256": FIT,
        "physics_receipt_sha256": fit["physics_sha256"],
        "global_sha256": physics["files"]["global.npy"],
        "forward_sha256": FOLDA,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return tape, groups, masks, primary["cells"], info


def compare(tape, groups, masks, primary, draws=judge.DRAWS):
    """Resample signed pairwise differences directly in each original stratum."""
    scores = {k: judge.measures(tape[k]) for k in dict.fromkeys(k for ab in CONTRASTS for k in ab)}
    keys = tuple(scores["full"])
    values = {k: np.column_stack(list(v.values())) for k, v in scores.items()}
    delta = np.stack([values[a] - values[b] for a, b in CONTRASTS], axis=1)
    ix, multiplicity = judge.component_draws(groups, draws)
    require(set(primary) == set(masks), "changed primary strata")
    cells, joint = {}, {}
    for cell, mask in masks.items():
        ids, pick = np.unique(ix[mask], return_inverse=True)
        n = int(mask.sum())
        rec = {"pairs": n, "components": len(ids)}
        require(all(primary[cell][k] == v for k, v in rec.items()), "changed primary population")
        cells[cell] = rec
        if not n:
            continue
        means = {k: dict(zip(keys, v[mask].mean(0).tolist(), strict=True)) for k, v in values.items()}
        for k in means.keys() - set(RAW):
            require(means[k] == primary[cell]["means"][k], "changed learned arm")
        rec.update(means=means, differences={})
        block = delta[mask]
        weights = multiplicity[:, ids]
        size = weights @ np.bincount(pick).astype(float)
        rec["empty_draws"] = int((size == 0).sum())
        boots = None
        if len(ids) > 1 and rec["empty_draws"] == 0:
            total = np.zeros((len(ids), len(CONTRASTS), len(keys)))
            np.add.at(total, pick, block)
            boots = (weights @ total.reshape(len(ids), -1) / size[:, None]).reshape(
                draws, len(CONTRASTS), len(keys)
            )
        for i, (a, b) in enumerate(CONTRASTS):
            label = f"{a}-{b}"
            diff = block[:, i, 0]
            result = {
                "delta": dict(zip(keys, block[:, i].mean(0).tolist(), strict=True)),
                "net_correct_directions": float(2 * diff.sum()),
                "pairs_better": int((diff > 0).sum()),
                "pairs_worse": int((diff < 0).sum()),
                "ci95": None,
            }
            if boots is not None:
                bounds = np.quantile(boots[:, i], [0.025, 0.975], axis=0).T
                result["ci95"] = dict(zip(keys, bounds.tolist(), strict=True))
                if cell in judge.CORE:
                    joint[cell, label] = boots[:, i, 0].copy()
            rec["differences"][label] = result
    require(len(joint) == len(judge.CORE) * len(CONTRASTS), "incomplete additional family")
    return {"cells": cells, "simultaneous_single": judge.joint_sensitivity(cells, joint), "draws": draws}


def main():
    out = judge.OUT / "forward.json"
    require(not out.exists(), "raw controls already graded")
    tape, groups, masks, primary, info = load()
    report = compare(tape, groups, masks, primary)
    report.update(**info, selection_eligible=False, scope="Post-hoc training split controls", usage=process())
    blob = json.dumps(report, allow_nan=False) + "\n"
    with out.open("x") as f:
        f.write(blob)
    print(
        out,
        len(blob),
        hashlib.sha256(blob.encode()).hexdigest(),
        report["usage"],
        report["simultaneous_single"],
    )
    for c in judge.CORE:
        rec = report["cells"][c]
        print(c, {k: round(v["single"], 5) for k, v in rec["means"].items()})
        if c in ("all", "near", "one_end", "equal_one_cut"):
            for k, d in rec["differences"].items():
                print(
                    k, np.round([d["delta"]["single"], *d["ci95"]["single"], *(d["simultaneous95"] or [])], 5)
                )


if __name__ == "__main__":
    main()
