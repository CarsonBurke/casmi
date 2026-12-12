"""Independent CPU-only readout of the two frozen source-transfer arms."""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import response_judge as judge
from scripts.v33 import response_source as protocol

DIAGNOSIS = "576e9f8289e6e9214ca9451d1f97c4be9b36c314b121bf7d787a59ae3830c39f"
MIXED = "50ff73b527e30ce736ca7c0e25494c5dcec2c8bec4ee74675f369fb64a92bbb2"
EDIT = "80af1000d9a1f141efaa365179851c1944690b4fe99bb9007f48721942e141e9"
RATIO = "983221cf9639eaf9863ef2f41935de1eeb2c096c95ad31522e6de54ee1b0f4a0"
# The source signatures from the real, prediction-free input check (36764).
CODE = {
    "response_source_fit.py": "9ed9697eefdc24b7593aba73ccba288cc50d44498b72a598f5504bd60e0c142f",
    "response_source.py": "d9f29f8b3862b84a60ea65f8f4982db82c37134b9da2ac3d521512a6aabdf03e",
    "fit_response.py": "d5bae1a050ea0c25d99cbc8f9b19a8121194988cfc5fa71b0a6e6c53ced2b7f1",
    "response.py": "aff2362ba6b255740d372b527234f9df32e173042518fe55bb2bf623477e985c",
}
METRICS = ("single", "both", "exchange", "nll", "ties")
DIAGNOSTICS = ("assignment_nll", "intercept_penalty", "response", "abs_intercept")


def verify(receipt):
    expected = dict(
        code=CODE,
        channels=["paths", "edit"],
        epochs=10,
        batch=256,
        input=judge.PROJECTION,
        edit=EDIT,
        ratio=RATIO,
        embargo=protocol.MASK_SHA,
        roster_sha256=protocol.HELD_SHA,
    )
    for key, value in expected.items():
        require(receipt[key] == value, "unverified fit " + key)
    arms = receipt["arms"]
    require(set(arms) == {"excluded", "mixed"}, "wrong treatments")
    for arm, sha, enveda, n in (("excluded", protocol.FIT_SHA, 0, 32969), ("mixed", MIXED, 332, 34971)):
        row = arms[arm]
        require(
            (row["fit_order"], row["enveda"], row["pairs"], row["near"], row["training_peaks"])
            == (sha, enveda, 626, 106, n),
            "changed treatment cohort",
        )
        require(len(row["loss"]) == 10 and np.isfinite(row["loss"]).all(), "incomplete training")


def contrast(groups, excluded, mixed, draws=4096, metrics=METRICS):
    """Compute cluster intervals on pair-weighted differences. Ties split in single only."""
    require(len(groups) == len(excluded) == len(mixed) and len(groups) > 0, "unpaired predictions")
    a, b = judge.measures(excluded), judge.measures(mixed)
    ix, counts = judge.component_draws(groups, draws)
    total = counts @ np.bincount(ix)
    result = {"n": len(groups), "components": counts.shape[1]}
    for key in metrics:
        d = a[key] - b[key]
        boot = counts @ np.bincount(ix, weights=d) / total
        result[key] = {
            "excluded": float(a[key].mean()),
            "mixed": float(b[key].mean()),
            "delta": float(d.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    return result


def run(sha, metrics=METRICS):
    root = protocol.FIT_OUTPUT
    receipt = json.loads(checked(root / "receipt.json", sha).read_bytes())
    verify(receipt)
    signatures = receipt["files"]
    require(set(signatures) == {"excluded.pt", "mixed.pt", "predictions.npz"}, "incomplete packet")
    for name, digest in signatures.items():
        checked(root / name, digest)
    pairs = pl.read_parquet(checked(protocol.PAIRS, protocol.PAIR_SHA))
    roles = protocol.roles(pairs)
    summary = pl.read_parquet(checked(protocol.OUT / "diagnosis.parquet", DIAGNOSIS))
    require(protocol.row_sha(summary) == protocol.HELD_SHA, "unbound diagnosis")
    with np.load(root / "predictions.npz", allow_pickle=False) as scores:
        require(sorted(scores.files) == ["excluded", "mixed"], "missing or duplicate treatment")
        x, y = scores["excluded"], scores["mixed"]
    for v in (x, y):
        require(
            v.shape == (3204, 2) and v.dtype == np.float32 and np.isfinite(v).all(), "invalid signed margins"
        )
    target = roles.target[roles.diagnose]
    near = summary["similarity"].to_numpy() >= 0.5
    same = summary["condition"].to_numpy()
    groups = summary["component"].to_numpy()
    results = {}
    for name, mask in (
        ("near_target", near & target),
        ("all_target", target),
        ("public", ~target),
        ("near_public", near & ~target),
        ("near_matched_ce", near & target & same),
        ("near_unmatched_ce", near & target & ~same),
    ):
        results[name] = contrast(groups[mask], x[mask], y[mask], metrics=metrics)
    return dict(fit_receipt=sha, diagnosis=DIAGNOSIS, scores=signatures["predictions.npz"], cells=results)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--receipt", required=True)
    arg.add_argument("--decompose", action="store_true")
    args = arg.parse_args()
    metrics = DIAGNOSTICS if args.decompose else METRICS
    path = protocol.OUT / ("decomposition.json" if args.decompose else "contrast.json")
    require(not path.exists(), "contrast already published")
    with Scope() as scope:
        report = run(args.receipt, metrics)
    report.update(usage=process(), scope=scope.report())
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, values in report["cells"].items():
        print(name, values["n"], values[metrics[0]], values[metrics[1]])
    print(report["usage"])


if __name__ == "__main__":
    main()
