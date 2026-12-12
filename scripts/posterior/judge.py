"""External score-file readback. Official ranking labels are joined only here."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import Judge, paired, require, roster
from casmi.eval.screen import anchors, stress
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.posterior.prepare import CANON, INPUTS, digest
from scripts.posterior.protocol import STUDIES, bind_slots, verify_inputs, verify_run

CONTRASTS = [
    ("rivals", "local"),
    ("rivals_clear", "local_clear"),
    ("open", "rivals"),
    ("source_open", "source"),
    ("reference_open", "reference"),
    ("both_open", "both"),
    ("source", "rivals"),
    ("both", "reference"),
    ("both", "source"),
    ("reference", "rivals"),
    ("source_open", "open"),
    ("both_open", "reference_open"),
    ("both_open", "source_open"),
    ("reference_open", "open"),
    ("both_open", "local"),
    ("both_open", "rivals"),
    ("both_open", "archive"),
]


def cube_contrasts(study):
    arms = STUDIES[study]
    primary = {"shift": "residual_no_mass", "signed": "full", "groups": "full"}[study]
    edges = [
        (a, b)
        for a, x in arms.items()
        for b, y in arms.items()
        if sum(i != j for i, j in zip(x, y, strict=True)) == 1 and sum(x) > sum(y)
    ]
    return (
        edges
        + [(primary, ref) for ref in ("source_open", "v13_oracle", "v13_raw_window", "v32")]
        + [(primary + "_clear", "source_open_clear")]
    )


def control_drift(root, receipt, current, rr, judge, ix):
    """Quantify math/compilation drift of the common control on identical slots."""
    ref = root / "fit"
    checked(ref / "train.json", "2d419960563a33c5c3fa9ea5236fc6d5a679192b0ff3c87179a0f8c9252af976")
    verify_run(ref, receipt)
    with np.load(ref / "scores.npz", allow_pickle=False) as old:
        for field in ("slots", "questions"):
            require(np.array_equal(old[field], current[field]), "different control slots")
        before = judge.rr(old["source_open"][ix])
        after = rr["source_open"]
        return {
            "n_changed_questions": int((before != after).sum()),
            "mean_absolute_rr_change": float(abs(before - after).mean()),
            "max_abs_difference": {
                k: float(np.max(abs(old[k] - current[k]))) for k in old if k.startswith("source_open")
            },
        }


def judge(data: Path, root: Path, run: Path):
    audit, receipt = verify_inputs(root)
    train = verify_run(run, receipt)
    study = train.get("study", "factorial")
    arms = STUDIES[study]
    panel, cells = roster(data)
    raw = (
        pl.read_parquet(
            checked(data / "tmp" / CANON, INPUTS[CANON]),
            columns=["uid", "metric_key", "mk", "is_alt_precursor_hyp", "score", "is_truth", "is_true"],
        )
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .sort("uid", "metric_key")
    )
    judge = Judge.build(panel, raw)
    ledger = pl.read_parquet(checked(root / "rows.parquet", audit["outputs"]["rows.parquet"])).rename(
        {"query_id": "uid"}
    )
    require(ledger.select("uid", "metric_key").equals(judge.ids), "prediction slot identities changed")
    require(ledger["mk"].equals(raw["mk"]), "candidate mapping mismatch")
    require(np.array_equal(ledger["slot"].to_numpy(), np.arange(len(judge.truth))), "raw slot order")
    require(np.array_equal(raw["is_truth"].to_numpy(), judge.truth), "canonical truth mismatch")
    miss = ~np.logical_or.reduceat(judge.truth, judge.starts)
    base = 1 - audit["train_supported"] / audit["train"]
    absence = {}
    rr = {"archive": judge.rr(raw["score"].to_numpy())}
    if study != "factorial":
        rr.update(anchors(data, panel))
        require(np.allclose(rr["archive"], rr["v32"], rtol=0, atol=1e-7), "v32 readback mismatch")
    with np.load(run / "scores.npz", allow_pickle=False) as z:
        ix = bind_slots(z["slots"], z["questions"], ledger["representative"].to_numpy(), judge.starts)
        controls = {}
        for arm, flags in arms.items():
            outside = flags[1]
            encoder = {"signed": (flags[2],), "groups": ()}.get(study, (flags[2], *flags[4:]))
            for suffix in ("", "_clear", "_evidence"):
                name = arm + suffix
                values = z[name]
                require(values.shape == z["slots"].shape, "wrong compact score count")
                rr[name] = judge.rr(values[ix])
                if suffix == "_evidence":
                    prior = controls.setdefault(encoder, values)
                    require(np.array_equal(values, prior), f"context changed spectral gradients for {arm}")
            if outside:
                p = z[arm + "_miss"]
                require(
                    p.shape == miss.shape and np.all((p >= 0) & (p <= 1)), "invalid outside probabilities"
                )
                absence[arm] = {"brier": float(((miss - p) ** 2).mean()), "mean_prediction": float(p.mean())}
        drift = control_drift(root, receipt, z, rr, judge, ix) if study in {"signed", "groups"} else None

    report = paired(
        panel["family"].to_numpy(),
        cells,
        rr,
        CONTRASTS if study == "factorial" else cube_contrasts(study),
        draws=16384,
        interactions=(("rivals", "local", "rivals_clear", "local_clear"),) if study == "factorial" else (),
    )
    report["study"] = study
    if drift is not None:
        report["control_vs_factorial"] = drift
    report["historical_stress_only"] = {n: stress(data, report["scores"], n) for n in arms}
    report["miss"] = {
        "n": int(miss.sum()),
        "prevalence_brier": float(((miss - base) ** 2).mean()),
        "predictions": absence,
    }
    report["scope"] = (
        "Fixed reach, adaptive development, upstream models not nested. No leaderboard promotion."
    )
    report["allow_promotion"] = False
    report["keys"] = {
        "raw": len(ix),
        "canonical": len(next(iter(controls.values()))),
        "legacy_row_label_disagreement": int((raw["is_true"].to_numpy() != judge.truth).sum()),
        "canonical_row_label_disagreement": 0,
    }
    report["receipt"] = receipt
    report["fit_sha256"] = digest(run / "train.json")
    report["artifacts"] = train["artifacts"]
    report["usage"] = process()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    result = judge(Path("data"), args.root, args.run)
    (args.run / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for key in ("exact", "v13cond", "c3", "v13_C1", "v13_C2"):
        print(
            key,
            {
                n: round(s, 5)
                for n, s in result["scores"][key].items()
                if n in STUDIES[result["study"]] or n in ("archive", "v13_oracle", "v13_raw_window")
            },
        )
    print(result["miss"], result["usage"])
    for name, cs in result["contrasts"].items():
        print(name, *(round(v, 5) for v in (cs["exact"]["delta"], *cs["exact"]["simultaneous95"])))
