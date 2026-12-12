"""Paired family replay of the two grouped-odds studies. Run under cpujob."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import Judge, paired, require, roster
from casmi.eval.screen import anchors
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.posterior.judge import cube_contrasts
from scripts.posterior.prepare import CANON, INPUTS, SPLIT, TEST
from scripts.posterior.protocol import GROUP_INPUTS, GROUPS, TENSORS, bind_slots, verify_inputs, verify_run
from scripts.posterior.repair import ROOT, checked_owners, verify_repair

ORIGINAL = "b00fb1e5c631ff58bd3c2b62e1a4c58ffcc7b88e6d8fba58454382a65f8b4ac5"
REPAIRED = "362f9fd5a041d0661819281fccd515013afeef05eebf4701a15b714c48dc6c18"
# The full-hypothesis and donor checks are from the independent 36074 census.
# Check their immutable inputs here along with the actual primary scoring slots.
DEV_CENSUS = {
    "job": 36074,
    "masked": 238,
    "hits": 193,
    "brics_analog": 1461,
    "brics_spec2fp": 0,
    "catalogue_exposed": [],
    "donor_exposed": [],
}
INTERACTIONS = (
    ("full", "source_open", "original_full", "original_source_open"),
    ("support", "source_open", "original_support", "original_source_open"),
)


def common_mask(panel, exposed):
    """Exclude all views of exposed metric-equivalent owners on both sides."""
    require(set(exposed) <= set(panel["uid"]), "foreign exposure")
    keys = panel.filter(pl.col("uid").is_in(exposed))["truth_key"].unique()
    return ~panel["truth_key"].is_in(keys.implode()).to_numpy()


def bind_panel(data, root):
    panel, cells = roster(data)
    # Bind the same archive and mask as the independent donor review.
    meta = f"{SPLIT}/{TEST}/panel_meta.json"
    checked(data / "tmp" / meta, INPUTS[meta])
    raw = (
        pl.read_parquet(
            checked(data / "tmp" / CANON, INPUTS[CANON]),
            columns=["uid", "metric_key", "mk", "is_alt_precursor_hyp", "score", "is_truth", "is_c3"],
        )
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .sort("uid", "metric_key")
    )
    judge = Judge.build(panel, raw)
    ledger = pl.read_parquet(checked(root / "rows.parquet", TENSORS["rows.parquet"])).rename(
        {"query_id": "uid"}
    )
    rep = ledger["representative"].to_numpy()
    ids = ledger.select("uid", "mk")
    require(
        ledger.select("uid", "metric_key").equals(judge.ids)
        and ledger["mk"].equals(raw["mk"])
        and np.array_equal(ledger["slot"].to_numpy(), np.arange(len(rep)))
        and np.array_equal(judge.truth, raw["is_truth"].to_numpy())
        and ids.equals(ids[rep])
        and ids.n_unique() == len(np.unique(rep)),
        "changed answer or slot map",
    )
    fixed = anchors(data, panel)
    require(np.allclose(judge.rr(raw["score"].to_numpy()), fixed["v32"], atol=1e-7, rtol=0), "v32 mismatch")
    hits = np.logical_or.reduceat(judge.truth, judge.starts)
    masked = cells["c3"]
    db = np.logical_or.reduceat(judge.truth & (raw["is_c3"].to_numpy() == 0), judge.starts)
    require(
        masked.sum() == DEV_CENSUS["masked"]
        and (hits & masked).sum() == DEV_CENSUS["hits"]
        and panel.filter(pl.Series(masked & db))["uid"].to_list() == DEV_CENSUS["catalogue_exposed"],
        "development exposure census mismatch",
    )
    return panel, cells, judge, rep, fixed, ~hits


def grade_tape(run, rep, judge, misses):
    values, absence = {}, {}
    with np.load(run / "scores.npz", allow_pickle=False) as scores:
        slots = scores["slots"]
        ix = bind_slots(slots, scores["questions"], rep, judge.starts)
        evidence = scores["source_open_evidence"]
        for arm in GROUPS:
            require(np.array_equal(scores[arm + "_evidence"], evidence), "changed spectral stream")
            for suffix in ("", "_clear", "_evidence"):
                key = arm + suffix
                x = scores[key]
                require(x.shape == slots.shape, "wrong number of scores")
                values[key] = judge.rr(x[ix])
                require((values[key][misses] == 0).all(), "credit on misses")
                if suffix == "_evidence":
                    continue
                p = scores[key + "_miss"]
                require(
                    p.shape == misses.shape and ((p >= 0) & (p <= 1)).all(), "invalid outside probability"
                )
                absence[key] = {
                    "brier": float(((misses - p) ** 2).mean()),
                    "mean_prediction": float(p.mean()),
                }
    return values, absence


def compare(families, cells, scores, *, draws=16384):
    contrasts = cube_contrasts("groups") + [(arm, "original_" + arm) for arm in GROUPS]
    return paired(families, cells, scores, contrasts, draws=draws, interactions=INTERACTIONS)


def grade(data: Path, root: Path):
    _, receipt = verify_inputs(root)
    q = checked_owners(root, receipt)
    for filename, sha in GROUP_INPUTS.items():
        checked(root / "group_inputs" / filename, sha)
    checked(root / "groups/train.json", ORIGINAL)
    checked(root / "repaired/train.json", REPAIRED)
    base = verify_run(root / "groups", receipt)
    fitted = verify_repair(root / "repaired", receipt)
    require(
        all(base[k] == fitted[k] for k in ("source_sha256", "steps", "arms_config", "torch", "gpu")),
        "unmatched base study",
    )
    panel, cells, judge, rep, fixed, misses = bind_panel(data, root)
    old, _ = grade_tape(root / "groups", rep, judge, misses)
    new, absence = grade_tape(root / "repaired", rep, judge, misses)
    scores = {**fixed, **new, **{"original_" + arm: old[arm] for arm in GROUPS}}
    families = panel["family"].to_numpy()
    result = compare(families, cells, scores)
    keep = common_mask(panel, DEV_CENSUS["catalogue_exposed"] + DEV_CENSUS["donor_exposed"])
    view = (
        result
        if keep.all()
        else compare(
            families[keep],
            {k: v[keep] for k, v in cells.items()},
            {k: v[keep] for k, v in scores.items()},
        )
    )
    sensitivity = {
        "removed": panel.filter(pl.Series(~keep))["uid"].to_list(),
        "same_as_primary": bool(keep.all()),
        "counts": view["counts"],
        "scores": {k: view["scores"][k] for k in ("exact", "c3", "v13_C1C2")},
        "contrasts": {
            name: {k: c[k] for k in ("exact", "c3", "v13_C1C2")} for name, c in view["contrasts"].items()
        },
    }
    result.update(
        study="groups",
        receipt=receipt,
        fit_sha256=REPAIRED,
        artifacts=fitted["artifacts"],
        original_fit_sha256=ORIGINAL,
        quarantine=q,
        exposure=DEV_CENSUS,
        common_support=sensitivity,
        miss={"n": int(misses.sum()), "predictions": absence},
        allow_promotion=False,
        scope="Adaptive fixed slates. Original catalogue and recorded BRICS paths checked. Upstream models not nested.",
        usage=process(),
    )
    return result


if __name__ == "__main__":
    result = grade(Path("data"), ROOT)
    with (ROOT / "repaired/report.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["usage"])
    for name, cell in result["contrasts"].items():
        print(name, cell["exact"], cell["c3"])
