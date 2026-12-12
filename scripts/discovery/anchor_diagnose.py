"""Separate discrimination within and between acquisition libraries in fixed discovery odds."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit
from scipy.stats import rankdata

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor
from scripts.posterior.domains import _design

REPORT = "0923fc982a029070bb87a8fbb20d52c72d9c8b03f6b1c0be17b08f94e7950fe8"


def concordance(y, probs):
    n = int(y.sum())
    correct = rankdata(probs)[y].sum() - n * (n + 1) / 2
    return np.array([correct, n * (len(y) - n)], dtype=float)


def decompose(y, prob, library):
    all_pairs = concordance(y, prob)
    same = np.zeros(2)
    sources = {}
    for k in np.unique(library):
        flag = library == k
        same += concordance(y[flag], prob[flag])
    for label, flag in [("enveda-180", library == "enveda-180"), ("rest", library != "enveda-180")]:
        sources[label] = anchor.calibration(y[flag], prob[flag])
    return dict(
        sources=sources,
        **{
            k: dict(pairs=int(v[1]), auc=float(v[0] / v[1]))
            for k, v in (("all", all_pairs), ("within", same), ("between", all_pairs - same))
        },
    )


def recover(p, menu, axis, keep, global_fits, weights):
    result = {k: np.full(len(keep), np.nan) for k in ("anchor", "global")}
    for key, v in weights.items():
        held = keep & (axis.astype(str) == key)
        coef = np.asarray(global_fits[key]["weights"]["global"])
        g = menu.x["global"] @ coef[:6]
        outside = menu.outside["global"] @ coef[6:]
        old, best, original = anchor.model.source_terms(p, g, outside)
        total = best + p.source @ np.asarray(v["discovery"])
        result["anchor"][held] = expit((total - old)[held])
        result["global"][held] = expit((original - old)[held])
    return result


def main():
    root = anchor.choice.base
    report = json.loads(checked(root.ROOT / "anchor.json", REPORT).read_bytes())
    checked(Path(anchor.__file__), report["judge"]["sha256"])
    checked(Path(anchor.model.__file__), report["model"]["sha256"])
    prior, _ = anchor.controls()
    ids, d, keys, menu, p = anchor.build()
    panel, cells = roster(root.DATA)
    frame, qid = _design(root.DATA, panel, cells)
    rows = panel.filter(pl.Series(cells["v13_C1C2"] | cells["c3"]))
    require(ids.equals(rows["uid"]), "changed identities")
    library = frame[qid]["library"].to_numpy()
    family = frame[qid]["family"].to_numpy()
    keep = ~anchor.choice.audit.exclusion(ids, family)
    path = root.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    event = np.logical_or.reduceat(p.new & (keys[d.retain] == rows["truth_key"].to_numpy()[p.owner]), p.start)
    selected = keep & np.logical_or.reduceat(p.new, p.start)
    result = {}
    for split, axis in (("panel", folds), ("libraries", library)):
        fit = report["refit"]["detail"][split]
        values = recover(p, menu, axis, keep, prior["refit"]["fits"][split], fit["weights"])
        result[split] = {}
        for arm, prob in values.items():
            stats = anchor.calibration(event[selected], prob[selected])
            require(stats == fit["calibration"][arm], "failed source replay")
            result[split][arm] = decompose(event[selected], prob[selected], library[selected])
    payload = dict(result=result, source=REPORT, program=file_digest(Path(__file__)), usage=process())
    with (root.ROOT / "anchor_diagnose.json").open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    for name, values in result.items():
        for arm, row in values.items():
            print(name, arm, row["within"], row["between"], row["sources"])
    print(payload["usage"])


if __name__ == "__main__":
    main()
