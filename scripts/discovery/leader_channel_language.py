"""Measure independent sequence evidence on the same outer-held odds comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor
from scripts.discovery import arbitrate as base
from scripts.discovery import leader_channel_eval as evaluator
from scripts.discovery import leader_channel_writer as writer
from scripts.discovery.arbitrate_sensitivity import exclusion
from scripts.discovery.choice_observations import slot_hash

CONTROL = "f2121de6afe19219d56e9adf6d9a595dd304473b816b060ca4e37bd979c454b2"
READER = "12adf070cbf183bd1700fa4109e9b6c54bf2ac2f4f49c8cd563eb3ca3b95b5c4"
OUTPUT = base.ROOT / "leader_channel_language.json"
PAIRS = ("search", "writer", "inverse", "search_writer", "best")
COLUMNS = tuple(f"{pair}_{unit}" for pair in PAIRS for unit in ("total", "per_token"))


def contrasts(leaders, generated, values, n, scale):
    """Generated relative to catalogue. An unread comparison contributes zero."""
    if not leaders:
        return np.zeros(len(COLUMNS))
    valid = (n > 0) & np.isfinite(values)
    per = values / np.maximum(n, 1)
    out = []
    for m, h in (*leaders, (leaders[0][0], leaders[1][1])):
        if min(m, h) < 0 or not (valid[m] and valid[h]):
            out.extend((0.0, 0.0))
        else:
            out.extend((values[h] - values[m], per[h] - per[m]))
    hm = generated & valid
    mm = ~generated & valid
    for col in (values, per):
        out.append(col[hm].max() - col[mm].max() if hm.any() and mm.any() else 0.0)
    # One standardized difference for a drawing and one for mean token quality.
    return np.arcsinh(np.array(out).reshape(-1, 2) / np.array([scale, scale / 55.0])).ravel()


def language(plans):
    binding = json.loads(checked(writer.BINDING, READER).read_bytes())
    checked(Path(writer.__file__), binding["program"]["sha256"])
    with np.load(checked(writer.OUTPUT, binding["output"]["sha256"]), allow_pickle=False) as f:
        require(f["slots"].item() == slot_hash(plans.table["uid"], plans.keys), "changed sequence order")
        n = f["n"]
        prior = f["prior"]
        cond = f["conditional"]
        control = f["rotated"]
    inputs = {"leaders": evaluator.designs(plans)["leaders"]}
    names, baseline, _ = inputs["leaders"]

    def stack(v, scale):
        return np.stack(
            [
                contrasts(e.leaders, plans.generated[sl], v[sl], n[sl], scale)
                for e, sl in zip(plans.evidence, plans.slices, strict=True)
            ]
        )

    columns = {
        "prior": stack(prior, 10.0),
        "conditional": stack(cond, 10.0),
        "lift": stack(cond - prior, 2.0),
        "rotated": stack(control - prior, 2.0),
    }
    for name, features in (
        ("prior", ("prior",)),
        ("conditional", ("conditional",)),
        ("lift", ("lift",)),
        ("joint", ("prior", "lift")),
        ("rotated", ("prior", "rotated")),
    ):
        labels = tuple(f"{family}_{col}" for family in features for col in COLUMNS)
        inputs[name] = (
            names + labels,
            np.column_stack([baseline, *[columns[col] for col in features]]),
            None,
        )
    return inputs


def readout(plans, inputs, proposed, controls, comparisons):
    """Refit offsets only under archived outer splits. Compare with the same held family draws."""
    y, target, group, axes, cells = evaluator.judge_inputs(plans)
    results = {}
    for subset, active in (("full", np.ones(len(group), bool)), ("refit", ~exclusion(plans.ids, group))):
        rows = active[plans.x.owner]
        sizes = np.diff(np.r_[plans.x.start, len(rows)])[active]
        start = sizes.cumsum() - sizes
        results[subset] = {}
        for label, axis in axes.items():
            rr, fits = {}, {}
            for recipient in ("global", "direct"):
                scores, fits[recipient] = evaluator.crossfit(
                    plans, target, group, axis, active, proposed[subset]["fits"][label], inputs, recipient
                )
                for k in ("base", *inputs):
                    rr[f"{recipient}_{k}"] = np.nan_to_num(
                        grouped_rr(start, y[rows], scores[k][rows]), nan=0.0
                    )
            pairs = [(f"{r}_{a}", f"{r}_{b}") for r in ("global", "direct") for a, b in comparisons]
            pairs.append((f"direct_{comparisons[0][0]}", "global_base"))
            result = paired(group[active], {k: m[active] for k, m in cells.items()}, rr, pairs, draws=8192)
            for k, arm in result["scores"].items():
                for name in ("direct_base", "direct_leaders", "global_base", "global_leaders"):
                    require(
                        abs(arm[name] - controls[subset][label]["scores"][k][name]) < 1e-12, "changed control"
                    )
            library = axes["libraries"][active]
            result["by_library"] = {
                lib: dict(
                    n=int((library == lib).sum()),
                    scores={k: float(x[library == lib].mean()) for k, x in rr.items()},
                )
                for lib in np.unique(library)
            }
            result["fits"] = fits
            results[subset][label] = result
    return results


def run():
    proposed, _ = anchor.controls()
    controls = json.loads(checked(evaluator.OUTPUT, CONTROL).read_bytes())
    checked(Path(evaluator.__file__), controls["evaluation"]["sha256"])
    checked(Path(evaluator.policy.__file__), controls["policy"]["sha256"])
    plans = evaluator.construct()
    inputs = language(plans)
    comparisons = [
        ("joint", "leaders"),
        ("joint", "base"),
        ("prior", "leaders"),
        ("conditional", "leaders"),
        ("lift", "leaders"),
        ("joint", "prior"),
        ("joint", "rotated"),
        ("rotated", "leaders"),
    ]
    result = readout(plans, inputs, proposed, controls, comparisons)
    result.update(
        program=file_digest(Path(__file__)),
        control=CONTROL,
        reader=READER,
        usage=process(),
        allow_promotion=False,
    )
    return result


if __name__ == "__main__":
    report = run()
    with OUTPUT.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["refit"]["libraries"]["scores"]["exact"], report["usage"])
