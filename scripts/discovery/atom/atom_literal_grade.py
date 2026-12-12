"""Canonical corrected v13 replay on exposed panels. Never promote or train from outputs."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import atom_literal_issue as issue
from scripts.discovery import atom_menu_grade as w1
from scripts.discovery import retrieval_free_grade as ref
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

data = issue.data


def mass(source, raw):
    """The dense group rank already includes query, formula and original source."""
    return w1.reprice(
        source.group[None].astype(np.int64),
        source.z[None],
        raw[None] * 0.25,
        np.ones((1, len(raw)), bool),
    )[0]


def summarize(family, masks, values, pairs):
    report = {}
    for key, mask in masks.items():
        delta = np.stack([(values[a] - values[b])[mask] for a, b in pairs], axis=1)
        point, band = ref.round_grade.intervals(family[mask], delta[:, :, None])
        report[key] = dict(
            n=int(mask.sum()),
            families=len(np.unique(family[mask])),
            scores={k: float(v[mask].mean()) for k, v in values.items()},
            contrasts={
                f"{a} - {b}": dict(
                    delta=float(delta[:, i].mean()),
                    ci95=point[i, 0].tolist(),
                    simultaneous95=band[i, 0].tolist(),
                    wins=int((delta[:, i] > 0).sum()),
                    losses=int((delta[:, i] < 0).sum()),
                )
                for i, (a, b) in enumerate(pairs)
            },
        )
    return report


def grade(name, pin):
    receipt = read_receipt(data.ROOT / "issue.json", pin)
    require(
        not receipt["allow_promotion"]
        and not receipt["allow_evaluation"]
        and receipt["inputs"] == issue.INPUT
        and receipt["fits"] == issue.PINS
        and receipt["code"] == digest(issue.__file__),
        "wrong sealed scores",
    )
    scores = vars(data.archive.load(data.ROOT / "scores.npz", receipt["sha256"]))
    require(
        set(scores)
        == {
            f"{panel}_{suffix}"
            for panel in data.PANELS
            for suffix in ["depth", *(f"{fit}_{arm}" for fit in issue.PINS for arm in issue.emit.issue.ARMS)]
        },
        "incomplete scores",
    )
    slots, z, outcome, family, masks, member = ref.panel(
        name, dict(free=scores[name + "_strict_ion"], depth=scores[name + "_depth"])
    )
    source = ref.source_positions(slots, z, member)
    formula = ref.old.Positions(slots, z)
    values = dict(v13=outcome(z), listed_v13=outcome(z, True))
    require(
        np.array_equal(outcome(source.adjust(z, 0)), values["v13"])
        and np.array_equal(mass(source, z * 0), z),
        "identity",
    )
    for fit in issue.PINS:
        for arm in issue.emit.issue.ARMS:
            tag = fit + "_" + arm
            raw = scores[name + "_" + tag].astype(np.float64)
            require(raw.shape == z.shape and np.isfinite(raw).all(), "invalid logits")
            values[tag] = outcome(raw)
            values["listed_" + tag] = outcome(raw, True)
            values["mass_" + tag] = outcome(mass(source, raw))
            values["formula_" + tag] = outcome(formula.adjust(raw, 0.25))
            for slope in ref.old.SLOPES:
                values[f"{tag}_{slope}"] = outcome(source.adjust(raw, slope))
    pairs = [(k, "listed_v13" if k.startswith("listed_") else "v13") for k in values if not k.endswith("v13")]
    pairs.extend((k, k.replace("supply", "strict")) for k in values if "supply" in k)
    pairs.extend((k, k.replace("_joint", "_ion")) for k in values if "_joint" in k)
    return summarize(family, masks, values, pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=data.PANELS)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = grade(args.name, args.pin)
        data.archive.publish(
            data.ROOT / f"{args.name}.json",
            scope,
            source=args.pin,
            code=digest(__file__),
            allow_promotion=False,
            allow_evaluation=False,
            report=report,
        )
