"""Paired source and formula schedules on previously sealed W1 tapes."""

import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_literal_grade as grade
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import atom_menu_issue as issuer
from scripts.discovery import retrieval_free_grade as ref
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PINS = {
    "strict": (
        "1a8e6ca2afb7b22bf5e72e6a204101d6785ae1c322df4bb5ad375f01be5b5a08",
        "bb6bb0a5abc5c37b5d438b4aceb965e1a9d212e455fb25167f1acff7bdc098d4",
    ),
    "supply": (
        "0c51295814b1281005462ca12e5a8610998628e0dba33dcf94771ad3819e1ea0",
        "d3a8f5f0b17b8623028bb8aa2928ae8b1cb33b274b07d0bc03f0a703c0e147bd",
    ),
}


def read(fit, menu, loc):
    root = issuer.directory(fit)
    doc = read_receipt(root / "receipt.json", PINS[fit][0])
    record = doc["reports"]["w1"]
    require(
        doc["binding"] == issuer.binding()
        and doc["run"] == fit
        and doc["proof"]["fit"] == grade.issue.PINS[fit]
        and menu.identity() == record["identity"],
        "incorrect W1 binding",
    )
    with np.load(checked(root / "w1.npz", record["payload"])) as f:
        z = dict(f)
    eligible = z.pop("eligible")
    require(np.array_equal(eligible, menu.valid), "missing positions")
    issuer.validate(menu, z, eligible)
    return {f"{fit}_{arm}": raw[loc].astype(float) for arm, raw in z.items()}


def run():
    menu = menus.w1()
    ids, _, index, loc, shape = menus.literal(())
    require(
        np.array_equal(menu.owners, ids)
        and menu.valid.shape == shape
        and np.array_equal(menu.sid[loc], index),
        "W1 slots",
    )
    scores = {k: v for fit in PINS for k, v in read(fit, menu, loc).items()}
    previous = ref.issue.prior
    prices = ref.issue.previous.read("w1", previous.GENERATION, previous.PREPARED, previous.ISSUE)
    slots, z, outcome, family, masks, member = ref.panel(
        "w1", dict(depth=prices["depth"], free=scores["strict_joint"])
    )
    source = ref.source_positions(slots, z, member)
    values = dict(v13=outcome(z), listed_v13=outcome(z, True))
    for tag, raw in scores.items():
        values[tag] = outcome(raw)
        values["listed_" + tag] = outcome(raw, True)
        values[tag + "_0.25"] = outcome(source.adjust(raw, 0.25))
        values["mass_" + tag] = outcome(grade.mass(source, raw))
    pairs = [(k, "listed_v13" if k.startswith("listed_") else "v13") for k in values if not k.endswith("v13")]
    pairs.extend((k, k.replace("supply", "strict")) for k in values if "supply" in k)
    pairs.extend((k, k.replace("_joint", "_ion")) for k in values if "_joint" in k)
    keys = ("all", "sparse", "dense", "listed_hit", "v13_C1C2", "c3", "C1", "C2")
    report = ref.system_grade.intervals(family, {k: masks[k] for k in keys}, values, pairs)
    exact = report["scores"]["exact"]
    for fit, (_, pin) in PINS.items():
        known = json.loads(checked(issuer.directory(fit) / "grade.json", pin).read_bytes())["reports"]["w1"][
            "points"
        ]
        for arm in issuer.ARMS:
            require(
                abs(exact["mass_" + fit + "_" + arm] - known["all." + arm + ".0.25"]) < 1e-12
                and abs(exact[fit + "_" + arm] - known["all." + arm]) < 1e-12,
                "different raw or mass control",
            )
    return report


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
        grade.data.archive.publish(
            grade.data.ROOT / "w1.json",
            scope,
            code=digest(__file__),
            source=PINS,
            mass=digest(grade.__file__),
            allow_promotion=False,
            allow_evaluation=False,
            report=report,
        )
