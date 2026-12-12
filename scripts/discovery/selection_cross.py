"""Freeze fixed support 39862 decisions with one public composition update."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross as cross
from scripts.discovery import observed_cross_scale as sealed
from scripts.discovery import observed_search_rank as order
from scripts.discovery import selection_admit as selection
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_selection_cross_20261212")
ROLES = ("history", "prospective")
MODELS = (*cross.MODELS, "hierarchy")
DECISIONS = ("cross", "integrated", "hierarchy")
PAIRS = tuple((k + "_D", k) for k in MODELS) + tuple(
    (k + "_D", ref) for k in DECISIONS for ref in ("repeat_D", "repeat")
)


def product(role, expected):
    """Read only the exposed role from the signed multi-roster order release."""
    receipt = order.ROOT / "receipt.json"
    require(
        role in ROLES
        and receipt.resolve() == receipt.absolute()
        and digest(receipt) == cross.event.products.PRODUCTS,
        "invalid exposed product policy",
    )
    proof = json.loads(receipt.read_bytes())
    require(proof["binding"] == order.binding(), "changed products issuer")
    info = proof["roles"][role]
    file = order.ROOT / (role + ".npz")
    require(
        not file.is_symlink()
        and file.stat().st_size == info["bytes"]
        and digest(file) == info["checksum"]
        and expected["owners"] == info["owners"],
        "wrong position archive",
    )
    index = order.ARMS.index("products")
    with np.load(file, allow_pickle=False) as f:
        parts = {}
        for field, dtype in order.early.FIELDS.items():
            x = f[field]
            require(
                x.dtype == dtype and x.shape == (len(order.ARMS), info["n"], order.rank.DEPTH),
                "changed physical shape",
            )
            parts[field] = x[index].copy()
    menu = SimpleNamespace(**parts, valid=parts["sid"] >= 0)
    require(
        sha(menu.sid) == expected["rows"]["products"]
        and np.array_equal(menu.valid, menu.groups >= 0)
        and np.array_equal(menu.scores, menu.gate),
        "wrong retained products",
    )
    return menu


def price(menu, effects, density):
    cross.event.physical.validate(effects, menu.valid)
    delta = dict(zip(cross.MODELS, effects, strict=True))
    original = menu.scores
    adjusted = original + selection.schema.density.project(density, menu.groups)
    output = {}
    for base, tag in ((original, ""), (adjusted, "_D")):
        for name, inc in delta.items():
            output[name + tag] = base + inc
        output["hierarchy" + tag] = cross.hierarchy(
            menu.groups, base, delta["separated"], delta["integrated"]
        )
    for k in MODELS:
        before, after = output[k], output[k + "_D"]
        residual = after - before - (adjusted - original)
        if k == "hierarchy":
            # Marginalization keeps the nominal log partition on each owner.
            residual -= residual[np.arange(len(menu.sid)), menu.valid.argmax(1), None]
        require(
            np.max(abs(residual[menu.valid]), initial=0) < 1e-10
            and np.isfinite(after).all()
            and not after[~menu.valid].any(),
            "conditional odds changed",
        )
    return output


def project():
    trial = cross.event.trial(cross.TRIAL)
    require(
        tuple(cross.event.ROLES) == ROLES and cross.event.arms(trial) == cross.MODELS,
        "wrong cross-fit emission",
    )
    effects, doc = cross.direct.load(trial, sealed.FIT, sealed.PIN)
    density = selection.schema.load(selection.TABLE).dense()
    decisions = {}
    proof = {}
    for role in ROLES:
        report = doc["reports"][role]
        menu = product(role, report)
        scores = price(menu, effects[role]["products"], density)
        decisions[role] = (menu, scores)
        proof[role] = dict(
            owners=report["owners"],
            menu={k: sha(getattr(menu, k)) for k in order.early.FIELDS},
            prices={k: sha(v) for k, v in scores.items()},
        )
    release = dict(
        schema="casmi.selection.cross.v1",
        producer=digest(__file__),
        table=selection.TABLE,
        fit=sealed.FIT,
        emission=sealed.PIN,
        prior=cross.event.products.PRODUCTS,
        helpers={
            m.__name__: digest(m.__file__)
            for m in (cross, cross.direct, cross.path_marginal, selection.schema)
        },
        reports=proof,
        contrasts=[list(p) for p in PAIRS],
        allow_promotion=False,
    )
    return decisions, release


def load(pin):
    path = ROOT / "receipt.json"
    require(path.resolve() == path.absolute() and digest(path) == pin, "unsigned decisions")
    doc = json.loads(path.read_bytes())
    result, proof = project()
    require(proof == doc["release"], "different price or role")
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, release = project()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "receipt.json"
    with path.open("x") as f:
        json.dump(
            dict(release=release, scope=scope.report(), usage=usage.process()), f, indent=2, allow_nan=False
        )
    print(digest(path), scope.report(), usage.process())
