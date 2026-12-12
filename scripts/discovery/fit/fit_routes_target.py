"""FIT-only physical witnesses. Nothing in this module generates candidate offers."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.structure.digests import DigestStore
from casmi.structure.skeleton import check_skeleton
from scripts.discovery import (
    fit_projection,
    fit_routes,
    fit_routes_menu,
    isomer_support_issue,
    panel_nested,
    panel_targets_issue,
    refit_catalogue_build,
    rel_bank,
    rel_issue_grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = fit_routes.ROOT / "target"
K = fit_routes_menu.K


@dataclass(frozen=True, slots=True, eq=False)
class Labels:
    sha256: str
    menu: str
    target: np.ndarray
    indexed: np.ndarray
    family: np.ndarray
    folds: np.ndarray


def binding(menu):
    return dict(
        schema="casmi.discovery.fit.cross-formula.labels.v1",
        menu=menu,
        role="fit",
        owners=fit_projection.OWNERS_SHA,
        keys=isomer_support_issue.BINDING["keys"],
        answers=rel_bank.ANSWER_SHA,
        plan=data.PLAN,
        outside=K,
        producer=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                panel_targets_issue,
                isomer_support_issue,
                refit_catalogue_build,
                panel_nested,
                rel_bank,
                fit_projection,
                fit_routes_menu,
                rel_issue_grade,
            )
        },
        allow_promotion=False,
        allow_evaluation=False,
    )


def load(pin):
    path = ROOT / "receipt.json"
    require(
        ROOT.resolve() == ROOT.absolute()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "target.u8", "families.npz"}
        and all(
            p.is_file() and not p.is_symlink() and not p.stat().st_mode & 0o222 and p.stat().st_nlink == 1
            for p in ROOT.iterdir()
        )
        and data.digest(path) == pin,
        "changed FIT witness",
    )
    doc = json.loads(path.read_bytes())
    menu = doc["binding"]["menu"]
    require(
        doc["binding"] == binding(menu)
        and data.digest(fit_routes_menu.ROOT / "receipt.json") == menu
        and data.digest(ROOT / "target.u8") == doc["target"]
        and data.digest(ROOT / "families.npz") == doc["families"],
        "changed witness ancestry",
    )
    target = np.frombuffer((ROOT / "target.u8").read_bytes(), np.uint8)
    with np.load(ROOT / "families.npz", allow_pickle=False) as f:
        meta = {k: np.frombuffer(f[k].tobytes(), f[k].dtype) for k in f.files}
    require(
        set(meta) == {"family", "folds", "indexed"}
        and all(x.shape == (fit_routes.N,) for x in (target, *meta.values()))
        and (target <= K).all()
        and int((target < K).sum()) == doc["stats"]["found"]
        and meta["indexed"].dtype == np.bool_
        and meta["indexed"].sum() == 69_112
        and np.all((meta["folds"] >= 1) & (meta["folds"] <= 4)),
        "changed witness support",
    )
    return Labels(pin, menu, target, **meta)


def addresses(owners):
    # Source the FIT-only role explicitly. The full TRAIN axis includes a separate
    # role and its molecular keys are not needed here.
    require(
        data.digest(panel_targets_issue.__file__) == isomer_support_issue.SOURCES["panel_targets_issue.py"],
        "foreign physical source",
    )
    names, keys = panel_targets_issue._source(SimpleNamespace(owners=owners, pairs=fit_projection.fit_rows()))
    rows = panel_targets_issue._cached(names, keys)
    words = keys.to_numpy().astype("S14")
    require(data.sha(words) == isomer_support_issue.BINDING["keys"], "wrong metric labels")
    return rows, words


def identify(sid, truth_skeleton, catalogue, words, resolve):
    """A matching skeleton is necessary. It never substitutes for exact metric equality."""
    ii, jj = [], []
    for start in range(0, len(sid), 2048):
        x = sid[start : start + 2048]
        possible = truth_skeleton[start : start + len(x), None] == catalogue[np.maximum(x, 0)]
        i, j = np.nonzero((x >= 0) & possible)
        ii.append(i + start)
        jj.append(j)
    i, j = np.concatenate(ii), np.concatenate(jj)
    rows, inverse = np.unique(sid[i, j], return_inverse=True)
    keys = resolve(rows)
    require(keys.shape == rows.shape and (keys != b"").all(), "unresolved witness")
    keep = words[i] == keys[inverse]
    matched = i[keep]
    require(len(np.unique(matched)) == len(matched), "duplicate metric key")
    target = np.full(len(sid), sid.shape[1], np.uint8)
    target[matched] = j[keep]
    return target, dict(possible=len(i), distinct=len(rows), found=len(matched))


def attach(menu):
    bank, _ = rel_bank.open_bank()
    slots = rel_bank.answers(bank)
    assigned = rel_issue_grade.identify(menu.sid, bank, slots)
    plan = panel_nested.Plan()
    axis = plan._a
    route = axis.assignment[axis.family]
    fit = route != 0
    require(
        plan.sha256 == data.PLAN
        and np.array_equal(menu.owners, bank.owners)
        and np.array_equal(menu.owners, axis.owners[fit])
        and (slots < 0).sum() == 1790,
        "different fitting authority",
    )
    families = dict(indexed=slots >= 0, family=axis.family[fit], folds=route[fit].astype(np.uint8))
    del plan, axis, bank
    physical, words = addresses(menu.owners)
    builder = refit_catalogue_build
    meta = builder.ISO / "meta.json"
    require(data.digest(meta) == builder.META, "changed isomer inventory")
    check_skeleton(json.loads(meta.read_bytes())["skeleton"], "isomers")
    store = DigestStore()
    store.check()
    require((physical >= 0).all() and (physical < len(store)).all(), "invalid metric row")
    truth = store.skeleton[physical]
    skel = builder._read("skel")

    def exact(rows):
        require(np.array_equal(skel[rows], store.skeleton[rows]), "different catalogue digest")
        result, _, cold = builder._keys(rows)
        require(cold == 0, "missing cached metric witness")
        return result

    target, stats = identify(menu.sid, truth, skel, words, exact)
    require((target[assigned < K] == assigned[assigned < K]).all(), "lost a known composition witness")
    stats.update(
        observed_alias=int(((target < K) & (assigned == K)).sum()),
        rescued_absent=int(((target < K) & (slots < 0)).sum()),
        outside=int((target == K).sum()),
    )
    return target, families, stats


def issue(pin, scope):
    require(not ROOT.exists(), "already attached")
    menu = fit_routes_menu.load(pin)
    proof = binding(pin)
    target, families, stats = attach(menu)
    require(binding(pin) == proof, "changed target authority")
    with TemporaryDirectory(dir=fit_routes.ROOT) as tmp:
        stage = Path(tmp)
        target.tofile(stage / "target.u8")
        np.savez(stage / "families.npz", **families)
        doc = dict(
            binding=proof,
            target=data.digest(stage / "target.u8"),
            families=data.digest(stage / "families.npz"),
            stats=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for path in stage.iterdir():
            path.chmod(0o444)
        label_pin = data.digest(receipt)
        stage.rename(ROOT)
    require(np.array_equal(load(label_pin).target, target), "wrong labelled output")
    print("target", label_pin, doc["target"], stats, usage.process(), scope.report(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pin")
    args = cli.parse_args()
    with usage.Scope() as resources:
        issue(args.pin, resources)
