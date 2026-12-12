"""Train four family-isolated calibration roots beneath the fixed outer FIT split."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.reduction import DupFd
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import fit_prior_train as train
from scripts.discovery import (
    fit_projection,
    isomer_fit,
    panel_ancestry,
    panel_inner,
    panel_nested,
    panel_spectra,
    panel_training,
    rel_issue_release,
    rel_oof,
    transfer_fit,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_fit_prior_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
FOLDS = (1, 2, 3, 4)
DONOR = transfer_fit.PAIR


def structure_parents():
    """Bind the actual 38539 Structure parent protecting each pair."""
    doc = read_receipt(rel_oof.ROOT / "fit.json", rel_issue_release.OOF)
    plan = rel_oof._plan()
    require(
        doc["profile"] is False
        and doc["contract"] == rel_oof._contract(plan)
        and len(doc["fits"]) == len(rel_oof.TEACHERS) == 2,
        "different Structure recipe",
    )
    audit = panel_inner._Audit(plan._a)
    parents = []
    for i, (teacher, fit) in enumerate(zip(rel_oof.TEACHERS, doc["fits"], strict=True)):
        rel_oof._check(fit, plan.fit_rows(teacher))
        parent = panel_ancestry.Parent(**fit["parent"])
        metadata = audit.document(parent)
        declaration = rel_oof._declaration(i)
        require(
            Path(parent.artifact) == declaration["output"]
            and Path(parent.receipt) == declaration["receipt"]
            and metadata["producer"]["file"] == str(parent.receipt) + ".training.json"
            and plan._pin(teacher, metadata["producer"]["sha256"]) == doc["contract"]["pins"][i],
            "changed supervised ancestor",
        )
        plan._check(teacher, metadata, audit)
        parents.append(parent)
    return tuple(parents)


def route(i, folds, family, teacher):
    """Any other donor's search model trained on the very family being predicted."""
    require(
        type(i) is int and i in FOLDS and folds.ndim == 1 and folds.shape == family.shape,
        "invalid scoring role",
    )
    p = DONOR[i]
    require(
        p in FOLDS
        and p != i
        and DONOR[p] == i
        and tuple(teacher) == tuple(sorted((0, i, p)))
        and np.array_equal(np.unique(folds), FOLDS),
        "invalid donor or upstream exposure",
    )
    order = family.argsort()
    require(
        not ((family[order][1:] == family[order][:-1]) & (folds[order][1:] != folds[order][:-1])).any(),
        "family crossed folds",
    )
    return folds == p


def declaration(i, parent):
    return dict(
        transfer_fit.base.declaration(ROOT / f"fold{i}"), producer=DRIVER, parents={"structure": parent}
    )


def split(i):
    # Fold zero is explicitly protected, never actually used for selection.
    return panel_inner.Split(i, 0)


def layout(*, prepare=False):
    plan = panel_nested.Plan()
    axis = plan._a
    keep = axis.assignment[axis.family] != 0
    owners = axis.owners[keep]
    family = axis.family[keep]
    folds = transfer_fit.folds(plan)
    require(
        transfer_fit.FOLD.read_bytes() == folds.tobytes() and data.sha(owners) == fit_projection.OWNERS_SHA,
        "different assignments",
    )
    parents = structure_parents()
    audit = panel_inner._Audit(axis)
    records = []
    source = []
    for i in FOLDS:
        which = next(j for j, t in enumerate(rel_oof.TEACHERS) if i in t)
        use = route(i, folds, family, rel_oof.TEACHERS[which])
        role = plan.rows(DONOR[i])
        require(np.array_equal(np.unique(role[:, 1]), owners[use]), "wrong physical donors")
        fam = family[use]
        side = train.partition(fam)
        decl = declaration(i, parents[which])
        path = decl["roles"]["fit"]
        if prepare:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("xb") as f:
                    f.write(role)
        require(
            not path.is_symlink() and path.stat().st_nlink == 1 and data.digest(path) == data.sha(role),
            "changed calibration rows",
        )
        recipe = panel_training._recipe(**decl)
        audit.check(recipe, split(i))
        seen = audit.inherited(parents[which])
        require(
            not seen[fam].any() and not seen[family[folds == i]].any(), "donor or query in Structure labels"
        )
        records.append(
            dict(
                receiver=i,
                donor=DONOR[i],
                n=int(use.sum()),
                held=int((folds == i).sum()),
                scans=len(role),
                owners=data.sha(owners[use]),
                family=data.sha(fam),
                partition=data.sha(side),
                rows=np.bincount(side).tolist(),
                pairs=data.sha(role),
                structure=which,
                pin=panel_inner.plan_sha256(split=split(i), **decl),
            )
        )
        source.append((decl, role, fam))
    require(sum(r["n"] for r in records) == len(owners) == 70902, "incomplete owner assignment")
    cfg = dict(
        schema="casmi.fit.prior.v1",
        plan=plan.sha256,
        assignment=panel_inner.ASSIGNMENT_SHA,
        source=transfer_fit.contract(),
        oof=rel_issue_release.OOF,
        score_tape=rel_issue_release.TAPE,
        routes=records,
        arms=list(train.ARMS),
        producer=data.digest(DRIVER),
        worker=data.digest(train.__file__),
        inherited_fit_negative_exclusions=True,
        allow_evaluation=False,
        allow_promotion=False,
    )
    return cfg, source, folds


def check(stats, spec):
    require(
        stats["binding"] == spec
        and tuple(stats["models"]) == train.ARMS
        and 0 < stats["active"] <= 4096
        and 0 <= stats["outside"] < spec["n"]
        and [b["donor"] for b in stats["inner"]] == [0, 1]
        and [b["rows"] for b in stats["inner"]] == spec["rows"]
        and [b["calibration"] for b in stats["inner"]] == spec["rows"][::-1],
        "incomplete inner calibration",
    )


def one(job, spec, decl, role, family):
    stats = {}

    def publish(steps):
        data.check_stream(steps, role)

        def write(stream):
            task = job.submit(train.run, decl["roles"]["fit"], family, spec, DupFd(stream.fileno()))
            report = task.result()
            check(report, spec)
            require(report["weight_bytes"] == os.fstat(stream.fileno()).st_size > 0, "incomplete model")
            stats.update(report)

        return write

    parent = panel_inner.fit(
        split=split(spec["receiver"]), expected_plan_sha256=spec["pin"], train=publish, **decl
    )
    print("fitted", spec["receiver"], stats["elapsed_s"], stats["reserved_gib"], flush=True)
    return dict(**stats, parent=parent.reference(), weights=data.digest(parent.artifact))


def run(pin, *, profile):
    start = perf_counter()
    cfg, sources, _ = layout()
    require(isomer_fit.contract_digest(cfg) == pin, "different calibration protocol")
    if profile:
        decl, _, family = sources[0]
        fit = train.run(decl["roles"]["fit"], family, cfg["routes"][0])
        check(fit, cfg["routes"][0])
        fits = [fit]
    else:
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as worker:
            fits = [one(worker, spec, *args) for spec, args in zip(cfg["routes"], sources, strict=True)]
        require(layout()[0] == cfg, "different inputs at publication")
    return dict(contract=cfg, fits=fits, profile=profile, elapsed=perf_counter() - start)


def verify(pin):
    header = ROOT / "fit.json"
    require(ROOT.resolve() == ROOT.absolute(), "substituted donor root")
    doc = read_receipt(header, pin)
    cfg, sources, folds = layout()
    require(
        doc["profile"] is False and cfg == doc["contract"] and len(doc["fits"]) == len(FOLDS),
        "invalid release",
    )
    audit = panel_inner._Audit(panel_inner._allocation())
    parents = {}
    ids = {}
    for s, r, (decl, _, _) in zip(cfg["routes"], doc["fits"], sources, strict=True):
        check(r, s)
        i = s["receiver"]
        key = f"fold{i}"
        parent = panel_ancestry.Parent(**r["parent"])
        path = Path(parent.artifact)
        metadata = audit.document(parent)
        require(
            path == decl["output"]
            and Path(parent.receipt) == decl["receipt"]
            and metadata["producer"]["file"] == str(parent.receipt) + ".training.json"
            and panel_inner._pin(split(i), metadata["producer"]["sha256"]) == s["pin"]
            and set(metadata["roles"]) == {"fit"}
            and metadata["roles"]["fit"]["sha256"] == s["pairs"]
            and metadata["parents"] == {"structure": decl["parents"]["structure"].reference()},
            "wrong fitted producer",
        )
        audit.check(metadata, split(i))
        parents[key] = parent
        ids[i] = panel_ancestry._identity(path)
    hashes = panel_ancestry.verify(parents, **panel_spectra.observed_sources())
    require(
        all(
            hashes[f"fold{i}"] == r["weights"] and ids[i][2] == r["weight_bytes"]
            for i, r in zip(FOLDS, doc["fits"], strict=True)
        ),
        "unverified prior state",
    )
    return doc, folds, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "profile", "fit"))
    p.add_argument("--pin")
    args = p.parse_args()
    with usage.Scope() as scope:
        if args.mode == "plan":
            cfg, _, _ = layout(prepare=True)
            print("pin", isomer_fit.contract_digest(cfg), flush=True)
            print(
                [(k["receiver"], k["donor"], k["rows"]) for k in cfg["routes"]],
                usage.process(),
                scope.report(),
            )
            raise SystemExit
        doc = run(args.pin, profile=args.mode == "profile")
    doc.update(usage=usage.process(), scope=scope.report())
    if args.mode == "profile":
        print(doc["fits"][0], doc["elapsed"], doc["scope"])
    else:
        path = ROOT / "fit.json"
        with path.open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
        print("fit", data.digest(path), doc["elapsed"], doc["usage"], doc["scope"])
