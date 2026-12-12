"""Evaluate registration evidence only on the four exposed, signed competitions."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import peak_reprice
from scripts.discovery import list_calibration_grade as raw
from scripts.discovery import retrieval_free_grade as replay
from scripts.discovery import source_selection_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha

ROOT, io, ARMS = issue.ROOT, issue.io, issue.ARMS
PIN = "3961c53fa111b2a6a3ba2d43481e4df6da25b1db3bf8f3543c8b06e8a22f0f67"
GENERATION = "97f3a560df26ba15b09278af882428b112a69a7eab8eb900a2bad582ec00d787"
REPLAY = "cf5a3a09ba5acca039c1df751d0436812e3a1b23c345eccb229a4a12c21f616e"
PAIRS = [(k, "v13") for k in ARMS] + [("expanded", "registration")]


def release(panel):
    doc = json.loads(checked(ROOT / "issue.json", PIN).read_bytes())
    require(
        not doc["promotion"]
        and doc["source"] == digest(issue.__file__)
        and tuple(doc["arms"]) == ARMS
        and doc["fit"] == issue.PIN
        and doc["controls"] == issue.data.fit.ISSUE,
        "changed lock",
    )
    report = doc["reports"][panel]
    tape = io.load(ROOT / (panel + ".npz"), report["payload"])
    require(
        all(np.isfinite(getattr(tape, k)).all() and not getattr(tape, k)[~tape.active].any() for k in ARMS),
        "unauthorized evidence",
    )
    if panel != "prospective":
        require(sha(issue.data.axes(panel).hash_rows().to_numpy()) == report["binding"], "changed proposal")
    return tape, doc


def controls(panel, active, slots):
    if panel != "w1":
        return 0
    ids, *_ = issue.data.archive.axes()
    y = replay.v13_scalar_audit.align(ids)
    hidden = y.filter(y["masked_c3"])["truth_key"]
    positions = slots["mk"].is_in(hidden.implode()).fill_null(False).to_numpy()
    require(len(hidden) == 238 and not active[positions].any(), "restored globally masked identity")
    return int(positions.sum())


def replay_slots(panel, tape, doc):
    archived = replay.issue.read(panel, GENERATION, REPLAY)
    slots, z, outcome, family, masks, member = replay.panel(panel, archived)
    require(
        issue.data.binding(slots) == doc["axes"][panel] and not (tape.active & ~member).any(),
        "crossed source",
    )
    masked = controls(panel, tape.active, slots)
    positions = replay.source_positions(slots, z, tape.active)
    anchor = positions.adjust(np.zeros_like(z), 0)
    base = outcome(z)
    require(np.array_equal(outcome(anchor), base), "wrong reference order")
    values = dict(v13=base)
    movements = {}
    for k in ARMS:
        order = positions.adjust(getattr(tape, k), 1.0)
        changed = order != anchor
        require(not changed[~tape.active].any(), "moved unlisted, masked or missing slot")
        new = values[k] = outcome(order)
        movements[k] = dict(
            moved_slots=int(changed.sum()),
            wins=int((new > base).sum()),
            losses=int((new < base).sum()),
            firsts=int((new == 1).sum()),
        )
    if panel == "w1":
        report = replay.system_grade.intervals(family, masks, values, PAIRS)
        cell = "exact"
    else:
        report = dict(scores={}, counts={}, contrasts={f"{a} - {b}": {} for a, b in PAIRS})
        for cell_name, selected in masks.items():
            effects = np.column_stack([(values[a] - values[b])[selected] for a, b in PAIRS])
            point, band = replay.round_grade.intervals(family[selected], effects[:, :, None])
            report["scores"][cell_name] = {k: float(v[selected].mean()) for k, v in values.items()}
            report["counts"][cell_name] = dict(
                n=int(selected.sum()), families=len(np.unique(family[selected]))
            )
            for i, (a, b) in enumerate(PAIRS):
                report["contrasts"][f"{a} - {b}"][cell_name] = dict(
                    delta=float(effects[:, i].mean()),
                    ci95=point[i, 0].tolist(),
                    simultaneous95=band[i, 0].tolist(),
                )
        cell = "all"
    print(panel, report["scores"][cell], report["contrasts"]["registration - v13"][cell], flush=True)
    return dict(
        summary=report,
        masked=masked,
        movements=movements,
        replay=REPLAY,
        reference=digest(replay.__file__),
        payload=io.save(ROOT / (panel + "_credits.npz"), **values),
    )


def prospective(tape, doc):
    role = "prospective"
    b = raw.benchmark
    db, x, p = issue.data.joint.sealed(role, doc["controls"])
    require(sha(db.sid) == doc["axes"][role] and np.array_equal(tape.active, db.sid >= 0), "changed raw axis")
    controls = {"db": p.db, "external": p.external}
    prices = controls.copy()
    pairs = []
    for ref, old in controls.items():
        for k in ARMS:
            y = old.copy()
            y[:, :128] = peak_reprice.reprice(y[:, :128], p.group[:, :128], getattr(tape, k))
            prices[k + "_" + ref] = y
            pairs.append((k + "_" + ref, ref))
        pairs.append(("expanded_" + ref, "registration_" + ref))
    root = b.ROOT / role
    previous = json.loads(
        checked(root / "joint_grade.json", raw.peak_duplex_grade.CONTROL[role]).read_bytes()
    )
    old = io.load(root / "joint_grades.npz", previous["payload"])
    _, y, sk, keys = b.dbgrade.benchmark(role, db)
    hits, match = b.previous.target(db, x, sk, keys)
    require(
        sha(y["family"]) == previous["family"]
        and sha(db.owners) == previous["owners"]
        and sha(keys) == previous["truth"]
        and match == previous["match"]
        and previous["pin"] == doc["controls"],
        "raw witness mismatch",
    )
    y.update(known=b.previous.composition(y["known"], p.formula), mask_db_retained=hits[:, :128].any(1))
    summary, arrays = b.judge.summarize(role, y, p.group, hits, prices.items(), pairs)
    effects, means = {}, {}
    for ref, original in controls.items():
        a = summary["arms"].index(ref)
        c = previous["summary"]["arms"].index(ref)
        require(np.array_equal(arrays["credits"][a], old.credits[c]), "different baseline")
        keep, initial = raw.costs(original, hits, p.group)
        losses = {ref: initial}
        for arm in ARMS:
            k = arm + "_" + ref
            u, v = raw.costs(prices[k], hits, p.group)
            require(
                np.array_equal(keep, u)
                and np.allclose(v[1], initial[1], rtol=0, atol=1e-10)
                and np.array_equal(prices[k][:, 128:], original[:, 128:]),
                "moved source or formula",
            )
            losses[k] = v
        effects[ref] = raw.observed_objective_grade.intervals(
            y["family"], keep, losses, [(a, b) for a, b in pairs if a in losses and b in losses]
        )
        means.update({k: float(v[0, keep].mean()) for k, v in losses.items()})
    print(role, summary["points"], summary["confidence"]["registration_external - external"], flush=True)
    return dict(
        summary=summary,
        likelihood=effects,
        nll=means,
        reference=raw.peak_duplex_grade.CONTROL[role],
        payload=io.save(ROOT / (role + "_credits.npz"), **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=issue.PANELS)
    name = parser.parse_args().panel
    with usage.Scope() as scope, threadpool_limits(limits=1):
        tape, doc = release(name)
        result = prospective(tape, doc) if name == "prospective" else replay_slots(name, tape, doc)
        io.publish(ROOT / (name + "_grade.json"), scope, issue=PIN, program=digest(__file__), **result)
