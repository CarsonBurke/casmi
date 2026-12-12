"""Verify scan-aware challenge scores against the original five role contracts."""

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import atom_dynamic_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

source, contest = issue.source, grade.contest


def oxygen_group(owners):
    """Include unreached W1 truths and resolve aliases on the signed owner axis."""
    from scripts.discovery import v13_scalar_audit as audit

    family = audit.hist.ROOT.parent / "ranker_20261121/queries.parquet"
    truth = pl.read_parquet(
        checked(family, "90f17e92e6f2d16b6cdc62c33df03072dbe5e5ccbe5a530d079d455b4b5c88bc"),
        columns=["qid", "truth_key", "truth_formula"],
    )
    panel = audit.align(owners)
    aligned = panel.join(truth, on=["qid", "truth_key"], validate="1:1", maintain_order="left")
    require(aligned.height == panel.height == 845, "unmatched W1 formula")
    counts = map(chem.parse_formula, aligned["truth_formula"])
    return np.array([c.get("N", 0) == 0 and c.get("O", 0) >= 4 for c in counts])


def run(model, pin):
    root = source.directory(model)
    spec = read_receipt(root / "issue.json", pin)
    proof = spec["binding"]
    require(
        spec["deployment_only"] == issue.deployment(model)
        and not spec["allow_evaluation"]
        and not spec["allow_promotion"]
        and proof == issue.binding(model, proof["fit"]),
        "untrusted issue",
    )
    arrays = vars(issue.archive.load(root / "prices.npz", spec["sha256"]))
    require(set(spec["panels"]) == set(arrays) == set(issue.roster(model)), "partial comparison")
    menus = source.axes()
    reports = {}
    for role, tape in arrays.items():
        if role in menus:
            menu = menus[role]
            pos, _ = issue.layout.data.axes(menu)
            result = contest.products(role, menu, pos)
            if role == "w1":
                result[3]["O4_no_N"] = oxygen_group(menu.owners)
        else:
            raw = issue.literal.incumbent(role)
            pos = raw.positions
            result = contest.native(role, raw)
        require(spec["panels"][role] == source.panel_identity(pos, result[-2]), "changed axis")
        if model.NAME in ("nested", "horizon"):
            full, major, delta, match, _, context, _ = tape
            require(
                np.max(np.abs(delta - (full - major))) < 5e-5
                and np.max(np.abs(delta - (match + context))) < 5e-5,
                "nested evidence decomposition",
            )
        report = grade.measure(model, role, tape, pos, *result)
        reports[role] = report
        print(role, report["ci"]["joint - base"], report["changes"]["joint"], flush=True)
    require(proof == issue.binding(model, proof["fit"]), "issuer changed")
    return reports


if __name__ == "__main__":
    model, pin = source.arguments()
    modules = (
        __file__,
        grade.__file__,
        contest.__file__,
        contest.grade.__file__,
        contest.common.__file__,
        contest.local.__file__,
    )
    code = list(map(digest, modules))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = run(model, pin)
    require(code == list(map(digest, modules)), "grade drift")
    issue.archive.publish(
        source.directory(model) / "grade.json",
        scope,
        pin=pin,
        arm=model.NAME,
        code=code,
        semantics=dict(zip(source.names(model), model.UPDATES, strict=True)),
        reports=reports,
        allow_evaluation=False,
        deployment_only=issue.deployment(model),
        allow_promotion=False,
    )
