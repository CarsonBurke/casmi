"""One pinned local development comparison of relation-model arms on complete choices."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

from casmi import _moved
from casmi.eval.replay import require
from casmi.lab.layout import source_path
from casmi.usage import Scope, process
from casmi.v34.receipt import authenticated
from scripts.v33 import physical_correction_judge as paired
from scripts.v33.response_tree import publish
from scripts.v34 import nomination_hold_grid as grid
from scripts.v34 import nomination_hold_judge as measure
from scripts.v34.slate_physics import digest
from scripts.v35 import hold, hold_judge, provenance
from scripts.v35 import hold_hard_checks as checks

ROOT = Path("data/tmp/v35_relation_20261211")
ARMS = ("local", "paired", "recycled")
CONTRASTS = (("recycled", "local"), ("paired", "local"), ("recycled", "paired"))
METRICS = ("rr", "nll", "top1")
STATES = ("correct", "original_partner", "another", "tie")
TIE_RULE = "e0841d56219e3e8865d1aeb92cd53e1788faa644dc5c5411c8135a410751e04c"
FIT_GRID = "016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a"
HELD_GRID = "c803065d25ab3f39a9a60bb64c9da108f39ac8b944888fd40dfc5dd8a799a698"
SCANS, SLOTS, PEAKS = 6408, 29448, 1333790
DRAWS = 4096
# Same historical local scans, identities and components as 37336. Never import its grades.
CENSUS = {
    "ambiguous": (530, 173),
    "clean_ambiguous": (528, 172),
    "clear": (2468, 311),
    "multi": (2998, 312),
    "clean_multi": (2978, 311),
    "near_multi": (226, 87),
    "other_multi": (2772, 311),
    "width4": (1284, 258),
    "width6_8": (962, 109),
    "width10_plus": (752, 39),
    "binary": (3410, 1119),
    "all": (6408, 1190),
}


def cohort(start, raw, component, masks, census=CENSUS):
    """Define difficulty solely by the rounded raw measurement, independent of all predictions."""
    require(raw.shape == (start[-1],) and np.isfinite(raw).all(), "invalid raw measurements")
    hard = checks.gap(start, raw.astype(float)) <= 1.0
    groups = {
        "ambiguous": masks["multi"] & hard,
        "clean_ambiguous": masks["clean_multi"] & hard,
        "clear": masks["multi"] & ~hard,
        **masks,
    }
    require(
        set(groups) == set(census)
        and component.shape == np.diff(start).shape
        and all(m.dtype == bool and m.shape == component.shape for m in groups.values()),
        "changed historical role or strata",
    )
    for key, m in groups.items():
        require(
            (int(m.sum()), len(np.unique(component[m]))) == census[key],
            f"changed population for {key}",
        )
    return groups


def reference():
    """Authenticate the uniform observations against both the verified and reconstructed axes."""
    uniform = provenance.load("held", HELD_GRID)
    roster, d = grid.plan()
    layout = hold._verified()
    start = uniform["start"]
    require(
        all(
            grid.digest(uniform[k]) == layout[k] and np.array_equal(uniform[k], d[k])
            for k in ("start", "candidate", "ion_off")
        )
        and start.shape == (SCANS + 1,)
        and start[-1] == SLOTS
        and uniform["ion_off"][-1] == PEAKS
        and (np.diff(uniform["ion_off"]) > 0).all()
        and uniform["global"].shape == (SLOTS, 4)
        and np.array_equal(d["owner"], np.repeat(np.arange(SCANS), np.diff(start))),
        "misaligned local choices",
    )
    measured = uniform["global"][:, 0].astype(float)
    components, base = hold_judge.masks(start, roster)
    groups = cohort(start, measured, components, base)
    truth = np.flatnonzero(d["owner"] == d["candidate"])
    partner = np.flatnonzero((d["owner"] ^ 1) == d["candidate"])
    return start, truth, partner, measured, components, groups


def _delete_one(x, component):
    """Range of the per-scan mean difference when dropping any one complete component."""
    _, idx, n = np.unique(component, return_inverse=True, return_counts=True)
    if len(n) < 2:
        return None
    leave = (x.sum() - np.bincount(idx, weights=x)) / (x.size - n)
    return [float(leave.min()), float(leave.max())]


def _winner_changes(start, truth, baseline, treatment, before, after, delta, mask):
    changed = np.logical_or.reduceat(baseline != treatment, start[:-1])[mask]
    transition = np.bincount(4 * before[mask] + after[mask], minlength=16).reshape(4, 4)
    credit = delta["top1"]
    return dict(
        winner_set_changed=int(changed.sum()),
        wrong_to_wrong=int((changed & ~(baseline[truth] | treatment[truth])[mask]).sum()),
        top1_rescues=int((credit > 0).sum()),
        top1_harms=int((credit < 0).sum()),
        top1_credit_gained=float(credit.clip(min=0).sum()),
        top1_credit_lost=float(-credit.clip(max=0).sum()),
        rr_gained=float(delta["rr"].clip(min=0).sum()),
        rr_lost=float(-delta["rr"].clip(max=0).sum()),
        transitions=transition.tolist(),
    )


def summarize(start, truth, partner, measured, component, groups, scores, *, draws=DRAWS):
    """Resample whole independent components once per population for all metrics and contrasts."""
    checks.validate(scores, ARMS, start[-1])
    scoped = {**scores, "raw": measured}
    scored = {k: measure.measure(start, truth, partner, x) for k, x in scoped.items()}
    states = {k: hold_judge.transition(start, truth, partner, v[1]) for k, v in scored.items()}
    cells = {}
    for name, mask in groups.items():
        require(
            mask.dtype == bool and mask.shape == truth.shape and mask.any(), "empty or invalid population"
        )
        owners = component[mask]
        means = {k: {m: float(x[mask].mean()) for m, x in f.items()} for k, (f, _) in scored.items()}
        effects, columns = {}, []
        for arm, control in CONTRASTS:
            base, before = scored[control]
            candidate, after = scored[arm]
            delta = {m: candidate[m][mask] - base[m][mask] for m in METRICS}
            effect = _winner_changes(start, truth, before, after, states[control], states[arm], delta, mask)
            effect["rr_delete_one"] = _delete_one(delta["rr"], owners)
            effects[f"{arm}_minus_{control}"] = effect
            columns.extend(delta.values())
        matrix = np.column_stack(columns)
        limits = paired.intervals(matrix, owners, draws=draws)
        estimates = iter(np.column_stack([matrix.mean(0), limits]).tolist())
        for effect in effects.values():
            effect.update({k: next(estimates) for k in METRICS})
        cells[name] = dict(
            queries=int(mask.sum()),
            components=len(np.unique(owners)),
            slots=int(np.diff(start)[mask].sum()),
            scores=means,
            contrasts=effects,
        )
    return cells


# Keep the judge independent of neural imports and GPU evaluation. Exact source
# inventories bind both receipts to the same physical model and numerical path.
FIT_MODULES = (
    "casmi.v35.choice",
    "casmi.v35.relational",
    "scripts.v35.features",
    "scripts.v35.choice_plan",
    "scripts.v35.relation_fit",
    "scripts.v35.train",
    "scripts.v35.choices",
    "scripts.v35.provenance",
    "scripts.v34.nomination",
    "scripts.v34.nomination_grid",
    "scripts.v34.slate_physics",
)
ISSUE_MODULES = (
    "scripts.v35.relation_fit",
    "casmi.v35.relational",
    "scripts.v35.train",
    "scripts.v35.choice_plan",
    "scripts.v35.features",
    "scripts.v35.choices",
    "scripts.v35.provenance",
    "scripts.v35.hold",
    "scripts.v34.nomination_hold_issue",
    "scripts.v34.nomination_hold_grid",
    "scripts.v35.issue",
    "scripts.v35.slates",
    "scripts.v34.slate_physics",
    "scripts.v34.slate_physics_domains",
    "scripts.v34.slate_inputs",
)
JUDGE_MODULES = (
    "scripts.v35.relation_hold",
    "scripts.v35.relation_issue",
    "scripts.v35.hold_judge",
    "scripts.v35.hold_hard_checks",
    "scripts.v34.nomination_hold_judge",
    "scripts.v34.nomination_hold",
    "scripts.v33.physical_correction_judge",
    "scripts.v33.physical_correction_fit",
    "scripts.v33.response_tree",
    "casmi.eval.replay",
    "casmi.eval.transfer",
    "casmi.v34.receipt",
)


def sources():
    base = Path(__file__).resolve().parents[2]
    files = {}
    for name in sorted(set(FIT_MODULES + ISSUE_MODULES + JUDGE_MODULES)):
        files[name] = digest(source_path(name, base))
    require(
        files["scripts.v34.nomination_hold_judge"] == TIE_RULE == digest(Path(measure.__file__))
        and (provenance.HELD, provenance.FIT) == (HELD_GRID, FIT_GRID),
        "changed winner rule or grid",
    )
    return files


def fingerprint(code):
    return hashlib.sha256(json.dumps(code, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _expect(meta, **expected):
    # Preserve the JSON types of flags, counts and numerical assertions.
    for key, value in expected.items():
        require(
            key in meta and json.dumps(meta[key], sort_keys=True) == json.dumps(value, sort_keys=True),
            f"unexpected {key}",
        )


def load(root, issue_sha, fit_sha, code):
    """Check both independently pinned receipts before joining scores to any answers."""
    fit_path = root / "fit/receipt.json"
    fit = json.loads(authenticated(fit_path, fit_sha))
    held = root / "held"
    issue = json.loads(authenticated(held / "receipt.json", issue_sha))
    # An issuer records its modules by `__name__`: a module's current name since the layer layout, its former before
    issue["dependencies"] = {_moved.canonical(k): v for k, v in issue.get("dependencies", {}).items()}
    common = dict(uniform=True, allow_promotion=False, grid_sha=FIT_GRID, arms=list(ARMS))
    _expect(
        fit,
        **common,
        schema="casmi.v35.relation.fit.v1",
        role="fit",
        sources={k.rsplit(".", 1)[1] + ".py": code[k] for k in FIT_MODULES},
        trainer=code["scripts.v35.relation_fit"],
        inputs=code["scripts.v35.choices"],
        epochs=10,
        budget=2048,
        scans=27292,
        slots=139808,
        ions=6403104,
    )
    require(tuple(fit["stats"]) == ARMS, "changed fitted arm roster")
    require(fit["weights"] == digest(fit_path.with_name("weights.pt")), "changed fitted weights")
    _expect(
        issue,
        **common,
        schema="casmi.v35.relation.held.v1",
        role="local_component_zero",
        issuer=code["scripts.v35.relation_issue"],
        dependencies={_moved.canonical(k): code[k] for k in ISSUE_MODULES},
        fit=fit_sha,
        fit_role="fit",
        fit_path=str(fit_path),
        weights=fit["weights"],
        grid=HELD_GRID,
        verification=hold.anonymous.VERIFY_SHA,
        order="canonical",
        canonical="physical-bytes-v1",
        permutations=[False, True],
        weak_order=True,
        max_permutation={k: 0.0 for k in ARMS},
        scans=SCANS,
        instances=SLOTS,
        scored=SLOTS,
        peaks=PEAKS,
        empty=0,
        zero_ion_scans=0,
    )
    require(re.fullmatch("[0-9a-f]{64}", issue.get("canonical_sha256", "")), "invalid physical digest")
    raw = authenticated(held / "scores.npz", issue["scores"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as tape:
        require(tuple(tape.files) == ARMS, "different arm menu or order")
        scores = {k: tape[k] for k in ARMS}
    checks.validate(scores, ARMS, SLOTS)
    return scores, issue


def grade(root, issue_sha, fit_sha, source_sha):
    code = sources()
    require(fingerprint(code) == source_sha, "changed grading dependencies")
    scores, meta = load(root, issue_sha, fit_sha, code)
    cells = summarize(*reference(), scores)
    require(sources() == code, "changed dependencies during comparison")
    return dict(
        schema="casmi.v35.relation.grade.v1",
        allow_promotion=False,
        role=meta["role"],
        arms=list(ARMS),
        fit=fit_sha,
        issued=issue_sha,
        grid=HELD_GRID,
        fit_grid=FIT_GRID,
        weights=meta["weights"],
        scores=meta["scores"],
        canonical_sha256=meta["canonical_sha256"],
        audit=measure.AUDIT,
        verification=hold.anonymous.VERIFY_SHA,
        judge=code["scripts.v35.relation_hold"],
        sources=code,
        source_sha=source_sha,
        primary="ambiguous/recycled_minus_local/rr",
        draws=DRAWS,
        statistics=["per_scan_mean", "component_p025", "component_p975"],
        states=list(STATES),
        transition_order="control row, treatment column",
        cells=cells,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issue_sha")
    parser.add_argument("fit_sha")
    parser.add_argument("source_sha")
    args = parser.parse_args()
    out = ROOT / "held/grade.json"
    require(not out.exists(), "already graded")
    with Scope() as scope:
        report = grade(ROOT, args.issue_sha, args.fit_sha, args.source_sha)
    report.update(usage=process(), scope=scope.report())
    print(json.dumps(dict(sha=publish(out, report), usage=report["usage"], scope=report["scope"])))


if __name__ == "__main__":
    main()
