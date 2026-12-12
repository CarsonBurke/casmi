"""Independent fixed-slate likelihood judge for the paired Writer V5 read.

All feature construction precedes access to targets or library partition labels.
Released summaries are aggregate, conditional on upstream development inputs.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import choice_model
from scripts.discovery import system_grade as grade

ROOT = Path("data/tmp/discovery_density_20261211")
MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
SOURCES = ("prior", "free", "native", "repaired")
BLOCKS = {
    "prior": ("prior",),
    "free": ("prior", "free_lift"),
    "native": ("prior", "native_lift"),
    "repaired": ("prior", "repaired_lift"),
    "native_split": ("prior", "free_lift", "native_context"),
    "repaired_split": ("prior", "free_lift", "repaired_context"),
}
PAIRS = [
    *((k, "direct") for k in BLOCKS),
    ("native", "prior"),
    ("free", "prior"),
    ("native", "free"),
    ("repaired", "native"),
    ("repaired_split", "native_split"),
    ("frozen_repair", "native"),
    ("repaired", "frozen_repair"),
]
PRIMARY = "native - direct"


@dataclass(frozen=True)
class Design:
    menu: choice_model.Menu
    single: dict[str, np.ndarray]
    valid: np.ndarray
    changed: np.ndarray


def observed(tape, slots):
    """Use one length and one exact spelling-support mask for every condition."""
    require(tape.keys() == {"length", *SOURCES}, "wrong likelihood conditions")
    n = tape["length"]
    require(n.shape == (slots,) and n.dtype == np.int64 and (n >= 0).all(), "invalid length axis")
    valid = n > 0
    raw = {}
    for key in SOURCES:
        v = tape[key]
        require(
            v.shape == (slots,)
            and v.dtype == np.float32
            and np.array_equal(np.isfinite(v), valid)
            and np.isnan(v[~valid]).all()
            and (v[valid] <= 0).all(),
            f"invalid log probability or support for {key}",
        )
        raw[key] = v.astype(np.float64)
    for k in ("free", "native", "repaired"):
        raw[k + "_lift"] = raw[k] - raw["prior"]
    for k in ("native", "repaired"):
        raw[k + "_context"] = raw[k] - raw["free"]
    return valid, raw


def design(menu, tape):
    """The only new inputs are the candidate likelihoods and their common lengths."""
    start, owner = menu.start, menu.owner
    n = len(owner)
    valid, raw = observed(tape, n)
    require(
        len(start) > 0
        and start[0] == 0
        and (np.diff(np.r_[start, n]) > 0).all()
        and np.array_equal(owner, np.repeat(np.arange(len(start)), np.diff(np.r_[start, n])))
        and menu.x["direct"].shape == (n, 16)
        and menu.outside["direct"].shape == (len(start), 3),
        "incompatible Direct menu",
    )
    single = {**raw, **{k + "_token": v / np.maximum(1, tape["length"]) for k, v in raw.items()}}
    # Index the supported entries before subtracting. An empty group has no origin.
    design_cols = {}
    for k, score in single.items():
        top = np.maximum.reduceat(np.where(valid, score, -np.inf), start)
        v = np.zeros(n)
        v[valid] = 0.5 * np.arcsinh(score[valid] - top[owner[valid]])
        design_cols[k] = v
    x = {"direct": menu.x["direct"]}
    for arm, names in BLOCKS.items():
        block = [design_cols[k + suffix] for k in names for suffix in ("", "_token")]
        x[arm] = np.column_stack([x["direct"], 0.5 * ~valid, *block])
    require(all(np.isfinite(v).all() for v in x.values()), "nonfinite design")
    built = choice_model.Menu(owner, start, x, dict.fromkeys(x, menu.outside["direct"]), menu.fallback)
    changed = valid & (raw["native"] != raw["repaired"])
    return Design(built, single, valid, changed)


def health(d, truth):
    def describe(x):
        x = x[d.valid]
        return np.quantile(x, [0, 0.01, 0.5, 0.99, 1]).tolist() if len(x) else []

    start = d.menu.start
    n = np.add.reduceat(d.valid.astype(int), start)
    return dict(
        slots=len(d.valid),
        unsupported=int((~d.valid).sum()),
        owners_unsupported=int((n == 0).sum()),
        owners_incomplete=int(np.logical_or.reduceat(~d.valid, start).sum()),
        truths_unsupported=int((truth & ~d.valid).sum()),
        changed_slots=int(d.changed.sum()),
        changed_owners=int(np.logical_or.reduceat(d.changed, start).sum()),
        changed_truths=int((truth & d.changed).sum()),
        quantiles={k: describe(v) for k, v in d.single.items()},
        repair_minus_native=describe(d.single["repaired"] - d.single["native"]),
    )


def formula_mask(menu, truth, formula_id):
    """Diagnostic only. Compare to the retained truth's declared formula, by owner."""
    require(
        truth.shape == formula_id.shape == menu.owner.shape
        and truth.dtype == bool
        and formula_id.dtype == np.int64
        and (formula_id >= 0).all()
        and (np.add.reduceat(truth.astype(int), menu.start) <= 1).all(),
        "wrong formula axis or multiple answers",
    )
    target = np.maximum.reduceat(np.where(truth, formula_id, -1), menu.start)
    return formula_id == target[menu.owner]


@dataclass(frozen=True)
class Credit:
    rr: np.ndarray
    same: np.ndarray
    first: np.ndarray
    paid: np.ndarray


def credit(menu, truth, same, scores):
    """Exclude unsupported spellings from standalone rank. Missing answers still pay zero."""
    require(scores.shape == same.shape == truth.shape and not np.isinf(scores).any(), "invalid score")
    best = np.maximum.reduceat(np.where(truth & np.isfinite(scores), scores, -np.inf), menu.start)
    present = np.isfinite(best)
    above, tied = metric.place(scores, best[menu.owner])

    def count(mask):
        return np.add.reduceat((mask & ~truth).astype(int), menu.start)

    better, equal = count(above), count(tied)
    return Credit(
        rr=metric.expected_rr(better, equal) * present,
        same=metric.expected_rr(count(above & same), count(tied & same)) * present,
        first=(present & (better == 0)) / (1 + equal),
        paid=present * np.clip((metric.MAX_RANK - better) / (1 + equal), 0, 1),
    )


def contrast(new, old, use):
    def gross(a, b):
        change = a[use] - b[use]
        return dict(
            saved=float(np.maximum(change, 0).sum()),
            lost=float(np.maximum(-change, 0).sum()),
        )

    delta = new.rr[use] - old.rr[use]
    return dict(
        wins=int((delta > 0).sum()),
        harms=int((delta < 0).sum()),
        rr=gross(new.rr, old.rr),
        first=gross(new.first, old.first),
        paid=gross(new.paid, old.paid),
        same_delta=float((new.same[use] - old.same[use]).mean()),
    )


def summary(credits, cells, active):
    def mean(x, use):
        return dict(
            rr=float(x.rr[use].mean()),
            same=float(x.same[use].mean()),
            first=float(x.first[use].sum()),
            paid=float(x.paid[use].sum()),
        )

    return {
        name: {k: mean(x, mask & active) for k, x in credits.items()}
        for name, mask in cells.items()
        if (mask & active).any()
    }


def check_splits(old, new, axis, group, active):
    """Reproduce the archived receiving sets and train/eval exclusion counts."""
    require(set(old) == set(new) == {str(k) for k in np.unique(axis[active])}, "different fold keys")
    for label in np.unique(axis[active]):
        held = (axis == label) & active
        train = active & ~np.isin(group, group[held])
        counts = dict(train=train.sum(), test=held.sum(), purged=(active & ~train & ~held).sum())
        require(
            train.any()
            and not (train & held).any()
            and all(old[str(label)][k] == new[str(label)][k] == v for k, v in counts.items()),
            "changed training population",
        )


def fit(d, truth, same, group, axis, active, historical):
    """Issue predictions exactly once per owner under its family-disjoint fit."""
    from scripts.discovery.choice_attribution import reconstruct

    menu = d.menu
    rr, fits = choice_model.crossfit(menu, truth, group, axis, active, arms=tuple(BLOCKS))
    check_splits(historical, fits, axis, group, active)
    direct = reconstruct(menu, axis, historical, "direct")
    result = {"direct": credit(menu, truth, same, direct)}
    for k in BLOCKS:
        score = reconstruct(menu, axis, fits, k)
        result[k] = credit(menu, truth, same, score)
        np.testing.assert_allclose(result[k].rr[active], rr[k], rtol=0, atol=1e-12)
    # Keep the original native coefficients, including the prices on Direct columns.
    frozen = {k: {"weights": {"repaired": v["weights"]["native"]}} for k, v in fits.items()}
    fixed = reconstruct(menu, axis, frozen, "repaired")
    result["frozen_repair"] = credit(menu, truth, same, fixed)
    unaffected = ~np.logical_or.reduceat(d.changed, menu.start)
    require(
        np.array_equal(result["native"].rr[unaffected], result["frozen_repair"].rr[unaffected]),
        "repair affected unmodified slates under frozen coefficients",
    )
    return direct, result, fits


POPULATION = "e9da17c57ad96fd5e098abe50353657575019383265ec86dd1242a79df7ce8a1"
CHECKPOINT = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
LENGTH_WITH_BOS = "301e7a5c5157b1760f2d65e9ea78e039ddbfa332cf4ff78aaff752e4943bbeea"


def verify_token_axis(n):
    # The independent 37707 projection includes BOS. One unpredicted BOS
    # precedes each supported spelling, including its predicted EOS.
    require(
        n.shape == (34615,)
        and n.dtype == np.int64
        and (n > 0).sum() == 34454
        and n.sum() == 1883435
        and grade.sha((n + (n > 0)).tobytes()) == LENGTH_WITH_BOS,
        "target count, BOS convention or spelling support differs from 37707",
    )


def read(sha):
    """Authenticate the producer and its complete score tape. No picker or fallback files."""
    meta = json.loads(grade.verified_bytes(ROOT / "receipt.json", sha), object_pairs_hook=grade.unique)
    require(
        meta["schema"] == "casmi.discovery.density.v1"
        and meta["allow_promotion"] is False
        and meta["slots"] == grade.SLOTS
        and meta["raw_manifest"] == MANIFEST
        and meta["checkpoint"] == CHECKPOINT,
        "different density inputs",
    )
    checked(Path(__file__).parents[1].joinpath("density/__init__.py"), meta["code"])
    with np.load(checked(ROOT / "scores.npz", meta["scores"]), allow_pickle=False) as source:
        require(len(source.files) == len(set(source.files)), "duplicate likelihood field")
        return dict(source), meta


def evaluate(d, truth, family, axes, active, cells, old, keys, order, same, singles):
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    results = {}
    coefficients = {}
    comparisons = []
    for split, axis in axes.items():
        direct, credits, fits = fit(d, truth, same, family, axis, active, old["fits"][split])
        if order is not None:
            expected = "direct" if split == "panel" else "direct_library"
            require(np.array_equal(grade.order(d.menu.start, keys, direct), order[expected]), "Direct order")
        coefficients[split] = fits
        results.update({f"{split}/{k}": v for k, v in credits.items()})
        comparisons.extend((f"{split}/{a}", f"{split}/{b}") for a, b in PAIRS)
    paired = grade.intervals(
        family[active], views, {k: v.rr[active] for k, v in results.items()}, comparisons
    )
    for label, published in old["scores"].items():
        for split, control in (("panel", "direct"), ("libraries", "transfer_direct")):
            name = f"{split}/direct"
            if label == "v13cond":
                # The 36169 control includes an extra mixture. Reconstruct it solely
                # from the registered exact-panel cells to check that control too.
                current = 0.85 * paired["scores"]["v13_C1C2"][name] + 0.15 * paired["scores"]["v13_C3"][name]
            else:
                current = paired["scores"][label][name]
            require(abs(current - published[control]) < 1e-12, f"control drift on {label}/{split}")
    changes = {
        f"{a} - {b}": {k: contrast(results[a], results[b], cells[k] & active) for k in views}
        for a, b in comparisons
    }
    return dict(
        paired=paired,
        changes=changes,
        summary=summary({**results, **singles}, cells, active),
        fits=coefficients,
    )


def run(sha):
    from scripts.discovery import anchor, choice, choice_attribution, free_pricing, system_reach
    from scripts.v34 import slate_prior

    checked(Path(free_pricing.__file__), POPULATION)
    tape, meta = read(sha)
    verify_token_axis(tape["length"])
    ids, keys, menu = choice.numerical_menu()
    require(
        len(ids) == 845
        and len(keys) == 34615
        and choice.choice_observations.slot_hash(ids.gather(menu.owner), keys) == grade.SLOTS,
        "changed candidate slot order",
    )
    d = design(menu, tape)
    del menu, tape
    prior = slate_prior.load(grade.PRIOR)
    require(
        np.array_equal(d.menu.owner, prior["owner"])
        and np.array_equal(d.menu.start, prior["start"])
        and np.array_equal(d.menu.x["direct"][:, :6], prior["origin"]),
        "formula slots changed",
    )
    formula = prior["formula_id"]
    del prior
    # No answer-dependent value goes into any of the menu designs.
    old, _ = anchor.controls()
    _, source_uid, order = grade.read_release(system_reach.POLICY)
    require(np.array_equal(ids, source_uid), "changed incumbent owner order")
    _, truth, group, axes, active, cells = free_pricing.population(ids, keys, d.menu)
    same = formula_mask(d.menu, truth, formula)
    changed = np.logical_or.reduceat(d.changed, d.menu.start)
    cells.update(
        all_supported=np.logical_and.reduceat(d.valid, d.menu.start),
        repair_changed=changed,
        repair_unchanged=~changed,
        changed_c3=changed & cells["c3"],
        changed_members=changed & cells["v13_C1C2"],
    )
    singles = {f"spelling/{k}": credit(d.menu, truth, same, v) for k, v in d.single.items()}
    report = {
        mode: evaluate(
            d,
            truth,
            group,
            axes,
            use,
            cells,
            old[mode],
            keys,
            order if mode == "full" else None,
            same,
            singles,
        )
        for mode, use in active.items()
    }
    primary = report["refit"]["paired"]["contrasts"]["libraries/native - libraries/direct"]["exact"]
    return dict(
        schema="casmi.discovery.density-grade.v1",
        allow_promotion=False,
        primary=primary,
        health=health(d, truth),
        reports=report,
        blocks=BLOCKS,
        bindings=dict(
            receipt=sha,
            checkpoint=meta["checkpoint"],
            producer=meta["code"],
            scores=meta["scores"],
            slots=grade.SLOTS,
            length_with_bos=LENGTH_WITH_BOS,
            controls=choice_attribution.PRIMARY,
            prices=system_reach.POLICY,
            population=POPULATION,
            prior=grade.PRIOR,
            contacts=choice.audit.MASK,
            judge=grade.sha(Path(__file__).read_bytes()),
            bootstrap=grade.sha(Path(grade.__file__).read_bytes()),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, help="Frozen density receipt digest")
    sha = parser.parse_args().sha
    require(re.fullmatch("[0-9a-f]{64}", sha), "invalid receipt digest")
    path = ROOT / f"grade_{sha}.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        report = run(sha)
    report.update(usage=usage.process(), scope=scope.report())
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(path, grade.sha(path.read_bytes()), report["usage"], report["primary"])
    primary = report["reports"]["refit"]["paired"]
    for label in ("exact", "v13_C1C2", "c3", "NP97", "masked_e180", "writer_only"):
        print(label, {k: v for k, v in primary["scores"][label].items() if k.startswith("libraries/")})


if __name__ == "__main__":
    main()
