"""Cumulative development comparison of every sealed posterior score tape.

Run under cpujob with python -m scripts.posterior.leaderboard. There are no
menu, subgroup or seed options. Prior interventions challenge eligible outputs
but never become selectable models. All inference conditions on this menu.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import binom

from casmi.eval.replay import Judge, require, roster
from casmi.eval.screen import ANCHOR_SHA, anchors
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.posterior import domains, selection
from scripts.posterior.prepare import CANON, INPUTS, SPLIT, TEST, digest
from scripts.posterior.protocol import (
    GROUP_INPUTS,
    STUDIES,
    TENSORS,
    bind_slots,
    verify_group_inputs,
    verify_inputs,
    verify_run,
)
from scripts.posterior.quarantine import donor_exposures
from scripts.posterior.repair import verify_repair

RUNS = {
    **selection.RELEASES,
    "signed": ("signed", domains.SIGNED_SHA),
    "groups": ("groups", "b00fb1e5c631ff58bd3c2b62e1a4c58ffcc7b88e6d8fba58454382a65f8b4ac5"),
    "repaired": ("groups", "362f9fd5a041d0661819281fccd515013afeef05eebf4701a15b714c48dc6c18"),
}
PENDING = ()
CONTROL = "fit/source_open"
HEADLINE = ("exact", "v13_C1", "v13_C2", "c3")
DRAWS = selection.DRAWS


def _census(root: Path) -> dict:
    """An unexpected fit cannot quietly disappear from the multiplicity count."""
    present = {
        str(p.parent.relative_to(root))
        for file in ("train.json", "scores.npz", "report.json")
        for p in root.rglob(file)
    }
    unknown = present - RUNS.keys() - set(PENDING)
    require(not unknown, f"unregistered posterior run(s): {sorted(unknown)}")
    for folder in RUNS:
        require((root / folder / "train.json").is_file(), f"missing registered fit {folder}")
    pending = {}
    for folder in PENDING:
        run = root / folder
        require(not (run / "train.json").exists(), f"pin sealed {folder} fit before grading")
        pending[folder] = "unsealed" if run.exists() else "pending"
    return pending


def _readback(path, meta, train_sha, expected):
    """Check independently computed exact scores against a linked external grade if present."""
    if not path.exists():
        return None
    raw = path.read_bytes()
    report = json.loads(raw)
    require(
        report["fit_sha256"] == train_sha
        and report["receipt"] == selection.PREP
        and report["artifacts"] == meta["artifacts"]
        and report["allow_promotion"] is False,
        "unbound external grade",
    )
    scores = report["scores"]["exact"]
    require(
        all(k in scores and abs(v - scores[k]) < 1e-12 for k, v in expected.items()),
        "external exact grades disagree",
    )
    return hashlib.sha256(raw).hexdigest()


def _layout(ledger, judge, slots, questions):
    """Prove compact slots stand for exactly one (query, canonical key) each."""
    rep = ledger["representative"].to_numpy()
    bind_slots(slots, questions, rep, judge.starts)
    ids = ledger.select("uid", "mk")
    require(
        ids.equals(ids[rep]) and ids.n_unique() == len(slots),
        "representative merges unrelated keys or retains aliases",
    )
    starts = np.searchsorted(slots, judge.starts)
    return starts, judge.truth[slots]


def _arm(tape, name, outside, slots, questions):
    """Fingerprint all output bytes before collapsing repeats. Equal MRR is insufficient."""
    h = hashlib.sha256()
    scores = {}
    for suffix in ("", "_clear", "_evidence", *(("_miss", "_clear_miss") if outside else ())):
        x = tape[name + suffix]
        miss = suffix.endswith("_miss")
        require(
            x.shape == (questions.shape if miss else slots.shape)
            and np.issubdtype(x.dtype, np.floating)
            and np.isfinite(x).all(),
            f"malformed {name + suffix}",
        )
        if miss:
            require(((x >= 0) & (x <= 1)).all(), "invalid outside probability")
        else:
            scores[suffix] = x
        h.update(repr((suffix, x.dtype.str, x.shape)).encode())
        h.update(memoryview(np.ascontiguousarray(x)))
    return scores, h.hexdigest()


def _tapes(root, ledger, judge, cells):
    runs, choices, aliases, seen = {}, {}, {}, {}
    receipt = selection.PREP
    verify_group_inputs(root, receipt)
    for name, sha in GROUP_INPUTS.items():
        checked(root / "group_inputs" / name, sha)
    slots = ledger["representative"].unique().sort().to_numpy()
    starts, truth = _layout(ledger, judge, slots, judge.starts)
    for folder, (study, sha) in RUNS.items():
        run = root / folder
        checked(run / "train.json", sha)
        meta = verify_repair(run, receipt) if folder == "repaired" else verify_run(run, receipt)
        arms = STUDIES[study]
        require(
            meta.get("study", "factorial") == study and set(meta["arms"]) == arms.keys(),
            "wrong study or incomplete arm registry",
        )
        exact, hashes = {}, {}
        with np.load(run / "scores.npz", allow_pickle=False) as z:
            require(
                np.array_equal(z["slots"], slots) and np.array_equal(z["questions"], judge.starts),
                "slot or question order changed",
            )
            fields = {"slots", "questions"}
            for arm, flags in arms.items():
                name = f"{folder}/{arm}"
                outputs, fingerprint = _arm(z, arm, flags[1], slots, judge.starts)
                fields.update(arm + s for s in outputs)
                if flags[1]:
                    fields.update((arm + "_miss", arm + "_clear_miss"))
                hashes[arm] = fingerprint
                canonical = seen.setdefault(fingerprint, name)
                aliases[name] = canonical
                rr = {}
                for suffix, x in outputs.items():
                    y = np.nan_to_num(grouped_rr(starts, truth, x), nan=0)
                    exact[arm + suffix] = selection._mix(y[cells["v13_C1C2"]].mean(), y[cells["c3"]].mean())
                    rr[suffix] = y
                if canonical == name:
                    choices[name] = (rr[""], rr["_clear"])
            require(len(z.files) == len(fields) and set(z.files) == fields, "unexpected score archive fields")
        grade = _readback(run / "report.json", meta, sha, exact)
        runs[folder] = dict(
            study=study,
            n_train=meta["n_train"],
            quarantine_sha256=meta.get("quarantine_sha256"),
            train_sha256=sha,
            scores_sha256=meta["artifacts"]["scores.npz"],
            report_sha256=grade,
            output_sha256=hashes,
        )
    return runs, choices, aliases


def _panel(data, root):
    _, receipt = verify_inputs(root)
    require(receipt == selection.PREP, "changed canonical preparation")
    for name, sha in TENSORS.items():
        checked(root / name, sha)
    panel, cells = roster(data)
    raw = (
        pl.read_parquet(
            checked(data / "tmp" / CANON, INPUTS[CANON]),
            columns=[
                "uid",
                "metric_key",
                "mk",
                "is_alt_precursor_hyp",
                "score",
                "is_truth",
                "is_true",
                "is_c3",
            ],
        )
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .sort("uid", "metric_key")
    )
    judge = Judge.build(panel, raw)
    ledger = pl.read_parquet(root / "rows.parquet").rename({"query_id": "uid"})
    require(
        ledger.select("uid", "metric_key").equals(judge.ids)
        and ledger["mk"].equals(raw["mk"])
        and np.array_equal(ledger["slot"].to_numpy(), np.arange(raw.height))
        and np.array_equal(judge.truth, raw["is_truth"].to_numpy()),
        "candidate ledger or canonical answer changed",
    )
    v32 = anchors(data, panel)["v32"]
    require(np.allclose(judge.rr(raw["score"].to_numpy()), v32, atol=1e-7, rtol=0), "v32 mismatch")
    misses = ~np.logical_or.reduceat(judge.truth, judge.starts)
    masked = cells["c3"]
    path = f"{SPLIT}/{TEST}/panel_meta.json"
    meta = json.loads(checked(data / "tmp" / path, INPUTS[path]).read_bytes())
    ids = panel.filter(pl.Series(masked))["uid"].to_list()
    require(set(ids) == {u for u, v in meta["uid_is_c3_query"].items() if v}, "different masked population")
    pools = donor_exposures(meta, ids)
    catalogue = masked & np.logical_or.reduceat(judge.truth & (raw["is_c3"].to_numpy() == 0), judge.starts)
    issues = catalogue | np.isin(panel["uid"].to_numpy(), [u for p in pools.values() for u in p["hits"]])
    if issues.any():
        cells["masked_unexposed"] = masked & ~issues
    diff = raw["is_true"].to_numpy() != judge.truth
    audit = dict(
        alias_rows=raw.height - ledger["representative"].n_unique(),
        changed_legacy_labels=int(diff.sum()),
        masked_changed_questions=int((masked & np.logical_or.reduceat(diff, judge.starts)).sum()),
        masked_catalogue_truths=panel.filter(pl.Series(catalogue))["uid"].to_list(),
        masked_donors=pools,
        masked_exposed_uids=panel.filter(pl.Series(issues))["uid"].to_list(),
        member_misses=int((misses & cells["v13_C1C2"]).sum()),
        masked_misses=int((misses & masked).sum()),
    )
    frame, qids = domains._design(data, panel, cells)
    families = frame["family"].to_numpy()[qids]
    require(len(np.unique(families)) == 581, "changed family closure")
    return ledger, judge, families, cells, v32, audit


def _metrics(groups, cells, values, weights):
    """Yield one statistic at a time. Resample complete chemistry families jointly."""

    def draw(key):
        mask = cells[key]
        require(mask.shape == groups.shape and mask.dtype == bool and mask.any(), f"invalid {key} mask")
        ids, local = np.unique(groups[mask], return_inverse=True)
        block = np.zeros((len(ids), values.shape[1] + 1))
        np.add.at(block, local, np.c_[values[mask], np.ones(len(local))])
        return selection._mean(np.vstack([block.sum(0), weights[:, ids] @ block]))

    member, masked = draw("v13_C1C2"), draw("c3")
    yield "exact", selection._mix(member, masked)
    yield "v13_C1C2", member
    yield "c3", masked
    for key in cells:
        if key in ("v13_C1C2", "c3"):
            continue
        x = draw(key)
        yield key, x
        if key == "masked_unexposed":
            yield "exact_unexposed", selection._mix(member, x)


def _contrasts(names, aliases):
    """Index standard and paired cleared outputs followed by unchanged archived v32."""
    n = len(names)
    source = names.index(CONTROL)
    for i, name in enumerate(names):
        for offset, regime in ((0, "full"), (n, "cleared")):
            yield (name, regime, "v32"), i + offset, 2 * n
            yield (name, regime, "source_open"), i + offset, source + offset
            for original, output in aliases.items():
                if output == name:
                    study = original.split("/")[0]
                    paired = names.index(aliases[f"{study}/source_open"])
                    if paired != source:
                        yield (name, regime, study + "_control"), i + offset, paired + offset


def compare(families, cells, choices, aliases, v32, *, draws=DRAWS):
    """Joint max statistic for the headline menu and for the full sensitivity menu."""
    names = list(choices)
    values = np.column_stack([*(choices[k][j] for j in (0, 1) for k in names), v32]).astype(float)
    require(len(values) == len(families) and np.all((values >= 0) & (values <= 1)), "invalid paired scores")
    require(
        np.all(cells["v13_C1C2"] ^ cells["c3"])
        and np.array_equal(cells["v13_C1"].astype(int) + cells["v13_C2"], cells["v13_C1C2"]),
        "inconsistent exact population",
    )
    _, groups = np.unique(families, return_inverse=True)
    n = int(groups.max()) + 1
    weights = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    tests = list(_contrasts(names, aliases))
    left = [i for _, i, _ in tests]
    right = [j for _, _, j in tests]
    primary = [k for k, ((_, r, b), _, _) in enumerate(tests) if r == "full" and b in ("v32", "source_open")]
    board = {name: {"full": {}, "cleared": {}} for name in names}
    joint = np.zeros(draws)
    active, tested = 0, 0
    for key, means in _metrics(groups, cells, values, weights):
        gain = means[:, left] - means[:, right]
        delta = gain[0]
        noise = gain[1:] - delta
        se = noise.std(axis=0, ddof=1)
        se[se < 1e-14] = 0
        z = np.divide(abs(noise), se, out=np.zeros_like(noise), where=se > 0)
        joint = np.maximum(joint, z.max(1))
        active += int(np.count_nonzero(se))
        tested += len(se)
        if key == "exact":
            headline = float(np.quantile(z[:, primary].max(1), 0.95))
        for k, ((name, regime, ref), i, _) in enumerate(tests):
            cell = board[name][regime].setdefault(key, {"score": float(means[0, i])})
            rec = {"delta": float(delta[k]), "se": float(se[k])}
            if key == "exact" and k in primary:
                rec["headline95"] = [float(delta[k] + sign * headline * se[k]) for sign in (-1, 1)]
            cell[ref] = rec
    critical = float(np.quantile(joint, 0.95))
    # Finite-draw sensitivity of the joint cutoff at the estimated standard errors.
    lo, hi = binom.interval(0.95, draws, 0.95)
    bracket = np.sort(joint)[[max(int(lo) - 1, 0), min(int(hi), draws - 1)]]
    positives = {}
    for name, candidate in board.items():
        for mode, regime in candidate.items():
            for key, cell in regime.items():
                for ref, rec in cell.items():
                    if ref != "score":
                        rec["joint95"] = [rec["delta"] + s * critical * rec["se"] for s in (-1, 1)]
                        if rec["joint95"][0] > 0:
                            label = f"{mode}/{key}/{ref}"
                            pos = positives.setdefault(label, dict(positive=[], at_upper_critical=[]))
                            pos["positive"].append(name)
                            if rec["delta"] > bracket[1] * rec["se"]:
                                pos["at_upper_critical"].append(name)
    return dict(
        n_families=n,
        n_by_cell={k: int(mask.sum()) for k, mask in cells.items()},
        draws=draws,
        headline_critical95=headline,
        joint_critical95=critical,
        joint_critical_rank_sensitivity=bracket.tolist(),
        joint_positive=positives,
        joint_tests=tested,
        nonconstant_tests=active,
        candidates=board,
        summary=_summary(board),
    )


def _summary(board):
    trials = [name for name in board if name != CONTROL]

    def envelope(keys, comparisons, ci="joint95"):
        # Simultaneous coordinate coverage implies coverage of each minimum and maximum.
        floors = {}
        for name in trials:
            records = [board[name][m][k][ref] for m, ref in comparisons for k in keys]
            floors[name] = [
                min(r[ci][0] for r in records),
                min(r["delta"] for r in records),
                min(r[ci][1] for r in records),
            ]
        return dict(
            positive_points=[name for name, x in floors.items() if x[1] > 0],
            positive_lower_bounds=[name for name, x in floors.items() if x[0] > 0],
            best_minimum_lower_point_upper=np.max(list(floors.values()), axis=0).tolist(),
        )

    full = (("full", "source_open"), ("full", "v32"))
    matched = (*full, ("cleared", "source_open"))
    return dict(
        winner=max(board, key=lambda name: board[name]["full"]["exact"]["score"]),
        exact=envelope(("exact",), full, "headline95"),
        by_anchor={ref: envelope(("exact",), [(m, ref)], "headline95") for m, ref in full},
        exact_and_cleared=envelope(("exact",), matched),
        broad=envelope(HEADLINE, matched),
        broad_with_unmatched_v32_stress=envelope(HEADLINE, (*matched, ("cleared", "v32"))),
        reversed_vs_source_open=[
            name
            for name in trials
            if np.prod([board[name][m]["exact"]["source_open"]["delta"] for m in ("full", "cleared")]) < 0
        ],
    )


def evaluate(data, root):
    require({study for study, _ in RUNS.values()} == STUDIES.keys(), "unregistered study")
    pending = _census(root)
    ledger, judge, families, cells, v32, audit = _panel(data, root)
    runs, choices, aliases = _tapes(root, ledger, judge, cells)
    keep = cells["v13_C1C2"] | cells["c3"]
    exact_cells = {k: v[keep] for k, v in cells.items() if k != "v13_C3"}
    exact_choices = {k: (full[keep], clear[keep]) for k, (full, clear) in choices.items()}
    report = compare(families, exact_cells, exact_choices, aliases, v32[keep])
    require(_census(root) == pending, "run registry changed during grading")
    return dict(
        scope="Adaptive, fixed-slate development. Bands condition on observed fits and menu. Cleared vs v32 uses unchanged v32.",
        allow_promotion=False,
        adaptive_history=True,
        complete_adaptive_search_history=False,
        pre_canonical_fits_without_comparable_receipts=3,
        pending=pending,
        all_registered_scores_complete=not pending,
        all_sealed_grades_verified=all(r["report_sha256"] for r in runs.values()),
        runs=runs,
        n_fits=len(aliases),
        n_choices=len(choices),
        aliases=aliases,
        audit=audit,
        inputs=dict(
            prepare=selection.PREP,
            anchor=ANCHOR_SHA,
            archive=INPUTS[CANON],
            development_meta=INPUTS[f"{SPLIT}/{TEST}/panel_meta.json"],
            domain={k: domains.INPUTS[k] for k in (domains.Q, domains.FRAME, domains.S)},
            script=digest(Path(__file__)),
        ),
        **report,
        usage=process(),
    )


def write_report(path, report):
    """A new run may extend the tape history, never silently replace or shrink it."""
    if path.exists():
        previous = json.loads(path.read_bytes())
        for name, run in previous["runs"].items():
            require(
                name in report["runs"] and report["runs"][name]["train_sha256"] == run["train_sha256"],
                "cannot replace or drop previous fit",
            )
    payload = json.dumps(report, allow_nan=False)
    tmp = path.with_suffix(".json.new")
    with tmp.open("x") as stream:
        stream.write(payload + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    result = evaluate(Path("data"), selection.ROOT)
    write_report(selection.ROOT / "leaderboard.json", result)
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("candidates", "runs", "inputs")}, indent=2)
    )
    print("best full-prior exact", result["candidates"][result["summary"]["winner"]]["full"]["exact"])
