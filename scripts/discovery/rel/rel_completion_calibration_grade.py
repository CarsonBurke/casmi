"""Judge sealed, disjoint source likelihoods on every supplied-formula placement."""

import argparse
import json

import numpy as np
from scipy.stats import rankdata

from casmi import metric, usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_bank, rel_issue, rel_issue_grade, rel_reader_grade, round_grade
from scripts.discovery import rel_completion_calibration as fit
from scripts.discovery import rel_completion_grade as old
from scripts.discovery import rel_completion_rewire as rw
from scripts.discovery import rel_completion_search as search
from scripts.discovery import unified_grade as grade
from scripts.discovery.frontier_real import require

CONTRASTS = tuple((a, b) for a in range(1, 5) for b in (0, 1) if a > b)
ARMS = ("indexed", *fit.model.TREATMENTS)
EPS = 1e-12


def ranks(db, novel, answer, hits, log_events):
    """Count complete cross-source placements under all locked odds, including ties."""
    w = log_events.reshape(-1, 3)
    shape = (*log_events.shape[:-1], 2)
    if answer < 0 and not hits.any():
        return np.broadcast_to(np.array([metric.MAX_RANK, 0]), shape)
    t = np.full(len(w), -np.inf)
    if answer >= 0:
        t = w[:, 0] + db[answer]
    if hits.any():
        t = np.maximum(t, w[:, 1] + novel[hits].max())
    counts = np.zeros((len(w), 2), np.int32)
    for k, axis in enumerate((db[np.arange(len(db)) != answer], novel[~hits])):
        # Group identical thresholds to avoid redundant full-list comparisons.
        params, inv = np.unique(np.stack((w[:, k], t), axis=1), axis=0, return_inverse=True)
        local = np.zeros((len(params), 2), np.int32)
        for start in range(0, len(axis), 4096):
            above, tied = metric.place(
                axis[None, start : start + 4096] + params[:, 0, None], params[:, 1, None]
            )
            local[:, 0] += above.sum(1)
            local[:, 1] += tied.sum(1)
        counts += local[inv.ravel()]
    return counts.reshape(shape)


def rotation(bank, answers):
    rows = rel_bank.sids(bank, answers)
    fixed, extra = rel_reader_grade.rotation_rows(rel_issue.load_fit())
    exposed = (rel_reader_grade.contacts(rows, fixed) > 0) | (rel_reader_grade.contacts(rows, extra) > 0)
    require(exposed.sum() == 5003 and (answers[exposed] >= 0).all(), "different FIT contacts")
    return exposed


def levels(exposed):
    """Reconstruct the incidental negative breakdown for the retained-catalogue control."""
    menu = rel_issue.load_receiver()
    labels = rel_issue_grade.attach(menu)
    density = rw.receiver(fit.search_issue.REWIRE)
    control = np.where(menu.valid, menu.scores, -np.inf)
    energy = [control, control + density[:, :, 0], control + density[:, :, 1]]
    rr = np.stack([rel_reader_grade.positions(x, labels.target)[0][:, 0] for x in energy], axis=1)
    require(abs(rr[:, 0].mean() - 0.5769721812504329) < 1e-12, "changed rewire control")
    return {
        label: dict(n=int(mask.sum()), mean=rr[mask].mean(0).tolist())
        for label, mask in (("contact", exposed), ("never_indexed", labels.indexed & ~exposed))
    }


def adjudicate(pin):
    scored, receipt = fit.load(pin)
    logits = np.stack([fit.model.events(scored["scores"], p) for p in fit.PRIORS], axis=1)
    require(np.allclose(np.exp(logits).sum(axis=-1), 1.0, rtol=0, atol=1e-12), "nonconserving allocation")
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    answers, _, families = grade.catalogue.receiver(bank)
    index = np.searchsorted(bank.owners, scored["owners"])
    require(
        np.array_equal(scored["owners"], bank.owners[index])
        and np.array_equal(scored["family"], families[index]),
        "different owners",
    )
    with fit.archive() as f:
        hits = {role: f[f"{role}_hit"] for role in ("earlier", "fresh")}
        prior = np.concatenate([f[f"{role}_counts"][:, 1] for role in ("earlier", "fresh")])
    counts = np.empty((*logits.shape[:-1], 2), np.int32)
    retained = np.zeros(len(index), bool)

    def grade_row(pos, q, start, db, gen, role, sl, duplicates):
        mask = hits[role][sl][~duplicates]
        local = answers[q] - start if answers[q] >= 0 else -1
        retained[pos] = mask.any()
        require(len(db) == np.diff(layout.scores[q : q + 2])[0] and len(mask) == len(gen), "different menu")
        counts[pos] = ranks(db, gen, local, mask, logits[pos])

    x, _, _, axes = fit.rows(grade_row)
    require(axes == receipt["axes"] and np.array_equal(x, scored["x"]), "changed likelihood evidence")
    for j, col in ((0, 5), (2, 6)):
        require(np.array_equal(counts[:, j, 0, 0], prior[:, col]), "fixed prior rank mismatch")
    missing = answers[index] < 0
    exposed = rotation(bank, answers)
    earlier = search.ORIGINAL
    with np.load(
        grade.verified(
            fit.parent.controller.ROOT / "decisions.npz",
            json.loads(
                grade.verified(
                    fit.parent.controller.ROOT / "grade.json",
                    "cd643d866626cff88c76670e6b12e9b1459b978cbc18dbd149ab6a534fd1d2d1",
                ).read_bytes()
            )["decisions"],
        ),
        allow_pickle=False,
    ) as f:
        require(np.array_equal(f["rotation_epochs"] > 0, exposed[index[:earlier]]), "changed contacts")
        writer = grade.credit(f["counts"][:, :2, 2])[:, :, 0]
    coverage = levels(exposed)
    for label, mask in (
        ("contact", exposed[index[:earlier]]),
        ("never_indexed", (~exposed[index[:earlier]]) & ~missing[:earlier]),
    ):
        coverage[label]["older_pair"] = writer[mask].mean(0).tolist()
    rows = dict(
        owners=scored["owners"],
        family=scored["family"],
        missing=missing,
        retained=retained,
        rotation=exposed[index],
        counts=counts,
        db=prior[:, 0],
        raw=prior[:, 2],
        log_events=logits,
    )
    return rows, scored["scores"], coverage


def auc(score, positive):
    n = int(positive.sum())
    require(0 < n < len(positive), "no AUROC support")
    return (
        (rankdata(score, axis=0)[positive].sum(0) - n * (n + 1) * 0.5) / (n * (len(positive) - n))
    ).tolist()


def compare(delta, missing, family):
    by_side = np.stack([delta[~missing].mean(0), delta[missing].mean(0)])
    p = np.array(fit.PRIORS)
    w = np.stack((1 - p, p), axis=1)
    center = np.einsum("ps,spjk->pjk", w, by_side)
    sample = grade.resample(delta.reshape(len(family), -1), missing, family)
    reps = sample.reshape(grade.DRAWS, 2, *delta.shape[1:])
    return old.simultaneous(center, np.einsum("ps,bspjk->bpjk", w, reps))


def report(rows, scores):
    family, missing, retained, exposed = (rows[k] for k in ("family", "missing", "retained", "rotation"))
    n = search.ORIGINAL
    earlier = np.arange(len(family)) < n
    inserted = grade.credit(rows["counts"])
    outcome = grade.credit(rows["db"])
    baseline = np.broadcast_to(outcome[:, None, None, None, :], (*inserted.shape[:3], 1, 3))
    credit = np.concatenate((baseline, inserted), axis=3)
    left, right = np.array(CONTRASTS).T
    changes = credit[:, :, :, left, 0] - credit[:, :, :, right, 0]
    weighted = compare(changes[:n], missing[:n], family[:n])
    test = changes[n:]
    _, bands = round_grade.intervals(family[n:], test.reshape(len(test), -1, 1), draws=grade.DRAWS)
    fresh = dict(point=test.mean(0).tolist(), simultaneous95=bands[:, 0].reshape(*test.shape[1:], 2).tolist())
    target = np.where(missing, np.where(retained, 1, 2), 0)
    log = rows["log_events"]
    p = np.exp(log)
    at = np.take_along_axis(log, target[:, None, None, None, None], axis=-1)[..., 0]
    event = -np.maximum(at, np.log(EPS))
    brier = ((p - np.eye(3)[target][:, None, None, None, :]) ** 2).sum(-1)
    source = -np.log(np.maximum(np.where(missing[:, None, None, None], p[..., 1:].sum(-1), p[..., 0]), EPS))
    comparison = {}
    for name, value in (("event_nll", event), ("source_nll", source), ("brier", brier)):
        comparison[name] = compare(value[:n, ..., 1:] - value[:n, ..., :1], missing[:n], family[:n])
    aucs = dict(
        earlier=auc(scores[:n, :, :, 0], missing[:n]),
        additional=auc(scores[missing | ~earlier, :, :, 0], missing[missing | ~earlier]),
        hit=auc(scores[missing, :, :, 1], retained[missing]),
    )
    parts = {}
    masks = {
        "indexed": earlier & ~missing,
        "missing": missing,
        "fresh": ~earlier,
        "reached": missing & retained,
        "unreached": missing & ~retained,
    }
    for cohort, active in (("earlier", earlier & ~missing), ("fresh", ~earlier)):
        for kind, mask in (
            ("paid", outcome[:, 2] > 0),
            ("outside25", outcome[:, 2] == 0),
            ("negative", exposed),
            ("never", ~exposed),
        ):
            masks[f"{cohort}_{kind}"] = active & mask
    for name, active in masks.items():
        table = credit[active]
        parts[name] = dict(
            n=int(active.sum()),
            means=table.mean(0).tolist(),
            gained=(table[..., 0] > table[..., :1, 0]).sum(0).tolist(),
            lost=(table[..., 0] < table[..., :1, 0]).sum(0).tolist(),
            event_nll=event[active].mean(0).tolist(),
            source_nll=source[active].mean(0).tolist(),
            zero_event=np.isneginf(at[active]).sum(0).tolist(),
            probability=p[active].mean(0).tolist(),
            raw=grade.credit(rows["raw"][active]).mean(0).tolist(),
        )
    return dict(
        arms=ARMS,
        contrasts=[f"{ARMS[a]} minus {ARMS[b]}" for a, b in CONTRASTS],
        metrics=grade.METRICS,
        priors=fit.PRIORS,
        splits=fit.SPLITS,
        epsilon=EPS,
        parts=parts,
        families=[len(np.unique(x)) for x in (family[:n], family[n:])],
        weighted=weighted,
        fresh=fresh,
        calibration=comparison,
        aucs=aucs,
        draws=grade.DRAWS,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pin")
    pin = cli.parse_args().pin
    with usage.Scope() as scope:
        rows, scores, contact = adjudicate(pin)
        result = report(rows, scores)
        with (fit.ROOT / "decisions.npz").open("xb") as f:
            np.savez_compressed(f, **rows)
        result.update(
            contacts=contact,
            decisions=grammar.digest(fit.ROOT / "decisions.npz"),
            oracle_inventory=True,
            code=grammar.digest(__file__),
            pin=pin,
            allow_promotion=False,
        )
    result.update(usage=usage.process(), scope=scope.report())
    print(result["aucs"], result["contacts"])
    print("RR", np.array(result["weighted"]["point"])[..., -2])
    print("Event", np.array(result["calibration"]["event_nll"]["point"])[..., -1])
    print(result["usage"], result["scope"])
    grammar.stamp(fit.ROOT / "grade.json", result)
