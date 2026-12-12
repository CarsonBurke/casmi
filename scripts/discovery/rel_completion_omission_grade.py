"""Post-publication development statistics for the omission likelihood experiment."""

from types import SimpleNamespace

import numpy as np
from scipy.special import logit, logsumexp
from scipy.stats import rankdata

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_omission_issue as issue
from scripts.discovery import rel_completion_raw_shift_witness as custody
from scripts.discovery.frontier_real import require

PIN = "10d1d7a0670dd04a00761ae9389ad8eacf5bd0b77ad1ff6662eb5ff424742b08"
ROOT = issue.ROOT
base = custody.grade.baseline


def subset(rows, role):
    return {k.removeprefix(role + "_"): v for k, v in rows.items() if k.startswith(role + "_")}


def calibration(scores, db, r, active, first_threshold, probability):
    positive = int(active.sum())
    require(0 < positive < len(active), "missing exposure class")
    defined = np.isfinite(db).any(1)
    lz = logsumexp(db, axis=1)
    h = logsumexp(scores, axis=1)
    ratio = np.full(len(active), -np.inf)
    ratio[defined] = h[defined] - lz[defined]
    unobserved = (1 - r) * np.exp(logit(issue.PRIOR))
    p = np.exp(ratio - np.logaddexp(np.log1p(unobserved), ratio))
    n = len(active)
    auc = (rankdata(p)[active].sum() - positive * (positive + 1) / 2) / (positive * (n - positive))
    return dict(
        n=n,
        positive=positive,
        rate=float(active.mean()),
        mean=float(p.mean()),
        auc=float(auc),
        brier=float(np.mean((active - p) ** 2)),
        nll=float(-np.log(np.where(active, p, 1 - p)).mean()),
        active=float(p[active].mean()),
        null=float(p[~active].mean()),
        first=int((first_threshold < issue.PRIOR).sum()),
        possible=int((probability > 0).sum()),
        certain=int((probability >= 1).sum()),
        threshold=np.percentile(first_threshold[active], [10, 50, 90]).tolist(),
        potential=int(((probability > 0) & active).sum()),
    )


def compare(role, menu, history, shift, old, published, receipt):
    db = shift["db"]
    truth = np.column_stack([history["correct"], old["correct"]])
    index = np.arange(128) == history["target"][:, None]
    combined = np.column_stack([index, truth])
    groups = np.column_stack([menu.groups, shift["groups"]])
    known = history["known"]
    masks = {k.removeprefix("cell_"): v for k, v in history.items() if k.startswith("cell_")}
    active = old["distinct"].any(1)
    masks.update(omitted=active, added=active & ~old["completion"].any(1))
    credit, loss, controls, writers = {}, {}, {}, {}
    controls["db"] = "db"
    credit["db"], loss["db"] = base.decompose(db, index, menu.groups, known)
    views = {k: shift["logits"][custody.order.ARMS.index(k)] for k in ("completion", "contact")}
    views.update(dict(zip(issue.ARMS, published["logits"], strict=True)))
    for name, z in views.items():
        controls[name] = "completion" if name.startswith("combined") else "contact"
        if name == "completion":
            controls[name] = name
        credit[name], loss[name] = base.decompose(np.column_stack([db, z]), combined, groups, known)
        writers[name] = base.decompose(z, truth, shift["groups"], known)[0]
    require(
        np.array_equal(credit["contact"], old["results"][:, custody.order.ARMS.index("contact") + 1])
        and np.array_equal(credit["completion"], history["results"][:, 3]),
        "issuer or metric changed",
    )
    labels = SimpleNamespace(family=history["family"])
    stats = base.summarize(role, labels, masks, old["distinct"], credit, loss, controls, writers)
    r = np.zeros(len(active))
    for model in receipt["fits"]:
        r[published["fold"] == model["label"]] = model["coverage"]
    require((r > 0).all(), "missing retained fractions")
    stats["probabilities"] = {
        k: calibration(
            views[k][:, 128:], db, r, active, published["threshold"][:, i], published["probability"][:, i]
        )
        for i, k in enumerate(("likelihood", "aligned"))
    }
    return stats


def run():
    published, receipt = issue.load(PIN)
    original = custody.order.load(custody.ORDER)
    history, _ = custody.grade.frozen.openings()
    grade, _ = custody.openings()
    refs = custody.order.base.references()
    results = {}
    for role in issue.ROLES:
        menu, _, owner = refs[role]
        require(receipt["reports"][role]["owners"] == owner, "changed owner order")
        stats = compare(
            role,
            menu,
            subset(history, role),
            subset(original, role),
            subset(grade, role),
            published[role],
            receipt["reports"][role],
        )
        print(role, stats["points"], stats["probabilities"]["likelihood"], flush=True)
        results[role] = stats
    return dict(
        pin=PIN, grade=custody.GRADE, code=grammar.digest(__file__), results=results, allow_promotion=False
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc["usage"], doc["scope"])
    grammar.stamp(ROOT / "grade.json", doc)
