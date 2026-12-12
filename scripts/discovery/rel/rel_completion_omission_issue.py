"""Transport independently recovered keys to held families with uncertain novelty odds."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit
from scipy.special import logit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_hazard
from casmi.inverse import completion_omission_fit as ratio
from scripts.discovery import analog_memory_exchange_release as analog
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_omission_source as bank
from scripts.discovery.frontier_real import require

INPUT = "241057c881491e2245d07d3ad091c1063681bec37ab8da94a9ce53bc7085519c"
CUSTODY = "5d8c9a4cebf6b8c490d5e8575c21315dbdba357a6b0a474f1db3acf4c33bc363"
ROOT = bank.ROOT / "issue"
FOLDS = 5
CORE = bank.model.NAMES[:-1]
PHYS = (
    "primary",
    "combined",
    "direct",
    "loss",
    "both",
    "k1_h1",
    "k2_h1",
    "bonds",
    "chain_exposure",
    "ring_exposure",
)
ROLES = bank.order.ROLES
P = bank.model.PRIORS
PRIOR = bank.model.marginal(P[0], P[2])
ARMS = ("likelihood", "low", "train", "high", "source_only", "aligned", "combined", "combined_aligned")


def binding():
    return dict(
        source=INPUT,
        code=grammar.digest(__file__),
        operator=grammar.digest(ratio.__file__),
        custody=CUSTODY,
        analogs=analog.PINS,
        features=list(CORE),
        aligned=list(PHYS),
        folds=FOLDS,
        prior=PRIOR,
        endpoints=list(P),
        arms=list(ARMS),
        training="history",
        allow_promotion=False,
        oracle_inventory=False,
    )


def families():
    """Open family assignments only. Outcomes and acquisition source labels stay closed."""
    path = bank.order.base.ROOT
    d = json.loads(checked(path / "grade.json", CUSTODY).read_bytes())
    require(d["pin"] == bank.order.PRIOR, "foreign source of family custody")
    with np.load(checked(path / "grade.npz", d["sha"]), allow_pickle=False) as f:
        return {k: f[k + "_family"] for k in ROLES}


@njit(cache=True)
def aligned(fields, db, groups, positive, negative):
    n, w = db.shape
    out = np.zeros_like(fields)
    for i in range(n):
        for j in range(2 * w):
            if not (positive[i, j] if j < w else negative[i, j - w]):
                continue
            leader = -1
            for k in range(w):
                if k == j or groups[i, j] != groups[i, k] or not np.isfinite(db[i, k]):
                    continue
                if leader < 0 or db[i, k] > db[i, leader]:
                    leader = k
            if leader < 0:
                raise ValueError("missing same-formula control")
            out[i, j] = fields[i, j] - fields[i, leader]
    return out


def examples(d, owners, role):
    extra = analog.load(role)
    db = d["db"]
    require(
        grammar.sha(extra["owners"]) == owners
        and np.array_equal(extra["logits"], np.column_stack([db, d["issued"]]))
        and np.array_equal(extra["group"], np.column_stack([d["groups"], d["novel_groups"]])),
        "changed physical comparison",
    )
    fields = np.ascontiguousarray(extra["features"][:, :, [analog.NAMES.index(k) for k in PHYS]])
    fields[:, :, -3:] = np.log1p(fields[:, :, -3:])
    observed = d.get("observed", np.zeros_like(db, bool))
    channel = aligned(fields, db, extra["group"], observed, np.isfinite(d["issued"]))
    for key, h in (("positive", channel[:, :128]), ("negative", channel[:, 128:])):
        if key not in d:
            continue
        values = np.concatenate([d[key][:, :, : len(CORE)], h], axis=2)
        require(np.isfinite(values).all(), "invalid analog features")
        d[key] = values


def transport(job):
    label, train, held, eligible, test, width = job
    n = int(eligible.sum())
    p = np.exp(ratio.normalized(train["db"][eligible])) * train["observed"][eligible]
    q = np.exp(ratio.normalized(train["issued"][eligible]))
    pos = train["positive"][eligible][p > 0, :width]
    neg = train["negative"][eligible][q > 0, :width]
    model = ratio.fit(pos, neg, p[p > 0], q[q > 0], n)
    h, gate, critical = ratio.price(
        model, held["negative"][test, :, :width], held["db"][test], held["issued"][test]
    )
    stats = dict(
        label=label,
        width=width,
        owners=n,
        test=len(test),
        positive=len(pos),
        negative=len(neg),
        coverage=float(model.coverage),
        effective=float(model.effective),
        adjustment=float(model.adjustment),
        center=model.center.tolist(),
        scale=model.scale.tolist(),
        weight=model.weight.tolist(),
    )
    return stats, test, h, gate, critical


def coexist(first, second, alias):
    both = np.column_stack([first, second])
    return np.stack([completion_hazard.distinct(z, key) for z, key in zip(both, alias, strict=True)])


def issue(root):
    t = perf_counter()
    data, doc = bank.load(INPUT)
    previous = bank.order.load(bank.ORDER)
    family = families()
    train = data["history"]
    reports = {}
    for role in ROLES:
        examples(data[role], doc["reports"][role]["owners"], role)
    ready = perf_counter()
    with ThreadPoolExecutor(max_workers=min(2, grant())) as pool:
        for role in ROLES:
            d = data[role]
            labels = family[role]
            folds = labels % FOLDS if role == "history" else np.zeros(len(labels), np.int32)
            jobs = []
            for fold in np.unique(folds):
                test = np.flatnonzero(folds == fold)
                keep = ratio.permitted(family["history"], train["groups"], labels[test], d["groups"][test])
                require(keep.sum() >= 500, "insufficient unrelated exposure")
                for width in (len(CORE), len(CORE) + len(PHYS)):
                    jobs.append((int(fold), train, d, keep, test, width))
            stats = []
            n, w = d["db"].shape
            logits = np.full((len(ARMS), n, 2 * w), -np.inf)
            output = logits[:6, :, w:]
            threshold = np.full((n, 2), np.nan)
            for report, at, h, gate, critical in pool.map(transport, jobs):
                if report["width"] == len(CORE):
                    for i, p in enumerate((PRIOR, *P)):
                        output[i, at] = h + logit(p)
                    output[4, at] = gate + logit(PRIOR)
                    threshold[at, 0] = critical
                else:
                    output[5, at] = h + logit(PRIOR)
                    threshold[at, 1] = critical
                stats.append(report)
                print(
                    role,
                    report["label"],
                    report["width"],
                    report["owners"],
                    report["coverage"],
                    report["adjustment"],
                    flush=True,
                )
            require(
                np.isfinite(threshold).all()
                and np.all(np.isfinite(output) == np.isfinite(d["issued"])[None]),
                "changed proposal support",
            )
            old = previous[role + "_logits"][bank.order.ARMS.index("completion"), :, :w]
            alias = previous[role + "_alias"]
            logits[6] = coexist(old, output[0], alias)
            logits[7] = coexist(old, output[5], alias)
            probability = ratio.survival(threshold, P[0], P[2])
            path = root / (role + ".npz")
            with path.open("xb") as f:
                np.savez(f, logits=logits, threshold=threshold, probability=probability, fold=folds)
            reports[role] = dict(
                sha=grammar.digest(path),
                owners=doc["reports"][role]["owners"],
                fits=stats,
                firsts=(threshold < PRIOR).sum(0).tolist(),
                possible=(threshold < P[2]).sum(0).tolist(),
            )
    return dict(binding=binding(), reports=reports, load_s=ready - t, fit_s=perf_counter() - ready)


def load(pin):
    doc = source.read_receipt(ROOT / "issued.json", pin)
    require(doc["binding"] == binding(), "foreign transport")
    rows = {}
    for role in ROLES:
        with np.load(checked(ROOT / (role + ".npz"), doc["reports"][role]["sha"]), allow_pickle=False) as f:
            rows[role] = dict(f)
    return rows, doc


if __name__ == "__main__":
    with TemporaryDirectory(dir=bank.ROOT) as tmp:
        root = Path(tmp) / "issue"
        root.mkdir()
        with usage.Scope() as scope:
            doc = issue(root)
        doc.update(usage=usage.process(), scope=scope.report())
        print(doc["usage"], doc["scope"])
        grammar.stamp(root / "issued.json", doc)
        root.rename(ROOT)
