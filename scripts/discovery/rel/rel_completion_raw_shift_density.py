"""Predict indexed structural contacts on held-out formulas and issue only unseen graph witnesses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from time import perf_counter

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_calibration as calibration
from casmi.inverse import completion_shift_density as density
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_k2_rank as current
from scripts.discovery import rel_completion_raw_shift_index as index
from scripts.discovery.frontier_real import require

PIN = "71abd7d7e268874d71be928e40bb311c306f35acfbdb972e475362e1830cdfc6"
ROOT = index.ROOT
FOLDS = 5
WIDTH = 128


def binding():
    return dict(
        index=PIN,
        code=grammar.digest(__file__),
        operator=grammar.digest(density.__file__),
        model=grammar.digest(calibration.__file__),
        source=grammar.digest(current.__file__),
        controls=current.price.CONTROL,
        policies=list(density.POLICIES),
        features=list(density.FIELDS),
        folds=FOLDS,
        width=WIDTH,
        oracle_inventory=False,
        allow_promotion=False,
    )


def prepare(profile):
    ix = index.load(PIN)
    refs = current.references()
    sid = []
    groups = []
    phy = []
    raw = []
    use = []
    n = 0
    for role in current.price.ROLES:
        menu, rulers, _ = refs[role]
        sid.append(menu.sid)
        groups.append(menu.groups)

        def relative(z, valid=menu.valid):
            active = np.where(valid, z, -np.inf)
            return active - active.max(1, keepdims=True, initial=-1e8)

        phy.append(relative(rulers[0]))
        raw.append(relative(menu.scores))
        if profile:
            use.extend(n + np.linspace(0, len(menu.sid) - 1, 26, dtype=int))
        n += len(menu.sid)
    require(np.array_equal(np.concatenate(sid), ix["sid"]), "different precursor issue")
    rows = np.array(use, np.int32) if profile else np.arange(n, dtype=np.int32)
    return rows, partial(
        density.recipient,
        ix,
        *density.lookup(ix),
        np.concatenate(groups),
        np.concatenate(phy),
        np.concatenate(raw),
    )


def sample(make, k):
    tag, _, group, x, known = make(k)
    used = known | ((tag & np.uint64(255)) == 0)
    return x[used], known[used], group[used], len(tag)


def auc(y, v):
    p = int(y.sum())
    return float((rankdata(v)[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def train(batch):
    x, y, g, n = zip(*batch, strict=True)
    x, y, g = map(np.concatenate, (x, y, g))
    models = []
    prediction = np.zeros(len(x))
    for fold in range(FOLDS):
        keep = g % FOLDS != fold
        model = calibration.Likelihood.fit(x[keep].astype(float), y[keep], balanced=True)
        prediction[~keep] = model.logits(x[~keep])
        models.append(model)
    aucs = dict(model=auc(y, prediction))
    aucs.update({name: auc(y, x[:, i]) for i, name in enumerate(density.FIELDS)})
    return models, dict(exposure=int(sum(n)), sampled=len(x), contacts=int(y.sum()), auc=aucs)


def select(make, models, k):
    tags, pos, g, x, known = make(k)
    score = np.zeros(len(x))
    fold = g % FOLDS
    for j in np.unique(fold):
        mask = fold == j
        score[mask] = models[j].logits(x[mask])
    chosen, ranks = density.select(x, score, known, WIDTH)
    normalization = logsumexp(score[~known]) if len(score) > known.sum() else -np.inf
    summary = np.array([len(tags), int(known.sum()), len(chosen), normalization])
    return dict(
        tags=tags[chosen],
        action=pos[chosen],
        groups=g[chosen],
        features=x[chosen],
        density=score[chosen],
        ranks=ranks,
    ), summary


def run(profile):
    start = perf_counter()
    rows, make = prepare(profile)
    loaded = perf_counter()
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        first = sample(make, rows[0])
        warm = perf_counter()
        values = [first, *pool.map(partial(sample, make), rows[1:])]
        sampled = perf_counter()
        models, stats = train(values)
        del values
        fitted = perf_counter()
        print("fit", stats, flush=True)
        selected = list(pool.map(partial(select, make, models), rows))
    done = perf_counter()
    records, summary = zip(*selected, strict=True)
    summary = np.array(summary)
    require(
        int(summary[:, 0].sum()) == stats["exposure"] and int(summary[:, 1].sum()) == stats["contacts"],
        "changed screen",
    )
    columns = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    stats.update(size=len(columns["tags"]), counts=(columns["ranks"] > 0).sum(0).tolist())
    columns.update(summary=summary, ptr=np.r_[0, summary[:, 2].astype(np.int64).cumsum()], owner=rows)
    for name in ("low", "high", "mean", "scale", "weight"):
        columns[name] = np.stack([getattr(m, name) for m in models])
    path = ROOT / "selected.npz"
    if not profile:
        with path.open("xb") as f:
            np.savez(f, **columns)
        stats["sha"] = grammar.digest(path)
    return dict(
        binding=binding(),
        stats=stats,
        load_s=loaded - start,
        warm_s=warm - loaded,
        sample_s=sampled - warm,
        train_s=fitted - sampled,
        select_s=done - fitted,
        save_s=perf_counter() - done,
    )


def load(pin):
    doc = source.read_receipt(ROOT / "selected.json", pin)
    require(binding() == doc["binding"], "foreign screen")
    with np.load(checked(ROOT / "selected.npz", doc["stats"]["sha"]), allow_pickle=False) as f:
        out = dict(f)
    require(out["ptr"][-1] == len(out["tags"]) and np.all(np.diff(out["ptr"]) >= 0), "wrong proposal lengths")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("profile", "issue"))
    profile = p.parse_args().stage == "profile"
    with usage.Scope() as scope:
        doc = run(profile)
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    if not profile:
        grammar.stamp(ROOT / "selected.json", doc)
