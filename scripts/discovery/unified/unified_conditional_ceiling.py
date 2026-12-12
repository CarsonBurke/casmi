"""Which measured source distinctions could reverse the frozen head decision?"""

import json

import numpy as np

from casmi import cache, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_conditional as policy
from scripts.discovery import unified_grade as grade
from scripts.discovery import unified_parity as parity
from scripts.discovery import unified_writer as issue
from scripts.discovery.frontier_real import require

PARENT = "b93e7b22ac38ec5f245b6f7f9d7b2e5896e9431bade8c8d02557aa385c551f80"


def separation(features, positives, negatives, family, draws=grade.DRAWS):
    """Paired AUC with equal-value scores assigned half, preserving family correlation."""
    keep = positives | negatives
    require(
        not (positives & negatives).any()
        and positives.any()
        and negatives.any()
        and not np.isnan(features[keep]).any(),
        "non-comparable source groups",
    )
    outcome = positives[keep]
    _, g = np.unique(family[keep], return_inverse=True)
    k = g.max() + 1
    mats = []
    for x in features[keep].T:
        _, order = np.unique(x, return_inverse=True)
        mats.append((order[outcome], order[~outcome], int(order.max() + 1)))
    rng = np.random.default_rng(38232)
    auc = np.empty((draws + 1, features.shape[1]))
    for i in range(0, len(auc), 64):
        n = min(64, len(auc) - i)
        ix = rng.integers(k, size=(n, k)) + k * np.arange(n)[:, None]
        weights = np.bincount(ix.ravel(), minlength=n * k).reshape(n, k)
        if not i:
            weights[0] = 1
        for j, (pos, neg, width) in enumerate(mats):
            pa, qa = np.zeros((2, n, width))
            np.add.at(pa.T, pos, weights[:, g[outcome]].T)
            np.add.at(qa.T, neg, weights[:, g[~outcome]].T)
            denom = pa.sum(1) * qa.sum(1)
            require((denom > 0).all(), "empty source bootstrap")
            auc[i : i + n, j] = (pa * (np.cumsum(qa, axis=1) - 0.5 * qa)).sum(1) / denom
    return dict(
        positives=int(positives.sum()),
        negatives=int(negatives.sum()),
        auc=auc[0].tolist(),
        ci95=np.quantile(auc[1:], [0.025, 0.975], axis=0).T.tolist(),
    )


def features(db, novel):
    """Log winner-odds advantage at equal source probabilities, then raw gap."""
    if not len(novel):
        return -np.inf, -np.inf
    db_log, _ = policy.normalize(db)
    fresh_log, _ = policy.normalize(novel)
    return fresh_log.max() - db_log.max(), float(novel.max()) - float(db.max())


def read():
    root = issue.ROOT
    parent = json.loads(grade.verified(root / "conditional.json", PARENT).read_bytes())
    require(
        parent["code"] == grammar.digest(policy.__file__)
        and parent["issuance"] == policy.PIN
        and parent["source_grade"] == parity.GRADE
        and not parent["allow_promotion"],
        "unmatched decisions",
    )
    doc = json.loads(grade.verified(root / "grade.json", parity.GRADE).read_bytes())
    with np.load(grade.verified(root / "decisions.npz", doc["decisions"]), allow_pickle=False) as f:
        ref = dict(f)
    menu, prices = issue.issued(policy.PIN)
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    tape, _, _ = grade.controls(bank, layout)
    ids = np.searchsorted(bank.owners, menu["owners"])
    require(np.array_equal(bank.owners[ids], ref["owners"]), "wrong owners")
    labels = grade.panel_targets.load()
    targets = labels.rows[labels.indices(menu["owners"])]
    columns = grammar.model.store_columns()
    archive = DigestStore()
    archive.check()
    codes = grade.database.digests(menu["exact"])
    winners = []
    first_source = []
    missing = ref["missing"]
    for i, j in enumerate(ids):
        sl = slice(*menu["ptr"][i : i + 2])
        slots = menu["slots"][sl]
        db = tape[layout.scores[j] : layout.scores[j + 1]]
        start = bank.rep_start[bank.group[j]]
        same, _ = parity.contacts(codes[slots], archive.identity[start : start + len(db)], ref["audit"][i, 2])
        novel = prices[sl][~same]
        winners.append(features(db, novel))
        if missing[i]:
            target = grade.certificates.key(grammar.graph_arrays(columns, targets[i]))
            hit = grade.certificates.grade.locate(menu["exact"][slots[~same]], target)
            require(hit.sum() == ref["audit"][i, 3], "changed absent target")
            first_source.append(grade.rank(novel, hit))
        else:
            first_source.append(ref["counts"][i, 0])
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    return ref, np.asarray(winners), grade.credit(np.asarray(first_source))


def run():
    ref, features, oracle = read()
    missing = ref["missing"]
    family = ref["family"]
    opportunity = missing & (oracle[:, 1] == 1)
    at_risk = (~missing) & (oracle[:, 1] == 1)
    odds = np.exp(-features[opportunity, 0])
    bins = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    source = oracle - grade.credit(ref["counts"][:, 0])
    draws = grade.resample(source, missing, family)
    out = {}
    for name, p in policy.PRIORS.items():
        multiplier = odds * (1 - p) / p
        out[name] = dict(
            odds_lift=np.quantile(multiplier, bins).tolist(),
            affected_absent=int((features[missing, 0] > np.log(p / (1 - p)) * -1).sum()),
            affected_indexed=int((features[~missing, 0] > np.log(p / (1 - p)) * -1).sum()),
            oracle_delta=(p * source[missing].mean(0)).tolist(),
            ci95=np.quantile(draws[:, 1] * p, [0.025, 0.975], axis=0).T.tolist(),
        )
    return dict(
        features=["log_normalized_head_ratio", "raw_head_difference"],
        all=separation(features, missing, ~missing, family),
        first=separation(features, opportunity, at_risk, family),
        opening=np.quantile(odds / (1 + odds), bins).tolist(),
        quantiles=bins,
        totals=oracle[missing].sum(0).tolist(),
        missing_mean=oracle[missing].mean(0).tolist(),
        mixes=out,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(
        parent=PARENT,
        usage=usage.process(),
        scope=scope.report(),
        code=grammar.digest(__file__),
        allow_promotion=False,
    )
    grammar.stamp(issue.ROOT / "conditional_ceiling.json", result)
    print(result)
