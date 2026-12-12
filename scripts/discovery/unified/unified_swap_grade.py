"""Intervene only on which measured query selected an equal-formula proposal menu."""

import json

import numpy as np

from casmi import cache, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import isomer_exchange as exchange
from scripts.discovery import unified_grade as grade
from scripts.discovery import unified_parity as parity
from scripts.discovery import unified_swap as issue
from scripts.discovery.frontier_real import require

PIN = "ef650f940b51c2fcee4da2c03a7940abadd625226a440b3eeaecfe28f59e77c1"
ARMS = ("db", "original", "foreign", "own", "swap", "random", "peers", "matched_peers", "pool")
METRICS = (
    *grade.METRICS,
    "size",
    "generated_exact",
    "beats_db",
    "max_gap",
    "explicit_gap",
    "learned_gap",
    "head",
    "mean",
    "held_head",
)
CONTRASTS = (
    ("swap", "own"),
    ("own", "db"),
    ("swap", "db"),
    ("foreign", "original"),
    ("random", "own"),
    ("matched_peers", "db"),
    ("peers", "db"),
    ("pool", "db"),
)


def sample(ids, order, n):
    require(0 <= n <= len(ids), "invalid equalization size")
    if n == len(ids):
        return ids
    return np.sort(ids[np.argsort(order[ids], kind="stable")[:n]])


def match(first, other, pool, order):
    """Preserve every shared graph. Sample only excess exclusive candidates."""
    shared = np.intersect1d(first, other, assume_unique=True)
    size = min(len(first), len(other))
    require(size > 0, "empty deduplicated menu")

    def trim(ids):
        if len(ids) == size:
            return ids
        distinct = np.setdiff1d(ids, shared, assume_unique=True)
        return np.sort(np.r_[shared, sample(distinct, order, size - len(shared))])

    return (
        trim(first),
        trim(other),
        sample(np.union1d(first, other), order, size),
        pool,
        sample(pool, order, min(len(pool), len(first))),
    )


def evaluate(menu, database, placement, prices, sender):
    """Change the proposal set only. Score every offered graph under the receiving spectrum."""
    db_score, db_truth, db_head = database
    baseline = grade.rank(db_score, db_truth)
    out = np.zeros((len(ARMS), len(METRICS)))
    out[0, :3] = grade.credit(np.array(baseline))
    results = []
    for i, ids in enumerate(menu, 1):
        truth = placement[ids]
        total = prices[0, ids]
        counts = grade.rank(np.r_[db_score, total], np.r_[db_truth, truth])
        results.append(counts)
        best = ids[total.argmax()]
        price, explicit = prices[:, best].astype(float)
        delta = price - db_head[0]
        fixed = explicit - db_head[1]
        # Keep the other query's original winning graph fixed and read its
        # score under this query, apart from re-selecting the best graph.
        held = ids[sender[0, ids].argmax()]
        out[i, 3:] = [
            len(ids),
            truth.sum(),
            delta > 0,
            delta,
            fixed,
            delta - fixed,
            price,
            total.mean(dtype=float),
            prices[0, held],
        ]
    out[1:, :3] = grade.credit(np.asarray(results))
    return out


def gather():
    root = issue.source.ROOT
    meta = json.loads(grade.verified(root / "grade.json", parity.GRADE).read_bytes())
    require(
        meta["issue"] == issue.PIN
        and meta["grade"] == grammar.digest(grade.__file__)
        and not meta["allow_promotion"],
        "changed grade",
    )
    with np.load(grade.verified(root / "decisions.npz", meta["decisions"]), allow_pickle=False) as f:
        labels = dict(f)
    menu, idx, ptr, prices = issue.issued(PIN)
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    db, reference, _ = grade.controls(bank, layout)
    answers, _, families = grade.catalogue.receiver(bank)
    ids = grade.sample(bank.owners, answers < 0)
    require(
        np.array_equal(bank.owners[ids], menu["owners"])
        and np.array_equal(menu["owners"], labels["owners"])
        and np.array_equal(families[ids], labels["family"])
        and np.array_equal(answers[ids] < 0, labels["missing"])
        and np.array_equal(labels["counts"][:, 0], reference[ids]),
        "foreign owners or status",
    )
    targets = grade.panel_targets.load()
    rows = targets.rows[targets.indices(menu["owners"])]
    columns = grammar.model.store_columns()
    store = DigestStore()
    store.check()
    identity = store.identity
    query = np.memmap(
        grade.verified(root / "encoded.f32", issue.source.menus.source()["query"]),
        mode="r",
        dtype="<f4",
        shape=(len(ids), 9472),
    )
    family, group = labels["family"], menu["group"]
    pairs, values, overlap = [], [], []
    for k in np.unique(group[idx]):
        peers = np.flatnonzero(group[idx] == k)
        a, b = menu["off"][k : k + 2]
        exact = menu["exact"][a:b]
        codes = grade.database.digests(exact)
        require(len(np.unique(codes)) == len(codes), "collision within candidate pool")
        proposals = {}
        for u in peers:
            i = idx[u]
            j = ids[i]
            start = bank.rep_start[bank.group[j]]
            size = layout.scores[j + 1] - layout.scores[j]
            slots = menu["slots"][slice(*menu["ptr"][i : i + 2])] - a
            same, _ = parity.contacts(codes[slots], identity[start : start + size], labels["audit"][i, 2])
            proposals[u] = slots[~same]
        combined = np.unique(np.concatenate(list(proposals.values())))
        for u in peers:
            i = idx[u]
            j = ids[i]
            own = proposals[u]
            pool = np.unique(np.concatenate([proposals[v] for v in peers if v != u]))
            db_score = db[layout.scores[j] : layout.scores[j + 1]]
            address = answers[j] - layout.starts[j] if answers[j] >= 0 else -1
            head = db_score.argmax()
            details = parity.split(bank.bits[layout.starts[j] + head], query[i], db_score[head])
            database = (db_score, np.arange(len(db_score)) == address, details)
            price = prices[:, ptr[u] : ptr[u + 1]]
            placement = grade.certificates.grade.locate(
                exact, grade.certificates.key(grammar.graph_arrays(columns, rows[i]))
            )
            for v in peers:
                if v == u:
                    continue
                other = proposals[v]
                lists = (own, other, *match(own, other, pool, codes), combined)
                val = evaluate(lists, database, placement, price, prices[:, ptr[v] : ptr[v + 1]])
                require(
                    np.array_equal(val[:2, :3], grade.credit(labels["counts"][i, [0, 2]])),
                    "original decision drift",
                )
                pairs.append((i, idx[v]))
                values.append(val)
                overlap.append(len(np.intersect1d(own, other, assume_unique=True)))
        cache.release_random()
    pairs = np.asarray(pairs)
    require(len(pairs) == 624 and len(np.unique(pairs[:, 0])) == 411, "changed swap census")
    return dict(
        pairs=pairs,
        values=np.stack(values),
        overlap=np.array(overlap),
        family=family[pairs],
        missing=labels["missing"][pairs[:, 0]],
        components=exchange.component_labels(family[pairs]),
    )


def summarize(data, mask):
    pairs = data["pairs"][mask]
    if not len(pairs):
        return None
    x = data["values"][mask]
    _, owner, count = np.unique(pairs[:, 0], return_inverse=True, return_counts=True)
    weight = 1 / count[owner]
    means = np.average(x, axis=0, weights=weight)
    _, clusters = np.unique(data["components"][mask], return_inverse=True)
    n = clusters.max() + 1
    out = dict(
        n=len(count),
        pairs=len(pairs),
        clusters=int(n),
        overlap=float(np.average(data["overlap"][mask], weights=weight)),
        mean=dict(zip(ARMS, means.tolist(), strict=True)),
    )
    if n < 2:
        return out
    changes = np.stack([x[:, ARMS.index(a), :3] - x[:, ARMS.index(b), :3] for a, b in CONTRASTS], axis=1)
    totals = np.zeros((n, changes.shape[1] * 3))
    np.add.at(totals, clusters, changes.reshape(len(x), -1) * weight[:, None])
    sizes = np.bincount(clusters, weights=weight)
    draws = np.random.default_rng(38374).multinomial(n, np.full(n, 1 / n), size=4096)
    sample = ((draws @ totals) / (draws @ sizes)[:, None]).reshape(len(draws), len(CONTRASTS), 3)
    shift = np.average(changes, axis=0, weights=weight)
    bounds = np.quantile(sample, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    out["change"] = {
        f"{a}-{b}": dict(delta=change.tolist(), ci95=ci.tolist())
        for (a, b), change, ci in zip(CONTRASTS, shift, bounds, strict=True)
    }
    good = sample[:, 1, 0] < 0
    if shift[1, 0] < 0 and good.any():
        out["saved"] = float(-shift[0, 0] / shift[1, 0])
        out["saved_ci95"] = np.quantile(-sample[good, 0, 0] / sample[good, 1, 0], [0.025, 0.975]).tolist()
    return out


def main():
    with usage.Scope() as scope:
        data = gather()
        missing = data["missing"]
        same = data["family"][:, 0] == data["family"][:, 1]
        cells = dict(
            indexed=~missing,
            missing=missing,
            indexed_cross_family=~missing & ~same,
            missing_cross_family=missing & ~same,
            indexed_same_family=~missing & same,
        )
        result = {key: summarize(data, mask) for key, mask in cells.items()}
        path = issue.ROOT / "pairs.npz"
        with path.open("xb") as stream:
            np.savez(stream, **data)
        report = dict(
            cells=result,
            metrics=METRICS,
            arms=ARMS,
            grade=grammar.digest(__file__),
            source=PIN,
            control=parity.GRADE,
            pairs=grammar.digest(path),
            allow_promotion=False,
            oracle_inventory=True,
        )
    report.update(process=usage.process(), scope=scope.report())
    grammar.stamp(issue.ROOT / "grade.json", report)
    print(report["process"], report["scope"])


if __name__ == "__main__":
    main()
