"""Read physical cross-route contacts and split head margins, without changing rankings."""

import json

import numpy as np

from casmi import usage
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_grade as grade
from scripts.discovery import unified_writer as issue
from scripts.discovery.frontier_real import require

GRADE = "97a8b74592b2c79d6c057c5e83133872a035a6d34a84878159143b83257d3498"
SPLITS = (256, 768, 1024)


def contacts(codes, existing, expected):
    """Only accept a digest join when all matches are unambiguous and equal verified counts."""
    order = np.argsort(existing)
    sorted_ids = existing[order]
    lo = np.searchsorted(sorted_ids, codes)
    hi = np.searchsorted(sorted_ids, codes, side="right")
    same = hi > lo
    require(same.sum() == expected and ((hi - lo) <= 1).all(), "unverified digest assignment")
    return same, order[lo[same]]


def split(packed, query, total):
    """Isomer('catalogue') concatenates a unit bit vector and a unit learned embedding."""
    active = np.unpackbits(packed, bitorder="big").astype(float)
    scale = np.sqrt(active.sum())
    require(scale > 0 and len(query) > len(active), "bad packed vector")
    by_family = np.add.reduceat(active * query[: len(active)], np.r_[0, np.asarray(SPLITS) * 8]) / scale
    fixed = by_family.sum()
    return np.r_[total, fixed, float(total) - fixed, by_family, active.sum()]


def summarize(t):
    return dict(mean=t.mean(0).tolist(), quantiles=np.quantile(t, [0.00, 0.1, 0.5, 0.9, 1], axis=0).tolist())


def run():
    root = issue.ROOT
    signed = json.loads(grade.verified(root / "grade.json", GRADE).read_bytes())
    require(
        signed["grade"] == grammar.digest(grade.__file__) and not signed["allow_promotion"], "changed judge"
    )
    with np.load(grade.verified(root / "decisions.npz", signed["decisions"]), allow_pickle=False) as f:
        rows = dict(f)
    menu, prices = issue.issued(signed["issue"])
    receipt = issue.p.rotation_grade_issue.read_receipt(root / "menus.json", issue.MENU)
    bits = np.memmap(
        grade.verified(root / "bits.u8", receipt["bits"]),
        mode="r",
        dtype="u1",
        shape=(receipt["unique"], 1152),
    )
    encoded = grade.verified(root / "encoded.f32", issue.menus.source()["query"])
    q = np.fromfile(encoded, dtype="<f4").reshape(len(menu["owners"]), 9472)
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    tape, _, _ = grade.controls(bank, layout)
    archive = DigestStore()
    archive.check()
    identity = archive.identity
    owners = np.searchsorted(bank.owners, menu["owners"])
    require(np.array_equal(bank.owners[owners], rows["owners"]), "invalid owners")
    codes = grade.database.digests(menu["exact"])
    overlap, comparisons, traces = [], [], []
    for i, j in enumerate(owners):
        sl = slice(*menu["ptr"][i : i + 2])
        ids = menu["slots"][sl]
        db = tape[layout.scores[j] : layout.scores[j + 1]]
        start = bank.rep_start[bank.group[j]]
        same, local = contacts(codes[ids], identity[start : start + len(db)], rows["audit"][i, 2])
        p = prices[sl]
        if len(local):
            prior = bank.bits[layout.starts[j] + local]
            fresh = bits[ids[same]]
            distance = np.column_stack(
                [np.bitwise_count(x).sum(1) for x in np.split(prior ^ fresh, SPLITS, axis=1)]
            )
            overlap.append(np.column_stack((np.full(len(local), i), p[same], db[local], distance)))
        remaining = np.flatnonzero(~same)
        if not len(remaining):
            continue
        winner = remaining[np.argmax(p[remaining])]
        incumbent = np.argmax(db)
        comparisons.append(i)
        traces.append(
            [
                split(bank.bits[layout.starts[j] + incumbent], q[i], db[incumbent]),
                split(bits[ids[winner]], q[i], p[winner]),
            ]
        )
    matched = np.concatenate(overlap)
    query = np.asarray(comparisons)
    heads = np.asarray(traces)
    price = np.abs(matched[:, 1] - matched[:, 2])
    diff = matched[:, 3:].sum(1)
    exact = diff == 0
    require(len(matched) == rows["audit"][:, 2].sum(), "wrong duplicate counts")
    credit = grade.credit(rows["counts"])[query]
    lost = (credit[:, 0, 1] == 1) & (credit[:, 2, 1] == 0)
    indexed = ~rows["missing"][query]
    sample = np.flatnonzero(lost)
    pos = sample[np.argsort((heads[:, 1, 0] - heads[:, 0, 0])[sample])[len(sample) // 2]]
    return dict(
        grade=GRADE,
        code=grammar.digest(__file__),
        allow_promotion=False,
        matched=len(matched),
        owners=int(np.unique(matched[:, 0]).size),
        exact_inputs=int(exact.sum()),
        changed_per_family=(matched[:, 3:] != 0).sum(0).tolist(),
        differences_per_family=matched[:, 3:].sum(0).tolist(),
        abs_diff=summarize(price),
        exact_abs_diff=summarize(price[exact]),
        drift=int((price > 5e-5).sum()),
        exact_drift=int((price[exact] > 5e-5).sum()),
        duplicate_scale=summarize(matched[:, 1:3]),
        fields=["total", "explicit", "learned", "morgan2", "morgan3", "pair", "torsion", "active"],
        median_loss=dict(owner=int(rows["owners"][query[pos]]), heads=heads[pos].tolist()),
        cells={
            k: dict(
                n=int(mask.sum()),
                db=summarize(heads[mask, 0]),
                new=summarize(heads[mask, 1]),
                gap=summarize(heads[mask, 1] - heads[mask, 0]),
                better=(heads[mask, 1] > heads[mask, 0]).sum(0).tolist(),
            )
            for k, mask in dict(
                indexed=indexed, missing=~indexed, lost=lost, retained=(credit[:, 0, 1] == 1) & ~lost
            ).items()
        },
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    grammar.stamp(issue.ROOT / "parity.json", report)
    print(report["process"], report["scope"])
