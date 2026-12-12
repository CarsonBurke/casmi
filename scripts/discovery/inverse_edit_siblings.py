"""Postgrade attribution on frozen literal positions sharing a measured parent."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inverse_edit_movement_grade as grade
from scripts.discovery.refit_model_data import digest, require

m = grade.m
d = m.d
PIN = "9a44c6e8399141f287a056faa26f38fd7da5837dd9ed45136d138cf14472991c"


def replay(x, lib, q):
    store = m.structures(np.empty((0, 3), np.int32), x, lib)
    source = d.ref.raw.source
    peaks = source._arrays(d.ref.metadata.panel_spectra.LIBRARY, source.PHYSICAL)
    idx = np.unique(x["pairs"][:, 2])
    chosen = lib.row[idx]
    off = peaks.peak_off
    lo, hi = off[chosen], off[chosen + 1]
    ptr = np.r_[0, (hi - lo).cumsum()]
    pos = np.repeat(lo - ptr[:-1], hi - lo) + np.arange(ptr[-1])
    extract = m.scans((ptr, peaks.mz[pos], peaks.intensity[pos]), lib.pmz[idx])

    def parent(j):
        return extract(np.searchsorted(idx, j))

    return list(m.blocks(x["edges"], x["pairs"], lib, m.scans(q.native, q.pmz), parent, store))


def diagnostic(rows, coef, owner, true, panel, y):
    n = len(panel)
    rank = np.arange(len(owner)) + 1 - np.searchsorted(owner, owner)
    optimal = np.zeros(n)
    optimal[owner[true]] = 1 / rank[true]
    old = optimal.copy()
    masks = grade.audit.cells(panel)
    price = np.where(masks["c3"], 0.15 / 238, 0.85 / 607)
    links = []
    left = set()
    indicated = set()
    siblings = set()
    for _, positions, common, site, labels, w, _ in rows:
        pos, back = np.unique(positions, return_inverse=True)
        if len(pos) < 2 or not true[pos].any():
            continue
        hit = int(np.flatnonzero(true[pos])[0])
        who = owner[pos[hit]]
        siblings.update((pos[hit], p) for p in pos if not true[p])
        optimal[who] = max(optimal[who], 1 / rank[pos[0]])
        z = common @ coef[:-2] + site @ coef[-2:]
        ll = labels * z - np.logaddexp(z, 0)
        group = np.zeros((len(pos), len(w)))
        np.add.at(group, back, ll)
        group /= np.bincount(back)[:, None]
        diff = group[hit] - np.delete(group, hit, axis=0)
        other = np.delete(pos, hit)
        assigned = (np.abs(site[back == hit]) > 1e-7).any((0, 2))
        discrim = (np.abs(diff) > 1e-7).any(0)
        margin = diff @ w
        win = margin > 1e-7
        tie = abs(margin) <= 1e-7
        for r, t in zip(other, tie, strict=True):
            if not t:
                indicated.add((pos[hit], r))
            if r < pos[hit]:
                left.add((pos[hit], r))
        links.append(
            [
                who,
                len(other),
                w.sum(),
                w @ assigned,
                w @ discrim,
                win.mean(),
                tie.mean(),
                (other > pos[hit]).mean(),
                float((margin >= -1e-7).all()),
                float(tie.all()),
            ]
        )
    a = np.array(links)
    require(len(np.unique(a[:, 0])) == 144, "changed truth support")
    pairs = np.array(sorted(siblings))
    who = owner[pairs[:, 0]]
    strength = y["site_delta"][pairs[:, 0]] - y["site_delta"][pairs[:, 1]]
    report = {}
    for name, cell in dict(all=masks["all"], members=masks["v13_C1C2"], masked=masks["c3"]).items():
        s = a[cell[a[:, 0].astype(int)]]
        keep = cell[who]
        report[name] = dict(
            links=len(s),
            owners=len(np.unique(s[:, 0])),
            pairs=int(keep.sum()),
            assigned=float(s[:, 3].sum() / s[:, 2].sum()),
            discriminating=float(s[:, 4].sum() / s[:, 2].sum()),
            link_win=float(s[:, 5].mean()),
            link_tie=float(s[:, 6].mean()),
            link_v13=float(s[:, 7].mean()),
            unresolved=int(s[:, 9].sum()),
            pair_win=int((keep & (strength > 1e-7)).sum()),
            pair_tie=int((keep & (abs(strength) <= 1e-7)).sum()),
            pair_v13=int((keep & (pairs[:, 0] < pairs[:, 1])).sum()),
            ceiling=float(price[cell] @ (optimal - old)[cell]),
            recoverable=int((optimal[cell] > old[cell]).sum()),
        )
    require(np.allclose(old, panel["v13_raw_window"].to_numpy()), "wrong anchor")
    losses = {}
    for name, reference in (("site", "base"), ("combined", "spectral")):
        first = rank == 1
        prior = y[reference][first]
        now = y[name][first]
        drop = true[prior] & ~true[now]
        losses[name] = dict(
            firsts=int(drop.sum()),
            siblings=sum((a, b) in siblings for a, b in zip(prior[drop], now[drop], strict=True)),
            distinct=sum((a, b) in indicated for a, b in zip(prior[drop], now[drop], strict=True)),
        )
    return dict(
        cells=report,
        losses=losses,
        distinct_pairs=len(indicated),
        v13_blockers=len(left),
        distinct_blockers=len(left & indicated),
    )


def run():
    parent = m.read_receipt(m.ROOT / "movement_grade.json", PIN)
    require(parent["binding"]["source"] == digest(grade.__file__), "grade drift")
    receipt = m.read_receipt(m.ROOT / "movement.json", grade.PIN)
    require(receipt["binding"] == m.binding(), "motion drift")
    with np.load(d.checked(m.ROOT / "movement.npz", receipt["file"])) as f:
        y = dict(f)
    x = m.load()
    ids, q, lib = d.reference()
    require(np.array_equal(ids, y["ids"]), "wrong owner order")
    rows = replay(x, lib, q)
    coef = np.array(receipt["fit"]["coef"])
    values = m.intervention(rows, len(x["owner"]), coef)
    require(
        all(
            np.array_equal(z, y[k])
            for z, k in zip(values, ("strength", "site_delta", "compete"), strict=True)
        ),
        "changed evidence",
    )
    panel = grade.audit.align(np.sort(ids))
    panel = panel[np.searchsorted(panel["owner"].to_numpy(), ids)]
    owner = x["owner"]
    true = x["keys"] == panel["truth_key"].to_numpy().astype("S14")[owner]
    out = diagnostic(rows, coef, owner, true, panel, y)
    print(out)
    out.update(binding=dict(grade=PIN, operator=digest(__file__)))
    return out


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    d.io.stamp(m.ROOT / "siblings.json", report)
