"""Post-grade bounds on the structural input and the two internal score channels.

The query-dependent and global envelopes use labels and cannot select a policy.
This reads released components, the sparse similarity ledger and static weights.
"""

import json
import mmap
from collections import defaultdict
from fractions import Fraction

import numpy as np
import torch

from casmi import metric, usage
from casmi.compile_cache import grant
from scripts.discovery import (
    adaptive_fit,
    capacity_weights,
    catalogue_replay,
    join_decisions,
    panel_ancestry,
    panel_spectra,
    refit_catalogue_build,
    refit_structure,
    rotation_grade_issue,
)
from scripts.discovery import (
    challenge_live_adaptive_grade as live,
)
from scripts.discovery.refit_model_data import require

GRADE = "f8ac576d5ef630bbd60d275875b8b9a6c79bf880ac313d07d29fa14811798f8d"
BYTES = (256, 512, 256, 128)


def rr(higher):
    return 1 / (1 + higher) if higher < metric.MAX_RANK else 0.0


def _rank_events(first, last, keys, answer):
    """Return the rank at x=0 and increments at and after each crossing.

    Scores follow first*(1-x)+last*x. Fractions preserve the exact ties on
    these frozen FP32 prices. Lexicographic keys break ties on this archive.
    """
    changes = defaultdict(lambda: [0, 0])
    start = 0
    dominated = 0
    a0 = Fraction(float(first[answer]))
    a1 = Fraction(float(last[answer]))
    for i, key in enumerate(keys):
        if i == answer:
            continue
        tie = int(key < keys[answer])
        p = Fraction(float(first[i])) - a0
        q = Fraction(float(last[i])) - a1
        start += int(p > 0) if p else tie
        dominated += int(p > 0 and q > 0)
        if p == q or p * q > 0:
            continue
        point = p / (p - q)
        before = tie if point == 0 else int(p > 0)
        after = tie if point == 1 else int(q > 0)
        changes[point][0] += tie - before
        changes[point][1] += after - tie
    return start, changes, dominated


def envelope(offsets, keys, truth, weights, first, last):
    """Oracle upper bounds at every achievable ratio including both endpoints."""
    total = defaultdict(lambda: [0.0, 0.0])
    value = oracle = 0.0
    solved = reachable = dominated = first_wins = end_wins = 0
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        rows = keys[a:b]
        hit = np.flatnonzero(rows == truth[i])
        require(len(set(rows)) == b - a, "repeated archive key")
        if not len(hit):
            continue
        reachable += 1
        start, updates, n = _rank_events(first[a:b], last[a:b], rows, hit[0])
        dominated += int(n > 0)
        first_wins += int(start == 0)
        w = weights[i]
        value += w * rr(start)
        best = rank = start
        for x in sorted(updates):
            at = rank + updates[x][0]
            after = at + updates[x][1]
            require(min(at, after) >= 0 and max(at, after) < b - a, "rank out of range")
            best = min(best, at, after)
            total[x][0] += w * (rr(at) - rr(rank))
            total[x][1] += w * (rr(after) - rr(at))
            rank = after
        end_wins += int(rank == 0)
        solved += int(best == 0)
        oracle += w * rr(best)
    before = maximum = value
    for x in sorted(total):
        at = value + total[x][0]
        value = at + total[x][1]
        maximum = max(maximum, at, value)
    require(maximum <= oracle + 1e-12, "invalid envelope")
    return dict(
        reachable=reachable,
        dominators=dominated,
        mixed=reachable - solved - dominated,
        either=solved,
        vector_first=first_wins,
        explicit_first=end_wins,
        vector_rr=before,
        explicit_rr=value,
        global_rr=maximum,
        per_query_rr=oracle,
        events=len(total),
    )


def historical():
    prices, _ = live.release()
    ids, owner, tab = live.source.offers()
    p = live.population(live.source.base.DATA).sort("uid")
    require(
        ids.equals(p["uid"])
        and np.array_equal(np.unique(owner), np.arange(845))
        and (np.diff(owner) >= 0).all(),
        "support",
    )
    labels = p["truth_key"].to_numpy()
    masked = p["masked_c3"].to_numpy()
    keys = tab["mk"].to_numpy()
    weights = 0.85 * (~masked) / (~masked).sum() + 0.15 * masked / masked.sum()
    offsets = np.r_[0, np.bincount(owner).cumsum()]
    n = len(owner)
    vector = prices["structure/vector"][:n]
    direct = prices["structure/fingerprint"][:n]
    native = prices["structure"][:n]
    result = {}
    for k, x in (("original", native), ("recombined", vector.astype(float) + direct.astype(float))):
        ordered = live.judge.order(offsets[:-1], keys, x)
        result[k] = float(weights @ live.judge.paid(ordered, labels))
    require(abs(result["original"] - 0.182112) < 1e-6, "archived score changed")
    for name, signal in (("normalized", direct), ("active", prices["structure/evidence"][:n])):
        result[name] = envelope(offsets, keys, labels, weights, vector, signal)
    return result


def distance(a, b):
    require(a.shape == b.shape and a.shape[1] == sum(BYTES), "changed bit columns")
    return np.stack(
        [np.bitwise_count(x).sum(1, dtype=np.int32) for x in np.split(a ^ b, np.cumsum(BYTES)[:-1], axis=1)],
        axis=1,
    )


def names(bank, query, slots):
    off, heap = map(refit_catalogue_build._read, ("smiles_off", "smiles_heap"))
    g = bank.group[query]
    rows = bank.rep_start[g] + np.array(slots) - bank.off[g]
    return [heap[off[r] : off[r + 1]].tobytes().decode() for r in rows]


def example(c, counts, i, s):
    index = c.answers[i]
    x, y = c.bank.bits[[index, s]]
    return dict(
        owner=int(c.bank.owners[i]),
        placement=counts[i].tolist(),
        distance=distance(x[None], y[None])[0].tolist(),
        drawings=names(c.bank, i, [index, s]),
    )


def geometry():
    c = catalogue_replay.prepare(catalogue_replay.CONTROL)
    _, all_counts, order = join_decisions.control(GRADE, len(c.answers))
    counts = all_counts[:, 0]
    c.bank.bits._mmap.madvise(mmap.MADV_RANDOM)
    e = c.edges
    sel = e.value == 1.0
    i = e.owner[sel]
    slot = e.slot[sel] - c.layout.scores[i] + c.layout.starts[i]
    require(
        (c.answers[i] != slot).all() and np.array_equal(np.unique(i), np.flatnonzero(e.best == 1.0)),
        "wrong collision addresses",
    )
    hamming = distance(c.bank.bits[c.answers[i]], c.bank.bits[slot])
    require((hamming[:, 0] == 0).all(), "not identical Morgan-2")
    output = []
    for n in range(4):
        unresolved = hamming[:, : n + 1].sum(1) == 0
        ties = np.bincount(i[unresolved], minlength=len(counts))
        upper = metric.expected_rr(np.zeros_like(ties), ties)
        output.append(
            dict(
                n=int((ties > 0).sum()),
                pairs=int(ties.sum()),
                max=int(ties.max()),
                debit=float(np.mean(1 - upper)),
            )
        )
    require((counts[:, 1] >= ties).all(), "identical fingerprints with different placements")
    cases = []
    if len(i):
        for k in np.argsort(hamming.sum(1), kind="stable"):
            if len(cases) >= 3:
                break
            if all(x["owner"] != c.bank.owners[i[k]] for x in cases):
                cases.append(example(c, counts, i[k], slot[k]))
    found = c.answers >= 0
    q = np.flatnonzero(found)
    reps = c.bank.rep_start[c.bank.group[q]]
    best = order[0, q, 0] - reps + c.layout.starts[q]
    lost = q[best != c.answers[q]]
    rival = best[best != c.answers[q]]
    require(
        (rival >= c.layout.starts[lost]).all() and (rival < c.layout.ends[lost]).all(),
        "leader outside formula",
    )
    source = c.bank.bits[c.answers[q]]
    x, y = source[best != c.answers[q]], c.bank.bits[rival]
    h = distance(x, y)
    case = int(np.argsort(h.sum(1), kind="stable")[len(h) // 2])
    train = refit_structure.load()
    taken = train.bits[np.searchsorted(train.owners, c.bank.owners[q])]
    diff = distance(taken, source)
    bits = [np.bitwise_count(z).sum(1) for z in np.split(source, np.cumsum(BYTES)[:-1], axis=1)]
    correct = metric.expected_rr(*counts[q].T)
    wrong = best != c.answers[q]
    same = np.all(diff == 0, axis=1)
    other = diff[:, 1] != 0
    require(same.sum() == 16320 and other.sum() == 949, "drawing drift")
    drift = {}
    for k, t in (("equal", same), ("torsion", ~same & ~other), ("drawing", other)):
        drift[k] = dict(
            n=int(t.sum()),
            rr=float(correct[t].mean()),
            debit=float((1 - correct[t]).sum() / len(found)),
            lost=int((wrong & t).sum()),
            lost50=int((wrong & t & (diff.sum(1) >= 50)).sum()),
        )
    return dict(
        collisions=output,
        examples=cases,
        debit=drift,
        leader=dict(
            n=len(lost),
            strict=int((counts[lost, 0] > 0).sum()),
            quantiles=np.quantile(h.sum(1), [0.1, 0.5, 0.9]).tolist(),
            per_channel=np.median(h, axis=0).tolist(),
            over100=int((h.sum(1) >= 100).sum()),
            example=example(c, counts, lost[case], rival[case]),
        ),
        bit_share=(np.sum(bits, 1) / np.sum(bits)).tolist(),
    )


def weights():
    root = adaptive_fit.ROOT / "fit"
    report = rotation_grade_issue.read_receipt(root / "fit.json", live.issue.FIT)
    path = root / "weights.pt"
    parent = panel_ancestry.Parent(**report["parent"])
    before = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(
        report["weights"] == digest
        and report["weight_bytes"] == before[2]
        and report["contract"] == adaptive_fit.contract()
        and parent.artifact == str(path),
        "wrong fit",
    )
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")["structure"]
    key = ("mass", "log_odds.weight", "query.weight", "structure.0.weight")
    geom = capacity_weights.geometry(*(state[x] for x in key))
    require(abs(geom["alignment"] - 0.287) < 0.001, "wrong linear control")
    result = {"linear_alignment": geom["alignment"]}
    for k, t in (("read", state[key[1]]), ("encode", state[key[3]].T)):
        norms = t.square().sum(1)
        result[k] = [float(z.sum() / norms.sum()) for z in torch.split(norms, tuple(8 * v for v in BYTES))]
    require(panel_ancestry._identity(path) == before, "changed weights")
    return result


if __name__ == "__main__":
    torch.set_num_threads(min(grant(), 2))
    with usage.Scope() as scope:
        for fn in (geometry, weights, historical):
            print(fn.__name__, json.dumps(fn(), allow_nan=False), flush=True)
    print(usage.process(), scope.report())
