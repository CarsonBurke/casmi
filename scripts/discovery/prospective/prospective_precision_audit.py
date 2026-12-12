"""Conditional identity capacity of tighter product and complement mass windows.

Test inputs only. The output contains no identifiers, candidate trajectories,
true labels or per-owner claims.
"""

from __future__ import annotations

import json
from collections import defaultdict
from time import process_time

import numpy as np

from casmi import usage
from scripts.discovery import prospective_contrast as selector
from scripts.discovery import prospective_precision as p
from scripts.discovery.prospective_frame import require, sha

audit = p.ledger.audit
tail = audit.incidence.tail
OUT = p.ledger.ROOT / "receipt.json"
COLUMNS = ("pairs", "pre", "post", "top25", "top25_post", "top2", "top2_post", "owners")
WINDOWS = "6f3a0538982c0d23691e39e7ee5e798761c42b013569728d1ad3bbfa34b97f84"


def binding():
    require(sha(p.windows.__file__) == WINDOWS, "changed residual convention")
    return dict(
        **p.ledger.inc.prior.DENY,
        role="descriptive physical capacity on 400 public measurements",
        producer=sha(__file__),
        projection=sha(p.__file__),
        residuals=WINDOWS,
        prior=p.ledger.binding(),
        events=p.PIN,
    )


def prices():
    # The authorization binds these scores to the same menu and deployment order.
    ref = audit.reference
    doc = ref.old.load(ref.ROOT / "authority.json", audit.PRICE)
    values = ref.old.load(ref.ROOT / "authority.npz", doc["prices"])
    require(np.array_equal(values["scores"] + values["delta"], values["final"]), "different scores")
    return values["scores"], values["final"]


class Totals:
    def __init__(self):
        self.splits = defaultdict(lambda: np.zeros(len(COLUMNS), np.float64))
        self.density = defaultdict(lambda: np.zeros(5, np.int64))
        self.selected = defaultdict(list)
        self.top = defaultdict(lambda: np.zeros(8, np.int64))

    def increment(self, label, table, mask):
        self.splits[label][:-1] += mask @ table
        self.splits[label][-1] += int(mask.any())

    def frequencies(self, label, data):
        # Per-occurrence density of reachable physical candidates, in the original and both shifts.
        n = np.count_nonzero(data, axis=1)
        self.density[label] += [int(bool(n.shape[1])), n.shape[1], *n.sum(axis=1)]

    def favored(self, key, data, best, runner):
        left = data[best]
        right = data[runner]
        pos = (left > 0) & (right == 0)
        neg = (right > 0) & (left == 0)
        other = (left != right) & (left > 0) & (right > 0)
        self.top[key] += [
            1,
            int(bool(len(left))),
            pos.sum(),
            neg.sum(),
            other.sum(),
            int(pos.any() and not neg.any()),
            int(neg.any() and not pos.any()),
            int(pos.any() and neg.any()),
        ]

    def summary(self):
        return dict(
            columns=COLUMNS,
            split={k: v.tolist() for k, v in self.splits.items()},
            exposure={k: v.tolist() for k, v in self.density.items()},
            top={k: v.tolist() for k, v in self.top.items()},
            gap={k: audit.gaps(v) for k, v in self.selected.items()},
        )


def row_weights(menu, pre, rank):
    i, j = menu.i[menu.tie], menu.j[menu.tie]
    top = np.maximum(rank[i], rank[j])
    mass = menu.mass[menu.tie]
    return np.column_stack(
        (np.ones(len(i)), pre[i] * pre[j], mass, top < 25, mass * (top < 25), top < 2, mass * (top < 2))
    )


def inspect(out, group, pre, post, broad, precise, slots, flags, measured_prefix):
    ranking = np.argsort(-post, kind="stable")
    menu = selector.Slate(group, measured_prefix, selector.probability(post))
    table = row_weights(menu, selector.probability(pre), np.argsort(ranking))
    i, j = menu.i[menu.tie], menu.j[menu.tie]
    best, runner = ranking[:2]
    paired = menu.prefix[best] == menu.prefix[runner]
    full = broad[0, i] != broad[0, j]
    matched = p.balanced(broad)
    keysets = {"active": np.ones(len(slots), bool), "balanced": matched}
    never = ~full.any(axis=1)
    out.increment("broad/prefix_ties", table, np.ones(len(i), bool))
    out.increment("broad/eligible_split", table, ~never)
    repeat = (flags & tail.REPEAT) != 0
    tag = {
        "repeat": repeat,
        "single": ~repeat,
        "changed_ce": (flags & tail.CE_REPEAT) != 0,
        "unanchored": repeat & (flags & tail.RETAINED_PARTNER == 0),
    }
    for key, valid in keysets.items():
        out.frequencies("broad/" + key, broad[:, :, valid])
    for kind, (heads, observations) in zip(p.KINDS, precise, strict=True):
        for side, label in enumerate(p.SIDES):
            first, extra = heads[side], observations[side]
            retained = (first[i] != first[j]).any(axis=1)
            bits = extra[i] ^ extra[j]
            diff = bits > 0
            new = diff.any(axis=1)
            both = retained | new
            answers = dict(
                retained=retained,
                omitted=new,
                any=both,
                omitted_only=new & ~retained,
                additional_over_broad=both & never,
                omitted_after_broad=new & never,
                broad_split_still_new=new & ~never,
                same_witness=(diff & full).any(axis=1),
                k1=((bits & 1) != 0).any(axis=1),
                k2=((bits & 2) != 0).any(axis=1),
                balanced=diff[:, matched].any(axis=1),
            )
            for name, sel in tag.items():
                answers[name] = diff[:, sel].any(axis=1)
            for name, hit in answers.items():
                out.increment(f"{kind}/{label}/{name}", table, hit)
            if paired:
                for name, sel in keysets.items():
                    out.favored(f"{kind}/{label}/{name}", extra[:, sel], best, runner)
                out.favored(f"{kind}/{label}/prefix", first, best, runner)
        out.frequencies(f"{kind}/prefix", heads)
        for key, valid in keysets.items():
            label = f"{kind}/{key}"
            data = np.ascontiguousarray(observations[:, :, valid])
            out.frequencies(label, data)
            if not valid.any() or menu.mass.sum() == 0:
                continue
            estimates = p.controls_at(menu, slots[valid], data)
            avg = (estimates[0, 1][0] + estimates[0, 2][0]) / 2
            for read, values in (("real", avg), ("null", estimates[1, 2][0])):
                out.selected[label + "/" + read].append(values)
            for (a, b), (_, one, other) in estimates.items():
                key = f"{label}/selected_{a}{b}"
                out.increment(key + "_first", table, one)
                out.increment(key + "_second", table, other)


def calculate(real, fine, controls, t, groups, logits, *, prefix_ok):
    pre, post = logits
    n = len(groups)
    owner, addr = tail.pages(t)
    edge = np.searchsorted(owner, np.arange(n + 1))
    out = Totals()
    start = process_time()
    for q in range(n):
        h = slice(q, q + 1)
        block = slice(edge[q], edge[q + 1])
        valid = controls["eligible"][block].ravel()
        ids = addr[block].ravel()[valid]
        broad = np.stack(
            [
                audit.marks(table[block])[:, valid]
                for table in (real[n:], controls["positive"], controls["negative"])
            ]
        )
        full_head = audit.marks(real[h])
        heads = []
        for matrix in fine:
            first = np.stack([audit.marks(part[h])[:, prefix_ok[q]] for part in matrix])
            extra = np.stack([audit.marks(part[n:][block])[:, valid] for part in matrix])
            heads.append((first, extra))
        inspect(out, groups[q], pre[q], post[q], broad, heads, ids, t.flags[ids], full_head)
        if q in (0, 63):
            print("Precision profile", q + 1, process_time() - start, usage.process(), flush=True)
    return out.summary()


def run(scope):
    require(not OUT.exists(), "already issued")
    proof = binding()
    real, fine, controls, t, groups, x, stats = p.project()
    print("Authenticated residuals", stats, usage.process(), flush=True)
    logits = prices()
    eligible = audit.shadow.eligible(x[:, :, 0], x[:, :, 2], p.windows.SHIFT)
    result = calculate(real, fine, controls, t, groups, logits, prefix_ok=eligible)
    original = result["split"]["broad/prefix_ties"]
    require(
        result["split"]["broad/eligible_split"][0] == 8378
        and original[0] == 27297
        and original[5] == 101
        and abs(original[2] - 15.559687377717099) < 1e-9,
        "changed competitive class definition",
    )
    require(proof == binding(), "changed issuer")
    doc = dict(binding=proof, exact=stats, summary=result, process=usage.process(), scope=scope.report())
    with OUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUT), doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
