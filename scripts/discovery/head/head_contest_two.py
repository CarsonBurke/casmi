"""Measure the information two-boundary products can add on the sealed top 15."""

import argparse
import json
from types import SimpleNamespace

import numpy as np

from scripts.discovery import atom_literal_council as prefixes
from scripts.discovery import atom_two_store as two
from scripts.discovery import head_contest as one
from scripts.discovery import head_contest_grade as grade
from scripts.discovery.refit_model_data import digest, require


def load(name, d):
    x, draw, g, b = one.structure(name)
    if name == "w1":
        ids, rows, _, loc, _ = one.c.menus.literal(("mk", "score"))
        axis = loc[0]
        order = one.c.ordered(
            axis,
            rows["mk"].to_numpy().astype("S14"),
            rows["ik14"].to_numpy().astype("S14"),
            rows["score"].to_numpy(),
        )
        size = np.bincount(axis[order], minlength=len(ids))
        positions = order[np.where(d["valid"], (size.cumsum() - size)[:, None] + np.arange(15), 0)]
        addr = draw[loc][positions]
        extra = two.load(name, two.PINS[name], device="cpu")
        second = SimpleNamespace(**{k: v.numpy() for k, v in extra._asdict().items()})
        require(
            np.array_equal(rows["score"].to_numpy()[positions], d["v13"]) and np.array_equal(ids, x.owners),
            "changed incumbent",
        )
    else:
        base = prefixes.incumbent(name)
        require(
            np.array_equal(x.owners, base.qid)
            and np.array_equal(x.owner, base.owner)
            and np.array_equal(base.score[base.top], d["v13"]),
            "changed prefix",
        )
        addr = draw[base.top]
        doc = grade.read_receipt(prefixes.ROOT / "pairs.json", prefixes.issued.PAIRS)
        second = prefixes.issued.archive.load(prefixes.ROOT / "pairs.npz", doc["sha256"])
    require(
        b.offsets.shape == second.offsets.shape and second.span.shape == b.u.shape, "mismatched boundaries"
    )
    return x, addr, g, b, second


def mixed(x):
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def boundaries(ids, g, b, t):
    width = b.offsets[ids + 1] - b.offsets[ids]
    count = width * (width - 1) // 2
    slot = np.repeat(np.arange(len(ids)), count)
    draw = ids[slot]
    # Enumerate triangular rows in increasing larger index.
    off = one.offsets(np.zeros_like(count), count)
    j = ((1 + np.sqrt(1 + 8 * off)) // 2).astype(int)
    i = off - j * (j - 1) // 2
    i += b.offsets[draw]
    j += b.offsets[draw]

    def sides(a, z):
        left, right = t.span[a], t.span[z] & 127
        inside = ((left & 127) <= right) & (right <= ((left >> 7) & 127))
        keep = inside == ((left & 16384) != 0)
        return np.where(keep, b.v[a], b.u[a]), np.where(keep, b.u[a], b.v[a]), b.mass[a, (~keep).astype(int)]

    def code(slot, u, v, w, x, ring):
        start = g.atom_off[ids[slot]]

        def edge(a, z):
            return mixed((g.atom[start + a].astype(np.uint64) << 32) + g.atom[start + z].astype(np.uint64))

        return mixed(edge(u, v) + edge(w, x) + np.uint64(37 if ring else 13))

    a, x, m = sides(i, j)
    c, y, n = sides(j, i)
    center = b.total[draw].astype(float) - m - n
    linear = code(slot, a, x, c, y, False)
    start, count = t.layout[ids].T
    ring = np.repeat(np.arange(len(ids)), count)
    draw = ids[ring]
    packed = t.pairs[one.offsets(start, count)].astype(np.int32)
    i = t.offsets[draw] + (packed & 255)
    j = t.offsets[draw] + ((packed >> 8) & 255)
    a, x, c, y = t.u[i], t.v[i], t.v[j], t.u[j]
    arc = t.prefix[i].astype(float) - t.prefix[j]
    mass = np.r_[center, arc, b.total[draw] - arc]
    require(np.all(mass > 0), "negative fragment")
    return (
        mass,
        np.r_[slot, ring, ring],
        np.r_[linear, code(ring, a, x, c, y, True), code(ring, x, a, y, c, True)],
    )


def evidence(x, idx, ids, g, b, t):
    _, mass, slot, code = one.inventory(ids, g, b)
    a, j, c = boundaries(ids, g, b, t)
    scan = one.spectrum(x, idx)
    first = one.observed(mass, slot, code, *scan, len(ids))
    result = one.observed(np.r_[mass, a], np.r_[slot, j], np.r_[code, c], *scan, len(ids))
    result["first"] = first["explained"]
    result["first_change"] = first["changed_any"]
    result["first_strong"] = first["strong"]
    result["products"] = np.bincount(j, minlength=len(ids))
    return result


def run(name):
    d = grade.load(name)
    p = grade.Panel(d)
    x, addr, g, b, t = load(name, d)
    rows = [evidence(x, i, ids, g, b, t) for i, ids in enumerate(addr)]
    tape = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    require(
        np.allclose(tape["first"], d["explained"])
        and np.array_equal(tape["first_change"], d["changed_any"])
        and np.array_equal(tape["first_strong"], d["strong"]),
        "different single-cut evidence",
    )
    require((tape["explained"] + 1.0e-8 >= d["explained"]).all(), "lost support")
    tape["same_signature"] = ~tape["changed_any"] & ((tape["exclusive"] + tape["lost"]) == 0)
    tape["same_strong"] = ~tape["changed_strong"] & ((tape["strong"] + tape["opposed"]) == 0)

    def stats(mask):
        def n(v):
            return int((v & mask).sum())

        def cost(v):
            return float(p.w @ ((mask & v) * (1 - 1 / grade.RANK)).sum(1))

        if not mask.any():
            return dict(n=0)
        return dict(
            n=int(mask.sum()),
            no_signature=n(tape["same_signature"]),
            no_strong=n(tape["same_strong"]),
            no_signature_rr=cost(tape["same_signature"]),
            no_strong_rr=cost(tape["same_strong"]),
            changed=n(tape["changed_any"]),
            changed_strong=n(tape["changed_strong"]),
            exclusive_win=n(tape["strong"] > tape["opposed"]),
            exclusive_loss=n(tape["strong"] < tape["opposed"]),
            intensity_win=n(tape["exclusive"] > tape["lost"]),
            intensity_loss=n(tape["exclusive"] < tape["lost"]),
            median={
                k: float(np.median(tape[k][mask]))
                for k in ("first", "explained", "neither", "shared", "changed", "products")
            },
        )

    p.diff["peak"] = np.sign(tape["strong"] - tape["opposed"])
    p.diff["explained"] = np.sign(tape["exclusive"] - tape["lost"])
    groups = dict(
        loss=p.truth,
        runner=p.truth & (grade.RANK == 2),
        near=p.truth & (d["environment"] >= 0.9),
        formerly_blind=p.truth & ~d["changed_any"] & ((d["exclusive"] + d["lost"]) == 0),
        cross=p.win & d["same"] & ~p.route,
        correct=p.live & p.head[:, None],
    )
    test = grade.contrasts(p)
    return dict(
        groups={k: stats(v) for k, v in groups.items()},
        matched={k: test[k] for k in ("peak", "explained")},
        hashes={k: one.sha(v) for k, v in tape.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=grade.PINS)
    name = parser.parse_args().panel
    pin = digest(__file__)
    with grade.usage.Scope() as scope, grade.threadpool_limits(limits=1):
        summary = run(name)
    require(pin == digest(__file__), "source drift")
    output = json.dumps(
        dict(
            panel=name,
            program=pin,
            parent=grade.PINS[name],
            report=summary,
            scope=scope.report(),
            process=grade.usage.process(),
            allow_evaluation=False,
            allow_promotion=False,
        ),
        indent=2,
        allow_nan=False,
    )
    path = one.ROOT / (name + "_two.json")
    with path.open("x") as f:
        f.write(output)
    print(digest(path), grade.usage.process())
