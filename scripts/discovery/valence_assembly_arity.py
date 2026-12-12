"""Post-support counts. No labels or per-owner results are passed to generation."""

from collections import Counter

import numpy as np

from casmi import usage
from scripts.discovery import valence_assembly_support as oracle


def run():
    table = oracle.va.load(oracle.ARCHIVE)
    donors = oracle.availability(table)
    ix, missing, _ = oracle.populations()
    present = Counter()
    size = Counter()
    minimal = Counter()
    beyond = Counter()
    branch = Counter()
    charge = Counter()
    for i in ix[missing]:
        v = donors[table["route"][i]]
        links = oracle.own(table, "terminal", i)
        cells = oracle.own(table, "block", i)
        terms = links[:, :2].flatten()
        port = table["data"][table["off"][terms]]
        active = v.terminal[terms]
        direct = active.reshape(-1, 2).all(1).any()
        candidates = []
        for j, center in enumerate(cells[:, 0]):
            if not v.block[center]:
                continue
            sub = np.flatnonzero(links[:, 2:].ravel() == j) ^ 1
            if len(sub) >= 2 and active[sub].all():
                candidates.append(
                    (len(sub), tuple(sorted(port[sub].tolist())), int(table["data"][table["off"][center]]))
                )
        present.update(set(k for k, _, _ in candidates))
        if candidates:
            minimal[min(candidates)[0]] += 1
        if not direct and candidates:
            d, parts, n = min(candidates)
            beyond[d] += 1
            size[n] += 1
            branch[(d, sum(s < 3 for s in parts))] += 1
        keys = [oracle.va.key(table, c) for c in cells[:, 0]]
        z = np.concatenate([a[1 : a[0] + 1] for a in keys])
        charge[(int((((z >> 8) & 31) - 16).sum()), int(((z >> 13) & 31).sum() - table["formula"][i, 1]))] += 1
    return dict(
        present=dict(present),
        minimum=dict(minimal),
        extra=dict(beyond),
        size=dict(size),
        branch={str(k): v for k, v in branch.items()},
        charge={str(k): v for k, v in charge.items()},
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        out = run()
    out.update(usage=usage.process(), scope=scope.report())
    print(out)
    oracle.va.io.stamp(oracle.va.ROOT / "arity.json", out)
