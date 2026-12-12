"""Cardinality-only bounds on shared inventory, averaged over pairs of recipients."""

from __future__ import annotations

from pathlib import Path

from casmi import receipt, usage
from scripts.discovery.system_supply import ROOT, deployments, published, require

FIRST = "5592abe4e2a60f0abadab911c6443c8030e9e3f1388108ef76bbe18edde24365"


def overlap(a, b, universe):
    """Mean number shared for two uniformly and independently selected recipients."""
    pairs = sum(v["n"] for v in a.values()) * sum(v["n"] for v in b.values())
    require(pairs > 0 and all(v["n"] > 0 for v in (*a.values(), *b.values())), "empty exposure")
    result = {}
    exact = sum(a[i]["n"] * b[i]["n"] for i in a.keys() & b.keys())
    for field, total in universe.items():
        low, high = 0, 0
        for i, left in a.items():
            for j, right in b.items():
                n = left["n"] * right["n"]
                x, y = left[field], right[field]
                require(0 <= x <= total and 0 <= y <= total, "invalid cardinality")
                require(i != j or x == y, "different size under a shared mask")
                low += n * (x if i == j else max(0, x + y - total))
                high += n * min(x, y)
        result[field] = [low / pairs, high / pairs]
    return dict(pairs=pairs, identical=exact / pairs, expected_intersection=result)


def main():
    output = ROOT / "overlap.json"
    require(not output.exists(), "overlap already published")
    with usage.Scope() as scope:
        require(receipt.file_digest(ROOT / "report.json")["sha256"] == FIRST, "changed parent")
        state = published()
        require(
            state["mixed"]["base"] == "0164c5a046444a46438fd1707ab071ce7d86248e1060a22c0ee4c56243790f80"
            and state["mixed"]["expanded"]
            == state["system_mixed"]["expanded"]
            == "d1358e66c66d1166188fdc029e7cb025849b4c79078e0343e2eadaca1eddb6ac"
            and state["fit"]["structures"] == state["system_fit"]["structures"] == 602
            and state["fit"]["rows"] == state["system_fit"]["rows"] == 1534,
            "different candidate universes",
        )
        universe = dict(donors=4492, measured=95174, expanded=139765, supervised=602, contrasts=932)
        result = overlap(*deployments(state), universe)
    result.update(
        universe=universe,
        first=FIRST,
        source=receipt.file_digest(Path(__file__)),
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    receipt.write(output, result)
    print(receipt.file_digest(output), result)


if __name__ == "__main__":
    main()
