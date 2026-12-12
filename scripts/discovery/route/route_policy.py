import hashlib
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence

from scripts.discovery.assembly_union import DENOMINATOR, LIMIT, MIXTURES, ROLES, combined, pad, votes


def select(
    rows: Sequence[Sequence[str | None]],
    neighborhoods: Mapping[str, Hashable] | None = None,
) -> list[str | None]:
    if len(rows) != len(ROLES):
        raise ValueError("incorrect component count")
    ballots = [votes(pad(row)) for row in rows]
    weights = MIXTURES["union"]
    ties = {s: hashlib.blake2b(s.encode(), digest_size=8).digest() for s in set().union(*ballots)}
    ordered = combined(ballots, weights, ties)

    counts = Counter()
    gains = {}
    for spelling in ordered:
        parent, site, pure, mixed = support = [b.get(spelling, 0) for b in ballots]
        if neighborhoods is None:
            group = (bool(parent or site), bool(pure), bool(mixed))
        else:
            if spelling not in neighborhoods or neighborhoods[spelling] is None:
                raise ValueError("missing neighborhood for offered spelling")
            group = neighborhoods[spelling]
        counts[group] += 1
        if counts[group] <= LIMIT:
            score = sum(w * v for w, v in zip(weights, support, strict=True))
            gains[spelling] = score * (DENOMINATOR // counts[group])

    return pad(sorted(gains, key=gains.get, reverse=True)[:LIMIT])
