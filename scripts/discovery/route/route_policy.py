"""Fixed-budget coverage over the four assembly_union ballots."""

import hashlib
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence

from scripts.discovery.assembly_union import DENOMINATOR, LIMIT, MIXTURES, ROLES, combined, pad, votes


def select(
    rows: Sequence[Sequence[str | None]],
    neighborhoods: Mapping[str, Hashable] | None = None,
) -> list[str | None]:
    """Select 25 paid slots from ballots ordered parent, site, pure, mixed.

    Supply one shared neighborhood ID per offered spelling across all routes.
    With ballots alone, group by the exact set of supporting route families
    (parent and site count as measured). This proxy cannot see chemical distance.

    For each group, value its selected union scores in descending order as
    s1 + s2/2 + s3/3 + ... . At any group size the strongest prefix is optimal.
    Its successive gains decrease, so merging gains maximizes this surrogate
    at every budget and preserves the union winner. This assumes redundancy
    within groups. Distinct spellings still cost distinct slots.
    """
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
        # Later members cannot enter the first LIMIT. The common multiple
        # makes division exact for all remaining positions, including ties.
        if counts[group] <= LIMIT:
            score = sum(w * v for w, v in zip(weights, support, strict=True))
            gains[spelling] = score * (DENOMINATOR // counts[group])

    # Stable ties retain union precedence.
    return pad(sorted(gains, key=gains.get, reverse=True)[:LIMIT])
