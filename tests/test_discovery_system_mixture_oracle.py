"""Check every registered policy against independent high-precision probability arithmetic."""

from collections import deque
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from scripts.discovery import system_policy


def _key(i):
    return "K" * 12 + chr(65 + i // 26) + chr(65 + i % 26)


def _expected(keys, direct, library, ballot):
    def order(x):
        return sorted(x, key=lambda k: (-x[k], k))

    first = {k: s for k, s in reversed(ballot) if k}
    offered = list(dict.fromkeys(k for k, _ in ballot if k))
    novel = [k for k in offered if k not in keys]

    def softmax(values, mass):
        # Exact division of 100-digit exponentials keeps source ties exact.
        raw = {k: Fraction(Decimal(v).exp()) for k, v in values.items()}
        total = sum(raw.values())
        return {k: mass * v / total for k, v in raw.items()}

    offers = softmax(first, Fraction(1, 20))

    def ranked(values, support):
        weights = softmax(dict(zip(keys, values, strict=True)), Fraction(19, 20))
        for k in support:
            weights[k] = weights.get(k, 0) + offers[k]
        return order(weights)[:25]

    base = order(dict(zip(keys, direct, strict=True)))
    alt = order(dict(zip(keys, library, strict=True)))
    incumbent, insertions = deque(base), deque(novel)
    mixed = []
    while len(mixed) < 25 and (incumbent or insertions):
        if insertions and (not incumbent or len(mixed) % 5 == 4):
            mixed.append(insertions.popleft())
        else:
            mixed.append(incumbent.popleft())
    return dict(
        direct=base[:25],
        direct_library=alt[:25],
        assembly=offered,
        mixture=ranked(direct, offered),
        mixture_library=ranked(library, offered),
        confirm=ranked(direct, set(offered).intersection(keys)),
        new_only=ranked(direct, novel),
        tail=(base[:24] + novel[:1]) if novel else base[:25],
        interleave=mixed,
    )


def _compare(keys, direct, library, ballot):
    ballot = ballot + [(None, None)] * (25 - len(ballot))
    with localcontext() as context:
        context.prec = 100
        expected = _expected(keys, direct, library, ballot)
    got = system_policy.row(keys, direct, library, *zip(*ballot, strict=True))
    assert got == expected
    return expected


def test_suppressed_mass_cannot_be_reallocated():
    # Both the incumbent head gap and the last incumbent's probability
    # fall between half and all of the .05 reserve.
    a, b, c, d = map(_key, range(4))
    actual = _compare([a, b, c], [-0.06, 0, -2.9], [0, -2.9, -0.06], [(d, -0.0), (a, 0.0)])
    assert actual["confirm"] == [b, a, c]
    assert actual["new_only"] == [b, a, c, d]


@pytest.mark.parametrize("size", [1, 4, 5, 24, 25, 41])
def test_short_support_and_both_sides_of_the_cutoff(size):
    keys = [_key(i) for i in reversed(range(size))]
    direct = [float(i % 7) for i in range(size)]
    library = [-float(i % 5) for i in range(size)]
    for offered in ([], [keys[0]], [keys[-1], _key(50), keys[-1], None, *map(_key, range(51, 71))]):
        _compare(keys, direct, library, [(k, -i / 4) for i, k in enumerate(offered)])


def test_long_tail_remains_ordered_in_both_sources():
    keys = list(map(_key, range(6)))
    direct = [-2000, -1100, -990, -900, -5, 0]
    ballot = [(_key(7), 2000), (keys[2], 1200), (_key(8), 1000), (keys[0], -1000)]
    _compare(keys, direct, direct[::-1], ballot)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 10])
def test_equal_cross_source_probability_breaks_ties_by_key(n):
    # Each incumbent gets .95/(19*n), each novel key .05/n.
    keys = list(map(_key, range(n, 20 * n)))
    ballot = [(_key(i), -0.0) for i in reversed(range(n))]
    _compare(keys, [0.0] * len(keys), [-0.0] * len(keys), ballot)


def test_equal_cross_source_probability_with_two_logit_levels():
    # For each assembly key there are 19 Direct keys with its logit.
    # At both levels the two sources give every key exactly the same mass.
    keys = list(map(_key, range(38)))
    direct = [0.0] * 19 + [-5.0] * 19
    ballot = [(_key(38), 0.0), (_key(39), -5.0)]
    result = _compare(keys, direct, direct[::-1], ballot)
    assert result["mixture"] == [*keys[:19], _key(38), *keys[19:24]]


def test_equal_offer_logits_retain_the_incumbent_advantage():
    # A and Z get equal offers, but Z also has positive Direct mass.
    # Their combined probabilities differ by less than a float64 ulp.
    a, b, z = map(_key, (0, 1, 25))
    result = _compare([b, z], [0, -42], [-42, 0], [(a, 0), (z, 0)])
    assert result["mixture"] == [b, z, a]
