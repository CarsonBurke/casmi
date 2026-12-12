from itertools import product
from time import perf_counter

import numpy as np
import pytest

from casmi.chem import ELEMENTS, formula_vector
from casmi.denovo.tokens import Vocab
from scripts.discovery.open_constraints import Constraints, Reason, select
from scripts.discovery.open_formulas import FormulaIndex


def _row(**counts):
    return formula_vector(counts)


def test_independent_cartesian_valence_and_ion_balance():
    rules = Constraints(["[2M-3H]3-", "[M+H-H2O]+", "[M+Na]+"], single_halogen=True)
    rows, expected = [], []
    for c, h, n, o, p, s, f, cl, k in product(range(1, 4), range(11), range(3), *[range(2)] * 6):
        rows.append(_row(C=c, H=h, N=n, O=o, P=p, S=s, F=f, Cl=cl, K=k))
        atoms = c + h + n + o + p + s + f + cl + k
        valence = 4 * c + h + 3 * n + 2 * o + 5 * p + 6 * s + f + cl
        reason = 0
        if k:
            reason |= Reason.OTHER_ELEMENT
        else:
            if valence % 2:
                reason |= Reason.ODD
            if valence // 2 < atoms - 1:
                reason |= Reason.CONNECTIVITY
        if f and cl:
            reason |= Reason.MIXED_HALOGENS
        if 2 * h - 3 < 0 or h + 1 - 2 < 0 or o - 1 < 0:
            reason |= Reason.ION_BALANCE
        expected.append(int(reason))
    np.testing.assert_array_equal(rules.flags(rows), expected)


def test_heuristics_are_explicit_and_allow_higher_valences():
    counts = np.stack(
        [
            _row(C=1, P=1, H=7),
            _row(C=1, S=1, H=8),
            _row(C=1, H=2, Cl=1, Br=1),
            _row(C=1, H=3),
            _row(C=1, H=6),
            _row(C=1, H=5),
            _row(C=2, H=3, O=2, Na=1),
            _row(C=32767, H=32766),
        ]
    )
    np.testing.assert_array_equal(
        Constraints().flags(counts),
        [
            0,
            0,
            0,
            Reason.ODD,
            Reason.CONNECTIVITY,
            Reason.ODD | Reason.CONNECTIVITY,
            Reason.OTHER_ELEMENT,
            0,
        ],
    )
    assert Constraints(single_halogen=True).flags(counts)[2] == Reason.MIXED_HALOGENS


@pytest.mark.parametrize(
    "adduct",
    [
        "[M+Na]+",
        "[M+K]+",
        "[M+NH4]+",
        "[M+Cl]-",
        "[M+CH2O2-H]-",
        "[2M+CH3COO]-",
        "[M+2H]2+",
        "[M-2H]--",
        "[M+2Na-H]+",
        "[2M+Na]+",
        "[M+HCOO]-",
    ],
)
def test_carrier_atoms_do_not_have_to_be_present_in_the_neutral(adduct):
    assert not Constraints(adduct).flags([_row(C=2, H=6, O=1)])[0]


def test_multimers_and_net_losses_even_when_one_partner_is_a_carrier():
    low_h = _row(C=1, H=1, N=1, O=1)
    assert not Constraints("[M+H-H2O]+").flags([low_h])[0]
    assert not Constraints("[M-2H2O+H]+").flags([_row(C=1, H=3, N=1, O=2)])[0]
    assert not Constraints("[2M-3H]3-").flags([_row(C=1, H=2, O=1)])[0]
    assert Constraints(["[M+H-H2O]+", "[M+Na-2H]-"]).flags([low_h])[0] == Reason.ION_BALANCE
    assert Constraints("[M-H]-").flags([_row(H=1)])[0] & Reason.ION_BALANCE


@pytest.mark.parametrize("name", [None, "", "[M+Li]+", "[M+ACN+H]+", "[0M-H]-", "[M]0+", "[M]+-", "[M+3]+"])
def test_unknown_or_malformed_carrier_retains_every_row_as_uncertain(name):
    assert Constraints(["[M+H]+", name]).flags([_row(C=2, H=6, O=1)])[0] == Reason.UNKNOWN_CARRIER
    assert Constraints(name).flags([_row(C=2, H=6, O=1)])[0] == Reason.UNKNOWN_CARRIER


def test_decoder_uses_heavy_atoms_only_and_reserves_both_special_tokens():
    tok = Vocab.build({"C", "O", "n", "Cl", "[NH+]", "(", ")", "="}).atoms()
    constraints = Constraints(token_atoms=tok.astype(np.float32), max_len=5)
    rows = [_row(C=2, H=6, O=1), _row(C=3, H=8, O=1), _row(C=2, H=5, Br=1)]
    np.testing.assert_array_equal(constraints.flags(rows), [0, Reason.TOKEN_BUDGET, Reason.TOKEN_ABSENT])
    with pytest.raises(ValueError):
        Constraints(token_atoms=tok)
    with pytest.raises(ValueError):
        Constraints(token_atoms=np.ones_like(tok), max_len=5)
    with pytest.raises(ValueError):
        Constraints(token_atoms=tok, max_len=1)


class _Score:
    measured = 650.0

    def __init__(self, tied=False):
        self.tied = tied
        c, h = np.indices((192, 192))
        values = np.zeros_like(c, dtype=float) if tied else -((c * 3.0 + h) % 17)
        self.prefix_lp = values - np.logaddexp.reduce(values.ravel())

    def tail_lp(self, x):
        if self.tied:
            return np.zeros(len(x))
        return -((x[:, 3] * 2.0 + x[:, 6] + 3 * x[:, 8]) % 9)


def _index():
    upper = {"C": 50, "H": 90, "N": 8, "O": 16, "P": 2, "S": 3, "F": 3, "Cl": 1, "Br": 1}
    return FormulaIndex(upper, lower={"C": 1}, page_rows=16384)


@pytest.mark.parametrize(
    "tied, empty, unknown", [(False, False, False), (True, True, False), (False, True, True)]
)
def test_two_budgets_match_dense_and_partition_all_candidates(tied, empty, unknown):
    index, score = _index(), _Score(tied=tied)
    rules = Constraints([None if unknown else "[M+H]+"], single_halogen=True)
    blocks = list(rules.blocks(index, score.measured, chunk_size=71))
    rows = np.concatenate([block for block, _ in blocks])
    flags = np.concatenate([flag for _, flag in blocks])
    np.testing.assert_array_equal(rows, np.concatenate(list(index.writer_window(score.measured))))
    np.testing.assert_array_equal(flags, rules.flags(rows))
    assert len(np.unique(rows, axis=0)) == len(rows)
    native = [] if empty else [rows[0], _row(B=1), rows[0], rows[1]]
    menu = select(index, rules, score, native=native, ordinary=5, escape=3, chunk_size=99, score_batch=13)
    routed = set(map(tuple, native))
    values = score.prefix_lp[rows[:, 0], rows[:, 1]] + score.tail_lp(rows)
    ids = [i for i, row in enumerate(rows) if tuple(row) not in routed]
    order = sorted(ids, key=lambda i: (-values[i], tuple(rows[i])))
    primary = [i for i in order if not flags[i]]
    other = [i for i in order if flags[i]]
    assert len(other) >= 3 and (not primary if unknown else len(primary) >= 5)
    assert menu.eligible == (len(primary), len(other))
    assert menu.n_ordinary == min(5, len(primary))
    assert menu.n_native == len(native)
    np.testing.assert_array_equal(menu.routes, np.stack([*native, *rows[primary[:5]], *rows[other[:3]]]))
    np.testing.assert_array_equal(menu.escape_flags, flags[other[:3]])
    if tied:
        assert menu.scored == menu.eligible
    else:
        assert sum(menu.scored) < len(ids)


def test_independent_escape_reservation_survives_high_and_low_scores():
    index = _index()
    rules = Constraints(single_halogen=True)
    score = _Score(tied=True)
    for favor_escape in [False, True]:

        def tail(x, favored=favor_escape):
            return -np.where((rules.flags(x) != 0) == favored, 0.0, 1000.0)

        score.tail_lp = tail
        menu = select(index, rules, score, ordinary=2, escape=1)
        assert (menu.n_native, menu.n_ordinary, len(menu.escape_flags)) == (0, 2, 1)
        assert (rules.flags(menu.routes) != 0).tolist() == [False, False, True]


def test_deferred_views_share_index_and_only_score_the_requested_lane():
    index, score = _index(), _Score()
    rules = Constraints(single_halogen=True)
    ordinary, escape = rules.lanes(index)
    assert ordinary.source is index and escape.source is index
    assert ordinary.max_count == escape.max_count == index.max_count
    all_rows = np.concatenate(list(index.writer_window(score.measured)))
    flags = rules.flags(all_rows)
    menu = select(index, rules, score, ordinary=4, escape=4, score_batch=47)
    for i, lane in enumerate((ordinary, escape)):
        assert isinstance(lane, FormulaIndex)
        expected = all_rows[(flags != 0) == bool(i)]
        assert len(expected) > 4
        seen = []

        def dense(rows, calls=seen):
            calls.append(rows)
            return score.prefix_lp[rows[:, 0], rows[:, 1]] + score.tail_lp(rows)

        actual = lane.augment(score.measured, [], score=dense, extra=4, chunk_size=153)
        np.testing.assert_array_equal(np.concatenate(seen), expected)
        np.testing.assert_array_equal(actual, menu.routes[4 * i : 4 * i + 4])
        bounded = lane.augment_bounded(
            score.measured, [], prefix_lp=score.prefix_lp, tail_lp=score.tail_lp, extra=4, score_batch=19
        )
        np.testing.assert_array_equal(bounded, actual)
        with pytest.raises(ValueError):
            rules.lanes(lane)
        with pytest.raises(ValueError):
            select(lane, rules, score, ordinary=1, escape=1)


def test_single_ordinary_row_empty_escape_and_invalid_contracts():
    index = FormulaIndex({"C": 1, "H": 4})
    score = _Score()
    score.measured = 16.0313
    options = dict(ordinary=2, escape=1)
    menu = select(index, Constraints(), score, **options)
    np.testing.assert_array_equal(menu.routes, [_row(C=1, H=4)])
    assert menu.eligible == menu.scored == (1, 0)
    for name in ["ordinary", "escape", "score_batch", "chunk_size"]:
        with pytest.raises(ValueError):
            select(index, Constraints(), score, **(options | {name: 0}))
    with pytest.raises(ValueError):
        select(index, Constraints(), score, native=[_row(Br=192)], **options)
    with pytest.raises(ValueError):
        select(FormulaIndex({"H": 192}), Constraints(), score, **options)
    score.tail_lp = lambda x: np.ones(len(x))
    with pytest.raises(ValueError):
        select(index, Constraints(), score, **options)
    for invalid in ([[-1] * 16], [[0] * 16], [[1] * 15], [[1.2] * 16], [[65537] * 16]):
        with pytest.raises(ValueError):
            Constraints().flags(invalid)


def test_single_vectorized_block_profile():
    n = np.arange(32768)
    rows = np.zeros((len(n), len(ELEMENTS)), np.int16)
    for col, radix in enumerate((36, 91, 8, 17, 3, 5, 5, 3, 3, 2)):
        rows[:, col] = (n // (col + 1)) % radix
    rows[:, 0] += 1
    rules = Constraints(
        ["[M+Na]+", "[M-2H2O+H]+"],
        single_halogen=True,
        token_atoms=Vocab.build({"C", "N", "O", "P", "S", "F", "Cl", "Br", "I"}).atoms(),
        max_len=62,
    )
    t0 = perf_counter()
    flags = rules.flags(rows)
    elapsed = perf_counter() - t0
    assert flags.shape == (len(rows),) and flags.dtype == np.uint8
    assert flags.any() and not flags.all()
    print(f"synthetic block {len(rows)} rows {elapsed * 1000:.3f} ms")
