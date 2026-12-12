from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import reference_portable_pack as pack
from scripts.discovery import reference_portable_runtime as runtime


def block():
    return SimpleNamespace(
        ids=np.array(["a", "b"]),
        owner=np.array([0, 0, 1], np.int64),
        key=np.array([0, 1, 2]),
        peaks=np.array([120, 500]),
    )


def registry():
    return SimpleNamespace(
        slot_off=np.array([0, 2, 3, 4]),
        sid=np.array([1, 2, 6, 8], np.int32),
        group=np.array([9, 9, 11, 18], np.int32),
    )


def menu_bank():
    routes = SimpleNamespace(
        owner=np.array([0, 0, 1]), group=np.array([9, 11, 18]), visible=np.array([2, 1, 3])
    )
    search = SimpleNamespace(routes=routes, banned=np.array([2]))
    return SimpleNamespace(
        search=search,
        selected=np.ones(3, bool),
        ids=block().ids,
        group=routes.group,
        sid=np.array([1, 3, 6, 7, 8, 9]),
        off=np.array([0, 2, 3, 6]),
    )


def test_packaged_definitions_have_no_source_dependency():
    sources = pack.modules()
    assert len(sources) == 11
    for path, code in sources.items():
        compile(code, path, "exec")
        assert b"torch." not in code and b"data/tmp" not in code


def test_address_never_restores_a_masked_candidate_or_sibling():
    joined = runtime.address(registry(), block(), menu_bank())
    np.testing.assert_array_equal(joined.sid, [1, 6, 8])
    np.testing.assert_array_equal(joined.link, [0, 1, 2])
    np.testing.assert_array_equal(joined.positions, [0, 2, 4])
    bank = menu_bank()
    bank.sid[0] = 0
    with pytest.raises(ValueError, match="wrong group or slot"):
        runtime.address(registry(), block(), bank)


def test_support_uses_physical_addresses_for_any_width():
    joined = runtime.address(registry(), block(), menu_bank())
    m = SimpleNamespace(sid=np.array([[3, 6], [8, -1]]), positions=np.array([[1, 2], [4, -1]]))
    z = np.array([[2.0, 3.0], [1.0, 0.0]])
    likelihood = SimpleNamespace(link=np.log([7.0, 3.0, 19.0]))
    change = runtime.increment(block(), likelihood, joined, m, z, 0.2)
    result = np.exp(z + change)
    np.testing.assert_allclose(result[0], [np.exp(2), np.exp(3) + 0.75 * np.exp(z[0]).sum()])
    np.testing.assert_allclose(result[1], [np.exp(1) * (1 + 19 * 0.25), 1])
    m.sid[1, 0] = 3
    with pytest.raises(ValueError, match="crossed"):
        runtime.increment(block(), likelihood, joined, m, z, 0.2)


def test_tied_tail_is_conservative_and_stratified():
    null = SimpleNamespace(
        cuts=np.array([100]), off=np.array([0, 3, 6]), values=np.array([-1.0, 0.0, 1.0, 4.0, 5.0, 5.0])
    )
    total = np.array([-np.inf, 3.0, 3.0, 5.0])
    log_e = runtime.conditional_tail(total, np.array([20, 20, 110, 110]), null)
    assert np.exp(log_e[0]) == pytest.approx(0.5)
    assert np.exp(log_e[1]) == pytest.approx((4 - 1 - np.log(4)) / np.log(4) ** 2)
    assert np.exp(log_e[2]) == pytest.approx(0.5)
    assert np.exp(log_e[3]) == pytest.approx((4 / 3 - 1 - np.log(4 / 3)) / np.log(4 / 3) ** 2)
    ranks = np.arange(10000)
    fixed = SimpleNamespace(cuts=np.empty(0), off=np.array([0, len(ranks) - 1]), values=ranks[:-1])
    assert np.exp(runtime.conditional_tail(ranks.astype(float), ranks, fixed)).mean() <= 1


def test_guard_preserves_relative_key_orders_and_absence():
    t = block()
    t.owner = t.owner[:2]
    raw = SimpleNamespace(total=np.array([80.0, -np.inf]), link=np.array([79.0, 77.0]))
    null = SimpleNamespace(cuts=np.empty(0), off=np.array([0, 9]), values=np.arange(9))
    guarded = runtime.constrained(t, raw, null)
    assert np.isneginf(guarded.total[1])
    assert guarded.total[0] < raw.total[0]
    assert guarded.link[0] - guarded.link[1] == pytest.approx(2.0)


def test_all_key_rows_screened_even_outside_declared_ion_window():
    q = SimpleNamespace(
        ids=np.array(["a"]),
        owner=np.array([0]),
        pmz=np.array([100.0]),
        mode=np.array([1]),
        starts=np.array([0, 1]),
        native=(np.array([0, 3]), None, None),
    )
    index = SimpleNamespace(
        precursor_mz=np.array([100.0, 100.0, 122.0]),
        is_neg=np.array([False, False, True]),
        identity=np.array([0, 1, 0]),
        by_key=np.array([0, 2, 1]),
        key=np.array([b"A", b"B"]),
    )
    n = runtime.nominations(index, q, np.ones(3, bool))
    np.testing.assert_array_equal(n.ri, [0, 1])
    np.testing.assert_array_equal(n.all_rows, [0, 2, 1])
    np.testing.assert_array_equal(n.full_link, [0, 0, 1])
    n = runtime.nominations(index, q, np.array([True, True, False]))
    np.testing.assert_array_equal(n.all_rows, [0, 1])


def test_single_sibling_contact_censors_every_observation_of_key(monkeypatch):
    q = SimpleNamespace(
        ids=np.array(["first", "other"]),
        owner=np.array([0, 1]),
        starts=np.array([0, 1, 2]),
        pmz=np.array([100.0, 100.0]),
        mode=np.ones(2, np.int8),
        adduct=np.array(["x", "x"]),
        native=(np.array([0, 8, 16]), None, None),
    )
    index = SimpleNamespace(
        pmz=q.pmz,
        precursor_mz=q.pmz,
        is_neg=np.zeros(2, bool),
        identity=np.array([0, 0]),
        by_key=np.array([0, 1]),
        key=np.array([b"K"]),
        adducts=np.array(["x"]),
        carrier=np.zeros(2, int),
        off=np.array([0, 9, 18]),
    )

    def score(_index, _q, n):
        # One donor sibling copied the first acquisition. Preserve the same
        # key in the second acquisition, where both siblings are independent.
        np.testing.assert_array_equal(n.link, [0, 0, 1, 1])
        veto = np.array([2, 0], np.uint8)
        return veto, np.tile([0.7, 0.6, 6, 4], (len(n.ri), 1))

    monkeypatch.setattr(runtime, "evaluate", score)
    table = runtime.measure(index, q)
    np.testing.assert_array_equal(table.owner, [1])
    np.testing.assert_array_equal(table.key, [0])
    np.testing.assert_array_equal(table.measurements, [0, 2])
    np.testing.assert_array_equal(table.direct, [1, 0])


def test_bidirectional_trimmed_entropy_can_veto_a_contact(monkeypatch):
    x = (np.array([0, 1]), np.array([10.0]), np.array([1.0]))
    a, b, c = object(), object(), object()
    monkeypatch.setattr(runtime.match, "processed", lambda *_: 0)
    monkeypatch.setattr(runtime.match, "_mirror", lambda lhs, _, rhs, __: lhs is c and rhs is b)
    flags = runtime.contacts.py_func(np.array([0]), np.array([0]), np.array([0, 1]), x, x, x, a, b, c)
    np.testing.assert_array_equal(flags, [8])
