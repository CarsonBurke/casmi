import numpy as np

from casmi.models.inverse import analog_memory_retention as rel


def test_distinct_types_repeated_one_peak_and_unresolved_carrier():
    peaks = np.zeros((96, 16), np.float32)
    peaks[:3, :4] = [150, 100, 250, 1]
    active = np.ones(96, np.uint8)
    active[2] = 0
    off = np.array([0, 4], np.int64)
    events = np.zeros((4, 8), np.uint8)
    events[:, 0] = [0, 0, 1, 2]
    events[:, 1] = [0, 0, 64, 96]
    values = np.zeros((96, 4))
    kept = rel._events(0, peaks, active, off, events, True, values)
    assert kept == 3 and values.sum() == 2
    assert values[0, 1] == values[1, 2] == 1
    assert not values[2].any()


def test_unavailable_alias_and_alternate_formula_do_not_depress_rarity():
    groups = np.array([[1, 1, 2, 1]])
    live = np.array([[1, 1, 1, 0]], bool)
    peaks = np.zeros((1, 96, 16), np.float32)
    peaks[0, 0, :4] = [150, 100, 250, 1]
    db = np.zeros((1, 2, 96), np.float32)
    db[0, 0, 0] = 1
    extras = np.ones_like(db)
    out = np.zeros((1, 4, 16))
    rel.normalize.py_func(groups, live, peaks, db, extras, out)
    assert out[0, 0, 5] == np.log(3 / 2) and not out[0, 1:, 5].any()
