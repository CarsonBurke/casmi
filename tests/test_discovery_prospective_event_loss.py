import numpy as np

from scripts.discovery import prospective_event_loss as audit


def test_incidence_ties_require_same_formula_and_same_occurrence():
    groups = np.array([1, 1, 1, 2], np.int32)
    base = np.zeros((4, 2, 12), np.uint8)
    base[0, 0, 0] = 1
    extra = np.zeros((2, 4, 2, 12), np.uint8)
    extra[1, 1, 0, 0] = 1
    mask = np.zeros((2, 96), bool)
    mask[1, 0] = True
    result = audit.ties(groups, base, extra, dict(found=mask, other=~mask))
    assert result == dict(pairs=3, prefix_tied=1, tail_distinct=2, changed=1, one_page=0, found=1, other=0)
    none = audit.ties(groups, base, extra[:0], dict(empty=mask[:0]))
    assert none["changed"] == none["empty"] == 0


def test_bit_packing_uses_original_positions_and_repeated_masks():
    table = np.zeros((1, 2, 2, 12), np.uint8)
    active = np.zeros((1, 2), np.uint8)
    packed = np.array([[4, 0], [3, 0]])
    history = np.array([[1, -1], [0, -1]])
    events = np.array([[95], [95], [2]], np.uint8)
    spans = np.array([0, 2, 2, 3, 3])
    audit._pack(table, active, packed, np.arange(2), history, np.zeros(2, np.int64), spans, events, 0)
    assert active.all() and table[0, 1, 0, -1] == 128 and table[0, 0, 0, 0] == 4
