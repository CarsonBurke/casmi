import numpy as np

from casmi.structure.certify import certificate, csr_of
from scripts.discovery import writer_closure as audit


def chain(labels, closed=False):
    n = len(labels)
    ends = np.column_stack((np.arange(n - 1), np.arange(1, n)))
    if closed:
        ends = np.vstack((ends, [0, n - 1]))
    return certificate(
        np.asarray(labels, dtype=np.int64), *csr_of(n, ends, np.ones(len(ends), np.int64))
    ).astype(np.int32)


def products(*args):
    table = np.zeros((len(args), 117), np.int32)
    for row, x in zip(table, args, strict=True):
        row[: len(x)] = x
        row[-1] = len(x)
    return table


def test_order_and_port_identity():
    p = audit.grammar.PORT
    c, n, o, f = [4096 + k for k in (6, 7, 8, 9)]
    query = [chain([c, n, o + p]).tobytes(), chain([n + p, c, f]).tobytes()]
    menu = products(chain([o, n, c, n, c, f]), chain([c, n, o, c, n, f]), chain([f, c, n, o, n, c]))
    rank, hit, q = audit.find_terminals(menu, *audit.targets(query))
    assert rank.tolist() == [2, 1] and hit.all() and not q.any()


def test_exclude_ring_and_keep_charge():
    p = audit.grammar.PORT
    c = 4102
    menu = products(chain([c] * 6, closed=True), chain([c + 256] + [c] * 5))
    rank, hit, q = audit.find_terminals(menu, *audit.targets([chain([c, c, c + p]).tobytes()]))
    assert rank.tolist() == [2] and hit.tolist() == [False, True] and q.tolist() == [0, 1]


def test_no_balanced_cut():
    c = 4102
    menu = products(chain([c] * 7))
    answer = audit.assess([], np.zeros((0, 3), bool), menu)
    assert answer["any_end"] == answer["both"] == audit.NEVER
