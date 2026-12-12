import numpy as np

from scripts.discovery import atom_siblings_graphs as graphs
from scripts.discovery import atom_siblings_routes as routes


def test_sibling_and_same_formula_backfill():
    off = np.array([0, 3, 5, 6], np.int64)
    products = np.arange(6, dtype=np.uint32)
    group = np.array([8, 8, 8, 9, 9, 8], np.int32)
    db = np.array([2, -1, -1, 3, -1, -1], np.int64)
    seed = np.array([True, True, False])
    route, direct, other, parent = routes.invert(4, 10, off, products, db, group, db >= 0, seed)
    assert direct.tolist() == [False, False, True, True]
    sid = np.array([[2, 3], [1, 0]], np.int32)
    groups = np.array([[8, 9], [8, 8]], np.int32)
    order = np.array([[1, 0], [0, 1]], np.int32)
    product, source, anchor = routes.select(
        sid, groups, order, route, off, products, group, db >= 0, other, parent
    )
    assert product[0, :3].tolist() == [4, 1, 2]
    assert source[0, :3].tolist() == [1, 0, 0]
    assert anchor[0, :3].tolist() == [1, 0, 0]
    assert product[1, :2].tolist() == [1, 2]
    assert (anchor[1] == -1).all()
    assert (product[:, 3:] == -1).all()


def test_all_skeleton_collisions_rejected_per_owner():
    index = np.array([[1, 2, 3, 0], [3, 2, 1, 4]], np.int32)
    skel = np.array([0, 8, 8, 9, 0], np.uint64)
    db = np.array([[9, 10], [8, 20]], np.uint64)
    assert graphs.unique(index, skel, db).tolist() == [[1, 0, 0, 0], [3, 0, 0, 0]]
