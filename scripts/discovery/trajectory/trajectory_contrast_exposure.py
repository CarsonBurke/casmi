"""Derive support classes from authenticated carrier-resolved incidences exactly once."""

from __future__ import annotations

import numpy as np

from casmi.inverse import trajectory_contrast_classes as classes
from scripts.discovery import observed_event_direct as raw
from scripts.discovery import observed_internal_loss_grade as support
from scripts.discovery import observed_support_innovation as original
from scripts.discovery.refit_model_data import require, sha


def compare(x, y):
    if x.shape != y.shape or not np.array_equal(x >= 0, y >= 0):
        return False
    for start in range(0, len(x), 256):
        a, b = x[start : start + 256], y[start : start + 256]
        if not np.array_equal(a[:, :, None] == a[:, None, :], b[:, :, None] == b[:, None, :]):
            return False
    return True


def build(role, menus, owners):
    physical = support.resolve.load(role)
    result = {}
    for p in raw.POLICIES:
        m = menus[p]
        v = physical.pop(p)
        require(
            sha(v.source.owners) == owners
            and np.array_equal(v.sid[v.source.index], m.sid)
            and np.array_equal(v.source.groups, m.groups),
            "different virtual measure",
        )
        partner = support.second.load(role, p, v)
        one = support.restore_words(v, v.hit_off, v.hits)
        two = support.restore_words(v, partner.off, partner.hits)
        del partner, v
        require(one.dtype == two.dtype == np.uint32, "wrong orientation occupancy")
        labels = classes.classify(m.groups, one, two)
        if p == "products":
            require(compare(labels["exact"], original.support(role, m, owners)), "different support classes")
        result[p] = labels
    return result


def verify(m, labels):
    require(tuple(labels) == classes.ARMS, "changed support arms")
    i = np.arange(len(m.valid))[:, None]
    for v in labels.values():
        require(
            v.shape == m.valid.shape
            and v.dtype == np.int8
            and np.array_equal(v >= 0, m.valid)
            and (v[~m.valid] == -1).all()
            and (v <= np.arange(m.valid.shape[1])).all(),
            "wrong candidate support labels",
        )
        require((~m.valid | ((v == v[i, v]) & (m.groups == m.groups[i, v]))).all(), "mixed formula class")
    a, d = labels["exact"], labels["direct"]
    require((~m.valid | (d == d[i, a])).all(), "non-nested occupancy")
