"""Retained competing FIT positions. Do not apply to an evaluation menu."""

import numpy as np

from scripts.discovery.refit_model_data import require

WIDTH = 15


def positions(menu, labels):
    """Ascending retained owners, stable descending live price, force answer into rank 15."""
    require(menu.role == "fit" and menu.valid.shape == menu.price.shape, "expected FIT prices")
    n, width = menu.valid.shape
    require(
        width >= WIDTH
        and labels.target.shape == labels.train.shape == labels.validation.shape == (n,)
        and not (labels.train & labels.validation).any(),
        "invalid FIT axes",
    )
    rows = np.flatnonzero(labels.train | labels.validation)
    targets = labels.target[rows]
    require(
        np.all((targets >= 0) & (targets < width)) and menu.valid[rows, targets].all(),
        "unreachable FIT answer",
    )
    out = np.empty((len(rows), WIDTH), np.int64)
    for first in range(0, len(rows), 4096):
        owners = rows[first : first + 4096]
        valid = menu.valid[owners]
        price = menu.price[owners]
        require(np.isfinite(price[valid]).all(), "invalid live price")
        order = np.argsort(np.where(valid, -price, np.inf), axis=1, kind="stable")[:, :WIDTH]
        truth = labels.target[owners]
        absent = (order != truth[:, None]).all(1)
        order[absent, -1] = truth[absent]
        out[first : first + len(owners)] = np.where(
            np.take_along_axis(valid, order, 1), owners[:, None] * width + order, -1
        )
    return out
