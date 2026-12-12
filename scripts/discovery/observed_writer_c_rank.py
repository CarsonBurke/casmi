"""Publish compact C menus for the independent downstream physical projection."""

import numpy as np

from scripts.discovery import observed_writer_c_issue as io
from scripts.discovery.observed_bundle import require
from scripts.discovery.refit_model_data import digest


def inputs(root, role, pin):
    score = io.read(root, "score", role, pin)
    built = io.read(root, "build", role, score["upstream"])
    prepare = io.read(root, "prepare", role, built["upstream"])
    req = io.load(root / "requests.npz", prepare["requests"])
    ledger = io.load(root / "ledger.npz", built["ledger"])
    lex = io.plan.bank.fragments(io.BANK / "completion", io.PIN)
    require(digest(root / "native.npy") == score["native"], "changed measured prices")
    return prepare, req, ledger, np.load(root / "native.npy", allow_pickle=False), lex.models


def rank(root, role, pin):
    prepare, req, ledger, raw, models = inputs(root, role, pin)
    grid = io.query.observed_search.catalogue()
    result = io.writer.rank(grid, req, ledger, raw, models)
    require(np.array_equal(np.isfinite(result.before), result.index > 0), "missing C price")
    return dict(
        owners=prepare["owners"],
        proposals=io.save(root / "proposals.npz", **vars(result)),
        retained=int(np.count_nonzero(result.index)),
        unique=len(result.off) - 1,
        producer=digest(__file__),
    )
