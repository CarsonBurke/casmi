"""Signed trailing 16 columns of the 39785 FIT menu. No ranker or target access."""

from types import SimpleNamespace

import numpy as np

from scripts.discovery import atom_context_store as graph
from scripts.discovery import atom_siblings_routes as routes
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "f95952c706f6c85944b036adfcafe9aa0f522bcb908d06594acf44558a440c22"
ROOT = routes.ROOT


def load():
    doc = read_receipt(ROOT / "graphs.json", PIN)
    base = read_receipt(graph.ROOT / "fit/receipt.json", graph.PINS["fit"])
    require(
        doc["fit"] == graph.PINS["fit"]
        and doc["menu"] == routes.menu.MENU
        and doc["owners"] == base["menu"]["owners"]
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"],
        "wrong FIT role",
    )
    x = routes.archive.load(ROOT / "axes.npz", doc["axes"])
    valid = x.group >= 0
    require(
        x.group.shape == x.anchor.shape == (70902, 16)
        and x.regenerated.shape == (70902, 128)
        and x.group.dtype == x.anchor.dtype == np.int32
        and x.regenerated.dtype == bool
        and valid.sum() == doc["stats"]["positions"]
        and (x.anchor[~valid] == -1).all()
        and (x.anchor >= -1).all()
        and (x.anchor < 128).all(),
        "wrong sibling geometry",
    )
    return SimpleNamespace(group=x.group, anchor=x.anchor, regenerated=x.regenerated)
