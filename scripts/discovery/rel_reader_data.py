"""Verified menu, atom topology and ion inputs to the conditional reader."""

from __future__ import annotations

import numpy as np
import torch

from casmi.inverse import relational
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_ions, rel_issue, rel_issue_release, rel_site_inputs, rel_sites_release
from scripts.discovery.refit_model_data import require


def binding(role):
    require(role in rel_issue.POPULATION, "unknown reader role")
    releases = {
        name: getattr(module, role.upper(), "")
        for name, module in (("ions", rel_ions), ("menu", rel_issue_release), ("sites", rel_sites_release))
    }
    require(all(len(pin) == 64 for pin in releases.values()), "unissued observation or menu")
    return dict(role=role, **releases)


def check(role, menu, ions, sites):
    require(
        dict(role=menu.role, ions=ions.sha256, sites=sites.sha256, menu=menu.sha256) == binding(role)
        and sites.menu == menu.sha256
        and np.array_equal(menu.owners, ions.owners)
        and sites.index.shape == menu.scores.shape
        and np.array_equal(menu.valid, sites.index != 0)
        and (ions.valid.any(1)).all()
        and int(sites.index.max()) < len(sites.unique)
        and int(sites.index.min()) >= 0,
        "misaligned menu, drawings or scans",
    )


def upload(x):
    # Release inputs are immutable. Only the returned device allocation is writable.
    return torch.from_numpy(np.asarray(x).view()).to(device="cuda")


def topology(unique):
    """One color refinement per distinct drawing. Keep only the resulting codes resident."""
    codes = torch.empty((*unique.shape[:2], 4), device="cuda", dtype=torch.int16)
    for i in range(0, len(codes), 65536):
        end = min(len(codes), i + 65536)
        codes[i:end].copy_(relational.rooted(upload(unique[i:end])))
    return codes


class Table:
    def __init__(self, role):
        menu = rel_issue.load_fit() if role == "fit" else rel_issue.load_receiver()
        ions = rel_ions.load_fit() if role == "fit" else rel_ions.load_receiver()
        sites = rel_site_inputs.load(role)
        check(role, menu, ions, sites)
        self.proof = dict(
            **binding(role), owners=data.sha(menu.owners), n=len(menu.owners), distinct=len(sites.unique) - 1
        )
        self.ions = upload(ions.values)
        self.valid = upload(ions.valid)
        self.index = upload(sites.index)
        self.scores = upload(menu.scores)
        self.live = self.index != 0
        self.codes = topology(sites.unique)

    def __len__(self):
        return len(self.index)

    def batch(self, ids):
        return self.ions[ids], self.valid[ids], self.codes[self.index[ids]], self.scores[ids], self.live[ids]
