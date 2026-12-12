"""Authenticated, answer-free FIT product menus with both conditional offsets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import cleavage_base, fit_routes
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = fit_routes.ROOT / "menu"
N, K = fit_routes.N, 128
FIELDS = dict(
    sid="<i4",
    groups="<i4",
    positions="<i8",
    branches="<i4",
    channels="<u2",
    flags="u1",
    log_mass="<f8",
    adjustment="<f4",
    native="<f4",
    scores="<f8",
    transfer="<f4",
    miss="<f4",
    mass="<f4",
)


@dataclass(frozen=True, slots=True, eq=False)
class Menu:
    sha256: str
    owners: np.ndarray
    sid: np.ndarray
    groups: np.ndarray
    positions: np.ndarray
    branches: np.ndarray
    channels: np.ndarray
    flags: np.ndarray
    mass: np.ndarray
    log_mass: np.ndarray
    adjustment: np.ndarray
    native: np.ndarray
    scores: np.ndarray
    valid: np.ndarray
    offsets: cleavage_base.Energies
    role: str = "fit"

    @property
    def gate(self):
        return self.scores


def binding(nomination, proposal):
    return dict(
        schema="casmi.discovery.fit.cross-formula.v1",
        role="fit",
        shape=[N, K],
        allow_promotion=False,
        allow_evaluation=False,
        owners=fit_routes.fit_projection.OWNERS_SHA,
        proposal=proposal,
        nomination=nomination,
        product="joint",
        control="transfer",
        columns=FIELDS,
        loader=data.digest(__file__),
        producer=data.digest(Path(__file__).with_name("fit_routes_menu_issue.py")),
        inputs=data.digest(fit_routes.__file__),
        offsets=data.digest(cleavage_base.__file__),
    )


def validate(cols):
    require(
        set(cols) == set(FIELDS)
        and all(
            a.dtype == np.dtype(FIELDS[k]) and a.shape == (N, {"miss": 2, "mass": 7}.get(k, K))
            for k, a in cols.items()
        ),
        "wrong cross-formula axes",
    )
    live = cols["sid"] >= 0
    require(
        live.any(1).all()
        and not ((~live[:, :-1]) & live[:, 1:]).any()
        and np.isfinite(cols["miss"]).all()
        and np.isfinite(cols["mass"][:, 0]).all()
        and (cols["mass"][:, 1:] <= cols["mass"][:, :1] + 1e-5).all()
        and (cols["flags"] < 64).all()
        and np.array_equal(live, np.isfinite(cols["transfer"]))
        and np.isneginf(cols["transfer"][~live]).all(),
        "bad support or no-public offsets",
    )
    for key in ("sid", "groups", "positions", "branches"):
        x = cols[key]
        require(np.array_equal(live, x >= 0) and (x[~live] == -1).all(), "mixed physical support")
    for key in ("scores", "native", "log_mass", "adjustment", "channels", "flags"):
        x = cols[key]
        require(np.isfinite(x).all() and not x[~live].any(), "invalid public fields")
    z = cols["scores"]
    pos = cols["positions"]
    require(
        not (
            live[:, 1:] & ((z[:, 1:] > z[:, :-1]) | ((z[:, 1:] == z[:, :-1]) & (pos[:, 1:] <= pos[:, :-1])))
        ).any(),
        "changed menu ranking",
    )
    return live


def load(pin):
    receipt = ROOT / "receipt.json"
    require(
        ROOT.resolve() == ROOT.absolute()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", *FIELDS}
        and all(
            x.is_file() and not x.is_symlink() and x.stat().st_nlink == 1 and not x.stat().st_mode & 0o222
            for x in ROOT.iterdir()
        )
        and data.digest(receipt) == pin,
        "wrong cross-formula release",
    )
    doc = json.loads(receipt.read_bytes())
    proof = doc["binding"]
    require(
        proof == binding(proof["nomination"], proof["proposal"]) and set(doc["files"]) == set(FIELDS),
        "changed cross-formula policy",
    )
    cols = {}
    for key, dt in FIELDS.items():
        path = ROOT / key
        width = {"miss": 2, "mass": 7}.get(key, K)
        require(
            path.stat().st_size == N * width * np.dtype(dt).itemsize
            and data.digest(path) == doc["files"][key],
            "changed FIT menu " + key,
        )
        cols[key] = np.memmap(path, dt, "r", shape=(N, width))
    valid = validate(cols)
    joint = np.array(cols["scores"], dtype=np.float32)
    joint[~valid] = -np.inf
    require(np.array_equal(np.isfinite(joint), valid), "joint out of range")
    valid.flags.writeable = joint.flags.writeable = False
    outside = cols.pop("miss")
    offsets = cleavage_base.Energies(pin, pin, cols.pop("transfer"), joint, outside[:, 1], outside[:, 0])
    return Menu(pin, fit_routes.owners(), **cols, valid=valid, offsets=offsets)
