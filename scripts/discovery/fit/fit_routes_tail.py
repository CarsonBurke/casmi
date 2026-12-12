"""Unchanged-price alternate drawings after the issued joint menu, with no label access."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes
from scripts.discovery import fit_routes_menu as core
from scripts.discovery import fit_routes_menu_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = fit_routes.ROOT / "tail"
MENU = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
SOURCE = "cad9262512003ceb9e036ba8cbb00757fc65784421b970500ac90db1906aa25b"
K = 32
FIELDS = {k: v for k, v in core.FIELDS.items() if k not in ("mass", "miss")}


def binding():
    return dict(
        schema="casmi.discovery.fit.cross-formula.tail.v1",
        menu=MENU,
        nomination=SOURCE,
        owners=fit_routes.fit_projection.OWNERS_SHA,
        role="fit",
        positions=[core.K, core.K + K],
        columns=FIELDS,
        frozen_prices=True,
        consumer=data.digest(core.__file__),
        mapping=data.digest(issue.__file__),
        producer=data.digest(__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )


def validate(x):
    require(
        set(x) == set(FIELDS)
        and all(v.shape == (core.N, K) and v.dtype == np.dtype(FIELDS[k]) for k, v in x.items()),
        "wrong tail shape",
    )
    live = x["sid"] >= 0
    for key in ("sid", "groups", "branches", "positions"):
        require(np.array_equal(x[key] >= 0, live) and (x[key][~live] == -1).all(), "changed address support")
    for key in ("scores", "native", "channels", "flags", "adjustment", "log_mass"):
        require(np.isfinite(x[key]).all() and not x[key][~live].any(), "invalid tail terms")
    require(
        (x["flags"] < 64).all()
        and np.array_equal(live, np.isfinite(x["transfer"]))
        and np.isneginf(x["transfer"][~live]).all()
        and not ((~live[:, :-1]) & live[:, 1:]).any(),
        "invalid alternate scores",
    )
    return live


def load(pin):
    receipt, raw = ROOT / "receipt.json", ROOT / "alternate.npz"
    require(
        ROOT.resolve() == ROOT.absolute()
        and set(ROOT.iterdir()) == {receipt, raw}
        and all(
            p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 and not p.stat().st_mode & 0o222
            for p in ROOT.iterdir()
        )
        and data.digest(receipt) == pin,
        "wrong alternate receipt",
    )
    doc = json.loads(receipt.read_bytes())
    require(
        binding() == doc["binding"]
        and data.digest(core.ROOT / "receipt.json") == MENU
        and data.digest(raw) == doc["sha256"],
        "changed support",
    )
    with np.load(raw, allow_pickle=False) as archive:
        x = dict(archive)
    live = validate(x)
    for v in (*x.values(), live):
        v.flags.writeable = False
    return SimpleNamespace(sha256=pin, menu=MENU, owners=fit_routes.owners(), valid=live, **x)


def prepare():
    menu = core.load(MENU)
    require(
        json.loads((core.ROOT / "receipt.json").read_bytes())["binding"]["nomination"] == SOURCE,
        "unrelated prefix",
    )
    tape, parent = issue.nominate.load(SOURCE)
    require(
        np.array_equal(menu.native, tape["native"][:, : core.K])
        and np.array_equal(menu.offsets.transfer, tape["transfer"][:, : core.K]),
        "unaligned nomination",
    )
    plan = issue.feed.layout.load(issue.feed.LAYOUT)
    route = issue.inputs()
    grid = fit_routes.observed_search.catalogue()
    product = issue.nominate.sweep.products.load_values(
        parent["products"], issue.feed.layout.SOURCE, len(route["group"])
    )
    # Include the final retained column to verify the physical and logical
    # boundary independently on every owner, then drop it from the tail.
    sid, branch, pos, total = issue.align(
        tape["address"][:, core.K - 1 :],
        np.r_[0, route["counts"].cumsum()],
        route["group"],
        plan["off"],
        grid.off,
        plan["banned"],
    )
    require(
        total == 10_112_993_738
        and np.array_equal(sid[:, 0], menu.sid[:, -1])
        and np.array_equal(branch[:, 0], menu.branches[:, -1])
        and np.array_equal(pos[:, 0], menu.positions[:, -1]),
        "prefix/address disagreement",
    )
    at = branch[:, 1:]
    x = dict(
        sid=sid[:, 1:],
        positions=pos[:, 1:],
        branches=at,
        groups=route["group"][at],
        channels=route["channels"][at],
        log_mass=plan["margin"][at],
        adjustment=product[at],
        **{k: tape[k][:, core.K :] for k in ("native", "transfer", "flags")},
        scores=tape["score"][:, core.K :].copy(),
    )
    pad = at < 0
    x["groups"][pad] = -1
    for name in ("channels", "log_mass", "scores", "adjustment"):
        x[name][pad] = 0
    validate(x)
    all_sid = np.column_stack((menu.sid, x["sid"]))
    return x, all_sid


def publish(scope):
    require(not ROOT.exists(), "already issued")
    proof = binding()
    data_out, complete = prepare()
    stats = issue.verify_keys(complete)
    stats["new"] = int((data_out["sid"] >= 0).sum())
    stats["represented"] = int((data_out["sid"][:, 0] >= 0).sum())
    require(binding() == proof, "changed producer")
    with TemporaryDirectory(dir=fit_routes.ROOT) as tmp:
        stage = Path(tmp)
        raw = stage / "alternate.npz"
        np.savez(raw, **data_out)
        receipt = stage / "receipt.json"
        doc = dict(
            binding=proof, sha256=data.digest(raw), stats=stats, usage=usage.process(), scope=scope.report()
        )
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for p in stage.iterdir():
            p.chmod(0o444)
        pin = data.digest(receipt)
        stage.rename(ROOT)
    require(np.array_equal(load(pin).sid, data_out["sid"]), "changed alternates")
    print(pin, stats, usage.process(), scope.report(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as resources:
        publish(resources)
