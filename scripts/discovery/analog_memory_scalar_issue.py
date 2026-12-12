"""Restore calibrated novelty on the raw product roster, with no measured outcomes."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import analog_memory_scalar as model
from casmi.inverse import analog_memory_writer as path
from scripts.discovery import analog_memory_scalar as reader
from scripts.discovery import analog_memory_writer_issue as original
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_innovation_prices as issued
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = reader.ROOT
READER = "9783aae62978da602026b155e81b346e62baae86a6f4133eb4c4c1057035e4a0"
PRICES = "77d3531cc7a1d6cbdaecb7842d09243997ea63e0d42c8e7deaaed1fe09eb8296"
RAW = "b6498e097c97ec8e5d0f8ccd0c5668ba9144fa805841d4d74c1a048fa9087df3"
layout = reader.source.layout
source = original.source
W = source.wbase.projection
C = source.cbase.old.prior.order
OPTIONS = ("db", "c", "cw", "raw", "free", "paths", "missing", "external", "early")
ARMS = (*OPTIONS, *(f"{key}{k}" for k in (32, 64) for key in ("c", "raw", "paths", "external", "early")))
TAKE = np.r_[0:128, 256:384]


def binding():
    return dict(
        geometry=reader.binding(),
        reader=READER,
        prices=PRICES,
        raw=RAW,
        prior=original.SOURCE,
        original=original.prior.binding(),
        cw=[C.COSTS, W.PIN],
        publisher=io.digest(__file__),
        modules={
            m.__name__: io.digest(m.__file__)
            for m in (issued, path, model, model.physical, model.conditional_native, C.prices, W.rank)
        },
        arms=list(ARMS),
        promotion=False,
    )


def native():
    price = C.prices
    d = read_receipt(C.ROOT / "prices.json", C.COSTS)
    require(d["binding"] == price.binding(d["binding"]["products"]), "changed C measurement")
    c = np.memmap(checked(C.ROOT / "prices.f32", d["ordered"]), mode="r", dtype="<f4")
    _, z = W.rank.load(W.PIN)
    raw = z["scores"][W.rank.ARMS.index("structure")] - z["precursor"]
    active = np.isfinite(raw)
    w = raw.astype(np.float32)
    require(len(c) == d["n"] and np.array_equal(w[active], raw[active]), "invalid original Structure terms")
    return c, w


def projected(role, energies, doc):
    arrays = []
    for key, energy in zip(("c", "w"), energies, strict=True):
        slots = layout.partial(role, key, ("slots",)).slots
        require(io.sha(slots) == doc["reports"][role + "_" + key]["slots"], "changed physical index")
        z = np.where(slots >= 0, energy[slots], np.float32(0.0))
        require(np.isfinite(z).all(), "unpriced writer")
        arrays.append(z)
    return np.column_stack(arrays)


def roster(x, native, absolute, settings):
    generated = x.before[:, TAKE]
    alias = x.alias[:, TAKE]
    prior = np.column_stack((x.prior, generated))
    group = x.group[:, np.r_[0:128, TAKE + 128]].astype(np.int32)
    active = (group >= 0) & np.isfinite(prior)
    require(np.array_equal(active[:, :128], x.index[:, :128] > 0), "wrong catalogue support")
    return model.Posterior(
        np.where(active, group, -1),
        np.where(active, native, 0),
        np.where(active, prior, 0.0),
        np.where(active, absolute, 0),
        alias,
        x.gain,
        settings,
    )


def outcomes(p):
    for name in ARMS:
        mode = name.rstrip("0123456789")
        price = p.price(mode, int(name[len(mode) :] or "128"))
        yield name, np.column_stack((price[:, :256], np.full_like(price[:, :128], -np.inf), price[:, 256:]))


def issue():
    t = perf_counter()
    doc, values = reader.load(READER)
    energies = native()
    catalog, proof = issued.load(PRICES)
    trial = issued.event.trial(issued.TRIAL)
    raw, _ = issued.direct.load(trial, reader.reader.FIT, RAW)
    settings = proof["coefficients"]["scalar"]
    require(settings == reader.reader.PARAMETERS and proof["raw"] == RAW, "different native treatment")
    start = perf_counter()
    reports = {}
    measured = {}
    for role, x, _ in original.prior.load(original.SOURCE):
        opened = perf_counter()
        native_score = projected(role, energies, doc)
        menus, expected, owners = catalog[role]
        menu = menus["products"]
        absolute = np.column_stack(
            (raw[role]["products"][issued.ARMS.index("scalar")], values[role + "_c"], values[role + "_w"])
        )
        full = np.column_stack((menu.native, native_score))
        require(
            io.sha(x.owners) == owners == doc["reports"][role + "_c"]["owners"]
            and np.array_equal(np.where(menu.valid, menu.scores, -np.inf), x.prior)
            and np.array_equal(menu.groups, x.group[:, :128]),
            "changed DB",
        )
        take = roster(x, full, absolute, settings)
        measured[role + "_native"] = full
        measured[role + "_absolute"] = absolute[:, :128].copy()
        checked_at = perf_counter()
        rows = {}
        for name, z in outcomes(take):
            if name == "db":
                require(
                    np.array_equal(np.where(menu.valid, z[:, :128], 0.0), expected["products"]["scalar"]),
                    "catalogue mismatch",
                )
            rows[name] = original.prior.issued.active(z)
        reports[role] = dict(
            owners=owners,
            settings=settings,
            scores=rows,
            setup_s=checked_at - opened,
            project_s=perf_counter() - checked_at,
        )
        print(role, {k: q["first"] for k, q in rows.items()}, reports[role]["project_s"])
    file = ROOT / "scalar_source.npz"
    with file.open("xb") as f:
        np.savez(f, **measured)
    return dict(
        binding=binding(), reports=reports, sha=io.digest(file), init_s=start - t, elapsed=perf_counter() - t
    )


def load(pin):
    d = read_receipt(ROOT / "scalar_source.json", pin)
    require(d["binding"] == binding(), "unrecognized calibrated writer")
    _, values = reader.load(READER)
    with np.load(checked(ROOT / "scalar_source.npz", d["sha"]), allow_pickle=False) as f:
        for role, x, _ in original.prior.load(original.SOURCE):
            report = d["reports"][role]
            require(io.sha(x.owners) == report["owners"], "unknown owners")
            absolute = np.column_stack((f[role + "_absolute"], values[role + "_c"], values[role + "_w"]))
            p = roster(x, f[role + "_native"], absolute, report["settings"])
            yield role, x, (p, report["scores"])


def read(locked):
    for name, z in outcomes(locked[0]):
        require(io.sha(z) == locked[1][name]["scores"], "changed calibrated reading")
        yield name, z


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["elapsed"], doc["process"])
    io.stamp(ROOT / "scalar_source.json", doc)
