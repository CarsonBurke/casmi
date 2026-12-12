"""Restore the signed balanced product slate and its unnormalized physical components."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_writer_balanced_grade_20261212")
ROLES = ("history", "prospective")
CONTROL = "83ab54096a3b0cf9ee0e703b08e9097496d91fd17f62986dc1db0147e5dd5fca"


def save(path, **arrays):
    require(all(not v.dtype.hasobject for v in arrays.values()), "unsafe payload")
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    path.chmod(0o444)
    return digest(path)


def load(path, pin):
    with np.load(checked(path, pin), allow_pickle=False) as f:
        return SimpleNamespace(**dict(f))


def publish(path, scope, **record):
    record.update(scope=scope.report(), process=usage.process(), promotion=False)
    with path.open("x") as stream:
        json.dump(record, stream, allow_nan=False, indent=2, sort_keys=True)
    path.chmod(0o444)
    print(path, digest(path), record["scope"], record["process"], flush=True)


def extract():
    from scripts.discovery import analog_memory_geometry as layout
    from scripts.discovery import observed_issue_rank as rank
    from scripts.discovery import observed_scalar_reference as reader
    from scripts.discovery import path_scan_table as scans
    from scripts.discovery import regate_innovation_prices as trial

    proof = json.loads(checked(trial.PATH, CONTROL).read_bytes())["proof"]
    pin = proof["binding"]["projection"]
    require(proof["binding"] == trial.binding(pin), "different calibrated release")
    orders, _, shifts = trial.reference.inputs()
    effects, doc = trial.source.load(pin, orders)
    require(
        doc["calibration"] == proof["coefficients"]
        and doc["calibration"]["scalar"] == reader.PARAMETERS
        and doc["owners"] == proof["owners"]
        and reader.FIT == trial.source.FIT,
        "changed scalar reader",
    )
    shared = rank.catalogue._read("skel")
    for field, expected in rank.KEY_TABLES.items():
        checked(rank.catalogue.ISO / f"{field}.npy", expected)
    reports = {}
    for role in ROLES:
        root = ROOT / role
        root.mkdir(parents=True, exist_ok=True)
        m = orders[role]["balanced"][0]["products"]
        ref = proof["reports"][role]["balanced"]
        x = trial.menu(m, shifts[role]["balanced"]["D"])
        absolute = effects[role]["balanced"]["scalar"]
        prices, _ = trial.corrected(x, absolute, reader.PARAMETERS)
        require(
            ref["axes"] == trial.reference.support(m)
            and sha(absolute) == ref["evidence"]["scalar"]
            and sha(prices) == ref["scenarios"]["D"]["prices"]["scalar"],
            "different catalogue",
        )
        raw = layout.partial(role, "c", ("owners", "values"))
        scan, _ = scans.columns(role)
        require(
            sha(raw.owners) == scan["roster"] == doc["owners"][role] and sha(raw.values) == scan["values"],
            "different observations",
        )
        payload = save(
            root / "catalogue.npz",
            sid=m.sid,
            groups=m.groups,
            native=m.native,
            shared=np.where(m.valid, shared[m.sid], np.uint64(0)),
            base=x.scores,
            absolute=absolute,
            prices=prices,
            owners=raw.owners,
            values=raw.values,
        )
        reports[role] = dict(
            owners=scan["roster"], values=scan["values"], payload=payload, slots=int(m.valid.sum())
        )
        print(role, reports[role], flush=True)
    return dict(control=CONTROL, program=digest(__file__), reports=reports, settings=reader.PARAMETERS)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(ROOT / "catalogue.json", scope, **extract())
