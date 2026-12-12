"""Freeze actual measured responses at fixed addresses of the deployed K2 reader."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release, observed_search, prospective, raw_references_library
from scripts.discovery import observed_path_mass as hazard
from scripts.discovery import reference_portable_local as mounted
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = mounted.ROOT / "k2"
ROLES = ("history", "prospective")
ARMS = ("base", "direct", "guarded", "low", "high")
TREATMENTS = ((0.04, False), (0.04, True), (0.01, True), (0.15, True))


def binding():
    return dict(
        schema="measured.exposure.control.1",
        issuer=digest(__file__),
        runtime=mounted.PIN,
        k2=hazard.PATHS,
        model=hazard.FIT,
        plans={k: list(observed_issue_release.PINS[k]) for k in ROLES},
        arms=list(ARMS),
        treatments=[list(t) for t in TREATMENTS],
        allow_promotion=False,
    )


def exposure(mod, assets, role, menu, energy, anchor):
    bank, layout, _, _ = rank.open_all(role, *observed_issue_release.PINS[role])
    path = (
        observed_search.HISTORY if role == "history" else prospective.load(raw_references_library.PROSPECTIVE)
    )
    require(
        digest(path) == bank.search.binding["raw"] and sha(bank.ids) == anchor["owners"],
        "wrong observed acquisitions",
    )
    raw = mod.inspect(assets, path)
    table = mod.attach(assets, raw, bank)
    e = table.edges
    active = menu.sid >= 0
    i = np.searchsorted(layout.slot[1:], e.positions, side="right")
    require(
        np.array_equal(bank.sid[layout.starts[i] + e.positions - layout.slot[i]], e.sid)
        and np.array_equal(bank.search.routes.owner[layout.routes[i]], e.owner)
        and np.array_equal(bank.search.routes.group[layout.routes[i]], e.groups),
        "wrong menu projection",
    )
    terms = np.stack(
        [mod.apply(table, menu, energy, prior=p, calibrated=enabled) for p, enabled in TREATMENTS]
    )
    require(
        np.isfinite(terms).all()
        and (terms >= 0).all()
        and not terms[:, ~active].any()
        and (terms[1] <= terms[0] + 1.0e-12).all(),
        "invalid measurement contributions",
    )
    m = table.measurements
    z = np.stack((table.raw.total, table.safe.total))
    changed = np.where(active[None], energy[None] + terms, -np.inf).argmax(2) != np.where(
        active, energy, -np.inf
    ).argmax(1)
    print(
        role,
        len(m.key),
        int(m.pairs.sum()),
        int(m.removed.sum()),
        len(e.sid),
        (z > np.log(24.0)).sum(1),
        changed.sum(1),
        usage.process(),
        flush=True,
    )
    return dict(
        terms=terms,
        access=z,
        keys=table.keys,
        owner=m.owner,
        rows=m.measurements,
        peak_count=m.peaks,
        removed=m.removed,
        direct=m.direct,
        entropy=m.entropy,
        proposed=m.pairs,
        matched=np.bincount(e.owner, minlength=len(m.ids)),
    )


def prices():
    return hazard.direct.prices(hazard.event.trial("path_reader_issue"), hazard.FIT, hazard.PATHS)


def publish():
    require(not ROOT.exists(), "duplicate k2 projection")
    proof = binding()
    mod, assets = mounted.mounted()
    controls, menus, doc = prices()
    details = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        for role in ROLES:
            m = menus[role]["products"]
            z = controls[role]["products"]["independent"]
            roster = doc["reports"][role]
            result = exposure(mod, assets, role, m, z, roster)
            path = stage / f"{role}.npz"
            np.savez(path, **result)
            details[role] = dict(
                sha256=digest(path),
                owners=roster["owners"],
                raw=sha(z),
                sid=sha(m.sid),
                positions=sha(m.positions),
            )
        require(proof == binding(), "changed deployment closure")
        (stage / "receipt.json").write_text(json.dumps(dict(binding=proof, reports=details), indent=2))
        stage.rename(ROOT)
    print("signed", digest(ROOT / "receipt.json"), usage.process(), flush=True)


def load(pin):
    path = ROOT / "receipt.json"
    require(digest(path) == pin, "different observed readout")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding() and tuple(doc["reports"]) == ROLES, "partial controls")
    controls, menus, proof = prices()
    result = {}
    for role, info in doc["reports"].items():
        m = menus[role]["products"]
        z = controls[role]["products"]["independent"]
        raw = ROOT / f"{role}.npz"
        require(
            digest(raw) == info["sha256"]
            and proof["reports"][role]["owners"] == info["owners"]
            and sha(z) == info["raw"]
            and sha(m.sid) == info["sid"]
            and sha(m.positions) == info["positions"],
            "changed physical prices",
        )
        with np.load(raw, allow_pickle=False) as f:
            result[role] = (dict(f), m, z)
    return result, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(scope.report())
