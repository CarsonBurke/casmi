"""Calibrated held menus and permitted reference metadata, before measured comparisons."""

import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import observed_search
from scripts.discovery import raw_references as raw
from scripts.discovery import raw_references_alternate as other
from scripts.discovery import reference_scalar_grade as control
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reference_v13_20261212")
SOURCE = control.issue.first
HISTORY = "da9f165ff21b1994b7ba344c17a57e17a2f24336410fb713dcdab476960a4578"
ALTERNATE = "17b7f02da2c034e29bb1d7a9ef505c24c70a25c22d01942850ecb6b2dbc186cf"
VIEWS = {"history": "history", "prospective": "alternate"}


def menu(role):
    path = control.issue.ROOT / "receipt.json"
    require(digest(path) == control.PIN, "changed scalar roster")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == control.issue.binding(), "unknown scalar")
    original, _ = control.restore(role, VIEWS[role], doc["reports"])
    search = observed_search.load(role, raw.release.PINS[role][0])
    require(sha(search.ids) == doc["reports"][role + "_" + VIEWS[role]]["owners"], "wrong owners")
    return original.sid[:, :128], search


def history(search):
    path = raw.ROOT / "receipt.json"
    require(
        digest(path) == other.BASE and json.loads(path.read_bytes())["binding"] == raw._binding(),
        "changed history",
    )
    lib = raw.source.library()
    allow = raw.source.allow_for_role("history", search.ids, lib.allowed, lib.fit)
    require(sha(allow) == HISTORY, "unknown historical access")
    s = lib.stage
    return dict(
        row=s.spec_orig_row[allow],
        pmz=s.precursor_mz[allow],
        negative=s.is_neg[allow],
        key=s.mol_metric_key[s.spec_mol[allow]],
        adduct=s.adduct_names[s.spec_adduct[allow]].astype(str),
    )


def alternate():
    path = other.ROOT / "receipt.json"
    require(
        digest(path) == SOURCE.ALTERNATE and json.loads(path.read_bytes())["binding"] == other.binding(),
        "changed alternate",
    )
    deny = np.load(raw.source._bound(other.DENY, other.DENY_SHA), allow_pickle=False)
    v = other.inventory(deny, other.NEVER)
    require(sha(v.row) == ALTERNATE, "changed admission")
    auth = other.identity(v, np.arange(len(v.row)))
    take = auth.pass_key
    return dict(
        row=v.row[take],
        pmz=v.precursor_mz[take],
        negative=v.is_neg[take],
        key=auth.stage.mol_metric_key[auth.stage.spec_mol[take]],
        adduct=v.vocab[v.carrier[take]].astype(str),
    )


def profile():
    ROOT.mkdir(exist_ok=True)
    sids = []
    report = {}
    for role in VIEWS:
        sid, search = menu(role)
        sids.append(sid[sid >= 0])
        records = history(search) if role == "history" else alternate()
        require(
            len(np.unique(records["row"])) == len(records["row"]) and (records["key"] != b"").all(),
            "duplicate measurement or invalid identity",
        )
        path = ROOT / (role + ".npz")
        with path.open("xb") as f:
            np.savez(f, **records)
        report[role] = dict(
            owners=sha(search.ids),
            sid=sha(sid),
            sha=digest(path),
            keys=len(np.unique(records["key"])),
            scans=len(records["row"]),
        )
        print(role, report[role], usage.process(), flush=True)
    rows = np.unique(np.concatenate(sids))
    known, shared, cold = raw.catalogue._keys(rows)
    path = ROOT / "lookup.npz"
    with path.open("xb") as f:
        np.savez(f, rows=rows, known=known)
    return dict(
        issuer=digest(__file__),
        reports=report,
        lookup=digest(path),
        positions=len(rows),
        shared=shared,
        cold=cold,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = profile()
    doc.update(scope=scope.report(), process=usage.process())
    path = ROOT / "profile.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2)
    print(digest(path), doc)
