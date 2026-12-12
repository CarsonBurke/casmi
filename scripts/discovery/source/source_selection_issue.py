"""Freeze public chemistry scores independent of all held outcomes and positions."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import source_selection_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha

ROOT, io, data = fit.ROOT, fit.io, fit.data
PIN = "d7cd61ad787e9e36541cdecfe67617d2478a237185cbb58c7fbea89cb1ca41b0"
ARMS = ("registration", "expanded", "registration_full", "expanded_full", "number", "natural")
PANELS = (*data.PANELS, "prospective")


def mask(keys):
    pub = data.pub
    banned, _ = pub.mask_rows()
    base = data.censored(keys)
    doc = json.loads(checked(pub.MASK, pub.MASK_HASH).read_bytes())
    require(not doc["curated_missing_rows"], "new censored source")
    sparse = []
    for field in ("key_rows", "key"):
        path = checked(pub.ISO / (field + ".npy"), doc["sha256"]["isomers/" + field + ".npy"])
        sparse.append(np.load(path, mmap_mode="r"))
    rows, words = sparse
    i = np.searchsorted(rows, banned)
    ok = (i < len(rows)) & (rows[i.clip(max=len(rows) - 1)] == banned)
    return np.unique(np.r_[base, words[i[ok]]])


def panel(name, proof, keys, banned):
    if name == "prospective":
        db, _, _ = data.joint.sealed(name, data.fit.ISSUE)
        require(sha(db.sid) == proof[name], "changed deployment")
        return data.row_codes(keys, db.sid), db.sid >= 0, sha(db.sid)
    frame = data.axes(name)
    require(data.binding(frame) == proof[name], "different panel")
    words = frame["ik14"].to_numpy().astype("S14")
    live = (frame["member"] & ~frame["written"]).to_numpy()
    if name == "w1":
        mk = frame["mk"].fill_null("").to_numpy().astype("S14")
        live = live & (mk != b"") & ~np.isin(mk, banned) & ~np.isin(words, banned)
    return words, live, sha(frame.hash_rows().to_numpy())


def pricing(model, natural, words, eligible):
    ix = fit.locate(model.keys, words[eligible])
    allowed = eligible.copy()
    allowed[eligible] = model.valid[ix]
    ids = ix[model.valid[ix]]
    result = dict(active=allowed)
    for k, values in zip(
        ARMS,
        (
            0.5 * model.registration,
            0.5 * model.expanded,
            model.registration,
            model.expanded,
            np.log(2) * model.cas,
            np.log(2) * natural,
        ),
        strict=True,
    ):
        a = np.zeros(words.shape)
        a[allowed] = values[ids]
        require(np.isfinite(a).all() and not a[~eligible].any(), "illegal price")
        result[k] = a
    return result


def run():
    receipt = json.loads(checked(ROOT / "fit.json", PIN).read_bytes())
    require(
        receipt["model"] == digest(fit.__file__)
        and receipt["evidence"] == fit.PIN
        and not receipt["promotion"],
        "changed conditional model",
    )
    projection = json.loads(checked(ROOT / "evidence.json", fit.PIN).read_bytes())
    require(projection["source"] == digest(data.__file__), "altered ETL")
    f = pl.read_parquet(
        checked(ROOT / "evidence.parquet", projection["payload"]), columns=["ik14", "natural_n"]
    )
    model = io.load(ROOT / "prior.npz", receipt["payload"])
    require(np.array_equal(f["ik14"].to_numpy().astype("S14"), model.keys), "evidence order mismatch")
    keys = data.index()
    require(sha(data.censored(keys)) == receipt["axes"]["block"], "mask changed")
    banned = mask(keys)
    reports = {}
    for name in PANELS:
        words, live, axis = panel(name, receipt["axes"], keys, banned)
        values = pricing(model, f["natural_n"].to_numpy() > 0, words, live)
        reports[name] = dict(
            binding=axis,
            available=int(live.sum()),
            active=int(values["active"].sum()),
            natural=int(np.count_nonzero(values["natural"])),
            number=int(np.count_nonzero(values["number"])),
            payload=io.save(ROOT / (name + ".npz"), **values),
        )
        print(name, reports[name], flush=True)
    return dict(
        reports=reports,
        block=sha(banned),
        fit=PIN,
        source=digest(__file__),
        arms=ARMS,
        axes=receipt["axes"],
        controls=data.fit.ISSUE,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        io.publish(ROOT / "issue.json", scope, **run())
