"""Find all possible alias conflicts across the blind intervention union."""

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes_codes as tables
from scripts.discovery import observed_bundle
from scripts.discovery import rival_mask_render as render
from scripts.discovery.refit_model_data import digest, require

ROOT = render.ROOT
blind = render.blind


def possible(d):
    gen = np.r_[np.uint64(0), d.sk][d.index]
    same = gen[:, :, None] == d.old_sk[:, None, :]
    paired = (gen[:, :, None] == gen[:, None, :]) & (d.index[:, :, None] != d.index[:, None, :])
    db = np.unique(d.sid[same.any(1)])
    ids = np.unique(d.index[same.any(2) | paired.any(2)])
    require(
        (ids > 0).all() and np.isin(d.db_keys, db).all() and np.isin(d.h_keys, ids).all(),
        "incomplete comparisons",
    )
    return db, ids


def public(db):
    root = tables.ASSETS / "identity"
    pin = tables.PINS["identity"]
    cert = observed_bundle.Certificates(root, pin)
    rows, keys = (
        np.load(
            checked_array(root / name, cert.key_pins[name.split(".")[0]]), allow_pickle=False, mmap_mode="r"
        )
        for name in ("key_rows.npy", "key.npy")
    )
    ix = np.minimum(np.searchsorted(rows, db), len(rows) - 1)
    hit = rows[ix] == db
    return np.where(hit, keys[ix], b"")


def checked_array(path, pin):
    require(digest(path) == pin, "changed identity index")
    return path


def issue(scope):
    d = render.draw.load(render.PIN)
    db, ids = possible(d)
    public_keys = public(db)
    print("DB", len(db), "needs", int((public_keys == b"").sum()), "H", len(ids), flush=True)
    payload = blind.io.save(ROOT / "collision.npz", db=db, known=public_keys, ids=ids)
    blind.io.publish(
        ROOT / "collision.json", scope, draw=render.PIN, payload=payload, program=digest(__file__)
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
