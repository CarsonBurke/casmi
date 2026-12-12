"""Authenticated metric-key lookup with pre-label reuse across the entire intervention union."""

import json

import numpy as np

from casmi import chem
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import guided_joint_candidates as plan
from scripts.discovery import guided_joint_filter as narrow
from scripts.discovery.refit_model_data import digest, require

ROOT = plan.ROOT
source = plan.source
io = plan.io


def resolve_public(ids, counts):
    c = source.collision
    words = c.public(ids)
    p = source.read("public", source.read("alias", plan.G)["public"])
    for old in (source.alias.read_public(), io.load(source.ROOT / "public.npz", p["payload"])):
        ix = np.minimum(np.searchsorted(old.db, ids), len(old.db) - 1)
        seen = old.db[ix] == ids
        require(not (seen & (words != b"") & (words != old.keys[ix])).any(), "public key disagreement")
        words[seen] = old.keys[ix[seen]]
    use = words == b""
    table = c.tables
    print("new public", use.sum(), flush=True)
    if use.any():
        names = c.observed_bundle.read_smiles(table.ASSETS / "identity", ids[use], table.PINS["identity"])
        words[use] = chem.MetricKeys().keys(names.tolist(), workers=grant(), chunk=16, counts=counts)
    return words


def resolve_products(tag, ids, counts):
    if tag == "H":
        a, pin = source.alias.read(plan.H)
        g = source.render.read(pin, "render")
    elif tag == "G":
        doc = source.read("alias", plan.G)
        a = io.load(source.ROOT / "alias.npz", doc["payload"])
        g = io.load(source.ROOT / "render.npz", source.read("render", doc["render"])["payload"])
    else:
        raise ValueError("foreign tag")
    words = a.words[ids]
    new = words == b""
    if new.any():
        words[new] = chem.MetricKeys().keys(
            source.alias.names(g, ids[new]), workers=grant(), chunk=16, counts=counts
        )
    return words


def load(tag, pin, upstream):
    d = json.loads(checked(ROOT / f"{tag}.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__)
        and d["upstream"] == upstream
        and d["tag"] == tag
        and not d["promotion"],
        "wrong axis",
    )
    return io.load(ROOT / f"{tag}.npz", d["payload"]).words


def run(scope, tag, pin):
    ids = getattr(narrow.load(pin), tag)
    counts = {}
    words = resolve_public(ids, counts) if tag == "db" else resolve_products(tag, ids, counts)
    require((words != b"").all() and words.dtype == np.dtype("S14"), "incomplete keys")
    print(counts, flush=True)
    payload = io.save(ROOT / f"{tag}.npz", words=words)
    io.publish(
        ROOT / f"{tag}.json",
        scope,
        program=digest(__file__),
        upstream=pin,
        tag=tag,
        payload=payload,
        counts=counts,
    )
