"""Issue only public, directly eligible chemistry pairs and blind menu features."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import selection_chemistry as chem
from scripts.discovery import observed_bridge_issue as base
from scripts.discovery import observed_bridge_release as release
from scripts.discovery import observed_physical_products as products
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_sites
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_completion_raw_hazard_data as generated
from scripts.discovery import selection_prior as prior
from scripts.discovery import selection_sample as sample
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_selection_chemistry_20261212")
MASK = Path("data/tmp/discovery_prospective_selection_guard_20261212")
INPUT = "340874e553aa1ab040e9f2c271b9085c351839cd1700eab780749189376be159"
VETO = "141c3d7b5e4731971961b0fde4142a15898e222b9aefcbcad90375f16295bddc"
DRAW = prior.order.price.data.K1
PI = 457666 / (457666 + 89932231)
FIELDS = ("features", "take", "pairs", "nominal", "groups")


def binding():
    return dict(
        schema="casmi.diagnostic.public-chemistry.v1",
        draw=INPUT,
        veto=VETO,
        order=prior.ORDER,
        roles=list(prior.ROLES),
        public=sample.binding(),
        issued=prior.binding(),
        menu=[release.PINS, products.EXTENDED, resolve.PIN, DRAW],
        source=data.digest(__file__),
        helpers={
            m.__name__: data.digest(m.__file__)
            for m in (chem, generated, observed_sites, generated.rel_sites)
        },
        natures=PI,
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
        scope="isolated public pair discrimination and exposed chemical diagnostics only",
    )


def checked(path, pin):
    require(path.absolute() == path.resolve() and data.digest(path) == pin, "changed chemical contract")
    return path


def authorized(rows, veto):
    require(
        rows.dtype == np.int32
        and rows.ndim == 2
        and rows.shape[1] == 2
        and veto.dtype == bool
        and veto.shape == (rows.size,)
        and np.array_equal(np.sort(rows.ravel()), np.arange(rows.size)),
        "ambiguous pair veto",
    )
    return rows[~veto[rows].any(1)]


def pairs():
    sid, rows = sample.load(INPUT)
    doc = json.loads(checked(MASK / "receipt.json", VETO).read_bytes())
    proof = doc["binding"]
    require(
        proof["axis"] == INPUT
        and proof["sid"] == data.digest(sample.AXIS / "sid.npy")
        and not any(
            proof[k] for k in ("private_scope", "allow_training", "allow_evaluation", "allow_promotion")
        )
        and proof["direct_only"],
        "missing direct chemistry authority",
    )
    block = np.load(checked(MASK / "veto.npy", doc["veto"]), allow_pickle=False)
    good = authorized(rows, block)
    require(len(good) == 6542, "different public support")
    return sid[good]


def cached():
    for role in prior.ROLES:
        root = base.ROOT / role
        receipt = json.loads(checked(root / "receipt.json", release.PINS[role]).read_bytes())
        yield tuple(
            np.load(checked(root / (k + ".npy"), receipt["files"][k]), allow_pickle=False, mmap_mode="r")
            for k in ("sid", "sites")
        )
    for parent, pin in ((products.ext.ROOT, products.EXTENDED), (products.ROOT, resolve.PIN)):
        root = parent / "inputs"
        receipt = json.loads(checked(root / "receipt.json", pin).read_bytes())
        with np.load(checked(root / "drawing.npz", receipt["drawing"]["sha256"]), allow_pickle=False) as ar:
            yield ar["sid"], ar["sites"]


def fetch(keys, new):
    """Read issued catalogue graphs directly. Only genuinely new draws need packing."""
    missing = np.arange(len(keys))
    out = np.empty((len(keys), 48, 8), np.uint8)
    for sid, sites in cached():
        require((np.diff(sid) > 0).all() and len(sid) == len(sites), "unbound graph axis")
        i = np.searchsorted(sid, keys[missing])
        found = sid[np.minimum(i, len(sid) - 1)] == keys[missing]
        out[missing[found]] = sites[i[found]]
        missing = missing[~found]
    require(np.isin(keys[missing], new).all(), "missing released chemistry")
    if len(missing):
        read = prior.sweep
        out[missing] = observed_sites.read(read.ASSETS / "graph", keys[missing], read.PINS["graph"])
    return out, len(missing)


def writer(role, menu, bank):
    """Read authorized paired graph columns only, with alias-aware slot order."""
    receipt = json.loads(checked(generated.ROOT / "inputs.json", DRAW).read_bytes())
    desc = receipt["reports"][role]
    with np.load(checked(generated.ROOT / (role + ".npz"), desc["sha"]), allow_pickle=False) as ar:
        index = ar["index"]
        slots = ar["slots"]
        use = np.isfinite(menu["price"][:, 128:])
        require(
            data.sha(slots) == menu["slot"]
            and data.sha(ar["owners"]) == menu["owner"]
            and np.array_equal(slots >= 0, index > 0)
            and (index[use] > 0).all(),
            "different generated menu",
        )
        rows, first, loc = np.unique(index[use], return_index=True, return_inverse=True)
        groups = menu["group"][:, 128:][use][first]
        require(np.array_equal(groups[loc], menu["group"][:, 128:][use]), "ambiguous writer formula")
        return use, loc, chem.counts(bank.formula[groups], ar["sites"][rows])


def project():
    start = perf_counter()
    sample_rows = pairs()
    bank = prior.observed_search.catalogue()
    groups = np.searchsorted(bank.off, sample_rows, side="right").astype(np.int32) - 1
    masses = np.floor(bank.mass[groups] + 0.5).astype(np.int32)
    require(np.array_equal(masses[:, 0], masses[:, 1]), "different nominal mass")
    hold = chem.holdout(masses[:, 0])
    menus = prior.anchors()
    banned = prior.observed_search.exclusions("history")
    ids = np.vstack([m["id"][:, :128] for m in menus.values()])
    allow = (ids >= 0) & ~np.isin(ids, banned)
    sid = np.union1d(sample_rows, ids[allow])
    require(not np.isin(sid, banned).any(), "masked address")
    active = np.searchsorted(sid, sample_rows).astype(np.int32)
    take = np.full((len(ids), 256), -1, np.int32)
    take[:, :128][allow] = np.searchsorted(sid, ids[allow])
    prepared = perf_counter()
    graphs, fresh = fetch(sid, sample_rows)
    read = perf_counter()
    g = np.searchsorted(bank.off, sid, side="right") - 1
    source = np.vstack([m["group"][:, :128] for m in menus.values()])
    require(np.array_equal(source[allow], g[take[:, :128][allow]]), "wrong composition")
    # Time the first occupied block, then retain its features for the full pass.
    k = 16384
    x = np.empty((len(g), chem.WIDTH), np.uint16)
    x[:k] = chem.counts(bank.formula[g[:k]], graphs[:k])
    profile = perf_counter() - read
    print(dict(first_block_s=profile, count=k), flush=True)
    for i in range(k, len(g), k):
        x[i : i + k] = chem.counts(bank.formula[g[i : i + k]], graphs[i : i + k])
    timed = perf_counter()
    stats = dict(
        n=len(sample_rows),
        first_block_s=profile,
        hold=int(hold.sum()),
        public_distinct=len(sid),
        fresh=fresh,
        seconds=dict(anchors=prepared - start, fetch=read - prepared, counts=timed - read),
        reports={},
    )
    del graphs
    parts = [x]
    offset = len(x)
    i = 0
    for role, menu in menus.items():
        key = take[i : i + len(menu["price"])]
        accepted, loc, novel = writer(role, menu, bank)
        key[:, 128:][accepted] = offset + loc
        require(not np.any((key >= 0) & ~np.isfinite(menu["price"])), "revived inadmissible key")
        overlap = np.isin(key[:, :128], active[~hold])
        stats["reports"][role] = dict(
            used=int((key >= 0).sum()),
            written=int(accepted.sum()),
            unique_written=len(novel),
            withheld=int((np.isfinite(menu["price"]) & (key < 0)).sum()),
            issued_overlap=int(overlap.sum()),
            owners_overlap=int(overlap.any(axis=1).sum()),
            owners=menu["owner"],
            scores=data.sha(menu["price"]),
            group=data.sha(menu["group"]),
            alias=menu["alias"],
            slot=menu["slot"],
            sid=data.sha(menu["id"]),
        )
        offset += len(novel)
        i += len(key)
        parts.append(novel)
    stats["seconds"]["generated"] = perf_counter() - timed
    features = np.concatenate(parts)
    stats["rows"] = len(features)
    return dict(features=features, take=take, pairs=active, nominal=masses[:, 0], groups=groups), stats


def publish(scope):
    destination = ROOT / "inputs"
    require(not destination.exists(), "already sealed")
    proof = binding()
    arrays, stats = project()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        files = {}
        for name in FIELDS:
            p = stage / (name + ".npy")
            np.save(p, arrays[name], allow_pickle=False)
            files[name] = data.digest(p)
        doc = dict(binding=proof, files=files, stats=stats, usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(destination)
    print(stats, data.digest(destination / "receipt.json"))


def load(pin):
    root = ROOT / "inputs"
    receipt = json.loads(checked(root / "receipt.json", pin).read_bytes())
    require(receipt["binding"] == binding() and tuple(receipt["files"]) == FIELDS, "ineligible transfer")
    return {
        k: np.load(checked(root / (k + ".npy"), value), allow_pickle=False, mmap_mode="r")
        for k, value in receipt["files"].items()
    }, receipt


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
