"""Label-free proposals from genuine served edit routes of 39785 catalogue offers."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_menu_inputs as menu
from scripts.discovery import fit_routes_menu as fit
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_siblings_20261212")
STORE = Path("data/roster/v2")
PIN = "1debb300a9f20070725eafaafdf4ce74e701c3cb6b7156bf46aeea3930154faf"
WIDTH = 16


def path(key):
    doc = read_receipt(STORE / "manifest.json", PIN)
    meta = json.loads(checked(catalogue.ISO / "meta.json", catalogue.META).read_bytes())
    require(doc["isomer_build"] == meta["build"], "wrong inventory")
    rel = "edits/" + key
    return checked(STORE / rel, doc["outputs"][rel]["sha256"])


def array(key):
    return np.load(path(key + ".npy"), mmap_mode="r")


@njit(cache=True)
def invert(n, ng, off, products, db, group, listed, eligible):
    # Uniformly spaced deterministic product reservoir per group, independent of labels.
    route = np.full(n, -1, np.int32)
    direct = np.zeros(n, np.bool_)
    reservoir = np.full((ng, WIDTH), -1, np.int32)
    parent = np.full((ng, WIDTH), -1, np.int32)
    counts = np.zeros(ng, np.int32)
    for t in range(len(off) - 1):
        if off[t] == off[t + 1] or not eligible[t % len(eligible)]:
            continue
        has = False
        for j in range(off[t], off[t + 1]):
            p = products[j]
            g = group[p]
            if db[p] >= 0:
                direct[db[p]] = True
            if g < 0 or listed[p]:
                continue
            has = True
            counts[g] += 1
            k = counts[g] - 1
            if k >= WIDTH:
                k = ((t * 2654435761 + j * 5780911) % 4294967291) % (k + 1)
            if k < WIDTH:
                reservoir[g, k] = p
                parent[g, k] = t
        if has:
            for j in range(off[t], off[t + 1]):
                anchor = db[products[j]]
                if anchor >= 0 and route[anchor] < 0:
                    route[anchor] = t
    return route, direct, reservoir, parent


@njit(cache=True)
def select(sid, groups, order, route, off, products, group, listed, reservoir, parent):
    selected = np.full((len(sid), WIDTH), -1, np.int32)
    source = np.full_like(selected, -1)
    anchor = np.full_like(selected, -1)
    for i in range(len(sid)):
        n = 0
        for limit in (4, WIDTH):
            for col in order[i]:
                s = sid[i, col]
                if s < 0 or n == WIDTH:
                    continue
                t = route[s]
                if t < 0:
                    continue
                taken = 0
                for k in range(off[t], off[t + 1]):
                    p = products[k]
                    if listed[p] or group[p] != groups[i, col]:
                        continue
                    if p in selected[i, :n]:
                        continue
                    selected[i, n] = p
                    source[i, n] = t
                    anchor[i, n] = col
                    n += 1
                    taken += 1
                    if n == WIDTH or taken == limit:
                        break
        g = groups[i, order[i, 0]]
        if g < 0:
            continue
        for k in range(WIDTH):
            p = reservoir[g, k]
            if n == WIDTH:
                break
            if p < 0 or p in selected[i, :n]:
                continue
            selected[i, n] = p
            source[i, n] = parent[g, k]
            n += 1
    return selected, source, anchor


def run(scope):
    ROOT.mkdir(exist_ok=True)
    x = fit.load(menu.MENU)
    seeds = pl.read_parquet(path("seeds.parquet"), columns=["seed", "seed_coconut", "seed_lotus", "seed_row"])
    require(
        np.array_equal(seeds["seed"], np.arange(len(seeds)))
        and (seeds["seed_coconut"] | seeds["seed_lotus"]).all(),
        "foreign seed",
    )
    live = seeds["seed_row"].to_numpy() >= 0
    off, p, db, group, listed = (
        array(k) for k in ("route_off", "route_product", "product_cat_row", "product_group", "product_in_db")
    )
    require(
        len(off) == 38 * len(seeds) + 1
        and off[0] == 0
        and off[-1] == len(p) == 61768822
        and len(db) == len(group) == len(listed) == 57672790
        and (db.max() < 90821723 and group.max() < 2925791)
        and p.max() < len(db),
        "invalid routes",
    )
    route, direct, reservoir, parent = invert(90821723, 2925791, off, p, db, group, listed, live)
    order = np.argsort(-x.offsets.joint, axis=1, kind="stable").astype(np.int32)
    product, source, anchor = select(x.sid, x.groups, order, route, off, p, group, listed, reservoir, parent)
    valid = product >= 0
    distinct = np.unique(product[valid])
    stats = dict(
        positions=int(valid.sum()),
        owners=int(valid.any(1).sum()),
        anchored=int((anchor >= 0).sum()),
        local=int((anchor >= 0).any(1).sum()),
        unique=len(distinct),
        parents=int(len(np.unique(source[valid] % len(seeds)))),
    )
    print(stats, usage.process(), flush=True)
    proof = archive.save(
        ROOT / "offers.npz",
        product=product,
        route=source,
        anchor=anchor,
        regenerated=direct[x.sid] & x.valid,
        group=np.where(valid, group[product], -1),
    )
    archive.publish(
        ROOT / "offers.json",
        scope,
        sha256=proof,
        owners=sha(x.owners),
        code=digest(__file__),
        menu=menu.MENU,
        roster=PIN,
        stats=stats,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
