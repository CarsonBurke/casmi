"""Re-walk the emitted routes and compare the sealed offers with FIT labels only after publication."""

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import atom_siblings_graphs as build
from scripts.discovery import atom_siblings_release as release
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

routes = build.routes
ROOT = build.ROOT


@njit(cache=True)
def validate(
    index, skel, anchors, groups, menus, sid, catalogue, lookup, off, product, db, assignment, listed
):
    for i in range(len(index)):
        for j in range(index.shape[1]):
            uid = index[i, j]
            if not uid:
                continue
            key = skel[uid]
            if not key or key in skel[index[i, :j]]:
                raise ValueError("ambiguous skeleton")
            for s in sid[i]:
                if s >= 0 and key == catalogue[s]:
                    raise ValueError("catalogue collision")
            anchor = anchors[i, j]
            t = lookup[i, j]
            hit = anchor < 0
            start = off[t]
            stop = off[t + 1]
            if not hit:
                for q in range(start, stop):
                    if (
                        db[product[q]] == sid[i, anchor]
                        and sid[i, anchor] >= 0
                        and groups[i, j] == menus[i, anchor]
                    ):
                        hit = True
                        break
            p = assignment[i, j]
            if not hit or p not in product[start:stop] or listed[p] or groups[i, j] not in menus[i]:
                raise ValueError("incorrect provenance")


def exposure(mask, target, x, target_groups):
    i = np.flatnonzero(mask)
    g = x.group[i]
    ok = g >= 0
    local = x.anchor[i] >= 0
    used = ok.any(1)
    return dict(
        n=len(i),
        positions=int(ok.sum()),
        with_rivals=int(used.sum()),
        local=int(local.any(1).sum()),
        anchors=int(local.sum()),
        regenerated=int(x.regenerated[i, target[i]].sum()),
        direct_truth=int((x.anchor[i] == target[i, None]).any(1).sum()),
        same_truth=int((g == target_groups[i, None]).any(1).sum()),
        per_owner=np.bincount(ok.sum(1), minlength=17).tolist(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = read_receipt(ROOT / "graphs.json", release.PIN)
        require(
            doc["code"] == digest(build.__file__) and doc["offers"] == build.lookup.OFFERS, "wrong release"
        )
        raw, _ = build.lookup.offers()
        x = release.load()
        axes = routes.archive.load(ROOT / "axes.npz", doc["axes"])
        graphs = routes.archive.load(ROOT / "graphs.npz", doc["sha256"])
        index = graphs.index
        keep = index > 0
        menu = routes.fit.load(doc["menu"])
        require(
            doc["owners"] == sha(menu.owners)
            and np.array_equal(keep, x.group >= 0)
            and np.array_equal(axes.product[index[keep]], raw.product[keep])
            and np.array_equal(x.group[keep], raw.group[keep])
            and np.array_equal(x.anchor[keep], raw.anchor[keep]),
            "wrong lookup",
        )
        validate(
            index,
            axes.skel,
            x.anchor,
            x.group,
            menu.groups,
            menu.sid,
            routes.catalogue._read("skel"),
            raw.route,
            routes.array("route_off"),
            routes.array("route_product"),
            routes.array("product_cat_row"),
            raw.product,
            routes.array("product_in_db"),
        )
        from scripts.discovery import fit_routes_target

        y = routes.menu.partition(fit_routes_target.load(routes.menu.TARGET), menu.valid)
        target_groups = menu.groups[np.arange(len(index)), y.target]
        stats = {
            k: exposure(mask, y.target, x, target_groups)
            for k, mask in (("train", y.train), ("internal", y.validation))
        }
        print(stats, flush=True)
        routes.archive.publish(
            ROOT / "audit.json",
            scope,
            source=release.PIN,
            code=digest(__file__),
            labels=routes.menu.TARGET,
            stats=stats,
            allow_evaluation=False,
            allow_promotion=False,
        )
