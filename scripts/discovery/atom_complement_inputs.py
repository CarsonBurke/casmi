"""Join signed top-15 issues and compute exposed panel identity components."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from casmi import usage
from scripts.discovery import atom_routing as route
from scripts.discovery import atom_unprior as unprior
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_complement_20261212")
ROLES = ("w1", "h1", "np500")
PINS = {
    "amplitude": "57520e8a8338d9617f8d38e59787bfeb8b7e0333e7a91797c312a4c7bf13dc72",
    "cavity": "a6ade1491d2421d6b3f7fc9acbb283bb442a49d79f70f3f9abe0379a26d4a814",
    "censor": "450fb5ae928355d62c99d1fc57c75226e942e7aaa8476c17d73706b43ec6ee76",
    "contest": "c6daebc19edb073359fef127b60ed71fdb512a1cf5ddb95de5411151621f44fe",
    "contrast": "9ee4d62d2f24b92080be3395bdb41a7e93ce6e022a99cee179e13e2d109ec000",
    "coupling": "a8940b4294f38279f4742cc53496c0d19c06e58c45aa6d9c9ea888cd55871fd5",
    "events": "d7aaca501cda5c2f41a570c1c735395c095897c49ad35011166c12843bec31a2",
    "intervene": "0d6ade37860ede962287d867d179b666d4f653ae71bfd30648cead1089a5d14c",
    "mixedtriad": "8938b15ab2c7fb7aca80014b69f48d91c87bc027b5d2345bc5e2399a157b9276",
    "neighbor": "42b54180ee4e1fb151ad89213add5370a21a4dfbc97f728d2e89d054304004ba",
    "orbit": "fe9195b4e283e257d0d97219d2ad9ba12a84158c96290b71f0b5a3e36919255b",
    "origin": "38c2933914157b755d0e0de27c997ac73f38a2bb30468481d3914e057fb6f392",
    "placebo": "d0a25d7023242299d33c0491f0ccb34f81cefd9c71f8475a5e36d18dba79754a",
    "reciprocal": "129a436bd3fdbf97b040a7f4ded785738b73edb11b3d2aeb52fe3118c37e30c3",
    "repriced": "4fd498f70ea9f8616a9c49fa4e52467189d7bd24548169a5412859a0abbb3bf5",
    "trace": "fe8c8fc65fb2f573acb9353eb41de5548f48d357434e8c17ac06ce7a60b91ef0",
    "tracepair": "0cb79fda79c933ebe81143d945815c14dbe1b0ba4e1abae0a0e491331177b876",
    "tracesite": "ec60e5c4c4d349d8ca2086701a82dd7465b4c86770c2d6937b0f8ace9c940ef2",
    "triad": "44af01e598e56f7427014fba6519c8a8fa28886b6e6e760afc314c83850176f1",
    "triangle": "e52f582aebac90c9b93e27a420c6aad99b97543230f7926784f05652d8b2d632",
    "wager": "1efde4908bb6f48ad83580d8f9ca25498a9e1e78c5bd9a5ab09ce03c213bc486",
    "weak": "cf3d954bf6c70e0b2edb98868b8754ae11ac655dd591d5c9fd09fb93e6692a0e",
}
issue = route.issue
archive = issue.archive
contest = route.grade.contest


def load_tape(name, pin):
    if name == "contest":
        a = contest.issue
        doc = read_receipt(a.ROOT / "issue.json", pin)
        require(
            not doc["allow_evaluation"]
            and not doc["allow_promotion"]
            and a.binding(doc["binding"]["fit"]) == doc["binding"],
            "contest recipe drift",
        )
        return doc, vars(archive.load(a.ROOT / "prices.npz", doc["sha256"]))
    return route.grade.read(issue.recipe(name), pin)


def read_panel(role):
    d = route.contest.load(role)
    if role == "w1":
        menu = issue.layout.base.menus.w1()
        pos, _ = issue.layout.data.axes(menu)
        result = contest.products(role, menu, pos)
        truth = audit.align(menu.owners)["truth_key"].to_numpy().astype("S14")
        leading = archive.load(
            unprior.menu_issue.directory("council") / "leading.npz", unprior.PINS["leading"]
        )
        require(np.array_equal(leading.positions, pos), "unmatched Council prefix")
        update = leading.logits[2]
    else:
        x, _, prefix = contest.local.read(role, "council", unprior.PINS["literal"])
        pos = x.positions
        result = contest.native(role, x)
        truth = contest.local.labels(role, x)[0]["truth_key"].to_numpy().astype("S14")
        update = prefix["intact"]
    y, before, family, cells, anchor, expected = result
    live = y >= 0
    valid = pos >= 0
    require(
        np.array_equal(valid, d["valid"])
        and np.array_equal(anchor[valid], d["v13"][valid])
        and np.array_equal(np.where((d["rank"] >= 1) & (d["rank"] <= 15), d["rank"] - 1, -1), y)
        and np.array_equal(d["family"], np.unique(family, return_inverse=True)[1])
        and abs(d["weight"] @ before - expected) < 1e-10
        and (np.char.str_len(truth) == 14).all(),
        "different candidates",
    )
    require(np.isfinite(update).all() and update.shape == valid.shape, "incomplete Council")
    return SimpleNamespace(
        name=role,
        d=d,
        y=y,
        truth=truth,
        before=before,
        cells=cells,
        family=family,
        expected=expected,
        pos=pos,
        valid=valid,
        anchor=anchor,
        live=live,
        weight=d["weight"],
        member=d["member"],
        same=d["same"],
        scores={"council": update.astype(float)},
    )


def components(panels):
    labels = np.concatenate([p.truth for p in panels])
    source = np.concatenate([np.full(len(p.y), i) for i, p in enumerate(panels)])
    family = np.concatenate([p.d["family"] for p in panels])
    _, f = np.unique(np.column_stack((source, family)), axis=0, return_inverse=True)
    _, key = np.unique(labels, return_inverse=True)
    g = coo_matrix((np.ones(len(f)), (f, key + f.max() + 1)), shape=(f.max() + key.max() + 2,) * 2)
    return connected_components(g, directed=False)[1][f]


def load():
    panels = [read_panel(role) for role in ROLES]
    for name, pin in PINS.items():
        spec, arrays = load_tape(name, pin)
        for p in panels:
            require(spec["panels"][p.name] == issue.panel_identity(p.pos, p.anchor), "different prices")
            a = arrays[p.name][2].astype(float)
            require(
                p.valid.shape == a.shape and np.isfinite(a).all() and not a[~p.valid].any(), "response drift"
            )
            p.scores[name] = a
    labels = components(panels)
    for p, grp in zip(panels, np.split(labels, np.cumsum([len(p.y) for p in panels])[:-1]), strict=True):
        p.group = grp
        p.x = np.stack(list(p.scores.values()), axis=-1)
    return panels


def census(panels):
    out = {}
    for p in panels:
        others = [q for q in panels if q is not p]
        out[p.name] = dict(
            n=len(p.y),
            hits=int(p.live.sum()),
            first=int((p.y == 0).sum()),
            groups=len(np.unique(p.group)),
            families=len(np.unique(p.family)),
            dtype=p.family.dtype.str,
            answers=len(np.unique(p.truth)),
            score=sha(p.x),
            group=sha(p.group),
            source=[
                dict(
                    role=q.name,
                    overlap=int(np.isin(q.truth, p.truth).sum()),
                    purged=int(np.isin(q.group, p.group).sum()),
                    alive=int((q.live & ~np.isin(q.group, p.group)).sum()),
                )
                for q in others
            ],
        )
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        panels = load()
        stats = census(panels)
        print(stats, flush=True)
        ROOT.mkdir(exist_ok=True)
        archive.publish(
            ROOT / "inputs.json",
            scope,
            code=digest(__file__),
            pins=PINS,
            unprior=unprior.PINS,
            contest=route.contest.PINS,
            stats=stats,
            allow_evaluation=False,
            allow_promotion=False,
        )
