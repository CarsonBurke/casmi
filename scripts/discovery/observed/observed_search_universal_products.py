"""Apply the frozen product response uniformly to catalogue-free elemental menus."""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from scripts.discovery import observed_search_crossfit_extend as extend
from scripts.discovery import observed_search_data as archive
from scripts.discovery import observed_search_deploy as deploy
from scripts.discovery import observed_search_release as released
from scripts.discovery import observed_search_universal_issue as issue
from scripts.discovery import refit_catalogue_build as catalog
from scripts.discovery.refit_model_data import digest, require, sha

PROFILE = "a4d59d993ad37a80bbc6a2372701eade01231c8744c6245fb3a4477f9b70eb83"
REST = "28a43eaee53f5021de052c8cffac2eb086de9b43b00ff111880bd3e05ec43ea9"
ROOT = issue.source.ROOT / "products"
ARMS = (*issue.rank.ARMS, *(a + "_products" for a in issue.rank.ARMS), "union_products")


def binding():
    return dict(
        schema="casmi.discovery.elemental.products.v1",
        source=issue.binding(),
        menus=[PROFILE, REST],
        head=released.HEAD,
        frozen={k: archive.PINS[k] for k in issue.source.ROLES},
        code=digest(__file__),
        arms=list(ARMS),
        support=extend.binding(),
        deploy=digest(deploy.__file__),
        allow_promotion=False,
    )


def combine(sets):
    """Distinct exact elemental choices in stable owner order, retaining origin arms."""
    q, a, t = np.nonzero(sets["atoms"][:, :, :, 0])
    v = sets["atoms"][q, a, t]
    terms = sets["terms"][q, a, t]
    keys = isomers.formula_keys(v)
    index = np.lexsort((keys, q))
    idx = index[np.r_[True, (np.diff(q[index]) != 0) | (np.diff(keys[index]) != 0)]]
    alias = np.empty(len(index), np.int32)
    compressed = np.zeros(len(index), np.int32)
    compressed[idx] = 1
    alias[index] = compressed[index].cumsum() - 1
    require(
        np.array_equal(v, v[idx[alias]]) and np.array_equal(terms, terms[idx[alias]]),
        "inconsistent elemental identity",
    )
    flags = np.zeros(len(idx), np.uint8)
    np.bitwise_or.at(flags, alias, (1 << a).astype(np.uint8))
    counts = np.minimum(sets["width"], sets["atoms"].shape[2])
    owner = q[idx].astype(np.int32)
    for arm in range(sets["atoms"].shape[1]):
        taken = owner[(flags & (1 << arm)) != 0]
        require(np.array_equal(np.bincount(taken, minlength=len(counts)), counts), "duplicate choice")
    return dict(owner=owner, atoms=v[idx].astype(np.int32), terms=terms[idx], flags=flags)


def locations(owner, atoms, r):
    key = catalog._read("formula_key")
    position = catalog._read("formula_group")
    formula = catalog._read("group_formula")
    lookup = isomers.formula_keys(atoms)
    i = np.minimum(np.searchsorted(key, lookup), len(key) - 1)
    g = position[i]
    live = (key[i] == lookup) & (formula[g] == atoms).all(1)
    live_rows = np.flatnonzero(live)
    n = len(formula)
    primary = r.owner.astype(np.int64) * n + r.group
    secondary = owner[live_rows].astype(np.int64) * n + g[live_rows]
    k = np.searchsorted(primary, secondary).clip(max=len(primary) - 1)
    match = primary[k] == secondary
    idx = np.full(len(owner), -1, np.int64)
    idx[live_rows[match]] = k[match]
    return idx


def charge_scopes(batch, incidence):
    multi = np.array([abs(deploy.chem.parse_adduct(key).charge) != 1 for key in batch._vocab])
    charged = np.logical_or.reduceat(multi[batch.adduct_id], batch.owner_offsets[:-1])
    ranges = archive.features.split_batches(batch, incidence, work=1_000_000)
    stops = np.unique(np.r_[0, [b for _, b in ranges], np.flatnonzero(np.diff(charged)) + 1])
    return charged, list(zip(stops[:-1], stops[1:], strict=True))


def projection(role, batch, raw, x):
    owner, atoms = x["owner"], x["atoms"]
    evidence = deque(archive.raw(role), maxlen=1)[0][1]
    r = raw.routes
    require(
        evidence is not None
        and np.array_equal(evidence.group, r.group)
        and np.array_equal(evidence.counts, np.diff(r.offsets))
        and np.array_equal(evidence.features.context, archive.features.context(batch)),
        "different raw acquisition",
    )
    previous = locations(owner, atoms, r)
    cached = previous >= 0
    features = evidence.features
    values = np.zeros((len(atoms), deploy.lattice.WIDTH), np.float32)
    values[cached] = features.values[previous[cached]]
    context = features.context
    del evidence, features
    fresh = np.flatnonzero(~cached)
    n = len(raw.ids)
    require(np.array_equal(np.diff(batch.owner_offsets), raw.counts), "missing expanded carrier")
    incidence = np.bincount(owner[fresh], minlength=n)
    off = np.r_[0, incidence.cumsum()]
    work = np.r_[0, (incidence * np.diff(batch.peak_off[batch.owner_offsets])).cumsum()]
    grid = SimpleNamespace(formula=atoms, mass=atoms @ issue.rank.lattice.MASS)
    charged, spans = charge_scopes(batch, incidence)
    spans.sort(key=lambda span: work[span[0]] - work[span[1]])

    def compute(pair):
        a, b = pair
        indices = fresh[off[a] : off[b]]
        if len(indices) == 0:
            return np.zeros(3, np.int64)
        sub = extend.take(batch, a, b)
        kernel = deploy.lattice.project if charged[a] else extend.fused.project
        val, tally = kernel(sub, grid, owner[indices] - a, indices)
        values[indices] = val
        return tally

    t = perf_counter()
    with ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        counts = np.sum(list(pool.map(compute, spans)), axis=0)
    elapsed = perf_counter() - t
    archive.features.Scores(values, context).validate(len(owner), n)
    # Every physical formula is evaluated at exposure one, including exact
    # catalogue intersections. The product head excludes size information.
    routes = SimpleNamespace(
        owner=owner, group=np.arange(len(atoms)), visible=np.ones(len(atoms)), unknown=np.zeros(n, bool)
    )
    w = released.fit.coefficients(released.HEAD)["products"].numpy()
    t = perf_counter()
    prices = deploy.apply(routes, grid, context, values, w, device="cpu")
    score = perf_counter() - t
    return prices, dict(
        n=n,
        total=len(owner),
        new=len(fresh),
        cached=int(cached.sum()),
        multiply_charged=int(incidence[charged].sum()),
        pairs=int(work[-1]),
        counters=counts.tolist(),
        project_s=elapsed,
        score_s=score,
        obs=sha(context),
    )


def orders(x, n, depth=issue.rank.DEPTH):
    """Reprice each fixed list separately, then the full union."""
    q = x["owner"]
    key = isomers.formula_keys(x["atoms"])
    off = np.r_[0, np.bincount(q, minlength=n).cumsum()]
    logits = issue.rank.logits(x["terms"])
    base = np.column_stack((logits, logits + x["products"][:, None], logits[:, -1] + x["products"]))
    order = np.full((n, len(ARMS), depth), -1, np.int32)
    for i in range(n):
        slots = np.arange(off[i], off[i + 1])
        for j in range(len(ARMS)):
            idx = (
                slots
                if j == len(ARMS) - 1
                else slots[(x["flags"][slots] & (1 << (j % len(issue.rank.ARMS)))) != 0]
            )
            chosen = idx[np.lexsort((key[idx], -base[idx, j]))[:depth]]
            order[i, j, : len(chosen)] = chosen
    return order


def process(role, stage):
    (raw, batch, _), menus = issue.load(PROFILE, REST, role)
    x = combine(menus)
    x["products"], doc = projection(role, batch, raw, x)
    x["order"] = orders(x, len(raw.ids))
    for j in range(len(issue.rank.ARMS)):
        ordered = x["order"][:, j]
        valid = ordered >= 0
        require(
            np.array_equal(x["atoms"][ordered[valid]], menus["atoms"][:, j][valid]),
            "changed first-pass order",
        )
    path = stage / (role + ".npz")
    np.savez_compressed(path, **x)
    return dict(digest=digest(path), ids=sha(raw.ids), **doc)


def run(scope):
    require(not ROOT.exists(), "products already issued")
    before = binding()
    with TemporaryDirectory(dir=issue.source.ROOT) as tmp:
        stage = Path(tmp)
        reports = {}
        for role in issue.source.ROLES:
            reports[role] = process(role, stage)
            print(role, reports[role], flush=True)
        require(binding() == before, "changed code or source")
        doc = dict(binding=before, roles=reports, usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(ROOT)
    print(digest(ROOT / "receipt.json"), doc["usage"], doc["scope"])


def load(pin, role):
    require(role in issue.source.ROLES, "invalid role")
    note = ROOT / "receipt.json"
    require(digest(note) == pin, "wrong issue")
    doc = json.loads(note.read_bytes())
    require(doc["binding"] == binding(), "changed binding")
    path = ROOT / (role + ".npz")
    report = doc["roles"][role]
    require(digest(path) == report["digest"], "changed positions")
    observed = issue.source.observe(role)
    require(sha(observed[0].ids) == report["ids"], "different observations")
    with np.load(path, allow_pickle=False) as f:
        return observed[:3], dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
