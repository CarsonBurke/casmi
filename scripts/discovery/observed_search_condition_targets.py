"""Product-ion features for exactly the original FIT one-edit precursor hypotheses."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.e2s import isomers
from scripts.discovery import novel_full_sources as offers
from scripts.discovery import observed_search_condition_issue as law
from scripts.discovery import observed_search_crossfit_stream as stream
from scripts.discovery import observed_search_regime_project as raw
from scripts.discovery import refit_catalogue_build as catalog
from scripts.discovery.refit_model_data import digest, require, sha

SOURCE = "65d2040f628db9bc67b3ebab7a4481d854f0e5c6f4241d57fd09a5cc0b0cc74c"
CHEMISTRY = "ba76b166e2254ab7d07a515fa6b938a54a4212733727ef3eff5b696ec5b59b99"
ROOT = law.ROOT / "target"


def binding():
    return dict(
        schema="casmi.discovery.condition.targets.v1",
        code=digest(__file__),
        input=SOURCE,
        frames=offers.binding("fit"),
        price=CHEMISTRY,
        terms=law.binding(),
        products=raw.PRODUCTS,
        stream=stream.extension.binding(),
        oof=stream.compact.COEFFICIENTS,
        fold=stream.cf.FOLD_PIN,
        allow_promotion=False,
    )


def input_law(stage):
    archive = law.policy.issue.archive
    _, z = archive.load(offers.grid.INPUTS[stage], "fit", stage)
    base, records, new = law.load(CHEMISTRY, stage)
    owners = np.repeat(z["source"], np.diff(z["target_off"]))
    slots = z["selected"]
    degree = base["counts"][slots, 0]
    require(
        np.array_equal(z["source"], base["source"])
        and np.array_equal(z["raw_off"], base["off"])
        and np.array_equal(records["score"][slots], z["evidence"])
        and np.array_equal(degree, np.bitwise_count(records["masks"][slots]).sum(1)),
        "changed precursor support",
    )
    terms = np.column_stack(
        (z["evidence"], base["delta"][slots], np.log(degree.astype(np.float64)), new["chemistry"][slots])
    )
    return dict(owner=owners, formula=z["formula"], terms=terms, who=z["source"], fold=base["folds"])


def validate(h, x):
    i = h["target"]
    require(
        np.array_equal(h["who"], x["who"])
        and np.array_equal(h["fold"], x["fold"])
        and np.array_equal(h["owner"], x["owner"][i])
        and np.array_equal(h["formula"], x["formula"])
        and np.array_equal(h["evidence"][:, 0], x["terms"][i, 0])
        and np.array_equal(h["evidence"][:, 1], x["terms"][i, :3].sum(1).astype(np.float32)),
        "changed sponsor or target",
    )


def indexed(counts, groups, owners, query):
    """Gather only exact recipient × group pairs. No match remains a fresh calculation."""
    if not np.array_equal(owners, np.sort(owners)) or (owners < 0).any() or (owners >= len(counts)).any():
        raise ValueError("unordered owners")
    off = np.r_[0, counts.cumsum()]
    result = np.full(len(query), -1, np.int64)
    ranges = np.r_[0, np.flatnonzero(np.diff(owners)) + 1, len(owners)]
    for a, b in zip(ranges[:-1], ranges[1:], strict=True):
        if b <= a:
            continue
        i = owners[a]
        y = groups[off[i] : off[i + 1]]
        if not len(y):
            continue
        k = query[a:b]
        j = np.searchsorted(y, k).clip(max=len(y) - 1)
        result[a:b] = np.where((y[j] == k) & (k >= 0), off[i] + j, -1)
    return result


def previous(x):
    counts, groups, _ = raw.fit_axis()
    key = catalog._read("formula_key")
    addresses = catalog._read("formula_group")
    vectors = catalog._read("group_formula")
    atoms = x["formula"]
    query = isomers.formula_keys(atoms)
    pos = np.searchsorted(key, query).clip(max=len(key) - 1)
    group = addresses[pos].astype(np.int64)
    group[~(vectors[group] == atoms).all(1)] = -1
    order = np.argsort(x["owner"], kind="stable")
    where = np.empty(len(group), np.int64)
    where[order] = indexed(counts, groups, x["owner"][order], group[order])
    known = where >= 0
    tape = stream.compact.load_values(raw.PRODUCTS, stream.extension.SOURCE, len(groups))
    out = np.full(len(group), np.nan, np.float32)
    out[known] = tape[where[known]]
    require((known == (group >= 0)).all(), "indexed formula lacks measured price")
    return out, where


def project():
    parts = [input_law(stage) for stage in ("profile", "fit")]
    x = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    del parts
    _, h = offers.load(SOURCE)
    validate(h, x)
    del h
    folds = stream.cf.assignments()
    require(np.array_equal(x["fold"], folds[x["who"]]), "different exclusion fold")
    x["cost"], locations = previous(x)
    new = np.flatnonzero(locations < 0)
    active = new[np.argsort(x["owner"][new], kind="stable")]
    rows = np.sort(x["who"]).astype(np.int32)
    local = np.searchsorted(rows, x["owner"][active])
    counts = np.bincount(local, minlength=len(rows))
    vectors = x["formula"]
    grid = SimpleNamespace(formula=vectors, mass=vectors @ law.policy.code.rank.lattice.MASS)
    feats = np.empty((len(active), stream.extension.fused.base.WIDTH), np.float32)
    context = stream.control.columns().context[rows]
    x.update(active=active, response=feats, context=context, rows=rows)
    print("fresh", len(active), "prior", len(vectors) - len(active), flush=True)
    stats = stream.extension.project(rows, counts, active, context, feats, grid)
    require(
        np.array_equal(rows[local], x["owner"][active]) and np.isfinite(feats).all(), "incomplete expansion"
    )
    return x, dict(
        n=len(rows),
        total=len(vectors),
        cached=int((locations >= 0).sum()),
        positions=sha(locations),
        fresh=stats,
    )


def run(scope):
    before = binding()
    require(not ROOT.exists(), "existing targets")
    x, report = project()
    require(before == binding(), "changed source")
    with TemporaryDirectory(dir=law.ROOT) as tmp:
        dst = Path(tmp)
        path = dst / "targets.npz"
        np.savez(path, **x)
        doc = dict(
            binding=before, digest=digest(path), report=report, usage=usage.process(), scope=scope.report()
        )
        (dst / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2))
        dst.rename(ROOT)
    print(digest(ROOT / "receipt.json"), report, doc["usage"], doc["scope"])


def load(pin):
    path = ROOT / "receipt.json"
    require(digest(path) == pin, "changed positions")
    doc = json.loads(path.read_bytes())
    data = ROOT / "targets.npz"
    require(binding() == doc["binding"] and digest(data) == doc["digest"], "changed chemistry")
    with np.load(data, allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
