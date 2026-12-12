"""Historical formula ledger and independent projection parity. Never needed at inference."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.e2s.isomers import formula_keys
from scripts.discovery import observed_search as obs
from scripts.discovery import precursor_rescue as source
from scripts.discovery import refit_catalogue_build as catalog
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

HISTORY = "3ca1f9a7650adac7c2c380bac85f925109bd1294b58ac05fbd026f04a10268f5"
TEST = "cc9de80c4bc9669809bc78fcf26cdaf419cd21133ef37f9c58a91c882f4bbc1a"
IONS = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"
SPARSE = "07755f8401708086851a9a0408595a10578270c4ae2d75b7dfa4423cedfaa86e"


def parity(x):
    from scripts.discovery import inverse_live_inputs, rel_live_inputs

    root = rel_live_inputs.INPUTS
    doc = json.loads(source.checked(root / "receipt.json", IONS).read_bytes())
    with np.load(source.checked(root / "overlay.npz", doc["sha256"]), allow_pickle=False) as f:
        ids = [source.opaque(k) for k in f["ids"]]
        direct = {k: i for i, k in enumerate(x.ids)}
        order = np.array([direct[k] for k in ids])
        require(
            len(ids) == len(set(ids)) == len(x) and np.array_equal(x.ions.values[order], f["ions"]),
            "ion mismatch",
        )
    root = inverse_live_inputs.ROOT
    doc = json.loads(source.checked(root / "features.json", SPARSE).read_bytes())
    ptr, idx, val = x.sparse
    n = np.diff(ptr)[order]
    pos = np.arange(n.sum()) + np.repeat(ptr[order + 1] - n.cumsum(), n)
    with np.load(source.checked(root / "features.npz", doc["sha256"]), allow_pickle=False) as f:
        require(
            np.array_equal(np.r_[0, n.cumsum()], f["pooled_indptr"])
            and np.array_equal(idx[pos], f["pooled_indices"])
            and np.array_equal(val[pos], f["pooled_values"]),
            "spectrum mismatch",
        )
    return dict(
        ion_pin=IONS, sparse_pin=SPARSE, rows=len(ids), ion_count=int(x.ions.valid.sum()), tokens=len(pos)
    )


def targets(x):
    raw = pl.read_parquet(source.checked(source.OWNERS, source.OWNER_SHA)).filter(pl.col("cell") != "extra")
    labels = {source.opaque(r["uid"]): r for r in raw.iter_rows(named=True)}
    require(set(labels) == set(x.ids) and raw.height == len(x) == 845, "roster")
    rows = [labels[k] for k in x.ids]
    v = np.stack([chem.formula_vector(chem.parse_formula(r["formula"])) for r in rows])
    key = catalog._read("formula_key")
    groups = catalog._read("formula_group")
    ix = np.minimum(np.searchsorted(key, formula_keys(v)), len(key) - 1)
    g = groups[ix].astype(np.int64)
    g[~(catalog._read("group_formula")[g] == v).all(axis=1)] = -1
    t = np.array([r["instrument"].lower() == "timstof" for r in rows])
    masked = np.array([r["cell"] == "C3" for r in rows])
    return g, dict(
        all=np.ones(len(x), bool),
        tims=t,
        other=~t,
        masked=masked,
        member=~masked,
        multi=x.observed > 1,
        single=x.observed == 1,
    )


def ranks(owner, value):
    order = np.lexsort((-value, owner))
    starts = np.flatnonzero(np.r_[True, np.diff(owner[order]) != 0])
    result = np.empty(len(owner), np.int32)
    result[order] = np.arange(len(owner)) + 1 - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    return result


def policies(r, probability):
    size = np.maximum(1, r.visible)

    def rank(value):
        return ranks(r.owner, np.where(r.active, value, -np.inf))

    order = rank(probability)
    nearest = rank(-r.distance)
    size_rank = rank(np.log(size) - 0.5 * r.distance**2)
    return dict(
        full=r.active,
        declared=r.active & r.declared,
        narrow=r.active & r.narrow,
        top1=r.active & (order <= 1),
        top3=r.active & (order <= 3),
        top5=r.active & (order <= 5),
        near1=r.active & (nearest == 1),
        size1=r.active & (size_rank == 1),
        size5=r.active & (size_rank <= 5),
        local4=r.select(4000),
        local8=r.select(8000),
    )


def assess(routes, truth, splits, *, probability=None):
    p = routes.probability if probability is None else probability
    q = routes.owner
    choices = policies(routes, p)
    target = (routes.group == truth[q]) & routes.active if truth is not None else np.zeros(len(q), bool)

    def cost(selected):
        keep = np.flatnonzero(selected)
        out = dict(slots=int(routes.visible[keep].sum()), served=len(np.unique(q[keep])), branches=len(keep))
        if truth is not None:
            out["reached"] = int(target[keep].sum())
        return out

    result = {}
    for name, mask in splits.items():
        keep = mask[q]
        record = {key: cost(chosen & keep) for key, chosen in choices.items()}
        record.update(n=int(mask.sum()), confidence=float(p[choices["top1"] & keep].sum() / mask.sum()))
        if truth is not None:
            prob = p[keep & target]
            record.update(nll_reached=float(-np.log(prob).mean()), absent=int(((truth < 0) & mask).sum()))
        if name in ("all", "tims", "other", "test"):
            live = np.flatnonzero(keep & routes.active)
            for label, score in (("prob", p[live]), ("density", p[live] / routes.visible[live])):
                order = live[np.argsort(-score, kind="stable")]
                cum = routes.visible[order].cumsum(dtype=np.int64)
                for budget in (2, 4, 8, 16):
                    chosen = np.zeros(len(q), bool)
                    chosen[order[cum <= mask.sum() * budget * 1000]] = True
                    record[f"{label}{budget}"] = cost(chosen)
        result[name] = record
    return result


def main():
    path = obs.ROOT / "grade.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope:
        x = obs.load("history", HISTORY)
        test = obs.load("test", TEST)
        aligned = parity(x)
        g, splits = targets(x)
        historical = assess(x.routes, g, splits)
        unknown = assess(test.routes, None, {"test": np.ones(len(test), bool)})
        print(aligned, historical["all"], historical["tims"], flush=True)
        doc = dict(
            code=data.digest(__file__),
            history=HISTORY,
            test=TEST,
            alignment=aligned,
            labels=source.OWNER_SHA,
            historical=historical,
            unlabelled=unknown,
            allow_promotion=False,
            process=usage.process(),
            scope=scope.report(),
        )
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(data.digest(path), doc["process"], doc["scope"])


if __name__ == "__main__":
    main()
