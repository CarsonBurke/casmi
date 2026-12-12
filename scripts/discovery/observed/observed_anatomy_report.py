"""Family uncertainty, chemistry support and size-matched topology controls."""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl
from scipy.stats import hypergeom
from threadpoolctl import threadpool_limits

from casmi import cache, metric, usage
from casmi.structure.graph import graph_cache
from scripts.discovery import observed_anatomy as study
from scripts.discovery import observed_anatomy_assay as assay
from scripts.discovery import observed_issue as issue
from scripts.discovery import (
    panel_allowlist,
    panel_nested,
    panel_spectra,
    refit_structure,
    rel_sites,
    round_grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ASSAY = "fa591bdc46b8fd52742285414808cf714dd6ea57b0e570bd25dc731f8d9ca206"
REFERENCES = study.ROOT / "support.json"


def categories(t):
    return {
        "aromatic": t["arom"] > 0,
        "S": t["sulfur"] > 0,
        "X": t["halogen"] > 0,
        "XS": t["sulfur"] + t["halogen"] > 0,
        "noXS": t["sulfur"] + t["halogen"] == 0,
        "N": t["nitrogen"] > 0,
        "O4": t["oxygen"] >= 4,
        "noXS_O4": (t["sulfur"] + t["halogen"] == 0) & (t["oxygen"] >= 4),
        "noN": t["nitrogen"] == 0,
        "noN_O4": (t["nitrogen"] == 0) & (t["oxygen"] >= 4),
        "no_aromatic": t["arom"] == 0,
    }


def support():
    fit = refit_structure.load().for_fit(panel_nested.Plan().fit_rows(data.TEACHER), teacher=data.TEACHER)
    require(
        data.digest(panel_spectra.STRUCTURES) == panel_allowlist.STRUCTURES_SHA, "wrong original literals"
    )
    names = (
        pl.scan_parquet(panel_spectra.STRUCTURES)
        .filter(pl.col("mol_id").is_in(pl.Series(fit.owners).implode()))
        .select("mol_id", "smiles")
        .collect()
        .sort("mol_id")
    )
    require(np.array_equal(names["mol_id"], fit.owners) and len(names) == 70902, "wrong fit role")
    store = graph_cache()
    require(
        store.root.name == rel_sites.GRAPH
        and data.digest(store.root / "database.json") == rel_sites.DATABASE,
        "wrong drawing source",
    )
    found = names.join(
        store.found(names["smiles"]), on="smiles", how="left", maintain_order="left", validate="1:1"
    )
    require(not found["row"].null_count(), "unmapped literal")
    sid = found["row"].to_numpy()
    order = np.argsort(sid)
    x = store.columns()
    for name in ("atom_off", "atom"):
        cache.random_access(x[name])
    d = assay.descriptors(sid[order], x["atom_off"], x["atom"])[np.argsort(order)]
    require(
        np.all(d[:, 0] > 0)
        and np.array_equal(d[:, 3], fit.formula[:, assay.N])
        and np.array_equal(d[:, 4], fit.formula[:, assay.OXYGEN])
        and np.array_equal(d[:, 5], fit.formula[:, assay.S]),
        "bad trained drawing",
    )
    t = pl.DataFrame(dict(arom=d[:, 1], nitrogen=d[:, 3], oxygen=d[:, 4], sulfur=d[:, 5], halogen=d[:, 6]))
    return dict(
        fit=refit_structure.RECEIPT_SHA,
        role=data.sha(fit.owners),
        sid=data.sha(sid),
        descriptors=data.sha(d),
        n=len(d),
        counts={k: int(v.sum()) for k, v in categories(t).items()},
    )


def matched_rr(width, higher, tied, keep):
    """Expected credit from knowing nothing except the number of surviving rivals."""
    require(
        (keep > 0).all() and (keep <= width).all() and (higher + tied < width).all(),
        "bad oracle width",
    )
    owner = np.repeat(np.arange(len(width)), tied + 1)
    ahead = higher[owner] + np.arange(len(owner)) - np.repeat((tied + 1).cumsum() - tied - 1, tied + 1)
    rivals = width[owner] - 1
    selected = keep[owner] - 1
    use = (rivals > 0) & (selected < rivals)
    reward = np.where(ahead < metric.MAX_RANK, 1.0 / (ahead + 1), 0.0)
    k = np.arange(metric.MAX_RANK)[:, None]
    if use.any():
        p = hypergeom.pmf(k, rivals[use], ahead[use], selected[use])
        reward[use] = (p / (k + 1)).sum(0)
    return np.bincount(owner, weights=reward, minlength=len(width)) / (tied + 1)


def table(role):
    root = study.ROOT / "assay"
    doc = issue.read_receipt(root / "receipt.json", ASSAY)
    path = root / f"{role}.parquet"
    require(data.digest(path) == doc["outputs"][role], "changed intervention result")
    t = pl.read_parquet(path)
    width = t["width"].to_numpy()
    counts = [t[k].to_numpy().astype(np.int64) for k in ("native_higher", "native_tied")]
    bin_frac = np.where(
        t["arom"].to_numpy() > 0, t["any_arom_pool"].to_numpy(), 1 - t["any_arom_pool"].to_numpy()
    )
    scopes = {
        "binary": bin_frac,
        "arom": t["equal_arom_pool"].to_numpy(),
        "arom_ring": t["equal_arom_ring_pool"].to_numpy(),
    }
    return t.with_columns(
        *[
            pl.Series(f"random_{k}", matched_rr(width, *counts, np.rint(width * v).astype(np.int64)))
            for k, v in scopes.items()
        ]
    )


def paired(t):
    pairs = [
        (k, "pooled")
        for k in (
            "seen",
            "supported",
            "no_mass",
            "no_context",
            "fine",
            "no_fine",
            "single_best",
            "single_average",
        )
    ]
    pairs.extend((f"oracle_{k}", f"random_{k}") for k in ("binary", "arom", "arom_ring"))
    diff = np.column_stack([(t[k] - t[v]).to_numpy() for k, v in pairs])
    point, band = round_grade.intervals(t["family"].to_numpy(), diff[:, :, None], draws=8192)
    return {
        f"{a} - {b}": dict(
            delta=float(diff[:, j].mean()), ci95=point[j, 0].tolist(), simultaneous95=band[j, 0].tolist()
        )
        for j, (a, b) in enumerate(pairs)
    }


def overlap(t):
    out = {}
    q = t["pooled"].to_numpy()
    for name in ("supported", "no_mass", "no_context", "fine", "no_fine", "single_best", "oracle_arom_ring"):
        z = t[name].to_numpy()
        out[name] = dict(
            new=int(((q == 0) & (z > 0)).sum()),
            lost=int(((q > 0) & (z == 0)).sum()),
            improved=int((z > q).sum()),
            worsened=int((z < q).sum()),
            rescue=float((z * (q == 0)).mean()),
            loss=float((q * (z == 0)).mean()),
        )
    return out


def stats(t):
    if not len(t):
        return dict(n=0)
    matched = t.filter(pl.col("ce40_count") > 0)
    keys = (
        "raw_rr",
        "pooled",
        "sample_128",
        "native_loss",
        "single_best",
        "seen",
        "supported",
        "no_mass",
        "no_context",
        "fine",
        "no_fine",
        "single_average",
        "oracle_binary",
        "oracle_arom",
        "oracle_arom_ring",
        "random_binary",
        "random_arom",
        "random_arom_ring",
        "fit_cos",
        "fit_tan",
        "neighbor",
        "winner_sim",
        "winner_arom",
        "arom",
        "rival_arom",
        "equal_arom_pool",
        "equal_arom_ring_pool",
    )
    ce = dict(n=len(matched))
    if len(matched):
        ce.update(pooled=float(matched["pooled"].mean()), ce40=float(matched["ce40"].mean()))
    return dict(
        n=len(t), families=t["family"].n_unique(), protocol=ce, **{k: float(t[k].mean()) for k in keys}
    )


def strata(t):
    tests = categories(t)
    tests.update(
        clear=t["fit_tan"] < 0.65,
        no_near=t["near65"] == 0,
        with_near=t["near65"] > 0,
        near_fit=t["fit_tan"] >= 0.45,
        far_fit=t["fit_tan"] < 0.35,
    )
    return dict(
        all=stats(t),
        cohorts={k: stats(t.filter(v)) for k, v in tests.items()},
        count={k: int(t[k].sum()) for k in ("pooled_paid", "single_paid")},
        paired=paired(t),
        overlap=overlap(t),
    )


def matching(left, right):
    def val(k):
        return left[k].to_numpy()[:, None], right[k].to_numpy()[None, :]

    def gap(k):
        a, b = val(k)
        return np.abs(a - b)

    x, y = val("width")
    w = np.maximum(x, y) <= 3 * np.minimum(x, y)
    nearest = w & (gap("neighbor") <= 0.12) & (gap("atoms") <= 5)
    local = nearest & (gap("fit_tan") <= 0.1)
    family = local & (gap("arom_frac") <= 0.2) & (gap("oxygen") <= 2)
    for k in ("XS", "N"):
        family &= categories(left)[k].to_numpy()[:, None] == categories(right)[k].to_numpy()[None, :]
    common = val("ce40_count")
    fixed = (common[0] > 0) & (common[1] > 0)
    result = {}
    for key, mask in dict(
        width=w,
        pool=nearest,
        fit=local,
        chemistry=family,
        shared=fixed,
        shared_pool=nearest & fixed,
        shared_fit=local & fixed,
        shared_chemistry=family & fixed,
    ).items():
        keep = mask.any(1)
        row = dict(targets=int(keep.sum()), unmatched=int((~keep).sum()), controls=int(mask.any(0).sum()))
        if keep.any():
            pairs = mask[keep]
            weight = (pairs / pairs.sum(1, keepdims=True)).mean(0)
            row["effective_controls"] = float(1.0 / np.dot(weight, weight))
            for col in ("pooled", "ce40") if key.startswith("shared") else ("pooled", "sample_128"):
                x, y = val(col)
                row[col] = [float(x[keep, 0].mean()), float(np.dot(weight, np.nan_to_num(y[0])))]
        result[key] = row
    return result


def run():
    support = json.loads(REFERENCES.read_bytes())
    require(support["issuer"] == data.digest(__file__), "changed chemistry policy")
    result = {}
    for role, names in study.SOURCES.items():
        t = table(role)
        cohorts = {k: strata(t.filter(pl.col(k))) for k in names}
        controls = matching(*(t.filter(pl.col(k)) for k in names[:2]))
        result[role] = dict(cohorts=cohorts, matched=controls)
    return dict(role=result, fit=support["measurement"], assay=ASSAY)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("support", "report"))
    mode = p.parse_args().command
    path = REFERENCES if mode == "support" else study.ROOT / "report.json"
    require(not path.exists() and not path.is_symlink(), "existing audit")
    with usage.Scope() as scope, threadpool_limits(1):
        measurement = support() if mode == "support" else run()
        doc = dict(
            measurement=measurement,
            issuer=data.digest(__file__),
            allow_promotion=False,
            usage=usage.process(),
            scope=scope.report(),
        )
        raw = json.dumps(doc, indent=2, allow_nan=False) + "\n"
        with path.open("x") as f:
            f.write(raw)
        print("Report", data.digest(path))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
