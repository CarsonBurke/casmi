"""Judge fixed-spelling V5 scores with entirely matched Direct candidate support.

The score comparison precedes any knowledge of true identities or candidate
origin. Only the external diagnostics use the answer, role and provenance.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import choice_model
from scripts.discovery import density_grade as density
from scripts.discovery import system_grade as grade

ROOT = Path("data/tmp/discovery_uniform_20261211")
REFERENCE = "26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c"
JUDGE = "4a2874c244320ae96a990e3c39dab90c97afd75053d7bb2659438c3917bf8b02"
ROUTE = "4e55e4fc8afe87b471bc569355f27599a0687b1908d2bf089e5e51213c75adc8"
SOURCES = ("prior", "free", "native")
METHODS = (*SOURCES, "lift", "joint")
SPELLINGS = ("original", "uniform")
SPLITS = ("libraries", "panel")
PRIMARY = "libraries/uniform/joint - libraries/original/joint"
ORIGINS = ("search_only", "shared", "writer_only")


def validate(reference, old, new, different):
    """Certify support and exact reuses independently against the original score issue."""
    n = len(reference["length"])
    require(different.shape == (n,) and different.dtype == bool, "invalid token-change axis")
    for tape in (old, new):
        length = tape["length"]
        require(
            tape.keys() == {"length", *SOURCES} and length.shape == (n,)
            and length.dtype == np.int64 and ((length == 0) | ((length >= 2) & (length < 162))).all(),
            "invalid length or sequence fields",
        )
        valid = length > 0
        for k in SOURCES:
            v = tape[k]
            require(
                v.shape == (n,) and v.dtype == np.float32 and np.isfinite(v[valid]).all()
                and (v[valid] <= 0).all() and np.isnan(v[~valid]).all(),
                "invalid likelihood or unscored row",
            )
    live = old["length"] > 0
    reuse = live & ~different
    require(
        np.array_equal(live, new["length"] > 0)
        and not (different & ~live).any()
        and np.array_equal(old["length"][live], reference["length"][live])
        and np.array_equal(new["length"][reuse], old["length"][reuse]),
        "inconsistent support or traversal length",
    )
    drift = {}
    for k in SOURCES:
        require(
            np.array_equal(old[k][reuse], reference[k][reuse])
            and np.array_equal(new[k][reuse], reference[k][reuse]),
            "unchanged sequence did not reuse original score",
        )
        delta = old[k][different].astype(float) - reference[k][different]
        drift[k] = dict(
            n_changed=int(np.count_nonzero(delta)),
            signed_min=float(delta.min()) if len(delta) else None,
            signed_max=float(delta.max()) if len(delta) else None,
            absolute_q50_q99=np.quantile(abs(delta), [.50, .99]).tolist() if len(delta) else [],
        )
    return dict(
        slots=n,
        reference_supported=int((reference["length"] > 0).sum()),
        supported=int(live.sum()),
        different=int(different.sum()),
        reused=int(reuse.sum()),
        drift=drift,
    )


def transform(tape, owner, start):
    """Two representations of the same likelihood under a single spelling policy."""
    n = tape["length"]
    live = n > 0
    score = {k: tape[k].astype(float) for k in SOURCES}
    score["lift"] = score["native"] - score["prior"]
    score.update({k + "_token": v / np.maximum(n, 1) for k,v in score.items()})
    x = {}
    for k, v in score.items():
        top = np.maximum.reduceat(np.where(live, v, -np.inf), start)
        column = np.zeros(len(n))
        column[live] = 0.5 * np.arcsinh(v[live] - top[owner[live]])
        x[k] = column
    blocks = {k: np.column_stack((x[k], x[k + "_token"])) for k in METHODS if k != "joint"}
    blocks["joint"] = np.column_stack((blocks["prior"], blocks["lift"]))
    return blocks, score


def build(menu, old, new):
    """Add identically parametrized reader features. No route, target or change mask."""
    base = menu.x["direct"]
    valid = old["length"] > 0
    require(
        base.shape == (len(valid), 16) and np.array_equal(valid, new["length"] > 0),
        "mismatched pricing support",
    )
    single, x = {}, {"direct": base}
    for side, tape in zip(SPELLINGS, (old, new), strict=True):
        evidence, standalone = transform(tape, menu.owner, menu.start)
        for k, block in evidence.items():
            x[f"{side}/{k}"] = np.column_stack((base, 0.5 * ~valid, block))
        single.update({f"spelling/{side}/{k}": v for k, v in standalone.items()})
    require(all(np.isfinite(b).all() for b in x.values()), "nonfinite pricing features")
    return choice_model.Menu(menu.owner, menu.start, x, dict.fromkeys(x, menu.outside["direct"]), menu.fallback), single


@dataclass(frozen=True)
class Routes:
    generated: np.ndarray
    origin: np.ndarray
    search_hit: np.ndarray
    formula: np.ndarray


def routes(ids, keys, menu, truth, target, prior):
    """Use the 36301 catalogue-wins-alias rule, including aliases off the shortlist."""
    from casmi.eval.screen import PINS
    from scripts.discovery import incumbent_native as source

    checked(Path(source.__file__), ROUTE)
    search = (
        pl.scan_parquet(checked(source.ROOT / "v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "is_c3").collect()
    )
    groups = source.provenance(search)
    require(set(groups) == set(ids), "unbound search owner")
    generated = np.array([
        key not in groups[u][0] for u,key in zip(ids.gather(menu.owner), keys, strict=True)
    ])
    hit = search.join(pl.DataFrame({"uid": ids, "mk": target}), on=["uid","mk"], how="semi")
    available = ids.is_in(hit["uid"].implode()).to_numpy()
    origin = prior["channel"]
    kept = np.logical_or.reduceat(truth, menu.start)
    require(
        np.array_equal(kept & available, np.logical_or.reduceat(truth & (origin != 2), menu.start))
        and generated[origin == 2].all() and kept.sum() == 792 and (kept | available).sum() == 816
        and (truth & ~generated).sum() == 569,
        "route or historical answer availability drift",
    )
    return Routes(generated, origin, available, prior["formula_id"])


def availability(menu, truth, tags, reference_live, valid, changed, mask):
    """Explicit denominators for both proposal coverage and spelling changes."""
    rows = mask[menu.owner]
    retained = truth & rows
    eligible = retained & valid
    return dict(
        owners=int(mask.sum()),
        search=int(tags.search_hit[mask].sum()),
        historical_writer=int((retained & (tags.origin != 0)).sum()),
        upstream_union=int((mask & (tags.search_hit | np.logical_or.reduceat(truth, menu.start))).sum()),
        retained=int(retained.sum()),
        originally_supported=int((retained & reference_live).sum()),
        jointly_supported=int(eligible.sum()),
        changed_answers=int((eligible & changed).sum()),
        changed_among_retained=float((eligible & changed).sum()/retained.sum()) if retained.any() else None,
        changed_among_owners=float((eligible & changed).sum()/mask.sum()) if mask.any() else None,
        unchanged_answers=int((eligible & ~changed).sum()),
        slots=int(rows.sum()),
        matched_slots=int((rows & valid).sum()),
        changed_slots=int((rows & changed).sum()),
        owners_any_changed=int(np.logical_or.reduceat(rows & changed, menu.start).sum()),
    )


def opposite(start, selected, generated, scores):
    """Per-owner P(generated > catalogue) on the same set of matched nonanswer pairs."""
    values = np.full(len(start), np.nan)
    for i, (lo, hi) in enumerate(zip(start, np.r_[start[1:],len(scores)], strict=True)):
        sl = slice(lo, hi)
        use = selected[sl]
        g = scores[sl][use & generated[sl]]
        db = scores[sl][use & ~generated[sl]]
        if len(g) and len(db):
            db.sort()
            tol = metric.TIE_RTOL * np.maximum(1., np.abs(g))
            lower = np.searchsorted(db, g - tol, side="left")
            upper = np.searchsorted(db, g + tol, side="right")
            values[i] = (lower + upper).mean() / (2 * len(db))
    return values


def role_summary(menu, truth, tags, reference_live, valid, changed, cells, single):
    """Candidate summaries and owner-balanced comparisons. Do not pool them."""
    slices = {"all": np.ones(len(valid),bool), "catalogue": ~tags.generated,"generated":tags.generated}
    slices.update({name:tags.origin == i for i,name in enumerate(ORIGINS)})
    for route in ("catalogue", "generated"):
        for origin in ORIGINS:
            slices[f"{route}/{origin}"] = slices[route] & slices[origin]
    evidence = {k:v for k,v in single.items() if not k.endswith("_token") or k.endswith("native_token")}
    head = {k:opposite(menu.start,valid & ~truth,tags.generated,v) for k,v in evidence.items()}
    result = {}
    for label in ("v13_C1C2","c3","NP97","masked_e180","writer_only"):
        mask = cells[label]
        owner_mask = mask[menu.owner]
        summary = {}
        for route, included in slices.items():
            for role, slots in (("target",truth), ("decoy", ~truth)):
                subset = owner_mask & included & slots
                if not subset.any():
                    continue
                use = subset & valid
                summary[f"{route}/{role}"] = dict(
                    slots=int(subset.sum()), supported=int(use.sum()), changed=int((use & changed).sum()),
                    mean_scores={k:float(v[use].mean()) for k,v in evidence.items()} if use.any() else {},
                )
        result[label] = dict(
            availability=availability(menu,truth,tags,reference_live,valid,changed,mask),
            generated_beats_catalogue={
                k:dict(owners=int(np.isfinite(x[mask]).sum()), probability=float(np.nanmean(x[mask]))
                       if np.isfinite(x[mask]).any() else None) for k,x in head.items()
            },
            by_source=summary,
        )
    return result
