"""Split a likelihood correction into calibrated source masses and within-source order."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("data/tmp/discovery_v13_source_impact_20261212")
SLOPES = (0.125, 0.25, 0.5)


def rank(source, tie, score):
    """Stable per-channel order and mass of its highest 25 uncollapsed rows."""
    order = np.lexsort((tie, -score, source))
    group = source[order]
    starts = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    size = np.diff(np.r_[starts, len(group)])
    selected = np.arange(len(order)) - np.repeat(starts, size) < 25
    active = order[selected]
    log_mass = np.logaddexp.reduceat(score[active], np.r_[0, np.minimum(size, 25).cumsum()[:-1]])
    return order, log_mass, size


def split(old, native, owner, hyp, tie, slopes):
    if not (
        len(old)
        and old.shape == native.shape == owner.shape == hyp.shape == tie.shape
        and old.ndim == 1
        and hyp.dtype == np.bool_
        and np.isfinite(old).all()
        and np.isfinite(native).all()
    ):
        raise ValueError("unaligned input")
    source = owner.astype(np.int64) * 2 + hyp
    before, mass, size = rank(source, tie, old)
    for slope in slopes:
        raw = old + native * slope
        after, now, _ = rank(source, tie, raw)
        change = np.empty_like(raw)
        change[before] = np.repeat(now - mass, size)
        permutation = np.empty_like(raw)
        permutation[after] = old[before]
        yield (
            slope,
            dict(
                raw=raw,
                within=raw - change,
                source=old + change,
                member=np.where(~hyp, permutation, old),
                hypothesis=np.where(hyp, permutation, old),
                both=permutation,
            ),
        )


def order(owner, tie, scores, symbol, valid):
    """Collapse a metric alias once at its best score before counting positions."""
    sort = np.lexsort((tie, -scores, owner))
    sort = sort[valid[sort]]
    first = np.full(symbol.max() + 1, len(sort), np.int64)
    np.minimum.at(first, symbol[sort], np.arange(len(sort)))
    return sort[first[symbol[sort]] == np.arange(len(sort))]


def run():
    import polars as pl

    from casmi.eval.transfer import checked
    from scripts.discovery import retrieval_v13_grade as base
    from scripts.discovery import system_grade
    from scripts.discovery.refit_model_data import digest, require, sha

    raw = base.price.load(base.PIN).astype(np.float64)
    ids, slots, _, _ = base.price.drawings.axes()
    archive = base.price.drawings.archive
    part = (
        pl.scan_parquet(checked(archive.ROOT / "v13_slates.parquet", archive.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(slots["qid"].unique().implode()))
        .select("qid", "ik14", "mk", "score", "member", "written")
        .collect()
    )
    require(part.select("qid", "ik14").equals(slots.select("qid", "ik14")), "wrong row order")
    member = (part["member"] & ~part["written"]).to_numpy()
    z = part["score"].to_numpy().astype(np.float64)
    owner = slots["owner"].to_numpy()
    mk = part["mk"].fill_null("").to_numpy().astype("S14")
    tie = part["ik14"].to_numpy().astype("S14")
    _, key = np.unique(mk, return_inverse=True)
    _, symbol = np.unique(owner.astype(np.int64) * len(owner) + key, return_inverse=True)
    valid = mk != b""
    ranked = {}
    rows = {}
    codes = {}

    def emit(name, score):
        idx = order(owner, tie, score, symbol, valid)
        start = np.bincount(owner[idx], minlength=len(ids))
        starts = np.cumsum(start) - start
        pos = np.arange(len(idx)) - starts[owner[idx]]
        table = np.full((len(ids), 25), -1, dtype=np.int32)
        mask = pos < 25
        table[owner[idx[mask]], pos[mask]] = idx[mask]
        ranked[name] = table
        rows[name] = len(idx)
        codes[name] = sha(score)

    emit("v13", z)
    for scale, arms in split(z, raw, owner, ~member, tie, SLOPES):
        for name, score in arms.items():
            emit(f"{name}_{scale}", score)
    del arms, score
    panel = base.audit.align(ids)
    truth = panel["truth_key"].to_numpy().astype("S14")
    scores = {}
    differences = {}
    original = ranked["v13"]
    for name, idx in ranked.items():
        hit = (mk[idx] == truth[:, None]) & (idx >= 0)
        scores[name] = np.where(hit.any(1), 1.0 / (hit.argmax(1) + 1), 0.0)
        changed = (member[idx] != member[original]) & (idx >= 0) & (original >= 0)
        differences[name] = dict(
            changed_leaders=int((idx[:, 0] != original[:, 0]).sum()),
            switched_channels=int(changed[:, 0].sum()),
            switched_slots=int(changed.sum()),
            rescued=int(((scores[name] == 1) & (scores["v13"] < 1)).sum()),
            lost=int(((scores[name] < 1) & (scores["v13"] == 1)).sum()),
        )
    require(
        np.allclose(scores["v13"], panel["v13_raw_window"].to_numpy(), rtol=0, atol=1e-8),
        "unreproduced archive",
    )
    cells = {
        k: v
        for k, v in base.audit.cells(panel).items()
        if k in ("all", "v13_C1C2", "c3", "C1", "C2", "C2_np", "C2_e180", "C3_np", "C3_e180")
    }
    pairs = [(k, "v13") for k in scores if k != "v13"] + [(f"within_{s}", f"raw_{s}") for s in SLOPES]
    result = system_grade.intervals(panel["merged_family"].to_numpy(), cells, scores, pairs)
    result.update(
        offer_scores=codes,
        prices=base.PIN,
        library=archive.SLATES,
        distinct=rows,
        changes=differences,
        code=digest(__file__),
    )
    return result


if __name__ == "__main__":
    from casmi import usage
    from scripts.discovery.refit_model_data import digest

    with usage.Scope() as scope:
        report = run()
    report.update(scope=scope.report(), usage=usage.process())
    path = ROOT / "result.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(digest(path), report["scores"]["exact"], report["usage"])
