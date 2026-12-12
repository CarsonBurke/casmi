"""Supplementary cells and leave-exposure-family-out refits of the locked arbiter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS, anchors
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as model
from scripts.posterior.domains import _design

PRIMARY = "e5a72e7804ae0afbe6221dd33762247b0ff144c2418a3e1a4736d913616710b2"
MASK = "71240f1b4e7e62aecc2c7c214023fe812f3df2a372347491b5c97f29ae6d9cba"
VIEWS = (
    "all",
    "v13_C1",
    "v13_C2",
    "v13_C1C2",
    "c3",
    "v13_C3",
    "np250",
    "np_lowlit",
    "np_highlit",
    "pub",
    "e180",
    "heavy550_notwin",
)


def family_exclusion(ids, families, mask, expected_order):
    """Translate the signed opaque order once, outside the numeric model."""
    opaque = np.array([model.opaque(u) for u in ids])
    order = np.argsort(opaque)
    digest = hashlib.sha256("\n".join(opaque[order]).encode()).hexdigest()
    require(digest == expected_order and len(np.unique(opaque)) == len(ids), "unbound exposure order")
    require(
        mask.dtype == bool and mask.shape == families.shape == opaque.shape and mask.any(), "invalid mask"
    )
    touched = np.zeros(len(ids), bool)
    touched[order] = mask
    return np.isin(families, families[touched])


def exclusion(ids, families):
    root = model.ROOT / "judge-only"
    m = json.loads(checked(root / "receipt.json", MASK).read_bytes())
    audit = json.loads(checked(model.ROOT / "raw-v5-grade.json", m["grade"]).read_bytes())
    mask = np.load(checked(root / "exposure.npy", m["mask"]["sha256"]), allow_pickle=False)
    require(
        m["version"] == 1
        and m["role"] == "external exclusion only"
        and audit["release"] == model.RELEASE
        and m["evidence"] == audit["exposure"]
        and mask.sum() == m["evidence"]["n_queries"] == 3,
        "wrong external exposure policy",
    )
    return family_exclusion(ids, families, mask, m["ordered_ids"])


def replay(rows, search, writer, families, folds, library, cells, reference):
    keys, d = model.design(rows["uid"], search, writer)
    truth = keys == rows["truth_key"].to_numpy()[d.owner]
    rr, fits = {}, {}
    for name, values in [("v32", d.base), ("writer", d.writer), ("equal", d.equal)]:
        rr[name] = d.judge(truth, values)[0]
    for name, axis in [("global", folds), ("gate", folds), ("library", library)]:
        values, fits[name] = model.crossfit(d, truth, families, axis, gate=name != "global")
        rr[name] = d.judge(truth, values)[0]
    require(np.allclose(rr["v32"], reference["v32"], atol=1e-7, rtol=0), "reference mismatch")
    rr.update({k: v for k, v in reference.items() if k != "v32"})
    result = paired(families, cells, rr, model.CONTRASTS, draws=8192)
    result["fits"] = fits
    return result


def validate(full, primary):
    require(full["fits"] == primary["fits"], "changed training")
    for k, result in primary["scores"].items():
        require(full["scores"][k] == result, f"changed {k} score")
    for name, cells in primary["contrasts"].items():
        for k, contrast in cells.items():
            require(full["contrasts"][name][k] == contrast, f"changed {name} on {k}")


def run():
    data = model.DATA
    primary = json.loads(checked(model.ROOT / "arbiter.json", PRIMARY).read_bytes())
    checked(Path(model.__file__), primary["program"]["sha256"])
    panel, masks = roster(data)
    frame, qids = _design(data, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    ids = rows["uid"]
    refs = {k: v[exact] for k, v in anchors(data, panel).items()}
    families = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    meta_path = data / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(meta_path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][uid] for uid in ids])
    search = (
        pl.scan_parquet(checked(data / "tmp/reach_vs_order_20261211/v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "score")
        .collect()
    )
    writer = model.read_writer(ids)
    cells = {k: masks[k][exact] for k in VIEWS}
    full = replay(rows, search, writer, families, folds, library, cells, refs)
    validate(full, primary)
    # The supplementary exclusion is inaccessible until original fits and
    # scores have been reproduced. No indicator reaches the ranking path.
    drop = exclusion(ids, families)
    keep = ~drop
    clean = rows.filter(pl.Series(keep))
    admitted = pl.col("uid").is_in(clean["uid"].implode())
    reduced = replay(
        clean,
        search.filter(admitted),
        writer.filter(admitted),
        families[keep],
        folds[keep],
        library[keep],
        {k: v[keep] for k, v in cells.items()},
        {k: v[keep] for k, v in refs.items()},
    )
    return dict(
        original=PRIMARY,
        external_mask=MASK,
        program=file_digest(Path(__file__)),
        excluded_owners=int(drop.sum()),
        excluded_families=int(np.unique(families[drop]).size),
        full=full,
        refit=reduced,
        scope="Development sensitivity. Historical upstream fits including v32 may be non-nested.",
        allow_promotion=False,
        usage=process(),
    )


if __name__ == "__main__":
    report = run()
    with (model.ROOT / "arbiter_sensitivity.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["excluded_owners"], report["excluded_families"], report["usage"])
    print({name: row["exact"] for name, row in report["refit"]["contrasts"].items()})
