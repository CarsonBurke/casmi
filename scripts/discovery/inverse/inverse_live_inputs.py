"""Public development inputs for scoring the retained Direct union without any truth fields."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import arbitrate as base
from scripts.discovery import choice_inputs, choice_observations, common_e
from scripts.discovery.prepare_blind import RAW, RAW_SHA

ROOT = Path("data/tmp/discovery_inverse_live_20261211")


def offers(*, include_short=False):
    ids, d, keys, tab, writer = choice_inputs.inputs()
    source = json.loads(checked(base.WRITER / "receipt.json", base.RELEASE).read_bytes())
    path = checked(base.WRITER / "offers.parquet", source["outputs"]["offers.parquet"]["sha256"])
    written = (
        pl.read_parquet(path, columns=["smiles", "metric_key"])
        .rename({"smiles": "draw", "metric_key": "draw_key"})
        .with_row_index("wrow")
    )
    rows = tab.join(written, on="wrow", how="left", maintain_order="left", validate="m:1")
    require(
        (rows["draw_key"].is_null() | (rows["draw_key"] == rows["mk"])).all()
        and rows["score"].is_null().equals(rows["smiles"].is_null())
        and np.array_equal(keys[d.retain], rows["mk"].to_numpy())
        and choice_observations.slot_hash(rows["uid"], keys[d.retain]) == common_e.SLOTS,
        "changed Direct offers",
    )
    out = rows.select(
        "uid",
        "mk",
        pl.coalesce("smiles", "draw").alias("smiles"),
        pl.coalesce("formula", "writer_formula").alias("formula"),
    )
    require(out.height == common_e.N and not out["smiles"].null_count(), "missing drawing")
    result = (ids, d.owner[d.retain], out)
    return (*result, radius_two(tab, writer)) if include_short else result


def raw_inputs():
    from casmi.v33.live_writer import _OPTIONAL, _RAW

    raw = pl.read_parquet(checked(RAW / "test.parquet", RAW_SHA), columns=sorted(_OPTIONAL | _RAW))
    require(raw.height == 2053 and raw["molecule_id"].n_unique() == 845, "unexpected query roster")
    return raw


def radius_two(tab, writer):
    """Read the same literal R2 bytes as Spec2FP. No shared append operations."""
    from casmi.chem import morgan_cache
    from scripts.discovery.refit_structure_build import _packed

    search = tab.filter(pl.col("score").is_not_null())
    fp = np.zeros((len(tab), 256), np.uint8)
    path = checked(
        base.DATA / "tmp/v32_full_run_20261211/fp_cache_eval_1012_v13cond.npz", choice_observations.FP
    )
    # The verified producer exported variable length text with an object dtype.
    with np.load(path, allow_pickle=True) as z:
        wanted = set(search["smiles"])
        known = {s: i for i, s in enumerate(z["smiles"]) if s in wanted}
        take = np.array([known.get(s, -1) for s in search["smiles"]])
        ok = take >= 0
        fp[search["slot"].to_numpy()[ok]] = z["fp_u8"][take[ok]]
    missing = search.filter(pl.Series(~ok))
    if len(missing):
        literals, order = np.unique(missing["smiles"].to_numpy(), return_inverse=True)
        found = np.empty((len(literals), 256), np.uint8)
        _packed(pl.Series("smiles", literals, dtype=pl.String), morgan_cache(), found, False)
        fp[missing["slot"].to_numpy()] = found[order.ravel()]
    exclusive = tab.filter(pl.col("score").is_null())
    fp[exclusive["slot"].to_numpy()] = writer["fp"][exclusive["wrow"].to_numpy()]
    require(fp.any(1).all(), "missing short features")
    return fp


def project():
    from casmi.inverse import fingerprint
    from scripts.discovery import inverse_live as live

    ids, owner, tab, short = offers(include_short=True)
    raw = raw_inputs()
    by_id = {k[0]: v.to_dicts() for k, v in raw.partition_by("molecule_id", as_dict=True).items()}
    groups = [by_id[base.opaque(q)] for q in ids]
    physical = live.acquisitions(groups, live.adducts())
    require(len(physical) == 2053, "missing acquisitions")
    orig = live.observations(physical)
    smooth = live.observations(physical, smooth=True, original=orig)
    print("tokens", len(orig[1]), len(smooth[1]), flush=True)
    wide = fingerprint.fp_cache()
    overlay = fingerprint.FpCache(ROOT / "overlay" / wide.root.name)
    bits, drawing = live.structures(tab["smiles"].to_list(), short, base=wide, overlay=overlay)
    require(len(bits) == 34387, "unexpected drawing population")
    arrays = dict(bits=bits, drawing=drawing, owner=owner.astype(np.int64))
    for mode, rows in (("pooled", orig), ("smooth", smooth)):
        live.Projection(*rows, bits, drawing, owner.astype(np.int64)).validate()
        for key, value in zip(("indptr", "indices", "values"), rows, strict=True):
            arrays[f"{mode}_{key}"] = value
    return arrays


def emit():
    from casmi import usage
    from scripts.discovery import continuous_spectra_issue, inverse_live, refit_spectra_features

    dst = ROOT / "features.npz"
    require(not dst.exists(), "already issued")
    with usage.Scope() as scope:
        arrays = project()
        with dst.open("xb") as f:
            np.savez(f, **arrays)
    doc = dict(
        slots=common_e.SLOTS,
        raw=RAW_SHA,
        writer=base.RELEASE,
        issuer=common_e.sha(__file__),
        code={
            m.__name__: common_e.sha(m.__file__)
            for m in (inverse_live, refit_spectra_features, continuous_spectra_issue)
        },
        sha256=common_e.sha(dst),
        allow_promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    with (ROOT / "features.json").open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print("published", common_e.sha(ROOT / "features.json"), doc)


if __name__ == "__main__":
    emit()
