"""Recover the held-fold six-term operator entirely from signed development predictions."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import parse_adduct
from casmi.usage import Scope, process
from scripts.discovery import choice_inputs, choice_observations
from scripts.posterior import prepare
from scripts.v34 import slate_judge_inputs, slate_prior
from scripts.v35 import common_calibration as cal
from scripts.v35.common_calibration import checked, digest, require

RAW = Path("data/tmp/v33_masked_20261211/inputs/test.parquet")
RAW_SHA = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
BASE = Path("data/tmp") / prepare.RUN
FULL = BASE / "part5_v32_zeroshot_dropalt_export/v32_factorised_params_f010.json"
V8 = "1c7360eca1a6c0db0ae500b242fa8564628a556a504a33f6b132afccadbb6ecd"
ARCHIVED = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
ARCHIVE = cal.ROOT / "archive.json"


def retained():
    """Return the six required arrays without reading any Direct decision field."""
    meta = slate_prior.receipt(ARCHIVED)
    require(meta["slots"] == cal.SLOTS and meta["projection"] == cal.PROJECTION, "wrong retained order")
    keys = ["start", "owner", "channel", "generated", "formula_id", "ll_E"]
    path = checked(slate_prior.ROOT / "prior.npz", meta["predictions"])
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in keys}


def acquisitions(ids):
    """Match the signed acquisition axis and convert (de)protonated mz into neutral mass."""
    from casmi.forward.serve_scorer import try_normalize_adduct_alias
    from scripts.v34 import slate_inputs

    scan = pl.read_parquet(checked(RAW, RAW_SHA), columns=["molecule_id", "precursor_mz", "adduct"])
    owners = {choice_inputs.base.opaque(uid): q for q, uid in enumerate(ids)}
    scan_owner = np.array([owners[key] for key in scan["molecule_id"]])
    meta = json.loads(checked(slate_inputs.ROOT / "receipt.json", cal.PROJECTION).read_bytes())
    path = checked(slate_inputs.ROOT / "scan_owner.npy", meta["files"]["scan_owner.npy"])
    require(
        meta["slots"] == cal.SLOTS and np.array_equal(np.load(path, allow_pickle=False), scan_owner),
        "raw acquisitions not aligned",
    )
    adduct = np.array([try_normalize_adduct_alias(a) for a in scan["adduct"]])
    require(all(adduct), "unparsed adduct")
    mass = np.full(len(scan), np.nan)
    for label in ("[M+H]+", "[M-H]-"):
        use = adduct == label
        mass[use] = parse_adduct(label).neutral_mass(scan["precursor_mz"].to_numpy()[use])
    return cal.regimes(scan_owner, mass, len(ids)), np.isfinite(mass)


def historical(rows, known):
    """Match the raw key selected before merging aliases. V8 keeps the first duplicate."""
    cols = ["mol_id", "metric_key"]
    table = pl.read_parquet(
        checked(BASE / f"fwd_v8_3dom_{prepare.TEST}.parquet", V8),
        columns=[*cols, *cal.AGG],
    ).unique(cols, keep="first", maintain_order=True)
    keys = rows.filter(pl.Series(known)).select(
        "metric_key",
        mol_id=pl.col("uid").str.split(":").list.get(1).cast(pl.Int64),
    )
    return (
        keys.join(table, on=cols, how="left", validate="m:1", maintain_order="left")
        .select(cal.AGG)
        .to_numpy()
    )


def recover():
    shipped = cal.all_data(FULL)
    p = retained()
    ids, _, _, rows, _ = choice_inputs.inputs()
    require(choice_observations.slot_hash(rows["uid"], rows["mk"]) == cal.SLOTS, "wrong engine order")
    owner, channel = p["owner"], p["channel"]
    require(rows["uid"].equals(ids.gather(owner)), "wrong engine ownership")
    known = channel != 2
    raw = rows["log_L_E"].to_numpy()
    require(np.array_equal(np.isfinite(raw), known), "wrong observed E coverage")
    fwd = historical(rows, known)
    regime, mh = acquisitions(ids)
    fold = slate_judge_inputs.panel_folds(ids)
    path = f"{prepare.SPLIT}/{prepare.TEST}/panel_meta.json"
    # Only test whether the two measurement field names exist. Decode no
    # other metadata. panel_folds separately projects just uid_to_fold.
    contents = checked(Path("data/tmp") / path, prepare.INPUTS[path]).read_bytes()
    fields = {
        name: bool(re.search(rb'"' + name.encode() + rb'"\s*:', contents))
        for name in ("uid_to_neutral_mass", "uid_to_adduct")
    }
    train = np.zeros(len(ids), bool)
    for f in range(5):
        for j in range(3):
            subset = np.flatnonzero((fold == f) & (regime == j))
            train[subset[::2]] = True
    x = cal.design(raw[known], fwd, regime[owner[known]])
    archived = p["ll_E"][known]
    print("Calibration census", np.bincount(regime), fields, flush=True)
    theta, diagnostic, error, measured = cal.isolate(
        x, archived, owner[known], fold, train, regime, channel[known] == 0
    )
    deployed_diff = abs(x @ shipped - archived)
    return dict(
        schema="casmi.v35.common-calibration.archive.v1",
        allow_promotion=False,
        projection=cal.PROJECTION,
        slots=cal.SLOTS,
        raw=RAW_SHA,
        v8=V8,
        archived=ARCHIVED,
        metadata_fields=fields,
        source={p.name: digest(p) for p in (Path(__file__), Path(cal.__file__))},
        terms=cal.TERMS,
        aggregates=cal.AGG,
        all_data_sha=cal.PRIOR,
        all_data=shipped.tolist(),
        all_data_exposure=[prepare.TEST, prepare.TRAIN],
        oof_exposure="other development folds",
        independent_owners=int((~train).sum()),
        independent_slots=int((~train[owner[known]]).sum()),
        shared=int((channel == 1).sum()),
        folds=diagnostic,
        recovered=theta.tolist(),
        max_abs=error,
        measured=measured,
        all_data_vs_oof_mae=float(deployed_diff.mean()),
        all_data_vs_oof_max=float(deployed_diff.max()),
        regime=regime.tolist(),
        fold=fold.tolist(),
        counts=np.bincount(regime).tolist(),
        mh=mh.tolist(),
    )


def main():
    require(not ARCHIVE.exists(), "already recovered")
    with Scope() as scope:
        payload = recover()
    payload.update(usage=process(), scope=scope.report())
    cal.ROOT.mkdir(exist_ok=True)
    with ARCHIVE.open("x") as stream:
        json.dump(payload, stream, sort_keys=True, allow_nan=False)
    print(digest(ARCHIVE), {k: v for k, v in payload.items() if k not in ("regime", "fold", "mh", "source")})


if __name__ == "__main__":
    main()
