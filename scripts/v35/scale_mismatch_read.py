"""Bind the signed input and output axes for scale_mismatch. No graph, grade or owner joins."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import random_access, read_ahead, release_random
from casmi.chem import adduct_carrier
from casmi.data.domains import DOMAIN_INDEX
from casmi.spectra import AdductVocab
from casmi.usage import Scope, process
from scripts.v34 import nomination
from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import digest, receipt, require
from scripts.v35 import provenance, slates
from scripts.v35 import scale_mismatch as scale

OUT = Path("data/tmp/v35_scale_mismatch_20261211")
LIB = Path("data/library_open_v2/spectra_store")
RAW = Path("data/tmp/v33_masked_20261211/inputs/test.parquet")
FOLD_A = Path("runs/forward_v10_oof2fold/full/foldA/stage1")
PACK = ("adduct_id", "domain_id", "lib_id", "charge", "carrier_h", "carrier_mass", "precursor_mz", "ce")
ROLES = {"fit": provenance.FIT, "held": provenance.HELD, "panel": slates.PHYSICS}


def array(path):
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    random_access(x)
    return x


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def ragged(root, ids, off_name, second):
    """Compact just the authorized rows in input order."""
    off = array(root / (off_name + ".npy"))
    n = off[ids + 1] - off[ids]
    ix = tape._ions(off, ids, n)
    order = np.sort(ids)
    out = []
    for name in ("mz", second):
        a = array(root / (name + ".npy"))
        read_ahead(a, off[order], off[order + 1])
        out.append(a[ix])
    return np.r_[0, n.cumsum()], *out


def library(role, ids, bound):
    root = provenance.ROOT / role
    meta = receipt(root, ROLES[role])
    require(
        meta["role"] == role
        and meta["parent"] == provenance.HISTORICAL[role]
        and meta["axes"]["scans"] == signature(ids)
        and all(bound["sources"][key] == val for key, val in meta["sources"].items()),
        "changed acquisition axis or scorer",
    )
    data = tape._arrays(root, meta, ("start", "ion_off", "obs", "global"))
    sp = {k: array(nomination.SPECTRA / (k + ".npy"))[ids] for k in PACK}
    off, mz, w = ragged(nomination.SPECTRA, ids, "off", "w")
    order = np.argsort(ids)
    signs = {k: signature(sp[k][order]) for k in PACK}
    n = np.diff(off)[order]
    ix = tape._ions(off, order, n)
    signs.update(counts=signature(n), mz=signature(mz[ix]), intensity=signature(w[ix]))
    require(signs == meta["spectra"], "wrong signed input spectrum")
    raw = ragged(LIB, ids, "peak_off", "intensity")
    source = pl.read_parquet(LIB / "meta.parquet", columns=["precursor_mz", "domain_id", "adduct_id"])
    for key in source.columns:
        require(np.array_equal(source[key].to_numpy()[ids], sp[key]), f"changed library {key}")
    require(np.array_equal(array(LIB / "ce.npy")[ids], sp["ce"], equal_nan=True), "library CE")
    return meta, data, sp, (off, mz, w), raw


def direct(names, bound):
    projection = receipt(grid.ROOT, slates.PROJECTION)
    transfer = receipt(grid.TRANSFER, grid.TRANSFER_SHA)
    require(
        bound["projection"] == slates.PROJECTION
        and projection["transfer"] == grid.TRANSFER_SHA
        and bound["mapper"] == slates.domains.MAPPER
        and not projection["allow_promotion"],
        "wrong panel projection",
    )

    def read(root, files, name):
        path = grid.checked(root / name, files[name])
        return np.load(path, mmap_mode="r", allow_pickle=False)

    ids, off = (read(grid.ROOT, projection["files"], k + ".npy") for k in ("scan_ids", "off"))
    require(ids[0] == 0 and ids[-1] == 2052 and np.isin(np.diff(ids), [0, 1]).all(), "bad panel order")
    data = tape._physics(slates.domains.ROOT, bound)
    data.update(start=np.r_[0, np.bincount(ids).cumsum()], ion_off=off)
    sp = {k: read(grid.TRANSFER, transfer["files"], f"spectra/{k}.npy") for k in (*PACK, "off", "mz", "w")}
    require((sp["domain_id"] == 0).all() and (sp["lib_id"] == 0).all(), "unexpected historical domain")
    sp["domain_id"] = np.array(bound["domain_id"])
    raw = pl.read_parquet(
        grid.checked(RAW, bound["raw"]),
        columns=[
            "instrument_type",
            "adduct",
            "precursor_mz",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    ce = np.full_like(sp["ce"], np.nan)
    for i, levels in enumerate(raw["collision_energy_ev"]):
        if levels is not None:
            ce[i, : len(levels)] = levels.to_numpy()
    require(
        np.array_equal(sp["domain_id"], [DOMAIN_INDEX[x] for x in raw["instrument_type"]])
        and np.array_equal(sp["adduct_id"], [names.index(x) for x in raw["adduct"]])
        and np.array_equal(sp["ce"], ce, equal_nan=True)
        and np.array_equal(sp["precursor_mz"], raw["precursor_mz"].to_numpy()),
        "panel acquisition mismatch",
    )
    peaks = np.r_[0, raw["ms2_mzs"].list.len().to_numpy().astype(np.int64).cumsum()]
    mz, it = (
        raw[k].explode(empty_as_null=False).to_numpy() for k in ("ms2_mzs", "ms2_normalized_intensities")
    )
    return bound, data, sp, (sp["off"], sp["mz"], sp["w"]), (peaks, mz, it.astype(np.float32))


def summarize(d):
    res = {}
    for key, a in d.items():
        if key in {"domain", "charge", "adduct", "n_ce", "width"}:
            x, n = np.unique(a, return_counts=True)
            res[key] = dict(zip(x.tolist(), n.tolist(), strict=True))
        else:
            finite = a[np.isfinite(a)].astype(float)
            res[key] = np.quantile(finite, [0, 0.1, 0.5, 0.9, 1]).tolist() if len(finite) else []
    return res


def examine(inputs, names):
    meta, data, sp, packed, raw = inputs
    require(
        meta["forward"] == tape.FORWARD
        and not meta["allow_promotion"]
        and meta["training"] == tape.TRAINING
        and tuple(meta["obs_channels"]) == tape.OBS
        and tuple(meta["global_channels"]) == tape.GLOBAL,
        "wrong physical channels or checkpoint",
    )
    vocab = AdductVocab(names)
    carrier_h = np.array([(adduct_carrier(name)[1] or {}).get("H", 0) for name in names])
    aid = sp["adduct_id"]
    require(
        (aid >= 0).all()
        and (aid < len(names)).all()
        and np.array_equal(vocab.charge[aid], sp["charge"])
        and np.array_equal(vocab.carrier_mass[aid], sp["carrier_mass"], equal_nan=True)
        and np.array_equal(carrier_h[aid], sp["carrier_h"]),
        "wrong carrier or charge",
    )
    off, mz, w = packed
    start, raw_mz, raw_it = raw
    require(len(start) == len(off) == len(data["start"]) == len(aid) + 1, "scan input order")
    records, weights = [], []
    for i, (pmz, z) in enumerate(zip(sp["precursor_mz"], sp["charge"], strict=True)):
        r = slice(*start[i : i + 2])
        p = slice(*off[i : i + 2])
        stats, chosen = scale.scan(raw_mz[r], raw_it[r], pmz, z, mz[p], w[p])
        records.append(stats)
        weights.append(chosen)
    d = {k: np.array([x[k] for x in records]) for k in records[0]}
    checks = scale.audit(data, d["selected"], np.concatenate(weights))
    ce = np.where(np.isfinite(sp["ce"]) & (sp["ce"] > 0), sp["ce"], 0)
    n = (ce > 0).sum(1)
    d.update(
        domain=sp["domain_id"],
        adduct=aid,
        charge=sp["charge"],
        pmz=sp["precursor_mz"],
        ce=np.divide(ce.sum(1), n, out=np.full(len(n), np.nan), where=n > 0),
        n_ce=n,
        **scale.gaps(data["start"], data["global"][:, 0]),
    )
    checks.update(
        floor_low=int((d["floor"] <= 1e-4).sum()),
        floor_high=int((d["floor"] >= 0.25).sum()),
        changed_serve_count=int(d["serve_changed"].sum()),
        changed_serve_tv_001=int((d["serve_tv"] > 0.001).sum()),
        above_cap=int(d["capped"].sum()),
        empty_fragment=int((d["selected"] == 0).sum()),
        full_48=int((d["selected"] == 48).sum()),
        dropped_ce=int((n > 4).sum()),
        total_weight_error_1e_minus_6=int((d["packed_error"] > 1e-6).sum()),
        all=summarize(d),
    )
    multi = {k: v[d["width"] >= 4] for k, v in d.items()}
    checks["multi"] = summarize(multi)
    for key, mask in (("unrecorded", multi["n_ce"] == 0), ("recorded", multi["n_ce"] > 0)):
        checks[key] = dict(
            n=int(mask.sum()), **summarize({k: multi[k][mask] for k in ("gap", "span", "relative")})
        )
    return checks, multi


def matched(source, target, weights):
    i, j = scale.match(source, target, include_weights=weights)
    out = dict(n=len(i))
    if not len(i):
        return out
    n = np.bincount(i)
    out.update(unique=int((n > 0).sum()), max_reuse=int(n.max()), effective=float(len(i) ** 2 / (n @ n)))
    for name, x, idx in (("reference", source, i), ("target", target, j)):
        out[name] = summarize(
            {k: x[k][idx] for k in ("gap", "span", "relative", "selected_mass", "precursor", "effective")}
        )
    return out


def run():
    bound = receipt(slates.domains.ROOT, slates.PHYSICS)
    cfg = json.loads(grid.checked(FOLD_A / "config.json", bound["config"]).read_bytes())
    expected = dict(
        denoise_mode="ABC",
        grass_tau=0.0005,
        absence_floor_nats=-6,
        absence_weight=0.2,
        library=False,
        n_energies=4,
        items_mode="v10_64",
    )
    names = cfg["adducts"]
    require(
        all(cfg["model"][k] == v for k, v in expected.items())
        and names == (LIB / "adducts.txt").read_text().splitlines()
        and digest(FOLD_A / "ema_best.pt") == bound["forward"],
        "wrong scorer, vocabulary or scales",
    )
    p = pl.read_parquet(
        grid.checked(nomination.PAIR_PATH, nomination.judge.PAIRS), columns=["s", "t", "fold"]
    )
    out = dict(
        receipts=ROLES,
        config=bound["config"],
        checkpoint=bound["forward"],
        scales=expected,
        code={f.name: digest(f) for f in (Path(__file__), Path(scale.__file__))},
        percentiles=[0, 10, 50, 90, 100],
        obs=tape.OBS,
        globals=tape.GLOBAL,
        allow_promotion=False,
    )
    for role in ROLES:
        if role == "panel":
            source = direct(names, bound)
        else:
            ids = p.filter((pl.col("fold") == 0) == (role == "held")).select("s", "t").to_numpy()
            source = library(role, ids.ravel().astype(np.int64), bound)
        release_random()
        results, multi = examine(source, names)
        del source
        if role == "fit":
            reference = multi
        else:
            results["acquisition"] = matched(reference, multi, False)
            results["weights"] = matched(reference, multi, True)
        out[role] = results
        print(
            role,
            results["max_weight_error"],
            results["max_global_error"],
            results["multi"]["gap"],
            results["multi"]["span"],
            results["multi"]["relative"],
            results.get("weights", {}).get("n"),
        )
    return out


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    with Scope() as scope:
        report = run()
    report.update(scope=scope.report(), usage=process())
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    OUT.mkdir()
    (OUT / "report.json").write_text(payload)
    print(report["usage"], report["scope"])
