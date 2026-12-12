"""Independent readback of the predeclared Direct score sources. No outcomes, labels or tuning."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.v34 import receipt
from scripts.v34 import slate_contract as checks
from scripts.v34.slate_contract import require

BASE = Path("data/tmp")
SLATE = BASE / "v34_slate_20261211"
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
PHYSICS = "075fa0502e8a64a499602301036db073e3c2f71b09fa47f66bfd8be1ee54a1d6"
MODEL = "0f796d600748992ae7da0bcb582f2b93f623cb30d84fa8c6cc9745b9890a1dbc"
COMBINED = "597861abe5223f58967f58d470d3f3fafd8820d93ea56a26a74a44c1f70325ec"
EDGE_REPORT = "9aa6594874739cbdbe1690c32c991392ebb32dc963f602706997603b6e0b73e5"
OUTPUT = BASE / "v34_slate_contract_20261211"


@dataclass(frozen=True)
class Release:
    suffix: str
    physics: str
    model: str
    combined: str


ORIGINAL = Release("", PHYSICS, MODEL, COMBINED)
CORRECTED = Release(
    "_domains",
    "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f",
    "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35",
    "9234b78e1d42e4797651f7579633342967b5d93439095293229d878d18696f44",
)


def _manifest(folder, pin):
    return json.loads(receipt.authenticated(folder / "receipt.json", pin))


def _npy(folder, meta, name):
    path = folder / (name + ".npy")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == meta["files"][path.name], f"changed {name}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _bundle(path, pin):
    with np.load(io.BytesIO(receipt.authenticated(path, pin)), allow_pickle=False) as arrays:
        require(len(set(arrays.files)) == len(arrays.files), "duplicate arrays")
        return dict(arrays)


def _score_source(folder, pin, names, bindings):
    meta = _manifest(folder, pin)
    require(
        meta["schema"] == "casmi.v34.slate-scores.v1"
        and meta["direction"] == "higher"
        and meta["projection"] == PROJECTION
        and meta["slots"] == SLOTS
        and meta["allow_promotion"] is False
        and all(meta[k] == v for k, v in bindings.items()),
        "unregistered producer or geometry",
    )
    data = _bundle(folder / "scores.npz", meta["predictions"])
    require(
        list(data) == meta["arms"]
        and set(data) == set(names)
        and all(
            x.dtype == np.float64 and x.shape == (34615,) and np.isfinite(x).all() for x in data.values()
        ),
        "incomplete score support",
    )
    return data, meta


def _inputs():
    meta = _manifest(SLATE, PROJECTION)
    require(
        meta["schema"] == "casmi.v34.slate-inputs.v1"
        and meta["transfer"] == receipt.TRANSFER
        and meta["slots"] == SLOTS
        and meta["allow_promotion"] is False,
        "wrong projection",
    )
    axes = (
        "start",
        "owner",
        "formula_id",
        "generated",
        "mol_rows",
        "scan_owner",
        "scan_ids",
        "rows",
        "reuse",
        "off",
        "slot_off",
        "slot_instance",
    )
    data = {name: _npy(SLATE, meta, name) for name in axes}
    require(
        len(data["start"]) == 845
        and len(data["owner"]) == 34615
        and len(data["scan_owner"]) == 2053
        and len(data["scan_ids"]) == 84107
        and data["off"][-1] == 3245385
        and (np.diff(data["slot_off"]) > 0).all(),
        "missing registered draws",
    )
    checks.check_geometry(data)
    path = BASE / "v34_slate_prior_20261211"
    m = _manifest(path, PRIOR)
    require(
        m["schema"] == "casmi.v34.slate-prior.v1"
        and m["projection"] == PROJECTION
        and m["slots"] == SLOTS
        and m["direction"] == "higher"
        and m["allow_promotion"] is False,
        "wrong prior",
    )
    prior = _bundle(path / "prior.npz", m["predictions"])
    for k in ("owner", "start", "generated", "formula_id"):
        require(np.array_equal(data[k], prior[k]), f"prior {k} changed")
    for suffix in ("", "_library"):
        x = prior["terms" + suffix]
        checks.check_close(prior["direct" + suffix], x.sum(axis=1) + prior["fallback"], "prior decomposition")
    return data, {k: prior[k] for k in ("direct", *checks.DIRECT)}


def _archive_parity():
    """Bind the already independently measured complete transfer instead of rejoining the same pairs."""
    path = BASE / "v34_calibration_geometry_20261211/edges.json"
    meta = json.loads(receipt.authenticated(path, EDGE_REPORT))
    votes = meta["prior_votes"]
    require(
        meta["projection"] == PROJECTION
        and meta["model"] == MODEL
        and meta["physics"] == PHYSICS
        and meta["slots"] == 34615
        and meta["slot_error"] <= checks.TOL
        and votes["n"] == receipt.SCANS
        and votes["changed"] == 0
        and votes["max_abs"] <= checks.TOL,
        "wrong archived evidence",
    )
    return dict(report=EDGE_REPORT, **votes)


def _same_except(old, current, changed, label):
    """Bitwise comparison in contiguous runs avoids a second copy of the spectral grid."""
    require(
        old.shape == current.shape
        and old.dtype == current.dtype
        and changed.shape == (len(old),)
        and changed.dtype == np.bool_,
        "wrong repair axis",
    )
    starts = np.flatnonzero(np.diff(np.r_[False, ~changed, False]))
    for a, b in starts.reshape(-1, 2):
        require(
            np.array_equal(old[a:b].view(np.uint8), current[a:b].view(np.uint8)), f"changed clean {label}"
        )


def _check_domain_scope(data, arrays, model, combined):
    original = _manifest(SLATE / "physics", PHYSICS)
    revised = _manifest(SLATE / "physics_domains", CORRECTED.physics)
    domain = np.asarray(revised["domain_id"])
    require(domain.shape == data["scan_owner"].shape and np.isin(domain, [0, 1, 2]).all(), "bad domain map")
    affected = domain != 0
    instances = affected[data["scan_ids"]]
    peaks = np.repeat(instances, np.diff(data["off"]))
    widths = np.bincount(data["scan_ids"], minlength=len(domain))
    edges = np.repeat(affected, widths * (widths - 1) // 2)
    slots = np.logical_or.reduceat(instances[data["slot_instance"]], data["slot_off"][:-1])
    old_meta = _manifest(SLATE / "model", MODEL)
    coverage = {
        k: int(v.sum())
        for k, v in (("scans", affected), ("instances", instances), ("edges", edges), ("slots", slots))
    }
    require(
        coverage == dict(scans=738, instances=30192, edges=602901, slots=14279)
        and int(peaks.sum()) == revised["changed_ions"] == 881530
        and ((data["reuse"] >= 0) & instances).sum() == revised["changed_archive_keys"] == 2264,
        "wrong domain repair coverage",
    )
    for key, mask in (("global", instances), ("obs", peaks)):
        old = _npy(SLATE / "physics", original, key)
        new = _npy(SLATE / "physics_domains", revised, key)
        _same_except(old, new, mask, key)
    for key, values in arrays.items():
        old = _npy(SLATE / "model", old_meta, key)
        _same_except(old, values, edges if key == "edges" else instances, key)
    for name, pin, current in (("model", MODEL, model), ("combined", COMBINED, combined)):
        root = SLATE / name
        original = _bundle(root / "scores.npz", _manifest(root, pin)["predictions"])
        for key, values in current.items():
            _same_except(original[key], values, slots, key)
    return dict(
        coverage, peaks=int(peaks.sum()), parent_physics=PHYSICS, parent_model=MODEL, parent_combined=COMBINED
    )


def physical(release):
    data, prior = _inputs()
    path = SLATE / ("physics" + release.suffix)
    physics = _manifest(path, release.physics)
    require(
        physics["schema"]
        == ("casmi.v34.slate-physics-domains.v1" if release == CORRECTED else "casmi.v34.slate-physics.v1")
        and physics["projection"] == PROJECTION
        and physics["training"] == receipt.FIT_PHYSICS
        and physics["forward"] == receipt.FORWARD
        and physics["archive"] == receipt.PHYSICS
        and physics["global_channels"][0] == "ll_fwd"
        and physics["allow_promotion"] is False,
        "unexpected physical ancestry",
    )
    g = _npy(path, physics, "global")[:, 0]
    path = SLATE / ("model" + release.suffix)
    model, meta = _score_source(
        path,
        release.model,
        checks.MODEL,
        dict(
            physics=release.physics,
            scored=34615,
            scans=2053,
            instances=84107,
            edges=1681201,
            peaks=3245385,
            empty=0,
            calibration=receipt.PACKAGE,
            forward=receipt.FORWARD,
            edge_order="conditional left minus right, ascending (scan, left row, right row) with left < right",
        ),
    )
    arrays = {k: _npy(path, meta, k) for k in ("forward", "basis", "edges")}
    package = json.loads(
        receipt.authenticated(BASE / "v34_issue_physical_20261211/conditional.json", receipt.PACKAGE)
    )
    result = checks.check_physical(data, arrays, model, g, package)
    if release == ORIGINAL:
        result["archived"] = _archive_parity()
    else:
        require(physics["parent"] == PHYSICS and meta["parent"] == MODEL, "wrong domain parents")
    return data, prior, model, arrays, result


def audit(release=ORIGINAL):
    require(release in (ORIGINAL, CORRECTED), "unregistered release")
    data, prior, model, arrays, physical_report = physical(release)
    combined, _ = _score_source(
        SLATE / ("combined" + release.suffix),
        release.combined,
        (*checks.MIXES, *checks.DIRECT),
        dict(
            prior=PRIOR,
            model=release.model,
            supported=34615,
        ),
    )
    result = dict(
        projection=PROJECTION,
        prior=PRIOR,
        physics=release.physics,
        model=release.model,
        combined=release.combined,
        physical=physical_report,
        scores=checks.check_combined(data, prior, model, combined),
        allow_promotion=False,
    )
    if release == CORRECTED:
        result["domain_repair"] = _check_domain_scope(data, arrays, model, combined)
    return data, prior, model, arrays, combined, result
