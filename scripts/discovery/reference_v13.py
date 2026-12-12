"""Measure all same-polarity scans of eligible catalogue keys after a whole-identity copy veto."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import reference_portable_runtime as measured
from scripts.discovery import reference_v13_profile as source
from scripts.discovery.refit_model_data import digest, require, sha

PROFILE = "498a5bc4c151b76c27648b84ff3e056b8fa326b5d33a065836f6d7831a54c5aa"
ROOT = source.ROOT
raw = source.raw
metadata = source.other
roles = source.VIEWS
MODES = ("window", "broad")
POWER = {"uniform": 0.0, "root": 0.5, "product": 1.0}
ARMS = ("base",) + tuple(m + "_" + k for m in MODES for k in POWER)
PAIRS = tuple((k, "base") for k in ARMS[1:]) + tuple(("broad_" + k, "window_" + k) for k in POWER)


def load():
    path = ROOT / "profile.json"
    require(digest(path) == PROFILE, "wrong profile")
    doc = json.loads(path.read_bytes())
    require(
        digest(source.__file__) == doc["issuer"] and digest(ROOT / "lookup.npz") == doc["lookup"],
        "wrong inputs",
    )
    bands = {}
    for role in roles:
        path = ROOT / (role + ".npz")
        require(digest(path) == doc["reports"][role]["sha"], "changed metadata")
        with np.load(path, allow_pickle=False) as f:
            bands[role] = SimpleNamespace(**dict(f))
    return bands, doc["reports"]


def identities(bands):
    cat = raw.catalogue
    with np.load(ROOT / "lookup.npz", allow_pickle=False) as f:
        rows = f["rows"]
        known = f["known"]
    for name, pin in raw.rank.KEY_TABLES.items():
        raw.source._bound(cat.ISO / (name + ".npy"), pin)
    catalogue = cat._read("skel")[rows]
    literal = np.load(
        raw.source._bound(cat.ISO / "ik14.npy", raw.RAW_KEYS), mmap_mode="r", allow_pickle=False
    )[rows]
    panel = metadata.panel_spectra
    inventory = np.unique(np.concatenate([x.row for x in bands.values()]))
    all_keys = np.unique(np.concatenate([x.key for x in bands.values()]))
    path = raw.source._bound(panel.LIBRARY / "meta.parquet", panel.LIBRARY_META)
    owners = np.unique(pl.read_parquet(path, columns=["mol_id"])["mol_id"].to_numpy()[inventory])
    source_file = raw.source._bound(panel.STRUCTURES, metadata.panel_allowlist.STRUCTURES_SHA)
    names = (
        pl.scan_parquet(source_file)
        .filter(pl.col("mol_id").is_in(pl.Series(owners).implode()))
        .select("mol_id", "smiles")
        .sort("mol_id")
        .collect()
    )
    require(np.array_equal(names["mol_id"].to_numpy(), owners), "changed approved owners")
    skeletons = np.unique(chem.skeletons(names["smiles"].to_list(), workers=grant()))
    require((skeletons != 0).all(), "missing skeleton")
    hit = np.isin(catalogue, skeletons) | np.isin(literal, all_keys)
    require(not np.isin(known[~hit], all_keys).any(), "alias screen misses warm drawing")
    missing = hit & (known == b"")
    if missing.any():
        known[missing] = raw.rank.witnesses(rows[missing])
    print("alias", len(rows), len(all_keys), hit.sum(), missing.sum(), usage.process(), flush=True)
    return rows, known, int(missing.sum())


def join(keys, index, q):
    order = np.argsort(index.key, kind="stable")
    sorted_keys = index.key[order]
    start = np.searchsorted(sorted_keys, keys)
    width = np.searchsorted(sorted_keys, keys, side="right") - start
    owner, col = np.nonzero(width)
    r = width[owner, col]
    link = np.repeat(np.arange(len(r)), r)
    local = np.repeat(start[owner, col] - r.cumsum() + r, r) + np.arange(len(link))
    records = order[local]
    count = np.diff(q.starts)[owner[link]]
    comparisons = np.repeat(np.arange(len(link)), count)
    qi = np.repeat(q.starts[owner[link]] - count.cumsum() + count, count) + np.arange(len(comparisons))
    ok = (q.mode[qi] < 0) == index.negative[records[comparisons]]
    matched = comparisons[ok]
    keep = qi[ok]
    return SimpleNamespace(
        owner=owner,
        key=col,
        all_rows=records,
        full_link=link,
        qi=keep,
        ri=records[matched],
        link=link[matched],
    )


def update(base, owner, col, evidence, exponent):
    out = base.copy()
    partition = np.logaddexp.reduce(base, axis=1)
    old = out[owner, col]
    mass = partition[owner] + measured.model.logit(0.04) + evidence + exponent * (old - partition[owner])
    out[owner, col] = np.logaddexp(old, mass)
    return out


def score(q, index, n, good, alignment, base, weight):
    active, link = np.unique(n.link[good], return_inverse=True)
    owner, key = n.owner[active], n.key[active]
    r, s = n.ri[good], n.qi[good]
    values = np.empty((len(r), 6), np.float32)
    values[:, :4] = alignment[good]
    values[:, 4] = (index.pmz[r] / q.pmz[s] - 1.0) * 1.0e6
    values[:, 5] = index.adduct[r] == q.adduct[s]
    features = measured.model.encode(link, s, r, values, np.diff(q.native[0])[s], np.diff(index.off)[r])
    strength = features[:, 33]
    evidence, _ = measured.model.access(owner, features @ weight, len(base))
    support = np.full(base.shape, -1.0)
    support[owner, key] = strength
    orders = {name: update(base, owner, key, evidence, power) for name, power in POWER.items()}
    return support, orders


def issue(role, x, report, rows, known, peaks, weight):
    sid, search = source.menu(role)
    require(sha(sid) == report["sid"] and sha(search.ids) == report["owners"], "changed scalar order")
    path = source.control.issue.ROOT / (role + "_" + roles[role] + ".npz")
    with np.load(path, allow_pickle=False) as f:
        base = f["energy"][:, :128].astype(np.float64)
        require(
            np.array_equal(f["sid"][:, :128], sid) and np.array_equal(np.isfinite(base), sid >= 0),
            "invalid control",
        )
    q = raw.match.acquisitions(role, search)
    keys = np.zeros_like(sid, dtype="S14")
    s = np.searchsorted(rows, sid[sid >= 0])
    require(np.array_equal(rows[s], sid[sid >= 0]), "missing offers")
    keys[sid >= 0] = known[s]
    n = join(keys, x, q)
    chosen = np.unique(n.all_rows)
    old = SimpleNamespace(off=peaks.peak_off, mz=peaks.mz, power=peaks.intensity)
    off, x.mz, x.power = measured.packed(old, x.row[chosen])
    length = np.zeros(len(x.row), np.int64)
    length[chosen] = np.diff(off)
    x.off = np.r_[np.int64(0), length.cumsum()]
    denied, alignment = measured.evaluate(x, q, n)
    valid = denied[n.link] == 0
    near = np.abs(x.pmz[n.ri] - q.pmz[n.qi]) <= 1.0e-5 * q.pmz[n.qi]
    require(np.isfinite(alignment[valid]).all() and (alignment[valid, :2] < 0.950001).all(), "copy survived")
    output = dict(
        base=base,
        mode=np.column_stack([np.bincount(q.owner[q.mode == v], minlength=len(sid)) > 0 for v in (-1, 1)]),
    )
    for mode, keep in zip(MODES, (valid & near, valid), strict=True):
        support, scores = score(q, x, n, keep, alignment, base, weight)
        output[mode] = support
        output.update({mode + "_" + k: z for k, z in scores.items()})
    require(((output["window"] < 0) | (output["window"] <= output["broad"])).all(), "lost matched pair")
    path = ROOT / (role + "_orders.npz")
    with path.open("xb") as f:
        np.savez(f, **output)
    return dict(
        sha=digest(path),
        owners=report["owners"],
        sid=report["sid"],
        cells=len(n.owner),
        pairs=len(n.qi),
        denied=int(np.count_nonzero(denied)),
        usable=int(valid.sum()),
        narrow=int((valid & near).sum()),
    )


def run():
    bands, inputs = load()
    rows, known, cold = identities(bands)
    model = source.control.issue.old
    weight = model.fit.load(model.FIT)["all_sources"]
    spectra = raw.source._arrays(metadata.panel_spectra.LIBRARY, raw.source.PHYSICAL)
    result = {}
    for role in roles:
        result[role] = issue(role, bands[role], inputs[role], rows, known, spectra, weight)
        print(role, result[role], usage.process(), flush=True)
    return dict(
        profile=PROFILE,
        issuer=digest(__file__),
        law=model.FIT,
        commission=digest(measured.__file__),
        anchor=source.control.PIN,
        reports=result,
        contrasts=PAIRS,
        cold=cold,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), process=usage.process())
    path = ROOT / "orders.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2)
    print(digest(path), doc["scope"], doc["process"])
