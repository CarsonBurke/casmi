"""Private preallocation check over every allowed transport unit, including its potential donors.

All same-identity records enter the audit, including low-resolution or
unregistered carriers. Cross-unit mirror components are never donors.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.data.mirrors import PREC
from casmi.isoformer.library_copy import _root
from scripts.discovery import prospective_audit as audit
from scripts.discovery import prospective_c1_cover as cover
from scripts.discovery import prospective_contacts as contacts
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_families as family
from scripts.discovery import prospective_variant as variant
from scripts.discovery import raw_references_library as physical
from scripts.discovery.prospective_frame import require, sha

SOURCE = "5020236c0eec5cd4fa0aa4679894f3c2122d0b1263faf40c08564de59c3f5497"
ROOT = variant.OUT.parent.with_name("discovery_prospective_transport_20261212")
OUT = ROOT / "preflight"


def candidates():
    doc = json.loads(custody.bound(variant.OUT, SOURCE))
    require(
        doc["producer"] == sha(variant.__file__) and doc["schema"] == "casmi.raw.controls.v1",
        "changed population",
    )
    with np.load(BytesIO(custody.bound(variant.AXIS, doc["axis"])), allow_pickle=False) as bundle:
        x = dict(bundle)
    n = len(x["parent"])
    require(
        all(len(v) == n for v in x.values())
        and n == 980
        and len(np.unique(x["unit"])) == 751
        and np.array_equal(variant.components(x), x["unit"])
        and np.isin(x["source"], [2, 3]).all()
        and np.isin(x["stratum"], [0, 1, 2, 3]).all()
        and x["novel_exposed"].all()
        and not (x["previous"] | x["historical"] | x["training_exclusion"]).any(),
        "bad population",
    )
    return x


def check_identity(units, roots, forbidden):
    order = np.argsort(roots)
    equal = np.diff(roots[order]) == 0
    require(
        not (equal & (np.diff(units[order]) != 0)).any() and not np.isin(roots, forbidden).any(),
        "identity crosses units or protected roles",
    )


def identities(data):
    table, keys = cover.identities()
    aliases = cover.aliases(table, keys)
    owner = data["parent"]
    status = issuer.roles()
    require(
        status["eligible"][owner].all()
        and np.array_equal(status["family"][owner], data["family"])
        and not status["historical_family"][owner].any(),
        "changed chemistry certification",
    )
    for path in (custody.H2, custody.PRETRAIN, custody.cohort.ROLES):
        require(sha(path) == custody.PINS[path], "wrong protected veto")
    ban = np.load(custody.H2, allow_pickle=False)
    with np.load(custody.cohort.ROLES, allow_pickle=False) as roles:
        ban[roles["mol_id"]] = True
    ban[pl.read_parquet(custody.PRETRAIN, columns=["mol_id"])["mol_id"].to_numpy()] = True
    ban[: custody.N] |= ~status["eligible"] | status["historical"]
    ban |= cover.capacity.history(table)
    label = aliases[owner]
    check_identity(data["unit"], label, aliases[ban])
    require(np.array_equal(aliases[owner], owner), "unresolved dual owner")
    lookup = np.full(len(table), -1, np.int32)
    lookup[label] = data["unit"]
    return lookup[aliases]


def physical_ids(data, status, raw, origin):
    k = len(custody.NAMES)
    slot = status["acquisition_index"]
    tagged = status["owner"].astype(np.int64) * k + origin[slot]
    wanted = data["parent"].astype(np.int64) * k + data["source"]
    require((np.diff(wanted) > 0).all(), "repeated source identity")
    group = np.minimum(wanted.searchsorted(tagged), len(wanted) - 1)
    keep = np.flatnonzero(wanted[group] == tagged)
    ix = keep[np.argsort(group[keep], kind="stable")]
    ids = raw[slot[ix]]
    assigned = group[ix]
    require(
        np.array_equal(assigned, np.repeat(np.arange(len(wanted)), data["n_scans"]))
        and len(ids) == len(np.unique(ids)),
        "raw projection lost or repeated scans",
    )
    return ids, assigned


def incoming(data):
    ids, group = physical_ids(data, issuer.roles(), *custody.frame())
    raw = pl.from_arrow(issuer.acquire(ids))
    meta = audit.metadata(
        pl.DataFrame({"row": ids, "group": group}), pl.DataFrame({"mol_id": data["parent"]})
    )
    q = audit.query_peaks(meta, raw)
    observed = contacts.describe(raw, q, len(data["parent"]))
    require(all(np.array_equal(observed[k], data[k]) for k in observed), "changed physical observations")
    tims = raw["instrument_type"].eq("timsTOF").fill_null(False).to_numpy()
    return (
        ids,
        group,
        q,
        dict(
            tims=np.bincount(group[tims], minlength=len(data["parent"])),
            unstored=np.bincount(group[meta["scan"].is_null().to_numpy()], minlength=len(data["parent"])),
        ),
    )


def donor_scans(lookup):
    require(sha(cover.META) == cover.panel_spectra.LIBRARY_META, "wrong spectrum store")
    meta = (
        pl.scan_parquet(cover.META)
        .with_row_index("scan")
        .filter(pl.col("mol_id").is_in(pl.Series(np.flatnonzero(lookup >= 0)).implode()))
        .select(
            "scan",
            "mol_id",
            "precursor_mz",
            "high_res",
            "adduct_id",
            "lib",
            mode=pl.col("mode").replace_strict({"positive": 1, "negative": -1}, default=0).cast(pl.Int8),
        )
        .collect()
    )
    ref = physical._arrays(cover.panel_spectra.LIBRARY, physical.PHYSICAL)
    scans = meta["scan"].to_numpy()
    a = ref.peak_off[scans]
    lengths = ref.peak_off[scans + 1] - a
    off = np.r_[0, lengths.cumsum(dtype=np.int64)]
    keep = audit._indices(a, lengths)
    units = lookup[meta["mol_id"].to_numpy()]
    pmz = meta["precursor_mz"].to_numpy().astype(np.float64)
    require((units >= 0).all() and np.isfinite(pmz).all() and (pmz > 0).all(), "invalid donor metadata")
    return meta, audit.Peaks(units, pmz, meta["mode"].to_numpy(), off, ref.mz[keep], ref.intensity[keep])


@njit(cache=True)
def components(order, pmz, mode, off, mz, it):
    roots = np.arange(len(order), dtype=np.int64)
    tested = 0
    for i, r in enumerate(order):
        for j in range(i - 1, -1, -1):
            s = order[j]
            delta = pmz[r] - pmz[s]
            if delta > PREC:
                break
            p, q = _root(roots, r), _root(roots, s)
            if p == q or mode[r] * mode[s] < 0:
                continue
            a, b = off[r], off[r + 1]
            c, d = off[s], off[s + 1]
            tested += 1
            if contacts.linked(delta, mode[r] * mode[s], mz[a:b], it[a:b], mz[c:d], it[c:d]):
                roots[max(p, q)] = min(p, q)
    for i in range(len(roots)):
        roots[i] = _root(roots, i)
    return roots, tested


def quarantine(units, roots, n):
    """Veto every donor touching another unit and check query graph independence separately."""
    check_identity(units[:n], roots[:n], np.empty(0, np.int64))
    crossed = units != units[roots]
    deny = family.touches(roots, crossed)
    check_identity(units[~deny], roots[~deny], np.empty(0, np.int64))
    return deny[n:]


def graph(data, q, ref):
    nq = len(q.pmz)
    pmz = np.r_[q.pmz, ref.pmz]
    mode = np.r_[q.mode, ref.mode]
    off = np.r_[q.off[:-1], q.off[-1] + ref.off]
    unit = np.r_[data["unit"][q.group], ref.group]
    roots, tested = components(
        np.argsort(pmz), pmz, mode, off, np.r_[q.mz, ref.mz], np.r_[q.intensity, ref.intensity]
    )
    veto = quarantine(unit, roots, nq)
    return roots, tested, veto


def proof():
    return dict(
        source=SOURCE,
        roles=issuer.ROLES,
        frame=custody.FRAME_SHA,
        meta=cover.panel_spectra.LIBRARY_META,
        physical=physical.PHYSICAL,
        producer=sha(__file__),
        code={
            m.__name__: sha(m.__file__)
            for m in (variant, audit, cover, contacts, custody, issuer, family, physical)
        },
    )


def run(scope):
    require(not OUT.exists(), "control projection already prepared")
    before = proof()
    data = candidates()
    lookup = identities(data)
    ids, group, q, observations = incoming(data)
    meta, ref = donor_scans(lookup)
    print("Incidence", len(ids), len(meta), usage.process(), flush=True)
    roots, tested, veto = graph(data, q, ref)
    stats = dict(
        scans=len(ids),
        units=len(np.unique(data["unit"])),
        n_tims=int(observations["tims"].sum()),
        unstored=int(observations["unstored"].sum()),
        donor_scans=len(meta),
        carrier_supported=int((meta["high_res"].fill_null(False) & meta["adduct_id"].ge(0)).sum()),
        linked=int((roots[len(ids) :] < len(ids)).sum()),
        vetoed=int(veto.sum()),
        pairs=tested,
    )
    require(before == proof(), "control methods changed")
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as d:
        stage = Path(d) / "preflight"
        stage.mkdir()
        np.savez(
            stage / "positions.npz",
            raw=ids,
            group=group,
            donors=meta["scan"].to_numpy(),
            donor_unit=ref.group,
            roots=roots,
            cross_donor_veto=veto,
            **observations,
        )
        doc = dict(
            schema="casmi.transport.preflight.v1",
            inputs=before,
            statistics=stats,
            axis=sha(stage / "positions.npz"),
            allow_release=False,
            allow_promotion=False,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "proof.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(OUT)
    print(stats, sha(OUT / "proof.json"))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
