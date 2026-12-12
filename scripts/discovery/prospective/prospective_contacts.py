"""Anonymous, answer-side contact census. No ranking, model or target assignment."""

from __future__ import annotations

import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.data.mirrors import PREC, PROCESSED_MIN_PEAKS, subset_copy
from casmi.isoformer.library_copy import SUBSET_PREC_TOL, _equal_peaks, _root
from scripts.discovery import panel_spectra, prospective
from scripts.discovery import prospective_audit as audit
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_frame as frame
from scripts.discovery import prospective_judge as judge
from scripts.discovery import prospective_transport as transport
from scripts.discovery.prospective_frame import require, sha

SOURCE = "39b41bae98e968b7cdcce5dd4ef21abf64dd1bb642e7216f486d93895913c049"
OUT = capacity.ROOT / "contacts.json"
AXIS = capacity.ROOT / "contacts.npz"


def pool():
    doc = json.loads(custody.bound(transport.OUT, SOURCE))
    require(doc["producer"] == sha(transport.__file__), "changed chemistry rules")
    with np.load(BytesIO(custody.bound(transport.AXIS, doc["axis"]))) as f:
        data = dict(f)
    known = data["stratum"] >= 0
    return {k: v[known] for k, v in data.items()}


def recover(data):
    raw, origin = custody.frame()
    membership = issuer.roles()
    index = membership["acquisition_index"]
    labels = membership["owner"].astype(np.int64) * len(custody.NAMES) + origin[index]
    selected = data["parent"].astype(np.int64) * len(custody.NAMES) + data["source"]
    require((selected[1:] > selected[:-1]).all(), "changed owner order")
    groups = np.minimum(selected.searchsorted(labels), len(selected) - 1)
    match = np.flatnonzero(labels == selected[groups])
    active = match[np.argsort(groups[match], kind="stable")]
    assigned = groups[active]
    require(np.array_equal(np.bincount(assigned), data["n_scans"]), "unmatched acquisitions")
    ids = raw[index[active]]
    queried = pl.from_arrow(issuer.acquire(ids))
    rows = pl.DataFrame({"row": ids, "group": assigned})
    owners = pl.DataFrame({"mol_id": data["parent"]})
    return queried, audit.query_peaks(audit.metadata(rows, owners), queried)


@njit(cache=True)
def linked(delta, mode, a, wa, b, wb):
    if mode < 0 or delta > PREC or not len(a) or not len(b):
        return False
    if len(a) == len(b) and _equal_peaks(a, b, wa, wb):
        return True
    if min(len(a), len(b)) < PROCESSED_MIN_PEAKS or delta > SUBSET_PREC_TOL:
        return False
    return subset_copy(a, b) or (len(a) == len(b) and subset_copy(b, a))


@njit(cache=True)
def donor_counts(
    bounds,
    source,
    q_start,
    q_pmz,
    q_mode,
    q_carrier,
    q_off,
    q_mz,
    q_it,
    reference,
    lib,
    pmz,
    mode,
    carrier,
    high,
    off,
    mz,
    it,
):
    """Close all matching recording edges under one assigned owner before choosing alternate references."""
    counts = np.zeros((len(bounds), 5), np.int64)
    for i in range(len(bounds)):
        lo, hi = bounds[i]
        qlo, qhi = q_start[i], q_start[i + 1]
        if hi <= lo:
            continue
        parent = np.arange(hi - lo, dtype=np.int64)
        for u in range(lo, hi):
            row = reference[u]
            a, b = off[row], off[row + 1]
            for v in range(lo, u):
                if mode[u] * mode[v] < 0 or abs(pmz[u] - pmz[v]) > PREC:
                    continue
                col = reference[v]
                c, d = off[col], off[col + 1]
                if linked(abs(pmz[u] - pmz[v]), mode[u] * mode[v], mz[a:b], it[a:b], mz[c:d], it[c:d]):
                    first, second = _root(parent, u - lo), _root(parent, v - lo)
                    parent[max(first, second)] = min(first, second)
        veto = np.zeros(hi - lo, np.bool_)
        for u in range(lo, hi):
            row = reference[u]
            a, b = off[row], off[row + 1]
            root = _root(parent, u - lo)
            if lib[u] == source[i]:
                veto[root] = True
            if veto[root]:
                continue
            for j in range(qlo, qhi):
                left, right = q_off[j], q_off[j + 1]
                if linked(
                    abs(q_pmz[j] - pmz[u]),
                    q_mode[j] * mode[u],
                    q_mz[left:right],
                    q_it[left:right],
                    mz[a:b],
                    it[a:b],
                ):
                    veto[root] = True
                    break
        for u in range(lo, hi):
            if lib[u] == source[i] or not high[u] or carrier[u] < 0:
                continue
            counts[i, 0] += 1
            if veto[_root(parent, u - lo)]:
                continue
            counts[i, 1] += 1
            same_mode = same_adduct = False
            for j in range(qlo, qhi):
                if q_carrier[j] < 0:
                    continue
                same_mode |= q_mode[j] == mode[u] and q_mode[j] != 0
                same_adduct |= q_carrier[j] == carrier[u]
            counts[i, 2] += int(same_mode)
            counts[i, 3] += int(same_adduct)
            counts[i, 4] += int(lib[u] >= 0)
    return counts


def adduct_ids(raw):
    vocab = dict(zip(frame.VOCAB.read_text().splitlines(), range(256), strict=False))
    return raw["adduct"].replace_strict(vocab, default=-1).to_numpy().astype(np.int32)


def donors(raw, query, parent, source):
    root = panel_spectra.LIBRARY
    require(
        sha(root / "meta.parquet") == panel_spectra.LIBRARY_META
        and sha(root / "adducts.txt") == panel_spectra.ADDUCTS_SHA,
        "changed donor namespace",
    )
    meta = (
        pl.scan_parquet(root / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("mol_id").is_in(pl.Series(np.unique(parent)).implode()))
        .select("scan", "mol_id", "adduct_id", "high_res", "mode", "precursor_mz", "lib")
        .collect()
        .sort("mol_id", "scan")
    )
    labels = meta["mol_id"].to_numpy()
    bounds = np.column_stack((labels.searchsorted(parent), labels.searchsorted(parent, side="right")))
    q_start = np.searchsorted(query.group, np.arange(len(parent) + 1))
    require((np.diff(q_start) > 0).all(), "empty query")
    keep = meta["high_res"].fill_null(False).to_numpy()
    names = {k: i for i, k in enumerate(custody.NAMES)}
    print(
        "Donor profile",
        len(parent),
        len(meta),
        int(sum(((b - a) * (b - a - 1)) // 2 for a, b in bounds)),
        usage.process(),
        flush=True,
    )
    return donor_counts(
        bounds,
        source.astype(np.int32),
        q_start,
        query.pmz,
        query.mode,
        adduct_ids(raw),
        query.off,
        query.mz,
        query.intensity,
        meta["scan"].to_numpy(),
        meta["lib"].replace_strict(names, default=-1).to_numpy().astype(np.int32),
        meta["precursor_mz"].to_numpy().astype(np.float64),
        meta["mode"].replace_strict({"positive": 1, "negative": -1}, default=0).to_numpy().astype(np.int8),
        meta["adduct_id"].to_numpy().astype(np.int32),
        keep,
        panel_spectra._array(root, "peak_off", "<i8"),
        panel_spectra._array(root, "mz", "<f8"),
        panel_spectra._array(root, "intensity", "<f4"),
    )


def count_summary(counts, sources):
    result = {}
    for label, ix in [("all", np.ones(len(sources), bool))] + [
        (k, sources == i) for i, k in enumerate(custody.NAMES)
    ]:
        x = counts[ix]
        result[label] = dict(
            groups=len(x),
            upper=int((x[:, 0] > 0).sum()),
            alternate=int((x[:, 1] > 0).sum()),
            polarity=int((x[:, 2] > 0).sum()),
            adduct=int((x[:, 3] > 0).sum()),
            other_frame_source=int((x[:, 4] > 0).sum()),
            all_donors=int(x[:, 1].sum()),
        )
    return result


def exposures(data, old_peaks, query):
    candidate = replace(query, group=data["family"][query.group].astype(np.int64))
    tested, direct = audit.audit_contacts(candidate)
    previous = replace(old_peaks, group=np.full(len(old_peaks.pmz), -1, np.int64))
    extra = np.zeros((1, len(query.pmz), 3), bool)
    tested += audit.contacts(
        candidate, previous, np.zeros(len(previous.pmz), np.int8), extra, np.argsort(candidate.pmz)
    )
    touch = np.concatenate([direct, extra])
    names = ("fit", "dev", "other", "prior")
    blocked = {}
    for i, name in enumerate(names):
        owners = np.unique(query.group[touch[i].any(axis=1)])
        blocked[name] = np.isin(data["family"], data["family"][owners])
    return tested, blocked


def describe(raw, query, n):
    def grouped(mask):
        return np.bincount(query.group[np.asarray(mask)], minlength=n).astype(np.int32)

    adduct = adduct_ids(raw)
    result = dict(
        positive=grouped(query.mode == 1),
        negative=grouped(query.mode == -1),
        proton=grouped(raw["adduct"].is_in(["[M+H]+", "[M-H]-"]).to_numpy()),
        sodium=grouped((raw["adduct"] == "[M+Na]+").to_numpy()),
        supported=grouped(adduct >= 0),
        missing_ce=grouped((raw["collision_energy_ev"].list.len().fill_null(0) == 0).to_numpy()),
        base_lt_1000=grouped((raw["base_peak_intensity"] < 1000).fill_null(False).to_numpy()),
        peaks=grouped(np.diff(query.off) > 0),
    )
    name = raw["instrument_type"].fill_null("unknown")
    labels = (
        pl.DataFrame({"owner": query.group, "instrument": name})
        .group_by("owner")
        .agg(
            pl.when(pl.col("instrument").n_unique() == 1)
            .then(pl.col("instrument").first())
            .otherwise(pl.lit("mixed"))
            .alias("instrument")
        )
        .sort("owner")
    )
    result["instrument"] = np.asarray(labels["instrument"].to_list())
    return result


def run(scope):
    require(not OUT.exists() and not AXIS.exists(), "contact receipt exists")
    data = pool()
    raw, query = recover(data)
    acquisition = describe(raw, query, len(data["parent"]))
    require(np.array_equal(acquisition["supported"], data["supported"]), "changed carrier support")
    print("Raw candidates", len(raw), usage.process(), flush=True)
    extra = donors(raw, query, data["parent"], data["source"])
    require(np.array_equal(extra[:, 0] > 0, data["supported_extra"]), "other source support changed")
    old = pl.read_parquet(prospective.load(judge.PIN))
    owners = judge.attach(old["molecule_id"].unique(maintain_order=True).to_numpy(), judge.PIN)
    _, scans = judge.private(judge.PIN)
    old_peaks = audit.query_peaks(audit.metadata(scans, owners), old)
    source = owners["source"].replace_strict({k: i for i, k in enumerate(custody.NAMES)}).to_numpy()
    first = donors(old, old_peaks, owners["mol_id"].to_numpy(), source)
    print("Prior controls", count_summary(first, source), flush=True)
    tested, blocked = exposures(data, old_peaks, query)
    veto = np.logical_or.reduce(list(blocked.values()))
    require(set(custody.NAMES[i] for i in data["source"]) == {"gnps", "massbank"}, "mixed transport")
    np.savez(AXIS, extra=extra, veto=veto, **acquisition)
    summary = transport.summarize(data, ~veto)
    doc = dict(
        schema="casmi.raw.contacts.v1",
        source=SOURCE,
        producer=sha(__file__),
        audit=sha(audit.__file__),
        axis=sha(AXIS),
        first=count_summary(first, source),
        before=count_summary(extra, data["source"]),
        after=count_summary(extra[~veto], data["source"][~veto]),
        tested=int(tested),
        veto={k: int(v.sum()) for k, v in blocked.items()},
        excluded=int(veto.sum()),
        summary=summary,
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    OUT.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    print("Contacts", sha(OUT), doc["veto"], doc["excluded"], doc["after"], summary["all"]["all"], flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
