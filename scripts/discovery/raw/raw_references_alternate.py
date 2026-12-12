"""Diagnostic open-library retrieval, conditional on an independent source.

Read only the acquisition indices admitted by the custodian's sealed, uniform
exclusion policy. No pilot identity, membership or answer enters this path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as release
from scripts.discovery import observed_search, panel_allowlist, panel_spectra
from scripts.discovery import raw_references as issue
from scripts.discovery import raw_references_library as source
from scripts.discovery import raw_references_match as match
from scripts.discovery.refit_model_data import digest, require, sha

BASE = "fe47d9ee81dfa87e8a35cbfcc71e2281e56e98170dec48a4433a0f6e475d99a2"
ROOT = issue.ROOT.with_name("discovery_raw_references_alternate_20261212")
ROLE = "prospective"
QUERY = release.PINS[ROLE]
CE = "fbbcc183156de9f03ef7c6b202fc84006d0870fdd83fc302295f72a44c39dc9c"
DENY = Path("data/tmp/discovery_prospective_c1_scans_20261212.npy")
DENY_EXT = Path("data/tmp/discovery_prospective_external_scans_20261212.npy")
DENY_SHA = "606d746372d8e3ce882ff01e898e1f8feb56cc21c3b1109ae9e2da45c8714501"
DENY_EXT_SHA = "e5be447565a3f14052f767bca340171bd9065c444cf04dede751eb86458e83d6"
TILE = 8192
NEVER = ("enveda", "gnps", "massbank")


def binding():
    return dict(
        schema="casmi.raw-open-alternate.v1",
        base=BASE,
        sources=issue._binding(),
        issuer=digest(__file__),
        veto=DENY_SHA,
        external_veto=DENY_EXT_SHA,
        role=ROLE,
        menu=list(QUERY),
        inventory=panel_allowlist.STRUCTURES_SHA,
        metadata=panel_spectra.LIBRARY_META,
        allow_promotion=False,
        allow_fit=False,
    )


def inventory(deny, excluded):
    """Select same-ion candidates from the approved physical roster."""
    store = panel_spectra.LIBRARY
    path = source._bound(store / "meta.parquet", panel_spectra.LIBRARY_META)
    require(deny.shape == (2579713,) and deny.dtype == np.bool_, "invalid physical projection")
    include = pl.Series(np.flatnonzero(~deny).astype(np.uint32)).implode()
    frame = (
        pl.scan_parquet(path)
        .with_row_index("record")
        .filter(pl.col("record").is_in(include) & pl.col("high_res") & (pl.col("adduct_id") >= 0))
        .select("record", "lib", "mol_id", "precursor_mz", "mode", "adduct_id")
        .collect()
    )
    names = sorted(frame["lib"].unique().to_list())
    allowed = [x for x in names if not any(word in x.lower() for word in excluded)]
    meta = frame.filter(pl.col("lib").is_in(allowed)).sort("precursor_mz", "record")
    rows = meta["record"].to_numpy()
    require(len(meta) > 0 and not deny[rows].any(), "prohibited donor")
    protocol = source._bound(store / "adducts.txt", panel_spectra.ADDUCTS_SHA)
    codes = (
        meta["lib"]
        .replace_strict(dict(zip(names, range(len(names)), strict=True)))
        .to_numpy()
        .astype(np.int16)
    )
    return SimpleNamespace(
        row=rows,
        name=np.asarray(names),
        source=codes,
        mol=meta["mol_id"].to_numpy(),
        precursor_mz=meta["precursor_mz"].to_numpy(),
        is_neg=match.modes(meta["mode"]) < 0,
        carrier=meta["adduct_id"].to_numpy(),
        vocab=np.asarray(protocol.read_text().splitlines()),
    )


def identity(meta, selected):
    """Use only the published identifier of measured, pre-approved reference owners."""
    record = source._bound(panel_spectra.STRUCTURES, panel_allowlist.STRUCTURES_SHA)
    owners, lookup = np.unique(meta.mol[selected], return_inverse=True)
    names = (
        pl.scan_parquet(record)
        .filter(pl.col("mol_id").is_in(pl.Series(owners).implode()))
        .select("mol_id", "key", "smiles")
        .sort("mol_id")
        .collect()
    )
    require(
        np.array_equal(names["mol_id"].to_numpy(), owners) and names["key"].str.len_bytes().eq(14).all(),
        "unaligned donor identities",
    )
    # Quarantine a stale structure assignment even if the library release retained it.
    strings = names["smiles"]
    keys = names["key"].to_numpy().astype("S14")
    held = chem.MetricKeys().held(strings)
    check = strings.to_frame().join(held, on="smiles", how="left", validate="m:1", maintain_order="left")[
        "key"
    ]
    measured = check.fill_null(b"").to_numpy().astype("S14")
    verified = measured == keys
    print(
        "identity",
        len(keys),
        "unresolved",
        check.null_count(),
        "mismatch",
        int((~verified).sum()) - check.null_count(),
        flush=True,
    )
    return SimpleNamespace(
        stage=SimpleNamespace(spec_mol=lookup, mol_metric_key=keys),
        smiles=lambda i: strings[int(i)],
        pass_key=verified[lookup],
    )


def pair_blocks(q, pmz, indexes, peaks, qi, ri):
    """Reuse two prepared query views and exactly one preparation per donor."""
    full = match._prepare(np.arange(len(q.pmz)), q.native, q.pmz)
    trimmed = match._prepare(np.arange(len(q.pmz)), q.clean, q.pmz)
    scores = np.zeros((len(qi), 4), np.float64)
    flags = np.zeros(len(qi), np.uint8)
    by_donor = np.argsort(ri, kind="stable")
    splits = np.arange(0, len(indexes), TILE)
    offset = np.searchsorted(ri[by_donor], np.r_[splits, len(indexes)])
    for i, start in enumerate(splits):
        ids = indexes[start : start + TILE]
        ms = pmz[start : start + TILE]
        off = peaks.peak_off
        lengths = off[ids + 1] - off[ids]
        ix = np.repeat(off[ids] - lengths.cumsum() + lengths, lengths)
        ix += np.arange(len(ix))
        donor = (np.r_[np.int64(0), lengths.cumsum()], peaks.mz[ix], peaks.intensity[ix])
        r = match._prepare(np.arange(len(ids)), donor, ms)
        at = by_donor[offset[i] : offset[i + 1]]
        d = ri[at] - start
        cells, rev = np.unique(q.owner[qi[at]] * len(ids) + d, return_inverse=True)
        owners, compact = np.divmod(cells, len(ids))
        flags[at] = match._screen(
            owners,
            compact,
            q.starts,
            q.pmz,
            ms,
            q.native,
            q.clean,
            donor,
            full,
            trimmed,
            r,
        )[rev]
        ok = flags[at] == 0
        scores[at[ok]] = match._pairs(qi[at[ok]], d[ok], full, r)
    require(
        np.isfinite(scores).all() and (scores[:, :2] < match.ref.MIRROR_SIM).all(),
        "invalid spectral measurements",
    )
    return flags, scores


def transfer(meta, q, profile, extension):
    qi, rows = match.windows(meta, q, np.ones(len(meta.row), bool), profile)
    nominations = np.unique(rows)
    lib = identity(meta, nominations)
    ids = np.searchsorted(nominations, rows)
    verified = lib.pass_key[ids]
    qi, ids = qi[verified], ids[verified]
    donors, ri = np.unique(ids, return_inverse=True)
    selected = nominations[donors]
    physical = meta.row[selected]
    pmz = meta.precursor_mz[selected]
    print("nominations", len(rows), len(physical), len(qi), usage.process(), flush=True)
    peaks = source._arrays(panel_spectra.LIBRARY, {**source.PHYSICAL, "ce": CE})
    flags, scores = pair_blocks(q, pmz, physical, peaks, qi, ri)
    keys = lib.stage.mol_metric_key[lib.stage.spec_mol[ids]]
    origins = meta.source[selected[ri]]
    veto = match.siblings(q.owner[qi], keys, origins, flags)
    ok = ~veto
    first = q.owner[qi]
    stats = dict(
        records=len(meta.row),
        windows=len(rows),
        verified=len(qi),
        donors=len(physical),
        any_contact=len(np.unique(first[flags > 0])),
        siblings=int((veto & (flags == 0)).sum()),
        surviving=int(ok.sum()),
        sources=meta.name.tolist(),
        admitted=meta.name[np.unique(meta.source)].tolist(),
        admissible_sha=sha(meta.row),
    )
    source_mz = pmz[ri[ok]]
    loc = selected[ri[ok]]
    adduct = meta.carrier[loc]
    ce = peaks.ce[meta.row[loc]]
    denominator = np.isfinite(ce).sum(1)
    avg = np.nansum(ce, axis=1) / np.maximum(denominator, 1)
    avg[denominator == 0] = np.nan
    result = dict(
        owner=first[ok].astype(np.int32),
        qscan=q.scan[qi[ok]],
        reference=ids[ok].astype(np.int32),
        key=keys[ok],
        source=origins[ok],
        external=~extension[meta.row[loc]],
        ppm=((source_mz / q.pmz[qi[ok]] - 1) * 1e6).astype(np.float32),
        same_carrier=meta.vocab[adduct] == q.adduct[qi[ok]],
        carrier=adduct,
        energy=avg.astype(np.float32),
        full=scores[ok, 0],
        fragment=scores[ok, 1],
        matched=scores[ok, 2].astype(np.int32),
        matched_fragment=scores[ok, 3].astype(np.int32),
    )
    lookup = issue.candidates(lib, {ROLE: result})
    result["reference"] = meta.row[nominations[result["reference"]]].astype(np.int32)
    return result, lookup, stats


def run(profile):
    scope = usage.Scope()
    proof = binding()
    source._bound(issue.ROOT / "receipt.json", BASE)
    view = observed_search.load(ROLE, QUERY[0])
    q = match.acquisitions(ROLE, view)
    deny = np.load(source._bound(DENY, DENY_SHA), allow_pickle=False)
    ext = np.load(source._bound(DENY_EXT, DENY_EXT_SHA), allow_pickle=False)
    require(
        ext.dtype == np.bool_ and ext.shape == deny.shape and ext[:2184776].all() and ext[deny].all(),
        "invalid extension veto",
    )
    meta = inventory(deny, NEVER)
    x, lookup, stats = transfer(meta, q, profile, ext)
    print("reference", stats, usage.process(), flush=True)
    if not profile:
        require(not ROOT.exists(), "alternate tape exists")
        bank, layout, _, menus = rank.open_all(ROLE, *QUERY)
        x = issue.bind(x, lookup, bank, layout, menus["evidence"])
        require(binding() == proof, "changed source selection")
        with TemporaryDirectory(dir=ROOT.parent) as temp:
            path = Path(temp)
            np.savez(path / "tokens.npz", **x)
            doc = dict(binding=proof, report=stats, sha256=digest(path / "tokens.npz"), owners=sha(x["ids"]))
            (path / "receipt.json").write_text(
                json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n"
            )
            path.rename(ROOT)
        print("release", digest(ROOT / "receipt.json"), len(x["sid"]))
    print(usage.process(), scope.report())


def load(pin):
    doc = json.loads(source._bound(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "alternate reference drift")
    path = source._bound(ROOT / "tokens.npz", doc["sha256"])
    with np.load(path, allow_pickle=False) as data:
        x = dict(data)
    require(sha(x["ids"]) == doc["owners"], "changed query roster")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profile", "issue"))
    set_num_threads(min(config.NUMBA_NUM_THREADS, grant()))
    run(parser.parse_args().action == "profile")
