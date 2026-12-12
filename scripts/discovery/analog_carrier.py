"""Blind V5 donor controls for precursor chemistry. No decoder or outcome inputs."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.aligned.analog_retrieval import ADDUCT_SHIFTS, N_CARRIERS, pack_queries, query_batch
from casmi.aligned.analog_store import adduct_carrier_table
from casmi.aligned.pack import Acquired
from casmi.aligned.synth import adduct_lines
from casmi.aligned.wdata import measured_neutral_mass
from casmi.aligned.writer import context_len
from casmi.chem import parse_adduct
from casmi.compile_cache import grant
from casmi.spectra import AdductVocab
from casmi.v33.live_writer import _INDEX, _LIBRARY
from scripts.discovery.issue_blind import BUNDLE, REFERENCES, TEST, bound, check, read
from scripts.discovery.writer_input import CONFIG, MANIFEST

NATIVE = "c8a80f5ab820ec8c0d8404a49dd01776bb37c3041ecec0cb5c615fabb1329a71"
STANDARD = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M-H]-")


def controls(src, groups, adducts):
    """Pack retrieval arguments. Every arm keeps native fragment m/z and carrier labels.

    Nonstandard single monomers are mapped to the precursor expected if their
    fragments carry the bank's conventional ion. Charge and cluster changes
    need a separate hypothesis and never change the measured m/z here.
    """
    names = adducts.names
    ids, pmz = src.s_adduct, src.s_pmz
    check(
        ids.ndim == 1
        and ids.dtype.kind in "iu"
        and ids.shape == pmz.shape
        and (ids >= 0).all()
        and (ids < len(names)).all()
        and np.isfinite(pmz).all()
        and (pmz > 0).all(),
        "unknown adduct or invalid precursor",
    )
    check(
        src.peak_off.shape == (len(ids) + 1,)
        and src.peak_off[0] == 0
        and src.peak_off[-1] == len(src.p_mz) == len(src.p_w)
        and (np.diff(src.peak_off) > 0).all(),
        "expected populated scan intervals",
    )
    cc = adduct_carrier_table(names)[ids]
    neutral = measured_neutral_mass(ids[:, None], pmz[:, None], adduct_lines(adducts))
    check(np.isfinite(neutral).all() and (neutral > 0).all(), "nonphysical neutral mass")
    projected = pmz.copy()
    for i in np.unique(ids):
        adduct = parse_adduct(names[i])
        if adduct.n_mol == 1 and abs(adduct.charge) == 1 and names[i] not in STANDARD:
            take = ids == i
            projected[take] = neutral[take] + ADDUCT_SHIFTS[cc[take]]
    check((projected > 0).all(), "nonphysical projected precursor")

    def pack(precursor):
        scans = [
            (cc[i], src.p_mz[a:b], src.p_w[a:b], precursor[i])
            for i, (a, b) in enumerate(zip(src.peak_off[:-1], src.peak_off[1:], strict=True))
        ]
        return pack_queries([[scans[i] for i in q] for q in groups], max_s1=32)

    owner = np.full(len(ids), -1, np.int64)
    by_class = np.empty(len(groups))
    by_scan = np.empty(len(groups))
    for j, q in enumerate(groups):
        check(
            q.ndim == 1
            and q.dtype.kind in "iu"
            and len(q)
            and q.min() >= 0
            and q.max() < len(ids)
            and len(np.unique(q)) == len(q)
            and (owner[q] == -1).all(),
            "invalid or duplicated scan",
        )
        owner[q] = j
        by_class[j] = np.median([np.median(neutral[q[cc[q] == c]]) for c in np.unique(cc[q])])
        by_scan[j] = np.median(neutral[q])
    native = pack(pmz)
    remapped = pack(projected)
    # pack_queries filters both stages at the supplied carrier median.
    # query_batch also filters stage 1 internally. Enforce the common
    # ceiling before changing the m/z used for loss and shifted matching.
    low = np.minimum(native[-2], remapped[-2])
    common = pack(low[owner, cc])
    s1_limit = np.repeat(low.ravel() - 1.6, np.diff(common[0]))
    check((common[1].astype(np.float64) < s1_limit).all(), "asymmetric nomination filter")
    return {
        "native": native,
        "class": (*native[:-1], by_class),
        "scan": (*native[:-1], by_scan),
        "common": (*common[:-2], native[-2], by_scan),
        "shift": (*common[:-2], remapped[-2], by_scan),
        "projected": (*remapped[:-1], by_scan),
    }


def nominate(packed, bank, threads=1):
    """V5-compatible int32[N,16] ordinals and float32[N,16,2] similarities."""
    n = len(packed[-1])
    hits, similarities = query_batch(
        *packed,
        np.zeros(n, np.uint64),
        *(getattr(bank, key) for key in (*_INDEX, *_LIBRARY)),
        bank.m_mass,
        bank.m_key,
        np.zeros(len(bank.m_key), bool),
        False,
        256,
        32,
        threads,
    )
    check(bank.clean_lib[hits[hits >= 0]].all(), "ineligible nomination")
    donors = np.full((n, 16), -1, np.int32)
    scores = np.zeros((n, 16, 2), np.float32)
    for i, row in enumerate(hits):
        valid = np.flatnonzero(row >= 0)
        _, first = np.unique(bank.m_key[row[valid]], return_index=True)
        take = valid[np.sort(first)[:16]]
        donors[i, : len(take)] = row[take]
        scores[i, : len(take)] = similarities[i, take]
    check(np.isfinite(scores).all(), "bad donor score")
    return donors, scores


def _take(packed, keep):
    out = []
    blocks = keep[:, None] * N_CARRIERS + np.arange(N_CARRIERS)
    for off, *cols in (packed[:3], packed[3:7]):
        start = off[blocks].ravel()
        width = (off[blocks + 1] - off[blocks]).ravel()
        offsets = np.r_[0, width.cumsum()]
        index = np.arange(offsets[-1]) + np.repeat(start - offsets[:-1], width)
        out.extend([offsets, *(col[index] for col in cols)])
    return (*out, packed[-2][keep], packed[-1][keep])


def _digest(arrays):
    h = hashlib.sha256()
    for value in arrays:
        h.update(str((value.shape, value.dtype.str)).encode())
        h.update(np.ascontiguousarray(value))
    return h.hexdigest()


def replay(arms, bank, threads=1, *, expected=None):
    """Reuse native answers only when the relevant packed arguments are identical."""
    native = arms["native"]
    results = {"native": nominate(native, bank, threads)}
    if expected:
        check(_digest(results["native"]) == expected, "native donor replay drift")
    moved = (native[-2] != arms["projected"][-2]).any(axis=1)
    for name, base in (
        ("class", "native"),
        ("scan", "class"),
        ("common", "scan"),
        ("shift", "common"),
        ("projected", "shift"),
    ):
        if name in ("class", "scan"):
            keep = np.flatnonzero(arms[name][-1] != arms[base][-1])
        else:
            keep = np.flatnonzero(moved)
        ids, scores = (x.copy() for x in results[base])
        if len(keep):
            ids[keep], scores[keep] = nominate(_take(arms[name], keep), bank, threads)
        results[name] = ids, scores
    return results


def _load():
    """Only approved projected measurements and numerical donor-bank assets."""
    manifest = bound(BUNDLE / "manifest.json", MANIFEST)
    custody = manifest["custody"]
    check(
        manifest["format"] == "blind-v5-projection-v1"
        and manifest["raw"] == TEST
        and manifest["references"] == REFERENCES
        and manifest["n"] == 845
        and manifest["scans"] == 2053
        and custody["retained_denied"] == custody["fit_identity_hits"] == 0,
        "unqualified projection",
    )
    arrays = (*_INDEX, *_LIBRARY, "clean_lib", "m_mass", "m_key", "m_canon_len", "adduct_carrier")
    scans = ("peak_off", "mz", "intensity", "ce")
    files = (
        "queries.parquet",
        "raw/meta.parquet",
        "raw/adducts.txt",
        *(f"raw/{x}.npy" for x in scans),
        *(f"analog/{x}.npy" for x in arrays),
    )
    for name in files:
        path = BUNDLE / name
        check(
            not path.is_symlink()
            and not path.parent.is_symlink()
            and receipt.file_digest(path) == manifest["files"][name],
            f"unbound {name}",
        )
    roster = pl.read_parquet(BUNDLE / "queries.parquet")
    groups = [np.asarray(q, np.int64) for q in roster["spectra"].to_list()]
    check(
        roster.columns == ["molecule_id", "spectra"]
        and roster["molecule_id"].is_sorted()
        and roster["molecule_id"].n_unique() == len(groups) == 845
        and np.array_equal(np.concatenate(groups), np.arange(2053))
        and max(map(len, groups)) <= CONFIG.spectra,
        "unexpected scan order",
    )
    root = BUNDLE / "raw"
    meta = pl.read_parquet(root / "meta.parquet", columns=["precursor_mz", "adduct_id"])
    vocab = AdductVocab((root / "adducts.txt").read_text().split("\n"))
    physical = SimpleNamespace(
        **{name: read(root, name) for name in scans},
        precursor_mz=meta["precursor_mz"].to_numpy(),
        adduct_id=meta["adduct_id"].to_numpy(),
        adducts=vocab,
    )
    source = Acquired.of(physical, np.arange(2053), SimpleNamespace(pad=CONFIG.pad), peaks=CONFIG.peaks)
    bank = SimpleNamespace(**{k: read(BUNDLE / "analog", k) for k in arrays})
    check(
        np.array_equal(bank.adduct_carrier, adduct_carrier_table(vocab.names))
        and bank.clean_lib.dtype == bool
        and bank.clean_lib.sum() == custody["kept_donors"]
        and bank.m_key.shape == bank.m_mass.shape == bank.m_canon_len.shape == bank.clean_lib.shape
        and not bank.m_key[~bank.clean_lib].any(),
        "invalid projected donors",
    )
    return source, groups, vocab, bank


def _orders(ids, bank):
    eligible = (
        (ids >= 0) & (bank.m_canon_len[ids] > 0) & (bank.m_canon_len[ids] <= context_len(CONFIG.max_len))
    )
    context = np.full((len(ids), CONFIG.context), -1, np.int32)
    for i, row in enumerate(ids):
        good = row[eligible[i]][: CONFIG.context]
        context[i, : len(good)] = good
    return [[tuple(map(int, bank.m_key[row[row >= 0]])) for row in frame] for frame in (ids, context)]


def _change(before, after):
    pairs = list(zip(before, after, strict=True))
    return dict(
        leader=sum(a[:1] != b[:1] for a, b in pairs),
        ordered=sum(a != b for a, b in pairs),
        membership=sum(set(a) != set(b) for a, b in pairs),
        entrants=sum(len(set(b).difference(a)) for a, b in pairs),
    )


def run():
    threads = min(2, grant(), config.NUMBA_NUM_THREADS)
    set_num_threads(threads)
    src, groups, vocab, bank = _load()
    arms = controls(src, groups, vocab)
    out = replay(arms, bank, threads, expected=NATIVE)
    orders = {name: _orders(ids, bank) for name, (ids, _) in out.items()}
    native = arms["native"]
    check(
        (out["native"][0] >= 0).sum() == 13488 and native[0][-1] == 32290 and native[3][-1] == 77139,
        "unexpected native counts",
    )
    moved = np.flatnonzero((native[-2] != arms["projected"][-2]).any(axis=1))
    large = np.abs(arms["scan"][-1] - native[-1]) > 1.0
    print("queries", len(groups), "reprojected", len(moved), "neutral_delta_gt1", int(large.sum()))
    for name, (ids, _) in out.items():
        print(
            name,
            "nominations",
            int((ids >= 0).sum()),
            "context",
            sum(map(len, orders[name][1])),
            "peaks",
            int(arms[name][0][-1]),
            int(arms[name][3][-1]),
        )
    for left, right in (
        ("native", "class"),
        ("class", "scan"),
        ("native", "scan"),
        ("scan", "common"),
        ("common", "shift"),
        ("shift", "projected"),
        ("native", "projected"),
    ):
        x, y = orders[left], orders[right]
        changes = dict(
            menu=_change(x[0], y[0]),
            context=_change(x[1], y[1]),
            large_context=sum(x[1][i] != y[1][i] for i in np.flatnonzero(large)),
        )
        print(left, right, json.dumps(changes))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
