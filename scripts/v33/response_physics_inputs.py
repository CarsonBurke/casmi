"""Target-free source and peak indices for the frozen development response study."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.cache import random_access, read_ahead, release_random
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from casmi.v33.pass1_io import _offsets
from scripts.v33 import ion_teacher
from scripts.v33.blind_split import FORWARD, _sha
from scripts.v33.ion_pairs import OUT, SPECTRA
from scripts.v33.ion_teacher_features import MAX_IONS, observations

RESPONSE = Path("data/tmp/v34_response_20261211")
RECEIPT = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"
MANIFEST = "6310865d6be7985119e646845733890dc006486130706c52ae696e1b6a95b979"
FEATURES = "a331ffe855de60f10958031db9f56f5331fb02950a0ea42e3aa7acdb0bd534dd"
FRAGS = 120_000
INSTANCES = 512


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def peak_slots(sp, ids, peaks):
    """Position in the complete scan, including duplicate m/z and stable top-k ties."""
    slots = np.empty(len(peaks.mz), np.int64)
    mz, weights, off = map(np.asarray, (sp.mz, sp.w, sp.off))
    for i, sid in enumerate(ids):
        a, b = off[sid : sid + 2]
        m, w = mz[a:b], weights[a:b]
        keep = np.flatnonzero((m > 1) & (m < sp.precursor_mz[sid] - 1.5) & (w > 0))
        if len(keep) > MAX_IONS:
            keep = np.sort(keep[np.argsort(-w[keep], kind="stable")[:MAX_IONS]])
        lo, hi = peaks.off[i : i + 2]
        require(hi - lo == len(keep), "changed observed slot count")
        slots[lo:hi] = keep
    packed = np.repeat(off[ids], np.diff(peaks.off)) + slots
    require(np.array_equal(mz[packed], peaks.mz), "changed measured peak order")
    return slots


@dataclass(frozen=True)
class Inputs:
    ms: MolStore
    spectra: PackedSpectra
    ids: np.ndarray
    rows: np.ndarray
    off: np.ndarray
    slots: np.ndarray
    bindings: dict


def inputs():
    # Use the exact graph roster and observation selector of checked_inputs.
    # Co-detection labels and the competing measurement are never necessary.
    _, ids, rows, meta = ion_teacher.roster()
    require(meta["manifest"] == MANIFEST and meta["features"] == FEATURES, "changed input contract")
    hashes = json.loads((OUT / "pairs.json").read_bytes())["input_hashes"]
    config = FORWARD.with_name("config.json")
    for f in (FORWARD, config):
        require(_sha(f) == hashes[str(f)], f"changed FoldA asset {f}")
    cfg = json.loads(config.read_bytes())["oof_exclusion"]
    require(cfg["excluded_folds"] == [0, 1] and cfg["split_mode"] == "skeleton_disjoint_v1", "OOF drift")
    require(_sha(RESPONSE / "receipt.json") == RECEIPT, "wrong response projection")
    files = json.loads((RESPONSE / "receipt.json").read_bytes())["files"]
    sp = PackedSpectra.load(SPECTRA)
    order = np.sort(ids)
    for column in (
        sp.off,
        sp.charge,
        sp.ce,
        sp.precursor_mz,
        sp.carrier_mass,
        sp.carrier_h,
        sp.adduct_id,
        sp.lib_id,
        sp.domain_id,
        sp.kept,
    ):
        random_access(column)
        read_ahead(column, order, order + (2 if column is sp.off else 1))
    for column in (sp.mz, sp.w):
        random_access(column)
        read_ahead(column, sp.off[order], sp.off[order + 1])
    peaks = observations(sp, ids)
    require(len(ids) == 33_700 and len(peaks.mz) == 1_475_125, "changed paired input")
    for name, a in (("off.npy", peaks.off), ("q.npy", peaks.context)):
        f = RESPONSE / name
        require(_sha(f) == files[name] and np.array_equal(a, np.load(f, mmap_mode="r")), f"{name} alignment")
    slots = peak_slots(sp, ids, peaks)
    bindings = dict(
        pairs=meta["pairs"],
        manifest=MANIFEST,
        response=RECEIPT,
        features=FEATURES,
        offset_file=files["off.npy"],
        context_file=files["q.npy"],
        ids=digest(ids),
        rows=digest(rows),
        mz=digest(peaks.mz),
        slots=digest(slots),
        checkpoint=hashes[str(FORWARD)],
        config=hashes[str(config)],
    )
    ms = MolStore(mol_cache())
    require(ms.root.name == "molstore_k3_f8192_b370d7adc364" and not ms.computed, "changed molecule store")
    _offsets(ms, rows)
    require(np.bincount(ms.status[rows]).tolist() == [33665, 35], "changed paired fragment status")
    bindings["store"] = ms.root.name
    return Inputs(ms, sp, ids, rows, peaks.off, slots, bindings)


def blocks(nf, *, fragments=FRAGS, instances=INSTANCES):
    """Keep each ordered x,y graph pair together, with bounded fragment and instance work."""
    require(nf.ndim == 1 and len(nf) % 2 == 0 and instances >= 2 and fragments > 0, "bad paired sizes")
    starts = np.r_[0, np.cumsum(nf.reshape(-1, 2).sum(1))]
    i = 0
    while i < len(starts) - 1:
        cap = np.searchsorted(starts, starts[i] + fragments, side="right") - 1
        j = min(i + instances // 2, max(i + 1, int(cap)))
        yield slice(2 * i, 2 * j)
        i = j


def geometry(data):
    nf = data.ms.group_sizes("frag_off", data.rows)
    nu = data.ms.group_sizes("formula_off", data.rows)
    kk = list(blocks(nf))
    return dict(
        inputs=data.bindings,
        scans=len(data.ids),
        observed=int(data.off[-1]),
        empty=int((np.diff(data.off) == 0).sum()),
        total_packed=int(np.sum(data.spectra.off[data.ids + 1] - data.spectra.off[data.ids])),
        fragments=int(nf.sum()),
        formulas=int(nu.sum()),
        blocks=len(kk),
        max_fragments=int(max(nf[s].sum() for s in kk)),
        max_formulas=int(max(nu[s].sum() for s in kk)),
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = geometry(inputs())
        release_random()
    print(json.dumps(dict(report, usage=process(), scope=scope.report()), indent=2))
