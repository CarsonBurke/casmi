"""V5 conditionals on development-only opaque acquisitions, without grades or proposals."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from numba import config as numba_config
from numba import set_num_threads

from casmi import receipt, usage
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.wdata import annotate, fill_analog_slots, hypothesis_rows
from casmi.aligned.writer import Writer, c_feat_dim, config_of, context_len, evidence_fields
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from casmi.spectra import SpectrumStore

if __package__:
    from ..issue import issue_blind as blind
else:  # run as a file: issue_blind is in another group, beside this one's (`casmi.lab.layout`)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "issue"))
    import issue_blind as blind


MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
FIT = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
ROOT = blind.BUNDLE
CONTEXT = ("c_tok", "c_formula", "c_feat", "p_analog")
DONORS = "c8a80f5ab820ec8c0d8404a49dd01776bb37c3041ecec0cb5c615fabb1329a71"
ORACLE = (
    "181b6c1b84ac2721d5da826010762b60d43840eb7c2ff528f9731e551e81a2ca",
    "614742c900e23a44b0cc831cb2b0c38213350e5b877ba2414af1c684192a8f55",
    "9a5eebb078d87a01ec9ba0ed762ab026c325d4c8a640751354f99b1851ca724e",
    "63a23869c90db8dcc78eab78fd10ba25a49e7780382602695aeab7f80725f9ac",
)


def _manifest(*, only_model=False):
    manifest = blind.bound(ROOT / "manifest.json", MANIFEST)
    audit = manifest["custody"]
    blind.check(
        manifest["format"] == "blind-v5-projection-v1"
        and manifest["raw"] == blind.TEST
        and manifest["references"] == blind.REFERENCES
        and manifest["files"]["fit/best.pt"]["sha256"] == FIT
        and manifest["n"] == 845
        and manifest["scans"] == 2053
        and audit["retained_denied"] == audit["fit_identity_hits"] == 0,
        "unqualified V5 projection",
    )
    for name, expected in manifest["files"].items():
        if only_model and name not in ("fit/best.pt", "context/vocab.json"):
            continue
        path = ROOT / name
        blind.check(not path.is_symlink() and receipt.file_digest(path) == expected, f"changed {name}")
    return manifest


def _model(manifest):
    # Load only after checking the independent immutable checkpoint pin.
    state = torch.load(ROOT / "fit/best.pt", map_location="cpu", mmap=True, weights_only=True)
    vocab = Vocab(tuple(json.loads((ROOT / "context/vocab.json").read_bytes())["tokens"]))
    cfg = config_of(state["config"])
    blind.check(
        tuple(state["vocab"]) == vocab.tokens
        and state["holdout"] == manifest["cohort"]
        and cfg.lossless
        and cfg.context_v2
        and cfg.formula_head
        and (cfg.spectra, cfg.peaks, cfg.context, cfg.energies, cfg.max_len) == (9, 182, 4, 6, 162),
        "wrong V5 ABI",
    )
    with torch.random.fork_rng(devices=[]):
        model = Writer(cfg, vocab)
    model.load_state_dict(state["model"], strict=True)
    blind.check(all(p.dtype == torch.float32 for p in model.parameters()), "wrong precision")
    return model.eval(), vocab


def load_model() -> Writer:
    """CPU FP32 evaluation weights, no acquisition or retrieval work."""
    return _model(_manifest(only_model=True))[0]


def _inputs():
    manifest = _manifest()
    model, vocab = _model(manifest)
    roster = pl.read_parquet(ROOT / "queries.parquet")
    ids = roster["molecule_id"].to_list()
    physical = [np.asarray(s, np.int64) for s in roster["spectra"].to_list()]
    blind.check(
        roster.columns == ["molecule_id", "spectra"]
        and len(set(ids)) == len(ids) == 845
        and ids == sorted(ids)
        and roster["molecule_id"].str.contains("^[a-f0-9]{20}$").all()
        and all(0 < len(q) <= model.config.spectra for q in physical)
        and np.array_equal(np.concatenate(physical), np.arange(2053)),
        "acquisition order",
    )
    pack = SimpleNamespace(**{n: blind.read(ROOT / "context", n) for n in blind.CONTEXT})
    analog = AnalogStore(ROOT / "analog")
    blind.check(analog.clean_lib.sum() == manifest["custody"]["kept_donors"], "wrong donor bank")
    threads = min(4, grant(), numba_config.NUMBA_NUM_THREADS)
    set_num_threads(threads)
    return model, vocab, ids, physical, pack, analog, threads


def _digest(arrays):
    h = hashlib.sha256()
    for value in arrays:
        h.update(str((value.shape, value.dtype.str)).encode())
        h.update(np.ascontiguousarray(value))
    return h.hexdigest()


def qualify(found, scores, keys):
    """The unknown-query branch of 37620's qualification, including padded tail."""
    ids = np.full((len(found), 16), -1, np.int32)
    sim = np.zeros((*ids.shape, 2), np.float32)
    for i, hits in enumerate(found):
        seen = set()
        for j, m in enumerate(hits):
            if m < 0 or keys[m] in seen:
                continue
            slot = len(seen)
            ids[i, slot] = m
            sim[i, slot] = scores[i, j]
            seen.add(keys[m])
            if len(seen) == 16:
                break
    return ids, sim


def retrieve(src, spectra, analog, threads):
    from casmi.aligned.analog_retrieval import pack_queries, query_batch
    from casmi.v33.live_writer import _INDEX, _LIBRARY

    scans = [
        (analog.adduct_carrier[src.s_adduct[i]], src.p_mz[a:b], src.p_w[a:b], src.s_pmz[i])
        for i, (a, b) in enumerate(zip(src.peak_off[:-1], src.peak_off[1:], strict=True))
    ]
    query = pack_queries([[scans[i] for i in q] for q in spectra], max_s1=32)
    keys = blind.read(analog.path, "m_key")
    hits, scores = query_batch(
        *query,
        np.zeros(len(spectra), np.uint64),
        *(blind.read(analog.path, key) for key in (*_INDEX, *_LIBRARY)),
        analog.m_mass,
        keys,
        analog.m_e180,
        False,
        256,
        32,
        threads,
    )
    ids, sims = qualify(hits, scores, keys)
    blind.check(analog.clean_lib[ids[ids >= 0]].all() and np.isfinite(sims).all(), "unapproved donor")
    return ids, sims


class Evidence:
    """Single-caller CPU batch builder. A native/repair pair shares all formula-dependent work."""

    def __init__(self, model, vocab, ids, base, repaired_sw, pack, bank, donors, threads):
        self.model, self.vocab, self.ids = model, vocab, ids
        self._base, self._repair = base, repaired_sw
        self._pack, self._bank, self._donors = pack, bank, donors
        self._workers = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
        self._last = None

    def _batch(self, owner, formula):
        cfg = self.model.config
        n, k = len(owner), cfg.context
        v = {name: self._base[name][owner] for name in evidence_fields(cfg) if name != "p_sw"}
        v.update(
            c_idx=np.arange(n, dtype=np.int64),
            c_tok=np.full((n, k, context_len(cfg.max_len)), cfg.pad, np.uint8),
            c_formula=np.zeros((n, k, formula.shape[1]), np.int16),
            c_feat=np.zeros((n, k, c_feat_dim(cfg)), np.float32),
            p_analog=np.zeros((n, cfg.peaks, k, 4), np.float32),
        )
        pack = self._pack

        def fill(i):
            q = owner[i]
            annotate(v, i, formula[i], pack.adduct_deltas, isotopes=True)
            mass = float(formula[i].astype(np.float64) @ ELEMENT_MASSES)
            fill_analog_slots(
                v,
                i,
                i,
                mass,
                self._donors[0][q],
                self._donors[1][q],
                pack.m_sp,
                pack.sp_off,
                pack.sp_tok,
                pack.m_formula,
                self._bank,
            )

        if self._workers is not None and n > 1:
            list(self._workers.map(fill, range(n)))
        else:
            for i in range(n):
                fill(i)
        del v["c_idx"]
        return v

    def rows(self, owner: np.ndarray, formula: np.ndarray, *, repaired: bool):
        """Gather original-order, writable V5 arrays. The caller may independently mask context."""
        blind.check(
            owner.ndim == 1
            and owner.dtype == np.int64
            and ((owner >= 0) & (owner < len(self.ids))).all()
            and formula.shape == (len(owner), len(ELEMENT_MASSES))
            and formula.dtype == np.int16
            and (formula >= 0).all()
            and formula.any(1).all()
            and type(repaired) is bool,
            "expected bound owner slots and nonempty element counts",
        )
        key = (owner.tobytes(), formula.tobytes())
        if self._last is None or self._last[0] != key:
            _, pos, inverse = np.unique(
                np.column_stack((owner, formula)), axis=0, return_index=True, return_inverse=True
            )
            batch = self._batch(owner[pos], formula[pos])
            self._last = key, batch, inverse.reshape(-1)
        _, cached, index = self._last
        result = {name: a[index] for name, a in cached.items()}
        result["p_sw"] = (self._repair if repaired else self._base["p_sw"])[owner]
        return result

    def close(self):
        if self._workers is not None:
            self._workers.shutdown()
            self._workers = None
        self._last = None


def load() -> Evidence:
    """Bind the signed development projection, run retrieval once and prepare both views."""
    from casmi.aligned.writer_breakdown import Breakdown

    model, vocab, ids, physical, pack, bank, threads = _inputs()
    measured = Breakdown.from_raw(SpectrumStore(ROOT / "raw"), model.config, physical, vocab)
    src, spectra = measured.source, measured.spectra
    blind.check(np.array_equal(pack.adduct_deltas, src.adduct_deltas, equal_nan=True), "adduct remap")
    donors = retrieve(src, spectra, bank, threads)
    blind.check(_digest(donors) == DONORS, "native donor replay drift")
    base = hypothesis_rows(src, model.config, spectra, None)
    return Evidence(model, vocab, ids, base, measured.rows()["p_sw"], pack, bank, donors, threads)


def _probes():
    # Synthetic formula counts only. Check repeated owners with a changed
    # formula, repeated formulas across different owners, and partial batches.
    owners = np.r_[np.arange(845), 0, 0, 844]
    f = np.zeros((len(owners), 16), np.int16)
    f[:, 0] = 14 + np.arange(len(f)) % 10
    f[:, 1] = f[:, 0] * 2 - 6
    f[:, 3] = 4
    for i in range(0, len(f), 256):
        yield owners[i : i + 256], f[i : i + 256]


def _reference():
    """Run only as a file under the original 37620 source tree."""
    from scripts.aligned.writer_v5_v4_analogs import INDEX, LIBRARY, AnalogIndex
    from scripts.specworld.evaluate_clean_writer import _acquire

    from scripts.aligned.stage1_guided_decode import _fill_context_chunk

    blind.runtime()
    m, vocab, _, physical, pack, bank, threads = _inputs()
    cfg = m.config
    names = (ROOT / "raw/adducts.txt").read_text().split("\n")
    src, qs, scans = _acquire(ROOT / "raw", physical, names, pack.adduct_deltas, vocab, cfg)
    path = ROOT / "analog"
    idx = AnalogIndex(
        path,
        tuple(blind.read(path, n) for n in INDEX),
        tuple(blind.read(path, n) for n in LIBRARY),
        threads=threads,
    )
    found, scores = idx.retrieve(scans, owners=None)
    print("donors", int((found >= 0).sum()), _digest((found, scores)), flush=True)
    for owners, formula in _probes():
        rows = hypothesis_rows(src, cfg, [qs[j] for j in owners], formula)
        donors = [(found[j], scores[j]) for j in owners]
        rows.update(_fill_context_chunk(rows, cfg, formula, bank, donors, pack))
        print(
            "reference", len(owners), _digest(rows[k] for k in (*evidence_fields(cfg), *CONTEXT)), flush=True
        )


def _check():
    start = perf_counter()
    evidence = load()
    print("load_s", perf_counter() - start, flush=True)
    changes = 0
    for (owner, formula), pin in zip(_probes(), ORACLE, strict=True):
        start = perf_counter()
        native = evidence.rows(owner, formula, repaired=False)
        second = perf_counter()
        repaired = evidence.rows(owner, formula, repaired=True)
        print(
            "batch", len(owner), "native_s", second - start, "repair_s", perf_counter() - second, flush=True
        )
        digest = _digest(native[k] for k in (*evidence_fields(evidence.model.config), *CONTEXT))
        blind.check(digest == pin, f"evidence drift {digest}")
        for name in native.keys() - {"p_sw"}:
            blind.check(native[name].tobytes() == repaired[name].tobytes(), name)
        changes += int(np.count_nonzero(native["p_sw"] != repaired["p_sw"]))
    evidence.close()
    blind.check(np.count_nonzero(evidence._repair != evidence._base["p_sw"]) == 11217, "repair drift")
    print("checked", changes)


if __name__ == "__main__":
    with usage.Scope() as scope:
        (_reference if "--reference" in sys.argv else _check)()
    print(usage.process(), scope.report())
