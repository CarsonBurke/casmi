"""Compact guarded v4 donor bank and native live acquisition lookup."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import receipt
from casmi.aligned.analog_store import N_CARRIERS, adduct_carrier_table
from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired
from casmi.denovo.tokens import Vocab

FORMAT = "c3-live-clean-analog-v1"
META = "analog-bank.json"
CARRIER = ("cc_off", "cc_mz", "cc_w", "m_mass", "m_e180", "clean_lib")
INDEX = ("f_off", "f_mol", "f_mz", "f_val", "f_norm", "l_off", "l_mol", "l_mz", "l_val", "l_norm")
NORM = ("lib_off", "lib_mz", "lib_qw", "lib_ent")
TOKENS = ("m_key", "m_sp", "m_formula", "sp_off", "sp_tok")
AUDIT = (
    "guarded_train_scans_in_cc", "v3_copy_closed_scans_in_cc",
    "v3_copy_closed_owners_in_clean_lib", "forbidden_keys_in_clean_lib", "legacy_v1_v2_used",
)


def _load(root: Path, name: str) -> np.ndarray:
    return np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def _record(root: Path, records: dict[str, Path], config: dict) -> None:
    meta = receipt.receipt(records, config)
    meta["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(root.iterdir()) if p.is_file()}
    receipt.write(root / META, meta)


def build(pack: Path, source: Path, out: Path) -> None:
    """Stage only measured fit donors and their first writer spelling."""
    from casmi import usage
    from scripts.aligned.build_analog_store_v4_clean import _build_ss_index, _precompute_lib_norm_peaks

    guard = json.loads((pack / "fit_guard.json").read_text())
    meta = json.loads((source / "meta.json").read_text())
    if (meta["pack_cohort_sha256"] != guard["cohort_sha256"]
            or meta["version"] != "v4_clean_self_contained_modcos_modent"
            or any(meta["audit"].get(name) != 0 for name in AUDIT)):
        raise ValueError("analog source is outside the guarded v4 fit cohort")
    with usage.Scope() as scope:
        clean, off, mz, w, mass = (_load(source, name) for name in ("clean_lib", "cc_off", "cc_mz", "cc_w", "m_mass"))
        counts = np.diff(off).reshape(-1, N_CARRIERS)
        if len(clean) != len(mass) or (counts[~clean] != 0).any():
            raise ValueError("carrier bank includes excluded molecule rows")
        keys, m_sp, formula, s_off, s_tok = (_load(pack, name) for name in TOKENS)
        rows = np.flatnonzero(clean)
        first = m_sp[rows]
        lengths = s_off[first + 1] - s_off[first]
        if (len(keys) != len(clean) or len(rows) != meta["clean_lib"] or (lengths <= 0).any()
                or np.isin(keys[rows], _load(source, "forbidden_keys")).any()):
            raise ValueError("invalid or forbidden writer donor")
        out.mkdir(parents=True)
        for name in ("cc_off", "cc_mz", "cc_w", "clean_lib"):
            shutil.copyfile(source / f"{name}.npy", out / f"{name}.npy")
        np.save(out / "m_mass.npy", np.where(clean, mass, 0.), allow_pickle=False)
        np.save(out / "m_e180.npy", clean & _load(source, "m_e180"), allow_pickle=False)
        shutil.copyfile(pack / "vocab.json", out / "vocab.json")
        compact_m_sp = np.r_[0, np.cumsum(clean, dtype=np.int64)]
        compact_off = np.r_[0, np.cumsum(lengths)]
        flat = np.empty(compact_off[-1], dtype=s_tok.dtype)
        for i, j in enumerate(first):
            flat[compact_off[i]:compact_off[i + 1]] = s_tok[s_off[j]:s_off[j + 1]]
        arrays = {
            "m_key": np.where(clean, keys, 0),
            "m_formula": np.where(clean[:, None], formula, 0),
            "m_sp": compact_m_sp,
            "sp_off": compact_off,
            "sp_tok": flat,
        }
        for name, arr in arrays.items():
            np.save(out / f"{name}.npy", arr, allow_pickle=False)
        lib = _precompute_lib_norm_peaks(clean, off, mz, w, mass)
        for name, arr in zip(NORM, lib, strict=True):
            np.save(out / f"{name}.npy", arr, allow_pickle=False)
        del lib
        bins = _build_ss_index(clean, off, mz, w, mass, 24)
        for name, arr in zip(INDEX, bins[:len(INDEX)], strict=True):
            np.save(out / f"{name}.npy", arr, allow_pickle=False)
    inputs = {"source": source / "meta.json", "guard": pack / "fit_guard.json", "code": Path(__file__)}
    inputs.update({f"source_{name}": source / f"{name}.npy" for name in (*CARRIER, "forbidden_keys")})
    inputs.update({f"pack_{name}": pack / f"{name}.npy" for name in TOKENS})
    _record(out, inputs, {"format": FORMAT, "cohort": guard["cohort_sha256"], "donors": len(rows),
                           "carrier_peaks": len(mz), "stage1_peaks": 24, "usage": scope.report()})


class AnalogBank:
    """Only admitted training structures, raw carrier evidence and lookup arrays."""

    def __init__(self, root: Path, cohort: str, *, verify: bool = True):
        self.root = root
        meta = json.loads((root / META).read_text())
        if meta["config"]["format"] != FORMAT or meta["config"]["cohort"] != cohort:
            raise ValueError("writer analog bank has a different cohort")
        files = {*[f"{name}.npy" for name in (*CARRIER, *TOKENS, *INDEX, *NORM)], "vocab.json"}
        if set(meta["outputs"]) != files:
            raise ValueError("unexpected donor payload inventory")
        if verify:
            for name in sorted(files):
                if receipt.file_digest(root / name) != meta["outputs"][name]:
                    raise ValueError(f"invalid writer analog file {name}")
        self.arrays = {name: _load(root, name) for name in (*CARRIER, *TOKENS, *INDEX, *NORM)}
        dropped = ~self.arrays["clean_lib"]
        if (self.arrays["m_key"][dropped].any() or self.arrays["m_formula"][dropped].any()
                or np.diff(self.arrays["m_sp"])[dropped].any() or self.arrays["m_mass"][dropped].any()
                or self.arrays["m_e180"][dropped].any()):
            raise ValueError("analog bank exposes excluded donor metadata")
        self.vocab = Vocab(tuple(json.loads((root / "vocab.json").read_text())["tokens"]))
        self.pack = SimpleNamespace(**{k: self.arrays[k] for k in ("m_sp", "sp_off", "sp_tok", "m_formula")})

    def context(self, spectra):
        """Read the query store's own adduct vocabulary, never the donor store's ordinals."""
        return SimpleNamespace(adduct_carrier=adduct_carrier_table(spectra.adducts.names),
                               **{k: self.arrays[k] for k in ("cc_off", "cc_mz", "cc_w", "m_mass")})

    def retrieve(self, acquired: Acquired, scans: list[np.ndarray], adduct_names: list[str],
                 *, threads: int) -> tuple[np.ndarray, np.ndarray]:
        from numba import set_num_threads

        from scripts.aligned.build_analog_store_v4_clean import _pack_eval_queries, _query_batch_clean

        carrier = adduct_carrier_table(adduct_names)
        packed = []
        for bag in scans:
            samples = []
            for r in bag[:9]:
                a, b = acquired.peak_off[r:r + 2]
                if b > a:
                    samples.append((int(carrier[acquired.s_adduct[r]]), acquired.p_mz[a:b], acquired.p_w[a:b],
                                    float(acquired.s_pmz[r])))
            packed.append(samples)
        import numba

        arrays = self.arrays
        n_threads = max(1, min(int(threads), int(numba.config.NUMBA_NUM_THREADS)))
        set_num_threads(n_threads)
        ids, sims = _query_batch_clean(
            *_pack_eval_queries(packed, max_s1=32), np.zeros(len(scans), np.uint64),
            *(arrays[k] for k in (*INDEX, *NORM, "m_mass", "m_key", "m_e180")), False, 256, 16, n_threads,
        )
        found = ids[ids >= 0]
        if not arrays["clean_lib"][found].all():
            raise ValueError("retrieval returned a donor outside the guarded bank")
        return ids, sims


def acquired_bags(spectra, scans: list[list[int]], vocab: Vocab) -> tuple[Acquired, list[np.ndarray]]:
    """Use the writer's native peak transform on live, ordered scan bags."""
    if any(any(not 0 <= i < len(spectra.adduct_id) for i in scan) for scan in scans):
        raise ValueError("physical spectrum row outside the live store")
    known = [[i for i in scan if spectra.adduct_id[i] >= 0] for scan in scans]
    flat = np.unique(np.array([i for scan in known for i in scan], dtype=np.int64))
    return Acquired.of(spectra, flat, vocab, peaks=PEAKS_LOSSLESS), [
        np.searchsorted(flat, np.asarray(scan, dtype=np.int64)) for scan in known
    ]


def parity(pack: Path, source: Path, root: Path, spectra: Path, route: Path, out: Path, threads: int) -> None:
    """Reproduce historical donor picks from scan evidence without supplying query keys."""
    import polars as pl

    from casmi import usage
    from casmi.spectra import SpectrumStore
    from scripts.aligned.score_analog_panels import _load_analog_map

    cohort = json.loads((pack / "fit_guard.json").read_text())["cohort_sha256"]
    start = time.monotonic()
    with usage.Scope() as scope:
        analog = AnalogBank(root, cohort)
        spec = SpectrumStore(spectra)
        q = pl.read_parquet(route, columns=["qid", "spectra"])
        qids, scanned = q["qid"].to_list(), q["spectra"].to_list()
        acquired, mapped = acquired_bags(spec, scanned, analog.vocab)
        verify_s = time.monotonic() - start
        ids, sims = analog.retrieve(acquired, mapped, spec.adducts.names, threads=threads)
        retrieval_s = time.monotonic() - start - verify_s
        table = pl.read_parquet(pack / "queries.parquet").filter(pl.col("set") == "eval")
        p2s = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id"]).to_series().to_numpy()
        by_scan = {tuple(p2s[np.asarray(rows[:9], dtype=np.int64)]): qid
                   for qid, rows in table.select("qid", "spectra").iter_rows() if rows}
        old = _load_analog_map(source, "eval")
        expected = [old[by_scan[tuple(i for i in rows if spec.adduct_id[i] >= 0)[:9]]] for rows in scanned]
        ref_ids, ref_sims = (np.stack(xs) for xs in zip(*expected, strict=True))
        same = (ids == ref_ids).all(axis=1)
        metrics = {"queries": len(qids), "identical_16": int(same.sum()),
                   "identical_top4": int((ids[:, :4] == ref_ids[:, :4]).all(axis=1).sum()),
                   "max_sim_delta_identical_rows": float(np.abs(sims[same] - ref_sims[same]).max(initial=0.)),
                   "scope": scope.report(), "verify_acquire_s": verify_s, "retrieval_s": retrieval_s}
        out.mkdir(parents=True)
        pl.DataFrame({"qid": qids, "nb_mol": ids.tolist(), "sim_frag": sims[:, :, 0].tolist(),
                      "sim_loss": sims[:, :, 1].tolist()}).write_parquet(out / "neighbors.parquet")
    result = receipt.receipt({"bank": root / META, "route": route, "reference": source / "eval_analogs/eval.parquet"},
                             metrics)
    result["outputs"] = {"neighbors.parquet": receipt.file_digest(out / "neighbors.parquet")}
    receipt.write(out / "parity.json", result)
    print(metrics, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for cmd, paths in (("build", ("pack", "source", "out")),
                       ("parity", ("pack", "source", "root", "spectra", "route", "out"))):
        mode = sub.add_parser(cmd)
        for path in paths:
            mode.add_argument(f"--{path}", type=Path, required=True)
        if cmd == "parity":
            mode.add_argument("--threads", type=int, required=True)
    kwargs = vars(parser.parse_args())
    mode = kwargs.pop("mode")
    (build if mode == "build" else parity)(**kwargs)


if __name__ == "__main__":
    main()
