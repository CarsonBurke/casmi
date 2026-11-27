"""Extend the frozen measured prompts with native donor-side reverse coverage."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest

FORMAT = "c3-blind-measured-context-v2-v1"


def stage(data: Path, prompts: Path, release: Path, admission: Path, out: Path) -> None:
    from casmi.aligned.analog_store import adduct_carrier_table, fill_decoy_absent
    from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired
    from casmi.aligned.writer import ABSENT
    from casmi.aligned.writer_synth import RELEASE_V4, open_admitted_writer
    from casmi.chem import ELEMENT_MASSES
    from casmi.spectra import SpectrumStore
    from scripts.aligned.build_analog_store_v4_clean import MAX_CC_PEAKS, _build_cc_chunk
    from scripts.editsearch.c3_evolve import _sealed_directory
    from scripts.editsearch.c3_mixed_held import open_context
    from scripts.editsearch.c3_neural_writer import BASE, PARENTS, _signed

    fit = open_admitted_writer(release, admission)
    if fit["manifest"]["format"] != RELEASE_V4:
        raise ValueError("Context v2 projection requires the admitted v4 writer")
    prompt = _signed(prompts, "prompts.json")
    parents, context = data / PARENTS, data / BASE
    p = require_digest(parents / "meta.json", prompt["inputs"]["parents"])
    c = require_digest(context / "context.json", prompt["inputs"]["context"])
    parent = read_json(p)
    guard = read_json(fit["fit_guard"])["inputs"]["v3_copy_closure"]
    if (parent["config"]["copy_closure"] != guard or parent["inputs"]["base"] != receipt.file_digest(c)
            or parent["inputs"]["c3"] != receipt.file_digest(fit["c3"])):
        raise ValueError("V4 prompt projection must retain the exact physical copy embargo")
    physical = parent["config"]["physical_measured"]["stores"]["reference_store"]["files"]
    library = data / "library/spectra_store"
    for name in ("meta.parquet", "adducts.txt", "peak_off.npy", "mz.npy", "intensity.npy", "ce.npy"):
        require_digest(library / name, physical[name])
    if physical["adducts.txt"] != prompt["inputs"]["adducts"]:
        raise ValueError("Measured reference carriers use a different adduct vocabulary")

    qids = pl.read_parquet(prompts / "requests.parquet", columns=["qid"])["qid"].to_numpy()
    old = open_context(parents, context, "measured")
    pos = np.searchsorted(old["qids"], qids)
    if (pos >= len(old["qids"])).any() or not np.array_equal(old["qids"][pos], qids):
        raise ValueError("Prompt query rows drifted from the guarded donor order")
    rows = old["lib_rows"][pos]
    keep = rows >= 0
    with np.load(prompts / "prompts.npz", allow_pickle=False) as f:
        q = {name: f[name] for name in ("formula", "c_formula", "p_slot", "p_mz", "p_w", "s_adduct", "c_feat")}
        tokens = f["c_tok"]
    if (not np.array_equal(tokens, old["c_tok"][pos]) or not np.array_equal(q["c_formula"], old["c_formula"][pos])
            or not np.array_equal(keep, (tokens != prompt["config"]["context_config"]["pad"]).any(-1))):
        raise ValueError("Frozen token slots disagree with exact measured donor rows")
    del old

    donors = np.unique(rows[keep])
    sp = SpectrumStore(library)
    acquired = Acquired.of(sp, donors, None, peaks=PEAKS_LOSSLESS)
    vocab = adduct_carrier_table(sp.adducts.names)
    indices = np.arange(len(donors), dtype=np.int64)
    counts, mz, weight = _build_cc_chunk(indices, np.arange(len(donors) + 1, dtype=np.int64), indices,
                                        acquired.s_adduct, vocab, acquired.peak_off, acquired.p_mz, acquired.p_w,
                                        MAX_CC_PEAKS)
    offsets = np.r_[0, counts.cumsum()]
    donor_pos = np.where(keep, np.searchsorted(donors, rows), -1)
    masses = q["formula"].astype(np.float64) @ ELEMENT_MASSES
    donor_mass = q["c_formula"].astype(np.float64) @ ELEMENT_MASSES
    present = q["p_slot"] != ABSENT
    n_peaks = present.sum(1)
    if not np.array_equal(present, np.arange(present.shape[1]) < n_peaks[:, None]):
        raise ValueError("Native reverse matching requires the frozen active peak prefix")
    absent = np.zeros(rows.shape, np.float32)
    for i, n in enumerate(n_peaks):
        fill_decoy_absent(i, i, n, q["p_slot"], q["p_mz"], q["s_adduct"], vocab, masses[i],
                          donor_pos[i], donor_mass[i], offsets, mz, weight, absent)
    features = np.concatenate((q["c_feat"], absent[..., None], np.zeros_like(absent[..., None])), axis=-1)
    if not np.isfinite(features).all() or not ((absent >= 0) & (absent <= 1)).all():
        raise ValueError("Invalid reverse carrier coverage")

    with _sealed_directory(out) as dest:
        payload = dest / "c_feat.npy"
        np.save(payload, features, allow_pickle=False)
        cfg = {"format": FORMAT, "prompt_rows": len(qids), "donor_rows": len(donors),
               "slots": int(keep.sum()), "nonzero_absent": int(np.count_nonzero(absent)), "physical": physical}
        seal = receipt.receipt({"prompts": prompts / "prompts.json", "release": release, "admission": admission,
                                "parents": p}, cfg)
        receipt.write(dest / "features.json", seal | {"outputs": {payload.name: receipt.file_digest(payload)}})
    print({key: val for key, val in cfg.items() if key != "physical"}, flush=True)


def project(prompt: dict, prompts: Path, release: Path, admission: Path, sidecar: Path) -> None:
    seal = read_json(sidecar)
    bindings = {"prompts": prompts / "prompts.json", "release": release, "admission": admission}
    if (seal["config"]["format"] != FORMAT
            or any(receipt.file_digest(path) != seal["inputs"][key] for key, path in bindings.items())):
        raise ValueError("Context v2 features have a different prompt or admitted checkpoint")
    c_feat = np.load(require_digest(sidecar.with_name("c_feat.npy"), seal["outputs"]["c_feat.npy"]), allow_pickle=False)
    base = prompt["c_feat"]
    if (c_feat.shape != (*base.shape[:-1], 6) or not np.array_equal(c_feat[..., :4], base)
            or c_feat[..., 5].any() or "p_w" not in prompt):
        raise ValueError("Context v2 projection changed frozen measured evidence")
    prompt["c_feat"] = c_feat


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("data", "prompts", "release", "admission", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    stage(**vars(parser.parse_args()))
