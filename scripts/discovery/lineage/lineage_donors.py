"""Reissue the same analog queries under additional global donor masks.

Run as a script, using the frozen Writer source and its Numba module path.
Never runs a decoder. The output is private to this lineage audit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from lineage_core import MANIFEST, ROOT, check, filtered_index, occupied, same_context

from casmi import receipt, usage

# issue_blind is in another group, beside this one's (`casmi.lab.layout`).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "issue"))
from issue_blind import BUNDLE, REVISION, bound, prepare, read, runtime, verify

MEASURED = "c8603583226a8e8243d153bb390d90feebf406a16a98cfddc472b63de8da8698"


def replay(measured_sha=MEASURED):
    runtime()
    import torch
    from scripts.aligned.writer_v5_v4_analogs import INDEX, LIBRARY, AnalogIndex

    from casmi.aligned.analog_store import carrier_of_adduct
    from casmi.aligned.writer import config_of, context_len

    scope = usage.Scope()
    manifest = bound(BUNDLE / "manifest.json", MANIFEST)
    verify(manifest)
    measured = bound(ROOT / "measured.json", measured_sha)
    check(
        measured["bundle"] == MANIFEST and measured["arrays"] == receipt.file_digest(ROOT / "measured.npz"),
        "guard",
    )
    masks = np.load(ROOT / "measured.npz", allow_pickle=False)
    _, _, _, source, _, spectra, bank, donors, _, _, _, audit = prepare(manifest, True)
    check(audit["donors"] == 13488 and audit["scans_used"] == 2053, "original nominations")
    state = torch.load(BUNDLE / "fit/best.pt", map_location="cpu", mmap=True, weights_only=False)
    cfg = config_of(state["config"])
    del state
    path = BUNDLE / "analog"
    length = read(path, "m_canon_len")
    capacity = context_len(cfg.max_len)

    def slots(ids, scores):
        return occupied(ids, scores, length, capacity, cfg.context)

    original = slots(*[np.stack(field) for field in zip(*donors, strict=True)])
    # Reconstruct exactly the _acquire carrier tuple, reusing its acquired
    # and retained peak rows so no second spectrum transformation is needed.
    names = (BUNDLE / "raw/adducts.txt").read_text().split("\n")
    carriers = [carrier_of_adduct(name) for name in names]
    off = source.peak_off
    scans = [
        (carriers[source.s_adduct[i]], source.p_mz[a:b], source.p_w[a:b], source.s_pmz[i])
        for i, (a, b) in enumerate(zip(off[:-1], off[1:], strict=True))
    ]
    queries = [[scans[i] for i in q] for q in spectra]
    postings = tuple(read(path, x) for x in INDEX)
    library = tuple(read(path, x) for x in LIBRARY)
    counts, values = {}, {"original_id": original[0], "original_sim": original[1]}
    for name in ("near", "strict"):
        kept = masks["donor_" + name]
        check(kept.dtype == bool and not (kept & ~bank.clean_lib).any(), "owner resurrection")
        t0 = perf_counter()
        index = AnalogIndex(path, filtered_index(postings, kept), library, threads=audit["workers"])
        index.clean = kept
        ids, scores = index.retrieve(queries, owners=None)
        check(kept[ids[ids >= 0]].all(), "retained barred owner")
        selected = slots(ids, scores)
        identical = same_context(original, selected)
        counts[name] = {
            "members": int(kept.sum()),
            "occupied": int((selected[0] >= 0).sum()),
            "identical": int(identical.sum()),
            "elapsed": perf_counter() - t0,
        }
        values[name + "_id"], values[name + "_sim"] = selected
        print(name, counts[name], flush=True)
        del index
    target = ROOT / "donors.npz"
    np.savez_compressed(target, **values)
    receipt.write(
        ROOT / "donors.json",
        {
            "bundle": MANIFEST,
            "measured": measured_sha,
            "revision": REVISION,
            "capacity": capacity,
            "original": audit,
            "deleted": counts,
            "source": receipt.file_digest(Path(__file__)),
            "arrays": receipt.file_digest(target),
            "usage": scope.report(),
            "process": usage.process(),
        },
    )
    print(usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measured", default=MEASURED)
    replay(parser.parse_args().measured)
