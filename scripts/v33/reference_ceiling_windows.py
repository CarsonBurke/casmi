"""Observable 10 ppm reference windows after provenance, copy and source filters."""

from __future__ import annotations

import json

import numpy as np
from numba import config, set_num_threads

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval import reflib_v2 as ref
from casmi.usage import process
from casmi.v32.input import load_test_bags
from casmi.v32.retrieval import bag_to_reflib_scans
from scripts.v33 import reference_ceiling as ceiling
from scripts.v33 import reference_ceiling_inventory as inv


def clean_source(lib):
    return np.array(["enveda" not in name.lower() and name != "clean_ext_v1" for name in lib.lib_names])[
        lib.spec_lib
    ]


def profile(qid, ref_keys, rows):
    """Repeated agreement requires distinct query scans and reference spectra."""
    unique = set(ref_keys)
    repeat = any(len(set(qid[ref_keys == k])) >= 2 and len(set(rows[ref_keys == k])) >= 2 for k in unique)
    return dict(any=bool(unique), ambiguous=len(unique) > 1, repeated=repeat)


def observe(lib, scans, allowed, source):
    q = ref.prepare(scans)
    qid, rows = [], []
    for i, s in enumerate(scans):
        window = lib.precursor_window(s.precursor_mz, s.is_neg, da=s.precursor_mz * ref.TOL_PPM * 1e-6)
        window = window[allowed[window]]
        rows.extend(window)
        qid.extend([i] * len(window))
    qid = np.asarray(qid, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    ids, reverse = np.unique(rows, return_inverse=True)
    copied = ref.is_query_copy_mask(lib, q, ids)[reverse]
    qid, rows = qid[~copied], rows[~copied]
    out = dict(copy_window=bool(copied.any()), window=bool(len(rows)))
    _, frag, matched = lib._sims(q, qid, rows)
    offers = {}
    for name, ok in (("all", np.ones(len(rows), bool)), ("independent", source[rows])):
        for cut in (70, 90):
            keep = (frag >= cut / 100) & (matched >= 4) & ok
            keys = lib.mol_metric_key[lib.spec_mol[rows[keep]]]
            suffix = f"{name}_{cut}"
            offers[suffix] = set(keys)
            for tag, present in profile(qid[keep], keys, rows[keep]).items():
                out[f"{tag}_{suffix}"] = present
    return out, offers


def run(lib, inputs, allowed, source, *, development):
    scans = [bag_to_reflib_scans(b) for b in inputs]
    records, proposals = zip(*(observe(lib, q, allowed, source) for q in scans), strict=True)
    labels = None
    if development:
        panel = inv.population(inv.DATA)
        labels = panel["v13_cls"].to_numpy()
        require([b.molecule_id for b in inputs] == panel["id"].to_list(), "alignment")
        for record, options, key in zip(records, proposals, panel["truth_key"], strict=True):
            for suffix, candidates in options.items():
                record[f"exact_{suffix}"] = key.encode() in candidates
    return ceiling.summary(records, ceiling.groups(scans, labels))


def main():
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    lib = inv.library()
    public = load_test_bags(checked(inv.DATA / "raw/competition/test.parquet", ceiling.VISIBLE))
    allowed = np.ones(lib.n_spec, bool)
    source = clean_source(lib)
    visible = run(lib, public, allowed, source, development=False)
    controls, blocked = inv.inputs()
    allowed[blocked] = False
    signed = run(lib, controls, allowed, source, development=True)
    out = dict(visible=visible, offline=signed, usage=process())
    print(visible["all"], signed["all"], process())
    inv.ROOT.mkdir(exist_ok=True)
    (inv.ROOT / "windows.json").write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
