"""An independent conditional SMILES writer backed by admitted spectral neighbors.

Autoregressive counts are trained only on the guarded bank. This module never
loads owner outcomes. Each query has one spelling per already issued answer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, set_num_threads

from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as base
from scripts.discovery import choice_inputs
from scripts.discovery.choice_observations import slot_hash

BUNDLE = base.ROOT / "raw-v5-clean"
OUTPUT = base.ROOT / "leader_channel_writer.npz"
BINDING = base.ROOT / "leader_channel_writer.json"
INDEX = ("f_off", "f_mol", "f_mz", "f_val", "f_norm", "l_off", "l_mol", "l_mz", "l_val", "l_norm")
LIBRARY = ("lib_off", "lib_mz", "lib_qw", "lib_ent")
STEREO = re.compile(r"\[([CNOPS])@@?H?\]")


def spell(smiles, vocab):
    """Retain the emitted traversal and remove stereo lexical markers before tokenization."""
    text = STEREO.sub(r"\1", smiles).replace("@", "").replace("/", "").replace(chr(92), "")
    try:
        encoded = vocab.encode(text)
    except AssertionError:
        return None
    return encoded if encoded is not None and len(encoded) > 2 else None


def candidates(tab, reads, vocab):
    proposed = reads.select("smiles").with_row_index("wrow").rename({"smiles": "writer_text"})
    t = tab.select("wrow", "smiles").join(
        proposed, on="wrow", how="left", maintain_order="left", validate="m:1"
    )
    # The retained search representative wins on shared keys.
    text = t.select(pl.coalesce("smiles", "writer_text").alias("text"))["text"]
    require(not text.null_count(), "missing key spelling")
    distinct = text.unique(maintain_order=True)
    encoded = {s: spell(s, vocab) for s in distinct}
    arrays = [encoded[s] for s in text]
    lengths = np.array([len(a) if a is not None else 0 for a in arrays], np.int64)
    return np.r_[0, lengths.cumsum()], np.concatenate([a for a in arrays if a is not None]).astype(np.uint8)


@njit(cache=True)
def population(tok, ends, width):
    """One count table per suffix length. Leading empty history uses padding zero."""
    sizes = np.array([1, width, width * width, width**3])
    offsets = np.array([0, 1, 1 + width, 1 + width + width * width])
    totals = np.zeros(offsets[-1] + sizes[-1], np.int32)
    counts = np.zeros((len(totals), width), np.int32)
    for i in range(len(ends) - 1):
        start = ends[i]
        if start == ends[i + 1]:
            continue
        history = int(tok[start])
        for j in range(start + 1, ends[i + 1]):
            t = int(tok[j])
            for order in range(4):
                row = offsets[order] + history % sizes[order]
                counts[row, t] += 1
                totals[row] += 1
            history = (width * history + t) % sizes[-1]
    return counts, totals, sizes, offsets


@njit(cache=True)
def read_sequences(prior, ref, ref_off, rows, tok, ends, ids, weights):
    """Evaluate exactly one conditional law per owner, sharing suffix counts across candidates."""
    counts, totals, sizes, offsets = prior
    width = counts.shape[1]
    local = np.zeros((sizes[-1], width), np.float64)
    mass = np.zeros(sizes[-1], np.float64)
    tags = np.full(sizes[-1], -1, np.int32)
    scores = np.zeros((len(ends) - 1, 2), np.float64)
    for q in range(len(rows) - 1):
        for slot in range(ids.shape[1]):
            donor = ids[q, slot]
            weight = weights[q, slot]
            if donor < 0 or weight <= 0:
                continue
            history = int(ref[ref_off[donor]])
            for j in range(ref_off[donor] + 1, ref_off[donor + 1]):
                t = int(ref[j])
                if tags[history] != q:
                    local[history, :] = 0.0
                    mass[history] = 0.0
                    tags[history] = q
                local[history, t] += weight
                mass[history] += weight
                history = (history * width + t) % sizes[-1]
        for i in range(rows[q], rows[q + 1]):
            if ends[i] == ends[i + 1]:
                continue
            history = int(tok[ends[i]])
            for j in range(ends[i] + 1, ends[i + 1]):
                t = int(tok[j])
                p = (counts[0, t] + 0.5) / (totals[0] + 0.5 * (width - 2))
                for order in range(1, 4):
                    idx = offsets[order] + history % sizes[order]
                    p = (counts[idx, t] + 8.0 * p) / (totals[idx] + 8.0)
                rate = p
                if tags[history] == q:
                    rate = (local[history, t] + 4.0 * p) / (mass[history] + 4.0)
                scores[i, 0] += np.log(p)
                scores[i, 1] += np.log(rate)
                history = (history * width + t) % sizes[-1]
    return scores


def inputs():
    manifest = json.loads(checked(BUNDLE / "manifest.json", base.MANIFEST).read_bytes())
    audit = manifest["custody"]
    require(
        audit["retained_denied"] == audit["fit_identity_hits"] == 0 and manifest["n"] == 845,
        "unsafe projection",
    )

    def read(key):
        return checked(BUNDLE / key, manifest["files"][key]["sha256"])

    vocab = Vocab(tuple(json.loads(read("context/vocab.json").read_bytes())["tokens"]))

    def get(key):
        return np.load(read(key + ".npy"), mmap_mode="r", allow_pickle=False)

    bank = {
        k: get("analog/" + k)
        for k in (*INDEX, *LIBRARY, "m_mass", "m_e180", "clean_lib", "m_key", "adduct_carrier")
    }
    off, tok = get("context/sp_off"), get("context/sp_tok")
    clean = bank["clean_lib"]
    ready = np.diff(off) > 0
    require(
        len(off) == len(clean) + 1
        and off[0] == 0
        and off[-1] == len(tok)
        and clean.sum() == audit["kept_donors"]
        and (np.diff(off) >= 0).all()
        and not ready[~clean].any()
        and (tok[off[:-1][ready]] == vocab.bos).all()
        and (tok[off[1:][ready] - 1] == vocab.eos).all()
        and vocab.pad == 0
        and tok.min() > 0
        and tok.max() < len(vocab.tokens)
        and (tok == vocab.bos).sum() == ready.sum(),
        "unexpected donor tokens",
    )
    roster = pl.read_parquet(read("queries.parquet"))
    meta = pl.read_parquet(read("raw/meta.parquet"), columns=["precursor_mz", "adduct_id"])
    mz, intensity, peak = (get("raw/" + k) for k in ("mz", "intensity", "peak_off"))
    require(
        np.array_equal(roster["spectra"].explode(empty_as_null=False).to_numpy(), np.arange(len(meta)))
        and meta["adduct_id"].min() >= 0,
        "unexpected query scans",
    )
    raw = []
    for i, (pmz, adduct) in enumerate(meta.iter_rows()):
        lo, hi = peak[i], peak[i + 1]
        raw.append((bank["adduct_carrier"][adduct], mz[lo:hi].astype(np.float32), intensity[lo:hi], pmz))
    groups = [[raw[j] for j in bag] for bag in roster["spectra"].to_list()]
    return vocab, bank, tok, off, roster["molecule_id"].to_list(), groups


def retrieve(bank, groups, off, threads):
    from scripts.aligned.build_analog_store_v4_clean import _pack_eval_queries, _query_batch_clean

    q = _pack_eval_queries(groups, max_s1=32)
    ids, sim = _query_batch_clean(
        *q,
        np.zeros(len(groups), np.uint64),
        *[bank[n] for n in (*INDEX, *LIBRARY)],
        bank["m_mass"],
        bank["m_key"],
        bank["m_e180"],
        False,
        256,
        32,
        threads,
    )
    require(bank["clean_lib"][ids[ids >= 0]].all() and np.isfinite(sim).all(), "inadmissible neighbor")
    weight = np.square(sim.mean(axis=2, dtype=float))
    weight[(ids < 0) | (np.diff(off)[ids.clip(min=0)] == 0)] = 0.0
    return ids, weight


def main():
    require(not OUTPUT.exists() and not BINDING.exists(), "writer already measured")
    threads = min(grant(), 3)
    set_num_threads(threads)
    vocab, bank, ref, off, ordered, queries = inputs()
    ids, d, keys, tab, _ = choice_inputs.inputs()
    keys = keys[d.retain]
    starts = np.r_[0, np.cumsum(np.bincount(d.owner[d.retain]))]
    target = [base.opaque(uid) for uid in ids]
    require(len(set(ordered)) == len(ids) and set(ordered) == set(target), "wrong projection")
    lookup = {u: i for i, u in enumerate(ordered)}
    indices = np.array([lookup[u] for u in target])
    release = json.loads(checked(base.WRITER / "receipt.json", base.RELEASE).read_bytes())
    reads = pl.read_parquet(
        checked(base.WRITER / "offers.parquet", release["outputs"]["offers.parquet"]["sha256"]),
        columns=["smiles"],
    )
    ends, tok = candidates(tab, reads, vocab)
    require(tok.min() > 0 and tok.max() < len(vocab.tokens), "invalid candidate token")
    print("language inputs", len(ref), len(tok), int(np.count_nonzero(np.diff(ends) == 0)), flush=True)
    neighbors, w = retrieve(bank, queries, off, threads)
    print("neighbors", int((w > 0).sum()), flush=True)
    prior = population(ref, off, len(vocab.tokens))

    def run(index):
        return read_sequences(prior, ref, off, starts, tok, ends, neighbors[index], w[index])

    real = run(indices)
    ablated = run((indices + 1) % len(indices))
    require(
        np.array_equal(real[:, 0], ablated[:, 0]) and np.isfinite(real).all() and np.isfinite(ablated).all(),
        "changed population score",
    )
    n = np.maximum(np.diff(ends) - 1, 0)
    slots = slot_hash(tab["uid"], keys)
    with OUTPUT.open("xb") as f:
        np.savez(f, slots=slots, n=n, prior=real[:, 0], conditional=real[:, 1], rotated=ablated[:, 1])
    result = dict(
        projection=base.MANIFEST,
        writer=base.RELEASE,
        program=file_digest(Path(__file__)),
        output=file_digest(OUTPUT),
        slots=slots,
        reference_tokens=len(ref),
        query_tokens=len(tok),
        eligible_donors=int((np.diff(off) > 0).sum()),
        active_neighbors=int((w > 0).sum()),
        no_neighbors=int((w.sum(axis=1) == 0).sum()),
        answers=len(n),
        scored=int((n > 0).sum()),
        coverage={
            "search": int(((n > 0) & np.isfinite(d.base[d.retain])).sum()),
            "writer_only": int(((n > 0) & ~np.isfinite(d.base[d.retain])).sum()),
        },
        usage=process(),
    )
    with BINDING.open("x") as out:
        json.dump(result, out, indent=2)
    print(result, flush=True)


if __name__ == "__main__":
    main()
