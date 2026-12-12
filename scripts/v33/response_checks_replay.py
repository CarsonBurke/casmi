"""Rebuild the V34 held features with no second spectrum or original position in the scorer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import random_access, release_random
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MolStore, mol_cache
from casmi.retrieval import reflib_v2 as lib
from scripts.v33 import ion_direction_paths as paths
from scripts.v33 import response_checks_run as audit
from scripts.v33.ion_teacher_features import observations

MASKS = "5891f7cbd9b1f9b0963bc61aba4b763d5e882d7450ab7d92aefcb7ecac9c4035"


def packed(sp, ids, slot):
    """Admit one physical scan per case. The companion slot has no peak or acquisition."""
    start, stop = sp.off[ids], sp.off[ids + 1]
    lengths = stop - start
    local = 2 * np.arange(len(ids)) + slot
    size = np.zeros(2 * len(ids), np.int64)
    size[local] = lengths
    take = np.repeat(start - (np.cumsum(lengths) - lengths), lengths) + np.arange(lengths.sum())
    fields = {}
    for name in ("charge", "precursor_mz", "carrier_mass", "carrier_h", "ce"):
        v = getattr(sp, name)[ids]
        anon = np.zeros((len(size), *v.shape[1:]), v.dtype)
        anon[local] = v
        fields[name] = anon
    return PackedSpectra(
        mz=sp.mz[take],
        w=sp.w[take],
        off=np.r_[0, np.cumsum(size)],
        kept=np.ones(len(size), bool),
        adduct_id=None,
        lib_id=None,
        domain_id=None,
        feat=None,
        **fields,
    )


def local(store, graphs, inputs):
    # No pair ID, scan ID, label, alternate acquisition or saved features.
    ids = np.arange(len(graphs), dtype=np.int64)
    peaks = observations(inputs, ids)
    values = paths.pathways(store, graphs, inputs, ids, peaks)
    return values, peaks.context, peaks.off


def match(issued, ix, slot, reverse, values, context, off):
    source = issued["off"]
    peaks = 0
    for i, q in enumerate(ix):
        j = 2 * i + slot[i]
        a, b = off[j : j + 2]
        require(off[2 * i] == a and off[2 * i + 2] == b, "nonempty companion")
        cand = values[a:b, ::-1] if reverse[i] else values[a:b]
        original = slice(source[q], source[q + 1])
        require(context[a:b].tobytes() == issued["q"][original].tobytes(), "context mismatch")
        require(cand.tobytes() == issued["x"][original].tobytes(), "evidence mismatch")
        peaks += int(b - a)
    return peaks


def replay(pairs, sp, issued):
    rng = np.random.default_rng(271831)
    ids = pairs.select("s", "t").to_numpy().ravel()
    graphs = pairs.select("row_x", "row_y").to_numpy()
    store = MolStore(mol_cache())
    test = np.flatnonzero(pairs["fold"].to_numpy() == 0)
    for col in (sp.mz, sp.w, sp.off):
        random_access(col)
    counts = np.zeros((2, 2), np.int64)
    total = 0
    for side in range(2):
        order = rng.permutation(test)
        for j in range(0, len(order), 256):
            idx = order[j : j + 256]
            slot = rng.integers(0, 2, len(idx))
            reverse = rng.integers(0, 2, len(idx)).astype(bool)
            np.add.at(counts, (slot, reverse.astype(int)), 1)
            ix = 2 * idx + side
            inputs = packed(sp, ids[ix], slot)
            selected = graphs[idx].copy()
            selected[reverse] = selected[reverse, ::-1]
            total += match(issued, ix, slot, reverse, *local(store, selected.ravel(), inputs))
    release_random()
    expected = int(np.diff(issued["off"]).reshape(-1, 2)[test].sum())
    require(total == expected and int(counts.sum()) == 2 * len(test), "missing held query")
    return {"peaks": total, "scans": 2 * len(test), "slot_by_reversal": counts.tolist()}


def target_access(y, off, held):
    """This is a deliberately forbidden control. The target file must stay outside prediction."""
    exclusive = np.r_[0, np.cumsum(y != 2)]
    known = np.diff(exclusive[off]).reshape(-1, 2)[held] > 0
    return {
        "revealed": int(known.sum()),
        "both": int(known.all(1).sum()),
        "scans": int(known.size),
        "accuracy_with_ties": 0.5 + 0.5 * float(known.mean()),
    }


def selection(rows, sp):
    own = rows.select("pair", "mol_id").with_row_index("index").with_columns(side=pl.col("index") % 2)
    same = (
        pl.scan_parquet(audit.EPOCH / "scan_meta.parquet")
        .filter(pl.col("mol_id").is_in(own["mol_id"].implode()) & ~pl.col("lib").str.contains("multiplex"))
        .select("mol_id", "scan_id", "lib", "domain", "adduct")
        .collect()
        .join(own, on="mol_id", validate="m:1")
    )
    ids = same["scan_id"].to_numpy()
    x = sp.ce[ids]
    ce = np.where(np.isfinite(x) & (x > 0), x, 0.0)
    valid = (ce.max(1) > 0) & (sp.charge[ids] != 0) & (sp.domain_id[ids] >= 0) & (sp.adduct_id[ids] >= 0)
    same = same.with_columns(
        pl.Series("charge", sp.charge[ids]),
        pl.Series("domain_id", sp.domain_id[ids]),
        pl.Series("adduct_id", sp.adduct_id[ids]),
        *(pl.Series(f"e{i}", values) for i, values in enumerate(ce.T)),
        pl.Series("mean", ce.sum(1) / np.maximum(1, np.sum(ce > 0, axis=1))),
    ).filter(pl.Series(valid))
    keys = ["pair", "lib", "domain", "adduct", "charge", "domain_id", "adduct_id"] + [
        f"e{i}" for i in range(ce.shape[1])
    ]
    options = (
        same.group_by(keys)
        .agg(
            pl.col("scan_id").filter(pl.col("side") == 0).min().alias("s"),
            pl.col("scan_id").filter(pl.col("side") == 1).min().alias("t"),
            pl.col("mean").first(),
        )
        .drop_nulls(["s", "t"])
        .sort("pair", "s", "t")
        .group_by("pair", maintain_order=True)
        .agg(
            pl.len().alias("n"),
            pl.col("s", "t", "mean").first(),
            pl.col("mean").min().alias("low"),
            pl.col("mean").max().alias("high"),
        )
    )
    require(np.array_equal(options.select("s", "t").to_numpy().ravel(), rows["scan_id"]), "choice drift")
    return options


def summarize_choices(options, mask):
    z = options.filter(pl.Series(mask))
    varied = z.filter(pl.col("low") < pl.col("high"))
    return {
        "n": len(z),
        "choices": int((z["n"] > 1).sum()),
        "different_energy_means": len(varied),
        "minimum": int((varied["low"] == varied["mean"]).sum()),
        "maximum": int((varied["high"] == varied["mean"]).sum()),
        "median_energy": float(z["mean"].median()),
        "median_conditions": float(z["n"].median()),
    }


def copy_detail(rows, held, flagged, sp):
    root = audit.LIBRARY / "spectra_store"
    mz, intensity, off = (
        np.load(root / f"{name}.npy", mmap_mode="r") for name in ("mz", "intensity", "peak_off")
    )
    sid = rows["scan_id"].to_numpy()
    pmz, negative = sp.precursor_mz[sid], sp.charge[sid] < 0
    result = []
    for i in np.flatnonzero(held)[flagged]:
        for q in (2 * i, 2 * i + 1):
            diff = np.abs(pmz - pmz[q])
            ok = diff <= lib.COPY_PREC
            for delta in lib.COPY_ADDUCT_DELTAS_NEG if negative[q] else lib.COPY_ADDUCT_DELTAS_POS:
                ok |= np.abs(diff - delta) <= lib.COPY_ADDUCT_TOL
            pool = np.flatnonzero(ok & (negative == negative[q]) & ~np.repeat(held, 2))
            index = np.r_[q, pool]
            start = off[sid[index]]
            stop = off[sid[index] + 1]
            a = np.r_[0, np.cumsum(stop - start)].astype(np.int64)

            def gather(col, start=start, stop=stop):
                return np.concatenate([col[s:e] for s, e in zip(start, stop, strict=True)])

            bank = SimpleNamespace(
                precursor_mz=pmz[index],
                is_neg=negative[index],
                peak_off=a,
                peak_mz=gather(mz),
                peak_in=gather(intensity),
            )
            bank._sims = lib.Reflib._sims.__get__(bank)
            query = lib.prepare([lib.Scan(bank.peak_mz[: a[1]], bank.peak_in[: a[1]], pmz[q], negative[q])])
            ids = np.arange(1, len(index))
            match = ids[lib.is_query_copy_mask(bank, query, ids)]
            if len(match):
                full, frag, count = bank._sims(query, np.zeros(len(match), np.int64), match)
                for j, f, g, n in zip(match, full, frag, count, strict=True):
                    r = int(index[j])
                    result.append(
                        {
                            "delta": float(diff[r]),
                            "same_lib": rows["lib"][int(q)] == rows["lib"][r],
                            "same_adduct": rows["adduct"][int(q)] == rows["adduct"][r],
                            "full": float(f),
                            "frag": float(g),
                            "matched": int(n),
                            "n_query": int(a[1]),
                            "n_fit": int(a[j + 1] - a[j]),
                        }
                    )
    return result


def main():
    scope = usage.Scope()
    output = audit.DEST / "replay.json"
    require(not output.exists(), "existing report")
    pairs, rows, _ = audit.load()
    mask = pl.read_parquet(checked(audit.DEST / "held.parquet", MASKS))
    held = pairs["fold"].to_numpy() == 0
    near = held & (pairs["similarity"].to_numpy() >= 0.5)
    require(
        pairs.filter(held).select("s", "t", "row_x", "row_y").equals(mask.select("s", "t", "row_x", "row_y")),
        "mask order",
    )
    sp = PackedSpectra.load(audit.SPECTRA)
    source = json.loads(checked(audit.V34 / "receipt.json", audit.PROJECTION).read_bytes())
    require(receipt.file_digest(Path(paths.__file__))["sha256"] == source["sources"]["paths"], "path change")

    def recorded(key):
        return np.load(checked(audit.V34 / f"{key}.npy", source["files"][f"{key}.npy"]), mmap_mode="r")

    issued = {k: recorded(k) for k in ("off", "x", "q")}
    parity = replay(pairs, sp, issued)
    print("replay", parity, usage.process(), flush=True)
    copies = copy_detail(rows, held, mask["acquisition_copy"].to_numpy(), sp)
    print("copy detail", copies, flush=True)
    choices = selection(rows, sp)
    labels = recorded("y")
    strata = {
        key: {
            "target": target_access(labels, issued["off"], sel),
            "selection": summarize_choices(choices, sel),
        }
        for key, sel in (("held", held), ("near", near), ("fit", ~held))
    }
    report = {
        "projection": audit.PROJECTION,
        "masks": MASKS,
        "copy": copies,
        "parity": parity,
        "groups": strata,
        "source": receipt.file_digest(Path(__file__)),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(output, report)
    print(receipt.file_digest(output), report)


if __name__ == "__main__":
    main()
