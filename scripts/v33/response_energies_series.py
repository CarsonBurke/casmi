"""Align the signed original and extra ion tapes with disjoint owner and channel groups."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from scripts.v33 import response_energies_inputs as data
from scripts.v33 import response_energies_model as model
from scripts.v33 import response_physics_inputs as src


@dataclass(frozen=True)
class Tape:
    obs: np.ndarray
    g: np.ndarray
    off: np.ndarray
    mz: np.ndarray


@dataclass(frozen=True)
class Series:
    groups: pl.DataFrame
    index: np.ndarray
    ce: np.ndarray
    off: np.ndarray
    selected: np.ndarray


def arrange(table):
    """Group exact channels, then duplicate each group over independent owner acquisitions."""
    pick = table["selected"].to_numpy()
    source = np.where(pick, pick.cumsum() - 1, pick.sum() + (~pick).cumsum() - 1)
    keys = ["pair", *data.CHANNEL]
    # Resolve ties between e.g. 10+30 and 20 by full vector, never by acquisition or label.
    doses = {f"level{i}": pl.col("ce").list.get(i) for i in range(6)}
    sorted_rows = table.with_columns(pl.Series("source", source), **doses).sort(*keys, "energy", *doses)
    groups = sorted_rows.group_by(*keys, maintain_order=True).agg(
        pl.len().alias("conditions"),
        *(pl.col(k).first() for k in ("fold", "component", "similarity", "same_channel")),
        *(pl.col(k).any() for k in ("selected", "stepped", "guard_target", "distinct_mean")),
    )
    sizes = groups["conditions"].to_numpy().astype(np.int64)
    counts = np.repeat(sizes, 2)
    off = np.r_[0, np.cumsum(counts)]
    side = np.repeat(np.arange(len(counts)) % 2, counts)
    row = np.arange(off[-1]) + np.repeat(np.repeat(np.r_[0, np.cumsum(sizes[:-1])], 2) - off[:-1], counts)
    index = 2 * sorted_rows["source"].to_numpy()[row] + side
    require(
        np.array_equal(np.sort(index), np.arange(2 * len(table)))
        and groups["selected"].sum() == pick.sum()
        and groups.filter("selected")["same_channel"].all(),
        "missing channel or scan",
    )
    ce = sorted_rows["ce"].list.to_array(6).to_numpy()[row]
    return Series(groups, index, ce, off, sorted_rows["selected"].to_numpy()[row])


def load(root, receipt, key):
    f = key + ".npy"
    return np.load(data.checked(root / f, receipt["files"][f]), mmap_mode="r", allow_pickle=False)


def original(table):
    """Only index authenticated, approved rows. No owner table, labels or alternate targets."""
    anchors = table.filter("selected")
    ids, _ = data.arrays(anchors)
    scans = np.repeat(2 * anchors["pair"].to_numpy().astype(np.int64), 2) + np.arange(len(ids)) % 2
    parent = json.loads(data.checked(data.RESPONSE / "receipt.json", data.PARENT).read_bytes())
    root = json.loads(data.checked(data.ORIGINAL / "receipt.json", data.TRAINING).read_bytes())
    require(
        root["response"] == data.PARENT
        and root["inputs"]["offset_file"] == parent["files"]["off.npy"]
        and root["candidate_order"] == ["x", "y"]
        and tuple(root["obs_channels"]) == model.pc.OBS
        and tuple(root["global_channels"]) == model.pc.GLOBAL,
        "unexpected original inputs",
    )
    peaks = src.observations(src.PackedSpectra.load(src.SPECTRA), ids)
    off = load(data.RESPONSE, parent, "off")
    counts = off[scans + 1] - off[scans]
    slots = np.arange(len(peaks.mz)) + np.repeat(off[scans] - peaks.off[:-1], counts)
    require(
        np.array_equal(counts, np.diff(peaks.off))
        and np.array_equal(load(data.RESPONSE, parent, "q")[slots], peaks.context),
        "changed original slots",
    )
    return Tape(
        load(data.ORIGINAL, root, "obs")[slots],
        load(data.ORIGINAL, root, "global")[scans],
        peaks.off,
        peaks.mz,
    )


def addition(args, table):
    path = data.TARGET / args.role
    meta = json.loads(data.checked(path / "receipt.json", args.projection).read_bytes())
    ids, rows = data.arrays(table.filter(~pl.col("selected")))
    require(
        meta["schema"] == data.SCHEMA
        and meta["role"] == args.role
        and meta["cohort"] == args.cohort
        and meta["training"] == data.TRAINING
        and meta["seal"] == args.seal
        and meta["adapter"] == data.sha(Path(__file__).with_name("response_energies_projection.py"))
        and meta["reader"] == data.sha(data.__file__)
        and meta["inputs"]["ids"] == src.digest(ids)
        and meta["inputs"]["rows"] == src.digest(rows)
        and meta["candidate_order"] == ["x", "y"]
        and tuple(meta["obs_channels"]) == model.pc.OBS
        and tuple(meta["global_channels"]) == model.pc.GLOBAL,
        "energy projection mismatch",
    )
    tape = Tape(*(load(path, meta, key) for key in ("obs", "global", "off", "mz")))
    require(
        len(tape.g) == len(ids)
        and tape.off.shape == (len(ids) + 1,)
        and tape.off[0] == 0
        and (np.diff(tape.off) >= 0).all()
        and tape.off[-1] == len(tape.mz) == len(tape.obs),
        "energy layouts changed",
    )
    return tape


def take(old, new, ids):
    """Interleave a bounded set of original and new queries. Never copy both entire tapes."""
    anchor = ids < len(old.g)
    local = np.where(anchor, ids, ids - len(old.g))
    counts = np.empty(len(ids), np.int64)
    g = np.empty((len(ids), 2, 4), np.float32)
    for tape, mask in ((old, anchor), (new, ~anchor)):
        q = local[mask]
        g[mask] = tape.g[q]
        counts[mask] = tape.off[q + 1] - tape.off[q]
    off = np.r_[0, np.cumsum(counts)]
    owner = np.repeat(np.arange(len(ids)), counts)
    pos = np.arange(off[-1]) - off[owner]
    mz = np.empty(len(pos), float)
    obs = np.empty((len(mz), 2, 16), np.float32)
    for tape, mask in ((old, anchor[owner]), (new, ~anchor[owner])):
        ix = tape.off[local[owner[mask]]] + pos[mask]
        mz[mask], obs[mask] = tape.mz[ix], tape.obs[ix]
    return obs, g, off, mz


def extract(series, old, new, block=384):
    """Verify exact odd symmetry and group isolation on one independent owner per chunk."""
    n = len(series.off) - 1
    for start in range(0, n, block):
        stop = min(start + block, n)
        sl = slice(series.off[start], series.off[stop])
        off = series.off[start : stop + 1] - sl.start
        obs, g, peaks, mz = take(old, new, series.index[sl])
        z = model.features(obs, g, peaks, mz, series.ce[sl], off)
        if start == 0:
            grouped = np.empty((n, z.grouped.shape[1]), float)
            scans = np.empty((len(series.ce), z.scans.shape[1]), float)
            names = z.names
        count = off[1]
        ions = peaks[count]
        swapped = model.features(
            obs[:ions, ::-1], g[:count, ::-1], peaks[: count + 1], mz[:ions], series.ce[sl][:count], off[:2]
        )
        require(
            swapped.names == z.names == names
            and np.array_equal(swapped.scans, -z.scans[:count])
            and np.allclose(swapped.grouped, -z.grouped[:1], rtol=0, atol=1e-12),
            "order or group dependence",
        )
        grouped[start:stop] = z.grouped
        scans[sl] = z.scans
    return model.Evidence(names, scans, grouped, z.dose_width)
