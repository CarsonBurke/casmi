"""Project public evidence onto the globally censored historical candidate menus."""

from __future__ import annotations

import json

import numpy as np

from casmi import oof_folds, usage
from casmi.structure import graph
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_live_inputs, transfer_prior, transfer_prior_issue
from scripts.discovery import transfer_prior_lookup as lookup
from scripts.discovery.refit_model_data import require

IDENT = "0f286bbc564f9648f3be2cf00746ab0fd00ba136266fbd5bc3f79726a6320b97"


def mapping():
    doc = json.loads(lookup.MASK.read_bytes())
    for name, value in (
        ("key.npy", doc["sha256"]["isomers/key.npy"]),
        ("key_rows.npy", doc["sha256"]["isomers/key_rows.npy"]),
        ("ident.npy", IDENT),
    ):
        require(data.digest(lookup.ISO / name) == value, "changed catalogue key relation")
    return tuple(np.load(lookup.ISO / f"{name}.npy", mmap_mode="r") for name in ("key_rows", "key", "ident"))


def matches(keys, words):
    """Stream the existing 14-byte index. Return (query key position, source position)."""
    require(
        keys.dtype == words.dtype == np.dtype("S14")
        and keys.ndim == words.ndim == 1
        and (keys[1:] > keys[:-1]).all(),
        "invalid public metric key index",
    )
    ht = oof_folds._build_ik14_ht(keys.view(np.uint8).reshape(-1, 14))
    numbers = np.arange(1, len(keys) + 1, dtype=np.uint64)
    parts = []
    for start in range(0, len(words), lookup.BLOCK):
        block = words[start : start + lookup.BLOCK].view(np.uint8).reshape(-1, 14)
        ids = oof_folds._lookup_ik14_ht(block, *ht, numbers)
        ii = np.flatnonzero(ids)
        parts.append((ids[ii].astype(np.int64) - 1, ii + start))
    bins, rows = (np.concatenate(piece) for piece in zip(*parts, strict=True))
    require(np.array_equal(keys[bins], words[rows]), "inexact public key")
    return bins, rows


def resolve(words, literal, key_rows, metric_keys, ident, blocked):
    """Exact literal or stored metric-key witnesses only. Reject any ambiguous representative."""
    keys, index = np.unique(words, return_inverse=True)
    index = index.ravel()
    require(
        words.shape == literal.shape == index.shape
        and literal.dtype.kind == "i"
        and np.all(literal >= -1)
        and all(len(key) == 14 for key in keys),
        "bad physical correspondence",
    )
    by_name = (literal >= 0) & (literal < len(ident))
    sparse_bins, rows = matches(keys, metric_keys)
    bins = np.r_[index[by_name], sparse_bins]
    physical = np.r_[literal[by_name], key_rows[rows]].astype(np.int64)
    reps = ident[physical].astype(np.int64)
    require(np.array_equal(ident[reps], reps), "not a representative")
    for left, right in lookup.EXCEPTIONS:
        reps[reps == right] = left
    lo, hi = np.full(len(keys), len(ident)), np.full(len(keys), -1)
    np.minimum.at(lo, bins, reps)
    np.maximum.at(hi, bins, reps)
    censored = np.zeros(len(keys), bool)
    np.logical_or.at(censored, bins, np.isin(physical, blocked) | np.isin(reps, blocked))
    supported = (lo == hi) & ~censored
    take = np.where(supported, lo, -1)[index]
    stats = dict(
        distinct=len(keys),
        literal=int(by_name.sum()),
        sparse=int(len(sparse_bins)),
        unknown=int((hi < 0).sum()),
        ambiguous=int((hi > lo).sum()),
        censored=int(censored.sum()),
        mapped=int((take >= 0).sum()),
    )
    return take, stats


def main():
    proof = transfer_prior.binding("historical")
    menu = rel_live_inputs.load(proof["menu"])
    source = lookup.index(masked=True)
    _, owners, tab = rel_live_inputs.source.offers()
    require(
        np.array_equal(owners, menu.owner)
        and np.array_equal(tab["mk"].to_numpy(), menu.keys)
        and tab["mk"].str.contains("^[A-Z]{14}$").all(),
        "changed historical keys",
    )
    matched = graph.graph_cache().found(tab["smiles"])
    literal = (
        tab.select("smiles")
        .join(matched, on="smiles", how="left", validate="m:1", maintain_order="left")["row"]
        .cast(int)
        .fill_null(-1)
        .to_numpy()
    )
    addresses, checks = resolve(menu.keys.astype("S14"), literal, *mapping(), source.blocked)
    print(checks, flush=True)
    selected = menu.selected()
    valid = selected >= 0
    sid = np.where(valid, addresses[selected.clip(min=0)], -1)
    packed = source.packed(sid)
    require(
        np.array_equal(packed[:, ::-1], source.packed(sid[:, ::-1]))
        and np.array_equal(packed, source.packed(sid.copy()))
        and not packed[sid == -1].any(),
        "historical leakage",
    )
    transfer_prior_issue.publish(
        proof,
        packed,
        valid,
        **checks,
        alignment=data.sha(selected),
        ordered_rows=data.sha(sid),
        nonzero=int(packed.any(-1).sum()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        main()
    print(usage.process(), scope.report())
