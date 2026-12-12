"""Draw an outcome-independent sample of development search proposals outside the retained lists."""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import morgan_cache
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.inverse import fingerprint
from scripts.discovery import choice_inputs, choice_observations, common_e, shortlist
from scripts.discovery.inverse_live_inputs import ROOT
from scripts.discovery.refit_structure_build import _packed


def selection(owner, limit=128):
    require(len(owner) and np.all(np.diff(owner) >= 0), "unordered tail")
    groups = np.split(np.arange(len(owner)), np.flatnonzero(np.diff(owner)) + 1)
    rng = np.random.default_rng(20261211)
    return np.sort(np.concatenate([rng.permutation(group)[:limit] for group in groups]))


def data():
    ids, d, keys, tab, _ = choice_inputs.inputs()
    require(
        choice_observations.slot_hash(tab["uid"], keys[d.retain]) == common_e.SLOTS, "changed retained roster"
    )
    tail = shortlist.align(ids, d, keys)
    owner = d.owner[~d.retain]
    require(len(tail) == len(owner) == 395050, "changed tail roster")
    draw = selection(owner)
    tab = tail[draw].select("query_id", "mk", "smiles", "s_ret")
    oldsize = len(tail)
    del tail, ids, d, keys
    names = tab["smiles"].unique().sort()
    wide = fingerprint.fp_cache()
    overlay = fingerprint.FpCache(ROOT / "overlay" / wide.root.name)
    known = names.is_in(wide.found(names)["smiles"].implode()).to_numpy()
    extra = names.is_in(overlay.found(names)["smiles"].implode()).to_numpy() & ~known
    path = checked(
        choice_inputs.base.DATA / "tmp/v32_full_run_20261211/fp_cache_eval_1012_v13cond.npz",
        choice_observations.FP,
    )
    with np.load(path, allow_pickle=True) as z:
        wanted = set(names)
        archived = {s: i for i, s in enumerate(z["smiles"]) if s in wanted}
        source = np.array([archived.get(s, -1) for s in names])
        pending = names.filter(pl.Series((source < 0) & (known | extra)))
        base = morgan_cache()
        short_found = (source >= 0) | names.is_in(base.found(pending)["smiles"].implode()).to_numpy()
        available = short_found & (known | extra)
        unique = names.filter(pl.Series(available))
        rows = source[available]
        require(len(unique) > 0, "no available wide features")
        bits = np.empty((len(unique), 1152), np.uint8)
        bits[rows >= 0, :256] = z["fp_u8"][rows[rows >= 0]]
    for store, mask, block in (
        (base, rows < 0, slice(256)),
        (wide, known[available], slice(256, None)),
        (overlay, extra[available], slice(256, None)),
    ):
        if not mask.any():
            continue
        packed = np.empty((mask.sum(), 256 if store is base else 896), np.uint8)
        _packed(unique.filter(pl.Series(mask)), store, packed, store is not base)
        bits[mask, block] = packed
    require(
        not (bits[:, :256] & ~(bits[:, 256:512] | bits[:, 512:768])).any(), "unmatched fingerprint drawings"
    )
    issued = tab.with_row_index("idx").join(
        unique.to_frame().with_row_index("drawing"),
        on="smiles",
        how="inner",
        maintain_order="left",
        validate="m:1",
    )
    pos = draw[issued["idx"].to_numpy()]
    k = issued["mk"].to_numpy().astype("U14")
    metadata = dict(
        offered=oldsize,
        selected=len(tab),
        distinct=len(names),
        known_wide=int(known.sum()),
        known_short=int(short_found.sum()),
        overlay=int(extra.sum()),
        usable=len(issued),
        unique=len(unique),
        owners=len(np.unique(owner[pos])),
        slots=choice_observations.slot_hash(issued["query_id"], k),
    )
    return metadata, dict(
        bits=bits,
        drawing=issued["drawing"].to_numpy().astype(np.int64),
        owner=owner[pos],
        keys=k,
        spec2fp=issued["s_ret"].to_numpy(),
    )


def main():
    with usage.Scope() as scope:
        doc, arrays = data()
        path = ROOT / "tail.npz"
        with path.open("xb") as f:
            np.savez(f, **arrays)
    doc.update(
        issuer=common_e.sha(__file__),
        archive=choice_observations.FP,
        retained=common_e.SLOTS,
        sha256=common_e.sha(path),
        scope=scope.report(),
        usage=usage.process(),
        allow_promotion=False,
    )
    receipt = ROOT / "tail.json"
    with receipt.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(common_e.sha(receipt), doc)


if __name__ == "__main__":
    main()
