"""Bind native W1 leading positions to distinct literals and old axis receipts."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage

from ..atom import atom_challenge_issue as challenge
from . import v13_domain_axis as axis
from .v13_domain_data import check, publish, sha

ROOT = Path("data/tmp/discovery_v13_domain_axis_20261212")
SOURCE = ROOT.parent / "inverse2_20261121"
PINS = {
    "token_sides/axis/axis.parquet": "ebaa5e6ca7b9e4c2a1e03c58f56a90fcb46dea5b10a4e7d8a5eeede4550540f0",
    "shortlist/roster.parquet": "20aaec26e4fff58ed4c90c4205b108020cad9ae9135c5e62ebd167b8a89b723e",
    "token_sides/shifts.npz": "4d3e51045fcbc520ea90a91caf767ab8a80f26dbe4a9e17f2a2d644327a7b2cd",
}
IDENTITY = {
    "addresses": "69219f4741efbdfcf8c92ae3a1c2dc13bc3d952081e70566991ce9fa4887ae71",
    "anchor": "7d35e8ebe6db535d19a6176398a786074323b5e85fb60bc2af65bed1d28840df",
    "slots": 12254,
}


def prepare():
    ROOT.mkdir(exist_ok=True)
    menu = challenge.axes()["w1"]
    layout = challenge.layout.data
    pos, price = layout.axes(menu)
    valid = pos >= 0
    anchor = np.where(valid, price.ravel()[pos], 0.0)
    identity = challenge.panel_identity(pos, anchor)
    assert identity == IDENTITY and pos.shape == (845, 15)
    owners, rows, idx, loc, shape = layout.inputs.literal(("smiles",))
    assert np.array_equal(menu.owners, owners) and np.array_equal(menu.sid[loc], idx)
    tab = np.full(shape, -1, np.int64)
    tab[loc] = np.arange(len(rows))
    selected = rows[tab.ravel()[pos[valid]]]
    keys = ["qid", "ik14"]
    paths = [check(SOURCE / k, v) for k, v in PINS.items()]
    cut = pl.col("qid").is_in(selected["qid"].unique().implode())
    legacy = pl.scan_parquet(paths[0]).filter(cut).select(*keys, "a_u_other").collect()
    source = pl.scan_parquet(paths[1]).filter(cut).select(*keys, "smiles").collect()
    assert source.select(keys).equals(legacy.select(keys))
    old = source.hstack(legacy.select("a_u_other"))
    ref = selected.join(old, on=keys + ["smiles"], how="left", maintain_order="left", validate="m:1")
    values = ref["a_u_other"].to_numpy()
    assert np.isfinite(values).sum() == 7429
    drawings = selected["smiles"].unique(maintain_order=True)
    names = drawings.to_frame().with_row_index("index")
    addr = selected.join(names, on="smiles", how="left", validate="m:1", maintain_order="left")[
        "index"
    ].to_numpy()
    assert len(drawings) == 12214 and drawings.gather(addr).equals(selected["smiles"])
    with np.load(paths[2], allow_pickle=False) as z:
        u = z["u_other"]
        assert (u == u[0]).all()
        vector = u[0].astype(np.float32)
    print(identity, len(drawings), flush=True)
    batches = axis.chunks(drawings, 4)
    path = ROOT / "batches.npz"
    np.savez(
        path,
        vector=vector,
        valid=valid,
        addr=addr,
        ref=values,
        counts=np.asarray([n for _, n in batches]),
        batches=np.stack([x.numpy() for x, _ in batches]),
    )
    return dict(
        panel_identity=identity,
        owners=challenge.sha(owners),
        code=sha(__file__),
        issuer=sha(challenge.__file__),
        tower=sha(axis.__file__),
        source=PINS,
        payload=sha(path),
        literals=len(drawings),
        batches=len(batches),
        bytes=path.stat().st_size,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        info = prepare()
    publish(ROOT / "pack.json", scope, **info)
