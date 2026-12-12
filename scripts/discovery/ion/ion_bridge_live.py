"""Historical bridge projection on the fixed, exposed 845-owner physical menus.

load() has the same arrays as ion_bridge.load(role). Here sid is a local
drawing id on the historical sorted literal axis, NOT a catalogue id. Use
unique_sites() to gather matching site tensors. Rows of index refer to
rel_live_inputs.History.selected(), including zero for every padded slot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import ion_bridge_graph as graphs
from scripts.discovery import ion_bridge_issue as issuer
from scripts.discovery import ion_bridge_release as release
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_live_inputs as live
from scripts.discovery import rel_sites
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_ion_bridge_live_20261212")
HISTORY = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"
COUNT = 34387


def _binding():
    return dict(
        schema="casmi.discovery.ion-bridge-live.v1",
        role="historical",
        menu=HISTORY,
        slots=live.common_e.SLOTS,
        issuer=data.digest(__file__),
        source=data.digest(live.__file__),
        incidence=issuer._header("fit"),
        projection=release.FIT,
        allow_promotion=False,
    )


def _join(drawing, sites, chosen):
    keys, take = np.unique(drawing, return_index=True)
    require(
        np.array_equal(keys, np.arange(len(keys)))
        and len(drawing) == len(sites)
        and np.array_equal(sites[take][drawing], sites),
        "ambiguous historical drawing",
    )
    require(
        chosen.ndim == 2
        and chosen.dtype.kind == "i"
        and chosen.min() >= -1
        and np.array_equal(np.sort(chosen[chosen >= 0]), np.arange(len(drawing))),
        "misaligned position order",
    )
    sid = np.arange(-1, len(keys), dtype=np.int32)
    index = np.zeros(chosen.shape, np.int32)
    index[chosen >= 0] = drawing[chosen[chosen >= 0]] + 1
    table = np.zeros((len(sid), *sites.shape[1:]), sites.dtype)
    table[1:] = sites[take]
    return sid, index, table


def _physical():
    history = live.load(HISTORY)
    physical = live.inverse_live_issue.load()["pooled"]
    selected = history.selected()
    sid, index, table = _join(physical.drawing, history.sites, selected)
    require(
        len(sid) == COUNT + 1
        and index.shape == (845, 41)
        and np.array_equal(table[index][index > 0], history.sites[selected[index > 0]]),
        "different historical projection",
    )
    return sid, index, history.values, table, physical.drawing


def unique_sites():
    """The original historical sites, with a leading pad to align to bridge.index."""
    return _physical()[3]


def _reorder(groups, n):
    # Source reads keep physical cache row order. Reindex each variable-length
    # span into the immutable sorted literal axis before incidence matching.
    whole = np.zeros((n + 1, 24), np.uint8)
    lengths = np.zeros(n + 1, np.int32)
    require(
        np.array_equal(np.sort(np.concatenate([ids for ids, _ in groups])), np.arange(n)),
        "missing or duplicated drawing",
    )
    for ids, part in groups:
        whole[ids + 1] = part.whole
        lengths[ids + 1] = np.diff(part.cut_off)
    off = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    cuts = np.empty((off[-1], 24), np.uint8)
    masks = np.empty((off[-1], 2), np.uint64)
    for ids, part in groups:
        delta = off[ids + 1] - part.cut_off[:-1]
        place = np.repeat(delta, np.diff(part.cut_off)) + np.arange(len(part.cuts))
        cuts[place] = part.cuts
        masks[place] = part.mask
    return graphs.Inventory(whole, off, cuts, masks)


def _inventory(names, table):
    common = live.graph.graph_cache()
    overlay = live.graph.DrawnCache(live.ROOT / "overlay" / common.root.name)
    extra = graphs.addresses(overlay, names)
    appended = extra >= 0
    regular = np.flatnonzero(~appended)
    secondary = np.flatnonzero(appended)
    require(len(secondary) == 430, "changed signed overlay")
    main = graphs.addresses(common, names.gather(regular))
    require(np.all(main >= 0), "uncovered original drawings")
    groups = []
    stats = {}
    for ids, source, key, graph in (
        (regular, main, "shared", None),
        (secondary, extra[secondary], "overlay", overlay.columns()),
    ):
        order = np.argsort(source)
        physical = source[order]
        originals = ids[order]
        # Verify every historical attachment, including contraction order.
        checked = rel_sites.read(physical) if graph is None else rel_sites.encode(graph, physical)
        require(np.array_equal(checked, table[originals + 1]), "changed native site ordering")
        local = {}
        first = 0
        for part in graphs.parts(physical, names=names.gather(originals), graph=graph, stats=local):
            count = len(part.whole)
            groups.append((originals[first : first + count], part))
            first += count
        require(first == len(ids), "incomplete historical projection")
        stats[key] = local
    return _reorder(groups, len(names)), stats


def publish(scope):
    proof = _binding()
    target = ROOT / "projection"
    require(not target.exists() and not target.is_symlink(), "existing historical projection")
    sid, index, values, table, drawing = _physical()
    names = live.drawing_names(live.source.offers()[2]["smiles"].to_numpy(), drawing)
    inv, lookup = _inventory(names, table)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "issue"
        stage.mkdir()
        for name in ("whole", "cuts", "mask", "cut_off"):
            getattr(inv, name).tofile(stage / name)
        stats = issuer._align(stage, index, values, inv)
        stats.update(
            cuts=len(inv.cuts),
            disconnected=int(np.count_nonzero(inv.whole[:, 0])),
            max_atoms=int(inv.whole[:, 5].max()),
            max_cuts=int(np.diff(inv.cut_off).max()),
            merged=int(np.count_nonzero(inv.whole[:, 5] > 48)),
        )
        require(_binding() == proof, "changed historical producer")
        doc = dict(
            binding=proof,
            stats=stats,
            lookup=lookup,
            sid=data.sha(sid),
            index=data.sha(index),
            sites=data.sha(table),
            ions=data.sha(values),
            process=usage.process(),
            scope=scope.report(),
            files={p.name: data.digest(p) for p in stage.iterdir()},
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for item in stage.iterdir():
            item.chmod(0o444)
        stage.rename(target)
    print("published", data.digest(target / "receipt.json"), stats, lookup, usage.process())


def load():
    from scripts.discovery.ion_bridge_live_release import PIN

    path = ROOT / "projection"
    require(path.resolve() == path.absolute(), "noncanonical historical path")
    sid, index, values, table, _ = _physical()
    out = issuer._open(path, PIN, _binding(), sid, index, values)
    doc = json.loads((path / "receipt.json").read_text())
    require(
        doc["index"] == data.sha(index)
        and doc["sites"] == data.sha(table)
        and doc["ions"] == data.sha(values),
        "changed historical inputs",
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    with usage.Scope() as scope:
        if p.parse_args().verify:
            x = load()
            print(x.sha256, len(x.hits), usage.process())
        else:
            publish(scope)
    print(scope.report())
