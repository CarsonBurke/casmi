"""Merge public, local-move and cross-formula FIT graph stores once per fit."""

from pathlib import Path
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_sibling_verify as verifier
from scripts.discovery import guided_fit_store as guided
from scripts.discovery import rival_mask_store as local
from scripts.discovery.refit_model_data import digest, require

geo = local.geometry
ROOT = Path("data/tmp/discovery_atom_joint_geometry_20261212")
H = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"
G = "290c79681591da0b7216b650db72cbbef2cff6b7a55cf7404dcc8f44e3575524"
WIDTHS = (128, 16, 16)
STRIDE = sum(WIDTHS)


def sources(base):
    g = base.table
    dev = g.index.device
    require(g.index.numel() == local.N * 128, "wrong base")
    return ((g, *base.physical[:2]), local.local(H, dev), guided.local(G, dev))


def join(parts):
    graphs, ones, twos = zip(*parts, strict=True)

    def cat(items, name):
        return torch.cat([getattr(t, name) for t in items])

    def offsets(items, key, payload):
        out = []
        cursor = 0
        for i, table in enumerate(items):
            x = getattr(table, key)
            out.append(x[2:] + cursor if i else x)
            cursor += len(getattr(table, payload))
        return torch.cat(out)

    indices = []
    layouts = []
    count = pair_count = 0
    for i, (g, t, width) in enumerate(zip(graphs, twos, WIDTHS, strict=True)):
        x = g.index.view(local.N, width)
        indices.append(torch.where(x > 0, x + count, 0) if i else x)
        if i:
            layout = t.layout[1:].clone()
            layout[:, 0].add_(pair_count)
        else:
            layout = t.layout
        layouts.append(layout)
        pair_count += len(t.pairs)
        count += len(g.atom_off) - 2
    graph = geo.graphs.GraphTable(
        torch.cat(indices, dim=1).flatten(),
        offsets(graphs, "atom_off", "atom"),
        offsets(graphs, "bond_off", "bond"),
        cat(graphs, "atom"),
        cat(graphs, "bond"),
    )
    one = geo.one.BridgeTable(
        offsets(ones, "offsets", "u"),
        cat(ones, "u"),
        cat(ones, "v"),
        cat(ones, "mass"),
        torch.cat([o.total[int(i > 0) :] for i, o in enumerate(ones)]),
    )
    two = geo.two.TwoTable(
        cat(twos, "span"),
        offsets(twos, "offsets", "u"),
        cat(twos, "u"),
        cat(twos, "v"),
        cat(twos, "prefix"),
        torch.cat(layouts),
        cat(twos, "pairs"),
    )
    return geo.segment.Inputs(graph, one, two)


def verify():
    start = perf_counter()
    parts = sources(verifier.base())
    torch.cuda.synchronize()
    ready = perf_counter()
    joint = join(parts)
    torch.cuda.synchronize()
    done = perf_counter()
    graph = joint.table
    ids = graph.index.reshape(local.N, STRIDE)
    cursor = base = 0
    counts = []
    for (g, _one, _two), width in zip(parts, WIDTHS, strict=True):
        encoded = ids[:, cursor : cursor + width].flatten()
        require(
            torch.equal(torch.where(encoded > 0, encoded - base, 0), g.index)
            and not ((encoded > 0) & (encoded <= base)).any(),
            "origin IDs",
        )
        active = g.index.nonzero().flatten()
        counts.append(len(active))
        sample = active[:: max(1, len(active) // 512)]
        old = g.gather(sample, 112)
        new, addresses, _ = joint.gather(sample // width * STRIDE + cursor + sample % width, 112)
        require(
            torch.equal(addresses, g._ids(sample) + base)
            and all(
                torch.equal(getattr(old, key), getattr(new, key))
                for key in ("atom", "valid", "bond", "src", "dst")
            ),
            "gather mismatch",
        )
        cursor += width
        base += len(g.atom_off) - 2
    for tier, (merged, keys) in enumerate(
        (
            (graph, ("atom", "bond", "atom_off", "bond_off")),
            (joint.physical[0], parts[0][1]._fields),
            (joint.physical[1], parts[0][2]._fields),
        )
    ):
        for key in keys:
            data = getattr(merged, key)
            at = 0
            pairs = 0
            for part in parts:
                x = getattr(part[tier], key)
                if at:
                    if key in ("offsets", "atom_off", "bond_off"):
                        x = x[2:] + data[at - 1]
                    elif key == "total":
                        x = x[1:]
                    elif key == "layout":
                        x = x[1:].clone()
                        x[:, 0] += pairs
                require(torch.equal(x, data[at : at + len(x)]), "changed " + key)
                at += len(x)
                pairs += len(part[2].pairs)
            require(at == len(data), "tail")
    return dict(
        drawings=base,
        slots=counts,
        load=ready - start,
        merge=done - ready,
        elapsed=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        stats = verify()
    print(stats)
    guided.io.publish(ROOT / "verify.json", scope, program=digest(__file__), local=H, guided=G, **stats)
