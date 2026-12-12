"""Authenticated FIT-only matched menus. No move metadata enters the scoring view."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from casmi.eval.transfer import checked
from scripts.discovery import atom_segment as segment
from scripts.discovery import atom_three_store as three
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_twins_20261212")
PIN = "8ac2b297bfd48865147ed74d5601e8f0c43f46567b75554a25fbbc1e4eee3be6"
WIDTH = 8
ROLES = ("sample", "train", "held")
two = segment.two
one = two.k1
graphs = one.graphs


@dataclass(frozen=True)
class Menu:
    owners: np.ndarray
    valid: np.ndarray
    positions: np.ndarray


def _manifest(pin):
    require(pin == PIN, "untrusted twins release")
    doc = read_receipt(ROOT / "release.json", pin)
    b = doc["binding"]
    require(
        ROOT.resolve() == ROOT.absolute()
        and doc["fit_only"]
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"]
        and b["graph"] == graphs.PINS["fit"]
        and b["one"] == one.PINS["fit"]
        and b["two"] == two.PINS["fit"]
        and b["three"] == three.PINS["fit"],
        "different twins sources",
    )
    blocks = {}
    for role in ROLES:
        x = read_receipt(ROOT / role / "receipt.json", doc[role])
        require(
            x["role"] == role
            and x["binding"] == b
            and not x["allow_evaluation"]
            and not x["allow_promotion"],
            "wrong orbit block",
        )
        blocks[role] = x
    data = archive.load(ROOT / "menu.npz", doc["menu"])
    require(len(data.owners) == 70902 and sha(data.owners) == doc["owners"], "different FIT owner order")
    return data, blocks


def load(pin, device="cuda", k3=False):
    """Return menu (NumPy) and atom_segment.Inputs. Only slot zero is real when valid.

    Pass flattened menu.positions as integer Tensor for lengths and gather.
    The invalid address −1 maps to graph sentinel zero. No sampling weights,
    class multiplicities, structural priors or target columns are exposed.
    """
    data, blocks = _manifest(pin)
    index = np.zeros((len(data.owners), WIDTH), np.int32)
    cols = {}
    cursors = dict(atom=0, bond=0, one=0, two=0, three=0, pairs=0)
    sizes = [blocks[k]["stats"]["positions"] for k in ROLES]
    upper = {}
    if k3:
        total = sum(x["stats"]["paths"] for x in blocks.values())
        upper = dict(
            mass=torch.empty(total, dtype=torch.float32, device=device),
            path=torch.empty(total, dtype=torch.int32, device=device),
        )

    def append(name, a):
        cols.setdefault(name, []).append(torch.from_numpy(a).to(device))

    for i, role in enumerate(ROLES):
        root = ROOT / role
        spec = blocks[role]
        files = spec["files"]
        g = archive.load(root / "graph.npz", files["graph"])
        n = sizes[i]
        live = g.index > 0
        policy = data.validation if role == "held" else data.train
        require(
            g.index.shape == (len(g.rows), WIDTH)
            and g.index.dtype == np.int32
            and len(np.unique(g.rows)) == len(g.rows)
            and policy[g.rows].all()
            and not index[g.rows].any()
            and (live.sum(1) >= 2).all()
            and not ((~live[:, :-1]) & live[:, 1:]).any()
            and np.array_equal(np.sort(g.index[live]), np.arange(1, n + 1))
            and len(g.atom_off) == len(g.bond_off) == n + 2,
            "overlap or malformed matched menu",
        )
        index[g.rows] = np.where(live, g.index + sum(sizes[:i]), 0)
        skip = 2 if i else 0
        for key in ("atom", "bond"):
            v = getattr(g, key)
            off = getattr(g, key + "_off")
            require(off[0] == off[1] == 0 and off[-1] == len(v), "bad graph extent")
            append(key, v)
            append(key + "_off", off[skip:] + cursors[key])
            cursors[key] += len(v)
        del g
        for kind in ("one", "two"):
            tab = archive.load(root / f"{kind}.npz", files[kind])
            require(
                len(tab.offsets) == n + 2
                and tab.offsets[0] == tab.offsets[1] == 0
                and tab.offsets[-1] == len(tab.u),
                "bad endpoints",
            )
            for field, a in vars(tab).items():
                if field == "offsets":
                    a = a[skip:] + cursors[kind]
                if field in ("total", "layout") and i:
                    a = a[1:]
                if field == "layout":
                    a[:, 0] += cursors["pairs"]
                append(kind + "_" + field, a)
            if kind == "two":
                cursors["pairs"] += len(tab.pairs)
            cursors[kind] += len(tab.u)
            del tab
        if k3:
            start = cursors["three"]
            end = start + spec["stats"]["paths"]
            with np.load(checked(root / "three.npz", files["three"])) as z:
                off = z["offsets"]
                require(
                    len(off) == n + 2
                    and off[0] == off[1] == 0
                    and off[-1] == end - start
                    and z["active"].all(),
                    "bad K3 rows",
                )
                append("three_offsets", off[skip:] + start)
                for key, dest in upper.items():
                    dest[start:end].copy_(torch.from_numpy(z["paths" if key == "path" else key]))
            cursors["three"] = end

    def joined(name):
        return torch.cat(cols.pop(name))

    graph = graphs.GraphTable(
        torch.from_numpy(index.ravel()).to(device),
        *(joined(k) for k in ("atom_off", "bond_off", "atom", "bond")),
    )
    first = one.BridgeTable(*(joined("one_" + k) for k in one.BridgeTable._fields))
    second = two.TwoTable(*(joined("two_" + k) for k in two.TwoTable._fields))
    table = segment.Inputs(graph, first, second)
    valid = index > 0
    positions = np.where(valid, np.arange(index.size, dtype=np.int64).reshape(index.shape), -1)
    if k3:
        high = three.ThreeTable(
            offsets=joined("three_offsets"),
            active=torch.ones(len(first.total), dtype=torch.bool, device=device),
            **upper,
        ).check(graph)
        table.physical = (table.physical, (high, graph, first.total))
    return Menu(data.owners, valid, positions), table
