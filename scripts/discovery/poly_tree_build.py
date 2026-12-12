"""Authenticate only required native projections and publish compact schedules."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import atom_contest_data as data
from scripts.discovery import atom_context_store as graphs
from scripts.discovery import atom_literal_council as literal
from scripts.discovery import path_archive
from scripts.discovery import poly_tree as table
from scripts.discovery import poly_tree_native as native
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ISSUE = "86f4fb19813c9c590ae3bbb1ebaf13ec588f1556448f0c60e75548e07c8aa4da"
RELEASE = Path("data/tmp/discovery_atom_nested_20261212/issue.json")
INPUTS = literal.issued.inputs
menus = data.inputs


def binding():
    return dict(
        axes=ISSUE,
        labels=menus.TARGET,
        fit=menus.MENU,
        graphs=graphs.PINS,
        literal=INPUTS.local.literal.INPUT,
        prefixes=literal.PINS,
        code=digest(__file__),
        components={
            x.__name__: digest(x.__file__)
            for x in (native, data, menus, graphs, literal, INPUTS.local.literal, INPUTS.data)
        },
    )


def context(pool, menu):
    role = menu.role
    root = graphs.ROOT / role
    d = read_receipt(root / "receipt.json", graphs.PINS[role])
    require(
        d["schema"] == 1
        and d["menu"] == menu.identity()
        and d["shape"] == list(menu.valid.shape)
        and tuple(d["widths"]) == graphs.ATOM_SIZES
        and tuple(d["shifts"]) == graphs.SHIFT,
        "changed native graph axis",
    )

    def read(k):
        return path_archive.Column(role, root / k, d["files"][k], "<i4", (d["counts"][k],)).read()[0]

    index, ao, bo, bond = pool.map(read, ("index", "atom_off", "bond_off", "bond"))
    require(
        len(ao) == len(bo)
        and ao[-1] == d["counts"]["atom"]
        and bo[-1] == len(bond)
        and np.array_equal(index > 0, menu.valid.ravel()),
        "wrong native extents",
    )
    return index, (ao, bo, bond)


def fit(pool):
    menu, labels = menus.fit()
    index, graph = context(pool, menu)
    keep = labels.train | labels.validation
    rows = np.flatnonzero(keep)
    pos = rows * menu.valid.shape[1] + labels.target[keep]
    require(len(rows) == 65960 and not (labels.train & labels.validation).any(), "wrong positive axis")
    spec = dict(
        addresses=sha(pos),
        slots=len(pos),
        train=sha(pos[labels.train[keep]]),
        validation=sha(pos[labels.validation[keep]]),
    )
    return pos, index[pos], graph, spec


def prefix(panels, role, pos, anchor):
    spec = dict(addresses=sha(pos), slots=int((pos >= 0).sum()), anchor=sha(anchor))
    require(pos.ndim == 2 and pos.shape[1] == 15 and spec == panels[role], "changed top-15 issue")
    return spec


def products(pool, panels):
    for menu in (*menus.products().values(), menus.w1()):
        index, graph = context(pool, menu)
        pos, score = data.axes(menu)
        spec = prefix(panels, menu.role, pos, np.where(pos >= 0, score.ravel()[pos], 0.0))
        live = pos[pos >= 0]
        yield menu.role, (live, index[live], graph, spec)


def alternatives(panels):
    source = INPUTS.data
    doc = read_receipt(source.ROOT / "inputs.json", INPUTS.local.literal.INPUT)
    require(
        doc["code"] == digest(source.__file__)
        and doc["archive"] == source.PREPARED
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"],
        "foreign literal inputs",
    )
    files = doc["files"]
    with np.load(checked(source.ROOT / "graphs.npz", files["graphs"]), allow_pickle=False) as z:
        graph = tuple(z[k] for k in ("atom_off", "bond_off", "bond"))
    for role in source.PANELS:
        a = literal.incumbent(role)
        with np.load(checked(source.ROOT / f"{role}.npz", files[role]), allow_pickle=False) as z:
            ids, owners, index = z["owners"], z["owner"], z["index"]
        col, shape = menus.addresses(owners, len(ids))
        require(
            np.array_equal(ids, a.qid)
            and np.array_equal(owners, a.owner)
            and np.array_equal(np.ravel_multi_index((owners, col), shape)[a.top], a.positions),
            "changed literal axis",
        )
        spec = prefix(panels, role, a.positions, a.score[a.top])
        yield role, (a.positions.ravel(), index[a.top].ravel(), graph, spec)


def schedules(pool, positions, source, graph):
    t = perf_counter()
    order = np.argsort(positions)
    pos = positions[order]
    require(pos[0] >= 0 and pos[-1] < 2**31 and np.all(np.diff(pos) > 0), "nonunique positions")
    ids, back = np.unique(source[order], return_inverse=True)
    ao, bo, bond = (np.asarray(x, dtype=np.int32) for x in graph)
    for x in (ao, bo, bond):
        x.setflags(write=False)
    require(
        0 < ids[0] <= ids[-1] < len(ao) - 1 and len(ao) == len(bo) and bo[-1] == len(bond),
        "invalid graph rows",
    )
    n = ao[ids + 1] - ao[ids]
    edges = bo[ids + 1] - bo[ids]
    require(
        np.all((n > 0) & (n <= native.LIMIT) & (edges >= n - 1) & (edges <= 2 * n)), "invalid graph bounds"
    )
    cyclic = edges >= n
    variants = native.VARIANTS
    extents = n * np.where(cyclic, variants, 1)
    offset = np.r_[1, 1 + extents.cumsum()].astype(np.int32)
    words = np.zeros(offset[-1], np.int32)
    stats = np.empty((len(ids), variants + 2), np.int32)

    def work(i):
        native.project(i, min(i + 1024, len(ids)), ids, ao, bo, bond, offset, words, stats)

    work(0)
    print("profile", min(1024, len(ids)), perf_counter() - t, flush=True)
    list(pool.map(work, range(1024, len(ids), 1024)))
    score = stats[:, :variants]
    stack = score >> 8
    unique = stats[:, variants]
    summary = dict(
        uncovered_edges=int(stats[:, variants + 1].sum()),
        drawings=len(ids),
        cyclic=int(cyclic.sum()),
        atoms=int(n.sum()),
        bonds=int(edges.sum()),
        max_atoms=int(n.max()),
        words=len(words),
        stack=stack.max(0).tolist(),
        depth=(score & 255).max(0).tolist(),
        stack_histogram=[np.bincount(col).tolist() for col in stack.T],
        distinct=np.bincount(unique, minlength=variants + 1).tolist(),
        seconds=perf_counter() - t,
    )
    columns = dict(
        position=np.r_[-1, pos].astype(np.int32),
        start=np.r_[0, offset[back]].astype(np.int32),
        size=np.r_[0, np.where(cyclic, n, -n)[back]].astype(np.int32),
        words=words,
    )
    return columns, summary


def build(pool, root, scope):
    spec = binding()
    issue = read_receipt(RELEASE, ISSUE)
    require(
        not issue["allow_promotion"] and not issue["allow_evaluation"] and not issue["deployment_only"],
        "foreign panel issue",
    )
    panels = issue["panels"]
    result = {}

    def write(role, inputs):
        pos, source, graph, info = inputs
        columns, stats = schedules(pool, pos, source, graph)
        pin = archive.save(root / f"{role}.npz", **columns)
        result[role] = dict(pin=pin, **info, **stats)
        print(role, len(pos), stats, usage.process(), flush=True)

    write("fit", fit(pool))
    for load in (products(pool, panels), alternatives(panels)):
        for role, inputs in load:
            write(role, inputs)
            del inputs
    require(set(result) == set(table.ROLES) and binding() == spec, "wrong schedule release")
    archive.publish(
        root / "receipt.json",
        scope,
        schema=1,
        variants=native.VARIANTS,
        binding=spec,
        roles=result,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        table.ROOT.mkdir(exist_ok=False)
        with TemporaryDirectory(dir=table.ROOT) as temp:
            path = Path(temp)
            build(pool, path, scope)
            for file in sorted(path.iterdir(), key=lambda p: p.suffix == ".json"):
                file.rename(table.ROOT / file.name)
