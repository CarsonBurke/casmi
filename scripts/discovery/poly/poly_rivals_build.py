"""Share all 42022 FIT drawings and extend only distinct native schedule inputs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import poly_rivals as loader
from scripts.discovery import poly_rivals_inputs as inputs
from scripts.discovery import poly_tree as prior
from scripts.discovery import poly_tree_build as source
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


def binding():
    return dict(
        prior=prior.PIN,
        role="fit",
        graph=source.graphs.PINS["fit"],
        menu=source.menus.MENU,
        labels=source.menus.TARGET,
        width=inputs.WIDTH,
        source=digest(__file__),
        dependencies={
            m.__name__: digest(m.__file__)
            for m in (source, source.native, source.graphs, source.menus, inputs, prior)
        },
    )


@njit(cache=True)
def representatives(graph_ids, ao, bo, bonds):
    # The scheduler only reads atom count and ordered native typed bonds.
    # Preserve the original local numbering and compare the complete stream.
    size = 1
    while size < 2 * len(graph_ids):
        size *= 2
    table = np.full(size, -1, np.int32)
    result = np.empty(len(graph_ids), np.int32)
    for i, g in enumerate(graph_ids):
        n = ao[g + 1] - ao[g]
        a, b = bo[g], bo[g + 1]
        h = n
        for j in range(a, b):
            h = ((h ^ bonds[j]) * 16777619) & 0xFFFFFFFF
        slot = (h ^ (h >> 16)) & (size - 1)
        while table[slot] >= 0:
            k = table[slot]
            candidate = graph_ids[k]
            if ao[candidate + 1] - ao[candidate] == n and bo[candidate + 1] - bo[candidate] == b - a:
                same = True
                for j in range(b - a):
                    if bonds[a + j] != bonds[bo[candidate] + j]:
                        same = False
                        break
                if same:
                    break
            slot = (slot + 1) & (size - 1)
        if table[slot] < 0:
            table[slot] = i
        result[i] = table[slot]
    return result


def positive(menu, y):
    rows = np.flatnonzero(y.train | y.validation)
    pos = rows * menu.valid.shape[1] + y.target[rows]
    signed = read_receipt(prior.ROOT / "receipt.json", prior.PIN)["roles"]["fit"]
    old = archive.load(prior.ROOT / "fit.npz", signed["pin"])
    require(
        len(pos) == 65960
        and len(old.words) == signed["words"]
        and sha(pos) == signed["addresses"]
        and np.array_equal(pos, old.position[1:])
        and sha(pos[y.train[rows]]) == signed["train"]
        and sha(pos[y.validation[rows]]) == signed["validation"],
        "incompatible positive schedule",
    )
    return old, signed


def extend(pool, slots, index, graph, old):
    pos = np.sort(slots[slots >= 0])
    require(np.all(np.diff(pos) > 0) and 0 <= pos[0] <= pos[-1] < 2**31, "repeated FIT positions")
    ids, restore = np.unique(index[pos], return_inverse=True)
    old_ids = index[old.position[1:]]
    nprior = len(old_ids)
    legacy = np.searchsorted(ids, old_ids)
    require(
        ids.min() > 0 and len(np.unique(old_ids)) == nprior and np.array_equal(ids[legacy], old_ids),
        "lost retained graph",
    )
    fresh = np.ones(len(ids), bool)
    fresh[legacy] = False
    order = np.r_[legacy, np.flatnonzero(fresh)]
    ao, bo, bonds = (np.asarray(x, dtype=np.int32) for x in graph)
    reps = representatives(ids[order], ao, bo, bonds)
    # Preserve even structurally redundant existing offsets for old graphs.
    reps[:nprior] = np.arange(nprior)
    add = np.flatnonzero(reps[nprior:] == np.arange(nprior, len(ids))) + nprior
    print("slots", len(pos), "drawings", len(ids), "reused", len(ids) - len(add), "new", len(add), flush=True)
    require(len(add) > 0, "empty extension")
    columns, summary = source.schedules(pool, add, ids[order[add]], graph)
    require(np.array_equal(columns["position"][1:], add), "unordered suffix")
    start = np.empty(len(ids), np.int32)
    size = np.empty_like(start)
    start[:nprior] = old.start[1:]
    size[:nprior] = old.size[1:]
    start[add] = columns["start"][1:] + len(old.words) - 1
    size[add] = columns["size"][1:]
    rank = np.empty(len(ids), np.int32)
    rank[order] = reps
    lookup = rank[restore]
    axis = dict(
        position=np.r_[-1, pos].astype(np.int32),
        start=np.r_[0, start[lookup]].astype(np.int32),
        size=np.r_[0, size[lookup]].astype(np.int32),
    )
    require(
        np.array_equal(np.abs(axis["size"][1:]), (ao[ids + 1] - ao[ids])[restore]), "native lengths differ"
    )
    summary.update(
        positions=len(pos),
        native=len(ids),
        existing=nprior,
        topology_aliases=len(ids) - nprior - len(add),
        existing_slots=int((lookup < nprior).sum()),
    )
    return axis, columns["words"][1:], summary


def run(pool, root, scope):
    spec = binding()
    t = perf_counter()
    menu, y = source.menus.fit()
    old, meta = positive(menu, y)
    slots = inputs.positions(menu, y)
    index, graph = source.context(pool, menu)
    rows = np.flatnonzero(y.train | y.validation)
    forced = np.zeros(len(rows), bool)
    for i in range(0, len(rows), 4096):
        r = rows[i : i + 4096]
        truth = y.target[r]
        price = menu.price[r]
        last = menu.price[r, truth][:, None]
        beats = (price > last) | ((price == last) & (np.arange(price.shape[1]) < truth[:, None]))
        forced[i : i + len(r)] = (beats & menu.valid[r]).sum(1) >= inputs.WIDTH
    require(
        np.all((slots == old.position[1:, None]).sum(1) == 1)
        and np.array_equal(slots[forced, -1], old.position[1:][forced]),
        "invalid answer insertion",
    )
    print("inputs", slots.shape, int(forced.sum()), perf_counter() - t, usage.process(), flush=True)
    axis, words, stats = extend(pool, slots, index, graph, old)
    axis_pin = archive.save(root / "axis.npz", **axis)
    path = root / "words"
    with path.open("xb") as f:
        words.tofile(f)
    path.chmod(0o444)
    pin = digest(path)
    stats.update(
        forced_train=int(forced[y.train[rows]].sum()),
        forced_validation=int(forced[y.validation[rows]].sum()),
        complete=int((slots[:, -1] >= 0).sum()),
        combined_stack=np.maximum(meta["stack"], stats["stack"]).tolist(),
        combined_depth=np.maximum(meta["depth"], stats["depth"]).tolist(),
        combined_max=max(stats["max_atoms"], meta["max_atoms"]),
    )
    print(stats, usage.process(), flush=True)
    require(binding() == spec, "builder drift")
    archive.publish(
        root / "receipt.json",
        scope,
        binding=spec,
        schema=1,
        variants=prior.VARIANTS,
        stats=stats,
        owners=sha(rows),
        positions=sha(slots),
        axis=axis_pin,
        words=pin,
        new_words=len(words),
        training_only=True,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(grant(), 3)) as pool:
        loader.ROOT.mkdir(exist_ok=True)
        require(not any(loader.ROOT.iterdir()), "nonempty release")
        with TemporaryDirectory(dir=loader.ROOT) as tmp:
            root = Path(tmp)
            run(pool, root, scope)
            for p in sorted(root.iterdir(), key=lambda f: f.suffix == ".json"):
                p.rename(loader.ROOT / p.name)
