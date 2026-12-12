"""Hold receiver and answer fixed while exposing the frozen direct K1 probe to guided alternatives."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import guided_fit_store as store
from scripts.discovery import reaction_memory_shift as probe
from scripts.discovery import rival_mask_frontier as frontier
from scripts.discovery.refit_model_data import digest, require

issue = probe.issue
ROOT = store.ROOT
H = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"


def local(source, pin, rows):
    bank = source.load(pin)
    v = bank.view()
    ids = np.where(v.valid[rows, 15:], v.position[rows, 15:] % 144 - 128, 0)
    a, b, _ = source.local(pin, "cpu")
    index = a.index.numpy().reshape(-1, 16)
    mask = v.valid[rows, 15:]
    address = np.where(mask, index[rows[:, None], ids], 0)
    require(np.array_equal(address > 0, mask), "wrong physical addresses")
    graph = tuple(t.numpy() for t in (a.atom_off, a.bond_off, a.atom, a.bond))
    geom = tuple(t.numpy() for t in b)
    return (address, graph, geom), mask


def describe(geom, rows, raw, table):
    z = issue.observations(rows, raw, geom)
    base, _, _, end = issue.estimates(table, z.hashes, z.mode)
    pos = np.arange(len(z.slot)), 0, z.outcome

    def agg(v):
        shape = geom[0].shape
        return np.bincount(z.slot, v, minlength=int(np.prod(shape))).reshape(shape)

    return dict(score=agg(np.log(end[pos]) - np.log(base[pos])), active=agg(z.outcome != 0), sites=agg(None))


def compare(z, live, y, family):
    score = z["score"]
    n = len(y)
    truth = np.arange(score.shape[1]) == y[:, None]
    rr = probe.grade.fair(score, live, y)
    chance = probe.grade.fair(np.zeros_like(score), live, y)
    stats = dict(n=n, rr=float(rr.mean()), chance=float(chance.mean()))
    for name, mask in (
        ("truth", truth),
        ("all", live & ~truth),
        ("tail", live & (np.arange(score.shape[1]) >= 7)),
    ):
        gap = score[np.arange(n), y, None] - score
        ties = np.abs(gap) <= 1e-9
        val = 0.5 + 0.5 * np.sign(np.where(ties, 0, gap))
        useful = mask.any(1)
        win = ((val * mask).sum(1)[useful] / mask.sum(1)[useful]).mean()
        stats[name] = dict(
            slots=int(mask.sum()),
            score=float(score[mask].mean()),
            active=float(z["active"][mask].sum() / z["sites"][mask].sum()),
            win=float(win),
            ties=float(ties[mask].mean()),
        )
    return stats, rr


def run(scope, pin):
    spec = probe.read_receipt(issue.ROOT / "challenge.json", probe.grade.PIN)
    require(spec["binding"] == issue.contract(), "different K1 challenge")
    table = vars(probe.archive.load(issue.ROOT / "library.npz", spec["table"]))
    menu, y, rows, pos, _ = issue.validation()
    take = (y.target[rows] >= 0) & (y.target[rows] < 7)
    pos = pos[take]
    rows = rows[take]
    labels = y.target[rows]
    family = y.family[rows]
    raw = issue.events.physical.load("fit")
    require(np.array_equal(raw.owners, menu.owners), "unmatched measurements")
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        geom = issue.standard(pool, "fit", menu, pos)
        base = describe(geom, rows, raw, table)
    del geom
    stats = {}
    stats["db"], control = compare(base, pos >= 0, labels, family)
    for name, src, key in (("H", store.original, H), ("guided", store, pin)):
        graph, active = local(src, key, rows)
        v = describe(graph, rows, raw, table)
        coupled = {k: np.column_stack((a[:, :7], v[k])) for k, a in base.items()}
        live = np.column_stack((pos[:, :7] >= 0, active))
        info, rr = compare(coupled, live, labels, family)
        info["delta_db"] = frontier.interval(rr - control, family)
        if name == "H":
            old = rr
        else:
            info["delta_h"] = frontier.interval(rr - old, family)
        stats[name] = info
    print(stats, flush=True)
    store.io.publish(
        ROOT / "challenge.json",
        scope,
        program=digest(__file__),
        release=pin,
        h=H,
        library=probe.grade.PIN,
        stats=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        run(scope, parser.parse_args().pin)
