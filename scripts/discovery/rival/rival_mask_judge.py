"""Post-seal FIT-only graph grade of the blind parent-local prices."""

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from scripts.discovery import rival_mask_grade as judge
from scripts.discovery import rival_mask_rank as rank
from scripts.discovery.refit_model_data import digest, require

p = rank.p
ROOT = p.ROOT
blind = p.blind


def witnesses(x, z, plan, y, m):
    folder = judge.source.ROOT / "orders"
    proof = json.loads(checked(folder / "receipt.json", judge.ORDERS).read_bytes())
    require(proof["labels"] == judge.TARGET and proof["binding"] == judge.source.binding(), "wrong witness")
    pairs = judge.source.load(proof["contacts"])["pairs"]
    expected = judge.locate(plan.sid[:, :3], pairs)
    label = judge.source.counterjoin_pairs.load()
    require(np.array_equal(label["owners"], plan.owner), "mismatched truth")
    rows = label["rows"]
    ds = DigestStore()
    ds.check()
    require((rows >= 0).all() and (rows < len(ds.identity)).all(), "invalid graph row")
    truth = ds.identity[rows]
    require(truth.all(), "missing truth digest")
    parent = x.index.ravel()
    count = np.diff(z.ptr)
    context = np.repeat(np.arange(len(parent), dtype=np.int32), count)
    source = x.ptr[parent[context]] + np.arange(len(context)) - z.ptr[context]
    contact = np.flatnonzero(x.keys[source] == truth[context // 3])
    j = context[contact]
    require((np.diff(j) > 0).all(), "repeated hits")
    match = np.zeros(len(parent), bool)
    match[j] = True
    print(
        "reverse",
        expected.sum(),
        "actual",
        match.sum(),
        "symmetric difference",
        np.count_nonzero(match != expected.ravel()),
        flush=True,
    )
    idx = source[contact]
    recipe = np.column_stack((x.sid[parent[j]], np.full(len(j), -1), x.op[idx])).astype(np.int32)
    prep = rank.producer.bits.prep
    cols = p.native.model.store_columns()
    graph = tuple(cols[k] for k in prep.base.COLS)
    require(prep.validate(graph, recipe, np.arange(len(j)), rows[j // 3], True).all(), "bad certificate")
    delta = match.reshape(-1, 3) ^ expected
    a, b = np.nonzero(delta)
    own = y.target[a] == b
    same = m.groups[a, b] == m.groups[a, np.minimum(y.target[a], 127)]
    print("delta indexed", int(y.indexed[a].sum()), "self", own.sum(), "same", int(same.sum()), flush=True)
    for i, k in zip(a[~own][:8], b[~own][:8], strict=True):
        print("delta", i, k, int(y.target[i]), m.sid[i, :3], m.groups[i, :3], rows[i], flush=True)
    require(own.all() and match.reshape(-1, 3)[a, b].all(), "failed reverse parity")
    return truth, match.reshape(-1, 3)


def metrics(r, x, m, y, truth, hit):
    owner = np.arange(len(truth))
    target = y.target
    live = target < blind.WIDTH
    held = ((y.family.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> 60) == 0
    order = blind.plan(blind.WIDTH)
    keys = np.where(r.index >= 0, x.keys[r.index], 0)
    groups = m.groups[:, :3]
    db = m.native[:, :16]
    listed = m.groups[:, :16]
    t = np.minimum(target, 14)
    out = {}
    for mode, mask in (("intact", np.ones(len(owner), bool)), ("deleted", live)):
        v = order[np.where(mask & live & (mode == "deleted"), target.astype(int) + 1, 0)]
        take = v[:, :2]
        active = hit[owner[:, None], take]
        active_group = groups[owner[:, None], take]
        refs = keys[owner[:, None], take]
        score = r.scores[owner[:, None], take]
        success = refs == truth[:, None, None]
        possible = active.any(1)
        require(not (success.any(2) & ~active).any(), "unseen graph")
        formula = np.where(active[:, 0], active_group[:, 0], active_group[:, 1])
        formula = np.where((mode == "intact") & live, listed[owner, t], formula)
        visible = listed[owner[:, None], v] == formula[:, None]
        native = db[owner[:, None], v]
        is_target = (v == target[:, None]) & live[:, None]
        top = np.where(visible & ~is_target, native, -np.inf).max(1)
        contact = active_group == formula[:, None]
        at = {}
        for k in (1, 2, 4, 8, 15):
            win = success[:, :, :k]
            q = score[:, :, :k]
            ok = win.any((1, 2))
            best = np.where(win, q, -np.inf).max((1, 2))
            other = np.where(contact[:, :, None] & ~win, q, -np.inf).max((1, 2))
            data = {}
            for name, cell in dict(
                live=live,
                natural=~y.indexed,
                miss=y.indexed & ~live,
                first=target == 0,
                other=live & (target > 0),
            ).items():
                for tag, part in (("", mask), ("_validation", mask & held), ("_train", mask & ~held)):
                    a = part & cell
                    if not a.any():
                        continue

                    def n(b, a=a):
                        return int((a & b).sum())

                    data[name + tag] = dict(
                        n=int(a.sum()),
                        possible=n(possible),
                        none=n(~possible),
                        hit=n(ok),
                        lost=n(possible & ~ok),
                        donor1=n(win[:, 0].any(1)),
                        donor2=n(win[:, 1].any(1)),
                        both=n(win.any(2).all(1)),
                        versus_db=n(ok & (best > top)),
                        db_ties=n(ok & (best == top)),
                        versus_h=n(ok & (best > other)),
                        h_ties=n(ok & (best == other)),
                        no_h=n(ok & ~np.isfinite(other)),
                        versus_both=n(ok & (best > top) & (best > other)),
                        no_db=n(ok & ~np.isfinite(top)),
                        live_raw_pressure=n(live & (mode == "intact") & (other > db[owner, t])),
                        live_raw_pressure_at_first=n(
                            live & (mode == "intact") & (other > db[owner, t]) & (db[owner, t] > top)
                        ),
                    )
            at[k] = data
        out[mode] = at
    return out


def run(scope, pin):
    r, z = rank.load(pin)
    x = p.load(rank.producer.bits.PRODUCTS)
    plan = blind.load(p.geometry.PIN)
    m = blind.menus.load(blind.MENU)
    y = judge.labels.load(judge.TARGET)
    truth, hit = witnesses(x, z, plan, y, m)
    stats = metrics(r, x, m, y, truth, hit)
    for mode, name in (("deleted", "live"), ("intact", "natural"), ("intact", "miss"), ("intact", "live")):
        for k in (1, 2, 4, 8, 15):
            print(mode, k, name, stats[mode][k][name], flush=True)
    blind.io.publish(
        ROOT / "grade.json", scope, program=digest(__file__), ranks=pin, witness=judge.ORDERS, results=stats
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        run(scope, parser.parse_args().pin)
