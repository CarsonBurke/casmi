"""Counterfactual omission of observed candidates. This stage reads no outcome ledger."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_omission as model
from casmi.inverse import completion_shift_density as density
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_shift_order as order
from scripts.discovery.frontier_real import require

ORDER = "9125f4bb7e217918ad26e2e773569a9d32dbb20c9961cac0b24b012e9c5aa01e"
ROOT = Path("data/tmp/discovery_rel_omission_20261212")
PACK = order.inventory.pack
SCREEN = PACK.screen


def binding():
    return dict(
        source=ORDER,
        effects=order.PRICES,
        cost=order.projection.COSTS,
        index=SCREEN.PIN,
        model=grammar.digest(model.__file__),
        code=grammar.digest(__file__),
        names=list(model.NAMES),
        training="history",
        allow_promotion=False,
        oracle_inventory=False,
    )


def opened(data, k):
    ix, row, user, groups, phy, prior, cols = data
    tag, pos, group, x, matched = density.recipient(ix, row, user, groups, phy, prior, k)
    out = np.zeros((len(row[k]), x.shape[1]), np.float32)
    verified = np.zeros(len(out), bool)
    use = np.flatnonzero(row[k] >= 0)
    if not matched.any() or not len(use):
        return out, verified, 0
    root = ix["keys"][ix["offset"][row[k, use]]]
    ids = np.searchsorted(tag, root)
    seen = (ids < len(tag)) & (tag[np.minimum(ids, len(tag) - 1)] == root)
    ids = ids[seen]
    use = use[seen]
    parents = ix["physical"][np.searchsorted(ix["offset"][1:], pos[ids], side="right")]
    right = ix["sid"][k, use]
    require(
        np.all(parents != right) and np.array_equal(groups[k, use], group[ids]),
        "self-recovery or misplaced witness",
    )
    observed = model.confirms(*cols, parents, ix["info"][pos[ids]], right)
    out[use[observed]] = x[ids[observed]]
    verified[use[observed]] = True
    return out, verified, int((~observed).sum())


def relative(scores, mask):
    v = np.where(mask, scores, -np.inf)
    return v - v.max(1, keepdims=True, initial=-1e8)


def omissions(m, db, ix):
    columns = grammar.model.store_columns()
    require(np.array_equal(m.sid, ix["sid"][: len(m.sid)]), "historical omission mismatch")
    data = (
        ix,
        *density.lookup(ix),
        m.groups,
        relative(db, m.valid),
        relative(m.scores, m.valid),
        tuple(columns[k] for k in PACK.COLS),
    )
    t = perf_counter()
    first = opened(data, 0)
    call = partial(opened, data)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        warm = [first, *pool.map(call, range(1, 28))]
        stage = perf_counter()
        print("profile", stage - t, sum(int(x[1].sum()) for x in warm), flush=True)
        result = [*warm, *pool.map(call, range(28, len(m.sid)))]
    witness, valid, refused = zip(*result, strict=True)
    valid = np.stack(valid)
    q = np.arange(m.sid.size).reshape(m.sid.shape)
    deleted = np.broadcast_to(np.arange(q.shape[1]), q.shape)
    x = model.signatures(
        m.native,
        m.scores,
        db,
        m.groups,
        m.valid,
        np.concatenate(witness),
        valid,
        q,
        m.groups,
        m.native,
        db - m.scores,
        deleted,
    )
    return dict(positive=x, observed=valid), dict(
        profile=stage - t, projection=perf_counter() - stage, seen=int(valid.sum()), rejected=sum(refused)
    )


def issue(root):
    t = perf_counter()
    selected, _, raw, _ = order.projection.price.load(order.projection.COSTS)
    effects, _ = order.pricing.load(order.PRICES)
    fixed = order.load(ORDER)
    refs = order.base.references()
    n = 0
    reports = {}
    for role in order.ROLES:
        before = perf_counter()
        m, catalogue, owner = refs[role]
        db = catalogue[0]
        h = fixed[role + "_h"]
        require(np.array_equal(m.sid, fixed[role + "_sid"]), "wrong parent menu")
        z = fixed[role + "_logits"][order.ARMS.index("contact"), :, 128:]
        live = np.isfinite(z)
        groups = fixed[role + "_groups"][:, 128:]
        require(
            np.isfinite(raw[h[live]]).all()
            and (h[live] >= 0).all()
            and np.array_equal(selected["groups"][h[live]], groups[live]),
            "altered H assignment",
        )
        emitted = model.signatures(
            m.native,
            m.scores,
            db,
            m.groups,
            m.valid,
            selected["features"],
            live,
            h,
            groups,
            raw[h],
            effects[role][0],
            np.full_like(h, -1),
        )
        require(np.isfinite(emitted).all(), "invalid H emissions")
        out = dict(
            sid=m.sid,
            groups=m.groups,
            novel_groups=groups,
            negative=emitted,
            db=np.where(m.valid, db, -np.inf),
            issued=z,
        )
        stats = dict(owners=owner, emitted=int(live.sum()), stage_s=perf_counter() - before)
        if role == "history":
            idx = SCREEN.index.load(SCREEN.PIN)
            training, report = omissions(m, db, idx)
            del idx
            out.update(training)
            stats.update(report)
        path = root / (role + ".npz")
        with path.open("xb") as f:
            np.savez(f, **out)
        stats.update(sha=grammar.digest(path), time=perf_counter() - before)
        reports[role] = stats
        print(role, stats, flush=True)
        n += len(h)
    require(n == len(selected["owner"]), "incomplete proposals")
    return dict(binding=binding(), reports=reports, total_s=perf_counter() - t)


def load(pin):
    d = source.read_receipt(ROOT / "source" / "receipt.json", pin)
    require(d["binding"] == binding(), "foreign omission bank")
    out = {}
    for role in order.ROLES:
        with np.load(
            checked(ROOT / "source" / (role + ".npz"), d["reports"][role]["sha"]), allow_pickle=False
        ) as f:
            out[role] = dict(f)
    return out, d


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as scratch:
        path = Path(scratch) / "source"
        path.mkdir()
        with usage.Scope() as scope:
            doc = issue(path)
        doc.update(scope=scope.report(), usage=usage.process())
        print(doc["usage"], doc["scope"])
        grammar.stamp(path / "receipt.json", doc)
        path.rename(ROOT / "source")
