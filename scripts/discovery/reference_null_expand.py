"""Pure raw precursor addressing and signed physical measurements on new reference slots."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import observed_physical_extend as ext
from scripts.discovery import observed_physical_products as products
from scripts.discovery import observed_search_release as chemistry
from scripts.discovery import reference_null_fit as fit
from scripts.discovery import reference_odds_issue as first
from scripts.discovery.refit_model_data import digest, require, sha

MODEL = "ce88b2c304e79847750b618484cb70f4cdcfa06093660f595fc7d9f0bd808389"
TAPE = "a10406d09a42577b323925895104ae74c3cbbdad60973e2d9747ff18b9750c6e"
ROOT = fit.ROOT / "inputs"
POLICIES = ("products", "full", "late")
ROLES = tuple(ext.ROLES)


def trial():
    return event.trial("ion_hazard_issue")


def binding():
    return dict(
        schema="reference.raw.geometry.1",
        driver=digest(__file__),
        product=products.proof(),
        event=event.proof(trial(), MODEL),
        physical=TAPE,
        inputs=first.binding(),
        policies=list(POLICIES),
        roles=list(ROLES),
        allow_promotion=False,
    )


def replay(bank, layout, native, graph, public, coeff, shift, pos):
    """Gather sparse equivalents of early.prices before applying the event increment."""
    require((pos >= 0).all() and (pos < layout.offsets[-1]).all(), "unknown price slots")
    index = np.searchsorted(layout.slot[1:], pos, side="right")
    slot = layout.starts[index] + pos - layout.slot[index]
    route = layout.routes[index]
    records = bank.search.routes
    sid = bank.sid[slot]
    mass = np.log(records.probability[route]) - np.log(records.visible[route])
    price = native[pos].astype(np.float64) * coeff + mass + public[sid] + graph[pos] + shift[route]
    return SimpleNamespace(
        sid=sid, groups=records.group[route], query=records.owner[route], position=pos, score=price
    )


def recover(old, spans):
    """Prefer products, then full, then late; store exact flattened addresses."""
    seen = np.concatenate([old[k].positions.ravel() for k in POLICIES])
    order = np.argsort(seen, kind="stable")
    pair = np.searchsorted(seen[order], spans.position)
    index = order[np.minimum(pair, len(seen) - 1)]
    reused = seen[index] == spans.position
    identities = np.concatenate([old[k].sid.ravel() for k in POLICIES])
    require(np.array_equal(identities[index[reused]], spans.sid[reused]), "changed physical representatives")
    return np.where(reused, index, -1).astype(np.int32)


def tiles(spans, prior, control):
    """One repeated product-policy anchor per tile of up to 127 fresh slots."""
    q = spans.query[prior < 0]
    require(len(q) > 0 and (np.diff(q) >= 0).all(), "expected ordered physical additions")
    width = control.shape[1]
    owner, count = np.unique(q, return_counts=True)
    blocks = (count + width - 2) // (width - 1)
    r = np.repeat(owner, blocks)
    s = np.full((len(r), width), -1, np.int32)
    s[:, 0] = control[r, 0]
    c = np.arange(len(q)) - np.repeat(count.cumsum() - count, count)
    j = np.repeat(blocks.cumsum() - blocks, count) + c // (width - 1)
    k = 1 + c % (width - 1)
    s[j, k] = spans.sid[prior < 0]
    require(
        (s[:, 0] >= 0).all()
        and np.array_equal(q, r[j])
        and np.array_equal(s[:, 1:][s[:, 1:] >= 0], spans.sid[prior < 0]),
        "crossed tile",
    )
    return r, s


def metadata(role, old, price, coeff, control, doc):
    bank, layout, z, _ = first.rank.open_all(role, *first.census.PINS[role])
    require(
        sha(bank.ids) == doc["reports"][role]["owners"] and np.array_equal(control.owners, bank.ids),
        "control roster",
    )
    shifts = chemistry.adjustments(role, bank.search.routes)["products"]

    def gather(pos):
        return replay(bank, layout, z[0], price[role], price["public"], coeff, shifts, pos)

    menu = old["products"]
    live = menu.sid >= 0
    original = gather(menu.positions[live])
    require(
        np.array_equal(original.sid, menu.sid[live])
        and np.array_equal(original.groups, menu.groups[live])
        and np.array_equal(original.score, menu.scores[live]),
        "inexact product baseline",
    )
    evidence = []
    for view in first.VIEWS[role]:
        token = first.tokens.load(view, first.ALTERNATE if view == "alternate" else first.BASE)
        require(np.array_equal(bank.ids, token.ids), "different raw owners")
        evidence.append(token.position)
    spans = gather(np.unique(np.concatenate(evidence)))
    prior = recover(old, spans)
    owner, need = tiles(spans, prior, menu.sid)
    print("sparse", role, len(spans.sid), int((prior < 0).sum()), len(owner), usage.process(), flush=True)
    return SimpleNamespace(**vars(spans), prior=prior, tile=owner), need


def project():
    require(not ROOT.exists(), "physical projection exists")
    proof = binding()
    fit.ROOT.mkdir(exist_ok=True)
    menus, doc = products.menus()
    price = first.sweep.load(first.orders.SWEEP)
    coeff = float(first.basis.load_weights()[0])
    spans, need, raw = {}, {}, {}
    for role in ROLES:
        raw[role] = products.physical.load(role)
        spans[role], need[role] = metadata(role, menus[role], price, coeff, raw[role], doc)
    del price
    early, _ = ext.load(products.EXTENDED)
    extension, _ = products.load(event.observed_physical_products_issue.INPUTS)
    sources = [extension[ROLES[0]][1].source, early[ROLES[0]][1].source, *raw.values()]
    with TemporaryDirectory(dir=fit.ROOT) as tmp:
        stage = Path(tmp)
        inv, info = ext.add_graphs(need, sources, stage)
        print("graphs", info, usage.process(), flush=True)
        proofs = {}
        for role in ROLES:
            item = spans[role]
            index = np.searchsorted(inv.sid, need[role]).astype(np.int32)
            require(np.array_equal(inv.sid[index], need[role]), "lost physical drawings")
            source = SimpleNamespace(**vars(inv), index=index, values=raw[role].values[item.tile])
            v = products.channel.condition(source)
            require(np.array_equal(v.restore(v.index), index), "changed virtual axes")
            path = stage / f"{role}.npz"
            np.savez(
                path, **vars(item), physical_index=index, **{f"event_{k}": getattr(v, k) for k in ext.VIRTUAL}
            )
            proofs[role] = dict(
                sha256=digest(path),
                owners=doc["reports"][role]["owners"],
                slots=len(item.sid),
                added=int((item.prior < 0).sum()),
                controls=len(item.tile),
                virtual=len(v.index),
                events=len(v.hits),
            )
            print(role, proofs[role], usage.process(), flush=True)
        require(proof == binding(), "projection changed")
        receipt = dict(binding=proof, drawing=info, reports=proofs)
        (stage / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2))
        stage.rename(ROOT)
    print("published", digest(ROOT / "receipt.json"))


def load(pin, events=False):
    def read(name, info):
        path = first.library._bound(ROOT / f"{name}.npz", info["sha256"])
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files if events or not k.startswith("event_")}

    doc = json.loads(first.library._bound(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and set(doc["reports"]) == set(ROLES), "wrong measurement receipt")
    if events:
        drawings = read("drawing", doc["drawing"])
    result = {}
    for role in ROLES:
        raw = read(role, doc["reports"][role])
        index = raw.pop("physical_index")
        if events:
            v = products.channel.Conditional(
                source=SimpleNamespace(index=index, **drawings),
                **{k: raw.pop(f"event_{k}") for k in ext.VIRTUAL},
            )
            require(np.array_equal(v.restore(v.index), index), "bad incidence")
        else:
            v = None
        result[role] = (SimpleNamespace(**raw), v)
    return result, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        project()
    print(scope.report())
