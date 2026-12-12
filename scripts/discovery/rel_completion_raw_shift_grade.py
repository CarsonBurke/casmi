"""Grade physical exchange positions only after closure of all policies on all receivers."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.digests import skeletons
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_grade as certificates
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import rel_completion_raw_k2_grade as baseline
from scripts.discovery import rel_completion_raw_k2_hurdle as frozen
from scripts.discovery import rel_completion_raw_shift_order as order
from scripts.discovery.frontier_real import require

ROOT = order.ROOT
pack = order.inventory.pack
proj = order.projection
CONTACTS = ("screen", "literal", "resolved", "projected", "distinct", "old", "increment", "both")


def receivers(role):
    raw = proj.k1.supply.raw(role)
    family, _, names, texts, known = (judge.history if role == "history" else judge.prospective)(raw)
    truth = judge.masked_policy.as_keys(names)
    sk = skeletons(texts, workers=grant(), extend=False)
    require(sk.all() and len(texts) == len(truth) == len(raw), "invalid receiver skeleton")
    return family, truth, known, texts, sk


def addresses(sk, menu, raw, ptr, truth, keys, texts):
    """Sparse identity verification on all screened slots, including the unacquired tail."""
    target = np.repeat(truth, np.diff(ptr))
    close = np.flatnonzero(sk[menu["back"]] == target)
    users = np.searchsorted(ptr[1:], close, side="right")
    physical, ix = np.unique(menu["back"][close], return_inverse=True)
    words = order.inventory.emit.literals(raw, menu["ptr"], physical, grant())
    metric = chem.metric_keys([s or None for s in words], workers=grant())
    matches = metric[ix] == keys[users]
    accepted = close[matches]
    owners = users[matches]
    exact = np.zeros(len(truth), bool)
    resolved = np.zeros(len(truth), bool)
    columns = grammar.model.store_columns()
    cached = proj.k1.graph.addresses(proj.k1.graph_cache(), pl.Series("smiles", texts))
    for p, k in zip(accepted, owners, strict=True):
        row = cached[k]
        if row < 0 or columns["status"][row]:
            continue
        native = certificates.key(grammar.graph_arrays(columns, row))
        if native is None:
            continue
        resolved[k] = True
        idx = menu["back"][p]
        code = raw[slice(*menu["ptr"][idx : idx + 2])]
        exact[k] |= code.tobytes() + b"!" == native
    hit = np.zeros(len(target), bool)
    hit[accepted] = True
    return (
        hit,
        exact,
        resolved,
        dict(
            skeleton=len(close),
            checked=len(metric),
            matches=int(matches.sum()),
            owners=len(np.unique(owners)),
            literal=int(exact.sum()),
            unresolved=int(len(np.unique(owners)) - resolved.sum()),
        ),
    )


def audit(counts, cells):
    return {
        k: dict(n=int(mask.sum()), **{field: int(v[mask].sum()) for field, v in counts.items()})
        for k, mask in cells.items()
        if mask.any()
    }


def evaluate(role, rows, facts, labels, ruler, hit, full, exact, resolved):
    m, _, owner = ruler
    target = facts["target"]
    correct = hit[rows["h"]] & (rows["h"] >= 0)
    previous = facts["correct"]
    require(
        np.array_equal(rows["sid"], m.sid)
        and np.array_equal(facts["family"], labels.family)
        and np.array_equal(facts["known"], labels.known)
        and owner == grammar.sha(labels.ids),
        "different role alignment",
    )
    indexed = target[:, None] == np.arange(m.sid.shape[1])
    raw = np.column_stack([previous, correct])
    fulltruth = np.column_stack([indexed, raw])
    groups = np.column_stack([m.groups, rows["groups"]])
    distinct = correct & (rows["alias"][:, 128:] >= 0)
    valid_old = previous & (rows["alias"][:, :128] >= 0)
    hgood = distinct.any(1)
    oldgood = valid_old.any(1)
    masks = {k.removeprefix("cell_"): v for k, v in facts.items() if k.startswith("cell_")}
    strict = masks["outside" if role == "history" else "train_and_v13_clear"]
    subset = masks["c3" if role == "history" else "unindexed"]
    masks.update(
        clear_absent=strict & subset,
        contact_absent=~strict & subset,
        h_retained=hgood,
        old_retained=oldgood,
        h_new=hgood & ~oldgood,
        h_indexed_outside=labels.visible & hgood,
        off_catalogue=masks["unindexed"] & strict,
    )
    if role == "history":
        masks.update(
            np_clear=masks["np"] & strict,
            np_contact=masks["np"] & ~strict,
            np_missing=masks["np"] & masks["unindexed"],
            np_listed=masks["np"] & ~masks["unindexed"],
            e180_clear=masks["enveda"] & strict,
        )
    counts = dict(
        screen=full[:, 0],
        literal=exact,
        resolved=resolved,
        projected=correct.any(1),
        distinct=hgood,
        old=oldgood,
        increment=hgood & ~oldgood,
        both=hgood & oldgood,
    )
    counts.update({"screen_" + label: full[:, i + 1] for i, label in enumerate(pack.screen.density.POLICIES)})
    assert tuple(counts)[: len(CONTACTS)] == CONTACTS
    credits, losses, writers, controls = {}, {}, {}, {}
    credits["db"], losses["db"] = baseline.decompose(rows["db"], indexed, m.groups, labels.known)
    controls["db"] = "db"
    for label, z in zip(order.ARMS, rows["logits"], strict=True):
        credits[label], losses[label] = baseline.decompose(
            np.column_stack([rows["db"], z]), fulltruth, groups, labels.known
        )
        writers[label] = baseline.decompose(z, raw, rows["groups"], labels.known)[0]
        controls[label] = "completion" if label in ("split", "separate") else "db"
    require(
        np.array_equal(credits["db"], facts["results"][:, 0])
        and np.array_equal(credits["completion"], facts["results"][:, 3]),
        "39334 failed to reproduce",
    )
    stats = baseline.summarize(role, labels, masks, distinct, credits, losses, controls, writers)
    stats["audit"] = audit(counts, masks)
    print(role, stats["points"], stats["audit"]["clear_absent"], flush=True)
    return stats, dict(
        correct=correct,
        distinct=distinct,
        completion=valid_old,
        screen=full,
        literal=exact,
        resolved=resolved,
        results=np.stack(list(credits.values()), 1),
        losses=np.stack(list(losses.values()), 1),
        owners=labels.ids,
    )


def run(pin):
    from types import SimpleNamespace

    rows = order.load(pin)
    refs = order.base.references()
    original, source = frozen.openings()
    projection = pack.screen.load(pack.PIN)
    menu, raw = pack.drawings(order.inventory.PIN)
    sk = order.inventory.load(order.SKELETON)
    panels = {role: receivers(role) for role in order.ROLES}
    truth = np.concatenate([p[4] for p in panels.values()])
    keys = np.concatenate([p[1] for p in panels.values()])
    texts = sum((list(p[3]) for p in panels.values()), [])
    ptr = projection["ptr"]
    hit, exact, resolved, contacts = addresses(sk, menu, raw, ptr, truth, keys, texts)
    coverage = np.column_stack(
        [hit, hit[:, None] & ((projection["ranks"] > 0) & (projection["ranks"] <= 128))]
    )
    owner = np.searchsorted(ptr[1:], np.flatnonzero(hit), side="right")
    full = np.zeros((len(keys), coverage.shape[1]), bool)
    np.logical_or.at(full, owner, coverage[hit])
    print("addresses", contacts, flush=True)
    saved = dict(hits=np.flatnonzero(hit))
    reports = {}
    base = 0
    for role, (family, key, known, _, _) in panels.items():
        flags = {k.removeprefix(role + "_"): v for k, v in original.items() if k.startswith(role + "_")}
        selected = {k.removeprefix(role + "_"): v for k, v in rows.items() if k.startswith(role + "_")}
        ids = proj.k1.supply.raw(role).ids
        trial = order.base.price.observed_event.trial("path_reader_issue")
        physical = json.loads(checked(trial.root / (role + "_grade.json"), baseline.GRADE[role]).read_bytes())
        require(
            physical["truth"] == baseline.control.data.sha(key)
            and physical["owners"] == grammar.sha(ids)
            and physical["family"] == baseline.control.data.sha(family),
            "changed role identity",
        )
        labels = SimpleNamespace(family=family, known=known, ids=ids, visible=flags["cell_visible"])
        sl = slice(base, base + len(key))
        stats, obs = evaluate(
            role, selected, flags, labels, refs[role], hit, full[sl], exact[sl], resolved[sl]
        )
        require(
            abs(stats["points"]["completion"] - source["results"][role]["points"]["independent.free.train"])
            < 1e-12,
            "changed completion",
        )
        reports[role] = stats
        saved.update({role + "_" + k: v for k, v in obs.items()})
        base = sl.stop
    path = ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **saved)
    return dict(
        pin=pin,
        grade=grammar.digest(__file__),
        parent=frozen.PIN,
        sha=grammar.digest(path),
        contacts=contacts,
        results=reports,
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("order")
    args = p.parse_args()
    with usage.Scope() as scope:
        doc = run(args.order)
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["usage"], doc["scope"])
    grammar.stamp(ROOT / "grade.json", doc)
