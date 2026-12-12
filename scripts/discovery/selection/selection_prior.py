"""Public occurrence measures on authenticated two-cut and written menus."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.inverse import selection
from scripts.discovery import observed_early_issue as sweep
from scripts.discovery import observed_early_release as early
from scripts.discovery import observed_issue_release, observed_search
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_completion_raw_k2_rank as order
from scripts.discovery import transfer_prior_lookup as lookup
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_selection_prior_20261212")
ORDER = "cd60390690ef57c1a3e931f895f5c7bb205f4550c9c341c8930e1b79cde908ad"
ROLES = ("history", "prospective")
WRITER = "independent.free.train"
PRIMARY = ("writer.tilt", "writer.base")


def binding():
    return dict(
        schema="casmi.public.occurrence.v1",
        inventory=observed_search.PINS,
        public=lookup.provenance(True),
        score=early.SWEEP,
        products=order.price.CONTROL,
        order=ORDER,
        writer=WRITER,
        arms=list(selection.POLICIES),
        roles=list(ROLES),
        primary=list(PRIMARY),
        source=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (observed_search, lookup, sweep, early, order, selection)
        },
        allow_promotion=False,
    )


def anchors():
    # No query answers or support inferred from answers here. The whole
    # catalogued and written membership is bound to the signed physical tape.
    decisions = order.load(ORDER)
    reference = order.references()
    menus = {}
    for role in ROLES:
        menu, values, owners = reference[role]
        rows = {k.removeprefix(role + "_"): v for k, v in decisions.items() if k.startswith(role + "_")}
        require(
            order.price.ARMS[0] == "independent"
            and np.array_equal(rows["db"], np.where(menu.valid[None], values, -np.inf))
            and np.array_equal(menu.sid, rows["sid"]),
            "different catalogued candidates",
        )
        db = rows["db"][0]
        novel = rows["logits"][order.ARMS.index(WRITER)]
        group = np.column_stack((menu.groups, rows["group"]))
        score = np.column_stack((db, novel))
        support = np.isfinite(score)
        require(
            group.shape == score.shape == (len(menu.sid), 256)
            and np.all(group[support] >= 0)
            and np.all(np.isneginf(score[~support]))
            and np.array_equal(support[:, :128], menu.sid >= 0)
            and not np.isfinite(novel[rows["alias"] < 0]).any(),
            "changed registry or writing support",
        )
        raw = observed_search.load(role, observed_issue_release.PINS[role][0])
        require(
            data.sha(raw.ids) == owners
            and np.isin(group[support], raw.routes.group[raw.routes.active]).all(),
            "unrecognized raw owner or formula",
        )
        ids = np.full_like(group, -1)
        ids[:, :128] = menu.sid
        menus[role] = dict(
            id=ids,
            group=group,
            price=score,
            owner=owners,
            slot=data.sha(rows["slots"]),
            alias=data.sha(rows["alias"]),
        )
    return menus


def correction(menu, visible, counts, totals, public, flags, denied):
    ids, group, price = menu["id"], menu["group"], menu["price"]
    live = np.isfinite(price)
    direct = ids >= 0
    require(
        ids.dtype.kind == "i"
        and not direct[:, 128:].any()
        and (ids[direct] < len(flags)).all()
        and np.isin(group[live], visible).all(),
        "invalid chemical membership",
    )
    # On the prospective population a historical withdrawal can still occur
    # as a rival under the already issued model. Keep the rival in the
    # denominator but never inspect its withdrawn paper or registry record.
    withheld = direct & np.isin(ids, denied)
    actual = direct & ~withheld
    idx = np.full_like(group, -1)
    idx[live] = np.searchsorted(visible, group[live])
    individual = selection.replacement(
        totals, counts[idx[actual], 0], flags[ids[actual]], public[ids[actual]]
    )
    table = selection.population(totals, counts)
    out = selection.apply(price, idx, actual, table, individual)
    require(
        all(np.array_equal(np.isfinite(x), live) for x in out.values()),
        "changed support",
    )
    return dict(base=price, **out), int(withheld.sum())


def project():
    proof = binding()
    menus = anchors()
    bank = observed_search.catalogue()
    flags_path = lookup.ISO / "flags.npy"
    require(data.digest(flags_path) == proof["public"]["flags"], "changed public flags")
    flags = np.load(flags_path, allow_pickle=False, mmap_mode="r")
    public = sweep.load(early.SWEEP)["public"]
    denied = observed_search.exclusions("history")
    require(
        np.isin(lookup.mask_rows()[0], denied).all() and not np.isin(menus["history"]["id"], denied).any(),
        "historical mask mismatch",
    )
    use = np.zeros(len(bank.mass), bool)
    for m in menus.values():
        active = np.isfinite(m["price"])
        use[m["group"][active]] = True
        live = m["id"] >= 0
        g = m["group"][live]
        pos = m["id"][live] - bank.off[g]
        require(((pos >= 0) & (pos < bank.reps[g])).all(), "off-inventory catalogue address")
    totals, counts = selection.census(bank.off, bank.reps, flags, denied, public, use)
    groups = np.flatnonzero(use)
    reports = {}
    payload = {}
    for role, menu in menus.items():
        out, withheld = correction(menu, groups, counts, totals, public, flags, denied)
        reports[role] = dict(
            owner=menu["owner"],
            alias=menu["alias"],
            slot=menu["slot"],
            sid=data.sha(menu["id"]),
            group=data.sha(menu["group"]),
            prices={name: data.sha(x) for name, x in out.items()},
            withheld=withheld,
            issued=int(np.isfinite(menu["price"]).sum()),
        )
        payload[role] = (menu["group"], out)
    doc = dict(
        binding=proof,
        totals=totals.tolist(),
        counts=data.sha(counts),
        groups=data.sha(groups),
        n=len(groups),
        reports=reports,
    )
    return payload, doc


def load(pin):
    path = ROOT / "receipt.json"
    require(path.absolute() == path.resolve() and data.digest(path) == pin, "different price receipt")
    previous = json.loads(path.read_bytes())
    payload, doc = project()
    require(doc == previous["binding"], "prices or source changed")
    return payload, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, doc = project()
    receipt = dict(binding=doc, scope=scope.report(), usage=usage.process())
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "receipt.json"
    with path.open("x") as f:
        json.dump(receipt, f, allow_nan=False, indent=2)
    print(
        data.digest(path),
        doc["totals"],
        doc["n"],
        [(k, v["issued"], v["withheld"]) for k, v in doc["reports"].items()],
        receipt["usage"],
        receipt["scope"],
    )
