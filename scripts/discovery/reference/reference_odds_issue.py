"""Project signed conditional reference mass onto every represented physical slot."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, logsumexp

from casmi import usage
from scripts.discovery import observed_bundle as bundle
from scripts.discovery import observed_early_issue as sweep
from scripts.discovery import observed_early_rank as early
from scripts.discovery import observed_early_release as orders
from scripts.discovery import observed_early_table as basis
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as census
from scripts.discovery import panel_spectra
from scripts.discovery import raw_references_library as library
from scripts.discovery import raw_references_match as match
from scripts.discovery import raw_references_tokens as tokens
from scripts.discovery import reference_odds as model
from scripts.discovery import reference_odds_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha

FIT = "ea3f99ef968807db4e8953e1ac0b726ecb95525762ffbc459a0b241d132042ca"
CONTROL = "0254d786aecb18919ceb8fd8c9aa8f85c8866bd18d4592c20c13043b10164216"
BASE = "fe47d9ee81dfa87e8a35cbfcc71e2281e56e98170dec48a4433a0f6e475d99a2"
ALTERNATE = "5e83b87cccab24d6526ab2667de92cba3f72d36157b2fabbe94fa432c9897063"
VIEWS = {"history": ("history",), "test": ("test",), "prospective": ("prospective", "alternate")}
PROB = {"p01": 0.01, "p04": 0.04, "p15": 0.15, "late04": 0.04}
ROOT = fit.ROOT / "orders"


def binding():
    return dict(
        schema="physical.access.1",
        issuer=digest(__file__),
        model=FIT,
        features=digest(model.__file__),
        adapter=digest(tokens.__file__),
        sources=[BASE, ALTERNATE],
        control=CONTROL,
        sweep=orders.SWEEP,
        public=basis.TAPE,
        arms=PROB,
        sequence=list(PROB),
        views={k: list(v) for k, v in VIEWS.items()},
        allow_promotion=False,
    )


def length_index(role, bank):
    q = match.acquisitions(role, bank.search)
    widths = np.empty(len(q.scan), np.int64)
    widths[q.scan] = np.diff(q.native[0])
    return widths


def evidence(view, weights, widths, bank, layout):
    alt = view == "alternate"
    pin = ALTERNATE if alt else BASE
    t = tokens.load(view, pin)
    require(np.array_equal(bank.ids, t.ids), "crossed raw owners")
    if alt:
        ref = library._arrays(panel_spectra.LIBRARY, {"peak_off": library.PHYSICAL["peak_off"]})
    else:
        ref = library._arrays(library.REF, {"peak_off": library.STAGE["peak_off"]})
    lengths = ref.peak_off[t.reference + 1] - ref.peak_off[t.reference]
    require(
        tokens.FEATURES[:6] == ("full", "fragment", "matched", "matched_fragment", "ppm", "same_carrier"),
        "feature layout",
    )
    x = model.encode(t.link, t.scan, t.reference, t.values[:, :6], widths[t.scan], lengths)
    owner = np.empty(len(x), np.int64)
    owner[t.link] = t.owner
    require(
        np.array_equal(owner[t.link], t.owner) and (np.diff(owner) >= 0).all(),
        "identity spans more than one bag",
    )
    lr, total = model.access(owner, x @ weights, len(t.ids))
    multiplicity = np.diff(t.off)
    key = np.repeat(np.arange(len(lr)), multiplicity)
    slot_owner = owner[key]
    require(
        ((layout.offsets[slot_owner] <= t.position) & (t.position < layout.offsets[slot_owner + 1])).all()
        and len(np.unique(t.position)) == len(t.position),
        "invalid reference addressing",
    )
    slot_lr = lr[key] - np.log(multiplicity[key])
    represented = np.full(len(t.ids), -np.inf)
    np.logaddexp.at(represented, slot_owner, slot_lr)
    require((represented <= total + 1.0e-10).all(), "reference mass exceeds measured support")
    return SimpleNamespace(
        idx=np.searchsorted(slot_owner, np.arange(len(t.ids) + 1)),
        position=t.position,
        key=key,
        sid=t.sid,
        slot_lr=slot_lr,
        total=total,
        represented=represented,
    )


def prefix(old, new, key, updated, depth, late=False):
    """Exact candidate set after nonnegative updates.

    Every omitted unmodified identity still has at least depth better distinct
    identities. An updated identity retains its best physical representative.
    """
    if late:
        take = np.isin(new, old)
        new, key, updated = new[take], key[take], updated[take]
    if len(new):
        # Alias winners are independent of the prior. A key's members share
        # equal added mass and therefore retain their previous relative order.
        order = np.lexsort((new, -updated, key))
        _, first = np.unique(key[order], return_index=True)
        retained = order[first]
    else:
        retained = np.empty(0, np.int64)
    union = np.r_[old[~np.isin(old, new)], new[retained]]
    require(len(union) >= len(old), "lost a certified original identity")
    return union


def update(old, energy, offset, pos, key, lr, log_z, prior, depth, *, late=False):
    corrected = np.logaddexp(energy[pos - offset], log_z + model.logit(prior) + lr)
    pool = prefix(old, pos, key, corrected, depth, late=late)
    slot = np.argsort(pos)
    lookup = np.searchsorted(pos[slot], pool)
    represented = np.isin(pool, pos)
    score = energy[pool - offset].copy()
    score[represented] = corrected[slot[lookup[represented]]]
    first = np.lexsort((pool, -score))[:depth]
    return pool[first], score[first]


def set_row(y, j, i, pos, values, groups, sids, native):
    payload = dict(positions=pos, scores=values, native=native, groups=groups, sid=sids)
    for k, v in payload.items():
        y[k][j, i, : len(v)] = v


def role_projection(role, price, control, certs, coeff, weights, profile):
    bank, layout, z, menus = rank.open_all(role, *census.PINS[role])
    old = control["full"]
    n, depth = old.sid.shape
    require(np.array_equal(bank.ids, menus["evidence"].ids), "underlying proposal order")
    widths = length_index(role, bank)
    support = {v: evidence(v, weights, widths, bank, layout) for v in VIEWS[role]}
    changes = {}
    for v, t in support.items():
        changes[v] = {
            k: np.repeat(getattr(old, k)[None], len(PROB), axis=0)
            for k in ("positions", "sid", "groups", "scores", "native")
        }
        changes[v]["total"] = t.total
        changes[v]["represented"] = t.represented
    routes = bank.search.routes
    start = layout.starts - layout.slot[:-1]
    log_mass = np.log(routes.probability[layout.routes]) - np.log(routes.visible[layout.routes])
    local = price["public"][bank.sid]
    tested, occupied, contacts = 0, 0, 0
    for i in range(n):
        if not any(t.idx[i] != t.idx[i + 1] for t in support.values()):
            continue
        occupied += 1
        if profile and occupied % 19:
            continue
        a, b = layout.offsets[i : i + 2]
        sl = slice(*layout.route_off[i : i + 2])
        groups = layout.routes[sl]
        width = routes.visible[groups]
        compact = np.arange(a, b) + np.repeat(start[sl], width)
        energy = early.prices(
            z[0, a:b],
            price[role][a:b],
            local[compact],
            coeff,
            width,
            log_mass[sl],
            arms=("full",),
        )["full"][1]
        points = old.positions[i]
        previous = points[points >= 0]
        require(
            np.array_equal(energy[previous - a], old.scores[i, : len(previous)])
            and np.array_equal(bank.sid[compact[previous - a]], old.sid[i, : len(previous)]),
            "cannot reconstruct signed control",
        )
        log_z = logsumexp(energy)
        tested += b - a
        stops = layout.slot[sl.start + 1 : sl.stop + 1]
        for v, t in support.items():
            r = slice(*t.idx[i : i + 2])
            pos = t.position[r]
            if not len(pos):
                continue
            require(np.array_equal(bank.sid[compact[pos - a]], t.sid[r]), "wrong evidence addresses")
            contacts += len(pos)
            for j, (name, p) in enumerate(PROB.items()):
                slots, score = update(
                    previous,
                    energy,
                    a,
                    pos,
                    t.key[r],
                    t.slot_lr[r],
                    log_z,
                    p,
                    depth,
                    late=name.startswith("late"),
                )
                group = routes.group[groups[np.searchsorted(stops, slots, side="right")]]
                set_row(changes[v], j, i, slots, score, group, bank.sid[compact[slots - a]], z[0, slots])
                if profile and not name.startswith("late") and len(np.unique(t.key[r])) == len(pos):
                    dense = energy.copy()
                    dense[pos - a] = np.logaddexp(dense[pos - a], log_z + model.logit(p) + t.slot_lr[r])
                    require(np.array_equal(rank.prefix(dense, depth) + a, slots), "dense disagreement")
    print("projected", role, occupied, tested, contacts, usage.process(), flush=True)
    for v, m in changes.items():
        duplicates, _ = rank.repeats(m["sid"].reshape(-1, depth), certs, certs.resolve)
        require(not duplicates, "duplicate representative after reference update")
        require(
            np.array_equal(m["sid"] >= 0, np.repeat((old.sid >= 0)[None], len(PROB), axis=0)),
            "unexpected depth change",
        )
        altered = (m["sid"][:, :, 0] != old.sid[:, 0]).sum(axis=1)
        print(
            "access",
            v,
            int(np.isfinite(m["total"]).sum()),
            int(np.isfinite(m["represented"]).sum()),
            int((expit(m["total"] + model.logit(0.04)) >= 0.5).sum()),
            "changed",
            altered,
            flush=True,
        )
    return bank.ids, changes


def publish(profile):
    require(profile or not ROOT.exists(), "already issued")
    weights = fit.load(FIT)
    price = sweep.load(orders.SWEEP)
    old, doc = orders.load(CONTROL)
    coeff = float(basis.load_weights()[0])
    certs = bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
    with TemporaryDirectory(dir=fit.ROOT) as tmp:
        stage = Path(tmp)
        proofs = {}
        for role in VIEWS:
            ids, changes = role_projection(role, price, old[role], certs, coeff, weights, profile)
            owners = sha(ids)
            require(owners == doc["reports"][role]["owners"], "different raw owners")
            if not profile:
                for view, y in changes.items():
                    path = stage / f"{view}.npz"
                    np.savez(path, **y)
                    proofs[view] = dict(role=role, n=len(ids), owners=owners, sha256=digest(path))
        if not profile:
            receipt = dict(binding=binding(), views=proofs)
            (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
            stage.rename(ROOT)
            print("issued", digest(ROOT / "receipt.json"), usage.process(), flush=True)


def load(pin):
    doc = json.loads(library._bound(ROOT / "receipt.json", pin).read_bytes())
    require(
        doc["binding"] == binding() and set(doc["views"]) == {v for a in VIEWS.values() for v in a},
        "incomplete issue",
    )
    out = {}
    for view, info in doc["views"].items():
        path = library._bound(ROOT / f"{view}.npz", info["sha256"])
        with np.load(path, allow_pickle=False) as raw:
            y = dict(raw)
        require(
            view in VIEWS[info["role"]]
            and all(
                y[k].shape == (len(PROB), info["n"], rank.DEPTH) and y[k].dtype == early.FIELDS[k]
                for k in ("sid", "positions", "groups", "scores", "native")
            )
            and y["total"].shape == y["represented"].shape == (info["n"],),
            "invalid projection layout",
        )
        for x in y.values():
            x.flags.writeable = False
        out[view] = y
    return out, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["profile", "issue"])
    with usage.Scope() as scope:
        publish(parser.parse_args().action == "profile")
    print(scope.report())
