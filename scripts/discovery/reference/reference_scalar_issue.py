"""Lock sparse measured and calibrated catalogue prices without opening outcomes."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import observed_bank, observed_issue
from scripts.discovery import reference_null_issue as old
from scripts.discovery import reference_portable_local as mounted
from scripts.discovery import reference_scalar as model
from scripts.discovery import regate_innovation_prices as scalar
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reference_scalar_20261212")
SCALAR = "83ab54096a3b0cf9ee0e703b08e9097496d91fd17f62986dc1db0147e5dd5fca"
VIEWS = {"history": ("history", "strict"), "prospective": ("prospective", "alternate", "strict")}
ARMS = ("base", "direct", "late", "guarded", "half", "low", "high")
first = old.first


def binding():
    return dict(
        schema="reference.scalar.v1",
        issuer=digest(__file__),
        model=digest(model.__file__),
        views={k: list(v) for k, v in VIEWS.items()},
        arms=list(ARMS),
        scalar=SCALAR,
        runtime=mounted.PIN,
        fit=old.FIT,
        tapes=[first.BASE, first.ALTERNATE],
        sources={m.__name__: digest(m.__file__) for m in (first, old, first.model, scalar)},
        allow_promotion=False,
    )


def archived(view, bank, layout, q, mod, assets):
    length = np.empty(len(q.scan), np.int64)
    length[q.scan] = np.diff(q.native[0])
    t = first.tokens.load(view, first.ALTERNATE if view == "alternate" else first.BASE)
    lib = first.library
    if view == "alternate":
        ref = lib._arrays(first.panel_spectra.LIBRARY, {"peak_off": lib.PHYSICAL["peak_off"]})
    else:
        ref = lib._arrays(lib.REF, {"peak_off": lib.STAGE["peak_off"]})
    require(np.array_equal(t.ids, bank.ids), "wrong owner order")
    widths = ref.peak_off[t.reference + 1] - ref.peak_off[t.reference]
    owner, logits = old.observation(t, length, widths, assets.law.weight)
    raw, total = first.model.access(owner, logits, len(t.ids))
    table = SimpleNamespace(owner=owner, peaks=np.diff(q.native[0][q.starts]))
    estimate = SimpleNamespace(link=raw, total=total)
    safe = mod.runtime.constrained(table, estimate, assets.law)
    keys = np.repeat(np.arange(len(owner)), np.diff(t.off))
    at = np.searchsorted(layout.slot[1:], t.position, side="right")
    edges = SimpleNamespace(
        link=keys,
        sid=t.sid,
        owner=owner[keys],
        positions=t.position,
        groups=bank.search.routes.group[layout.routes[at]],
    )
    return SimpleNamespace(raw=estimate, safe=safe, edges=edges)


def publish():
    proof = binding()
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / "receipt.json").exists(), "sealed")
    mod, assets = mounted.mounted()
    require(np.array_equal(old.fit.load(old.FIT)["all_sources"], assets.law.weight), "changed law")
    scores, doc = scalar.load(SCALAR)
    cert = first.bundle.Certificates(first.sweep.ASSETS / "identity", first.sweep.PINS["identity"])
    reports = {}
    for role, views in VIEWS.items():
        bank = observed_bank.open_bank(role, first.census.PINS[role][0])
        layout = observed_issue.Layout(bank)
        require(sha(bank.ids) == doc["owners"][role], "wrong owners")
        chosen, prices = scores[role]["balanced"]
        energy = prices["D"]["scalar"]
        q = first.match.acquisitions(role, bank.search)
        q.ids = bank.ids
        q.adduct = np.where(q.adduct == None, "", q.adduct)  # noqa: E711
        for view in views:
            if view == "strict":
                table = mod.runtime.measure(assets.index, q)
                direct = mod.runtime.scores(table, assets.law.weight)
                evidence = SimpleNamespace(
                    edges=mod.runtime.address(assets.index, table, bank),
                    raw=direct,
                    safe=mod.runtime.constrained(table, direct, assets.law),
                )
            else:
                evidence = archived(view, bank, layout, q, mod, assets)
            e = evidence.edges
            at = np.searchsorted(layout.slot[1:], e.positions, side="right")
            require(
                np.array_equal(bank.sid[layout.starts[at] + e.positions - layout.slot[at]], e.sid)
                and np.array_equal(bank.search.routes.owner[layout.routes[at]], e.owner)
                and np.array_equal(bank.search.routes.group[layout.routes[at]], e.groups),
                "invalid alias",
            )
            menu = model.union(chosen, energy, e)
            require(not (menu.sid[~np.isfinite(menu.partition)] >= 0).any(), "unknown reference partition")
            repeats, _ = first.rank.repeats(menu.sid, cert, cert.resolve)
            require(not repeats, "duplicate metric identity in union")
            file = ROOT / f"{role}_{view}.npz"
            with file.open("xb") as f:
                np.savez(
                    f,
                    **vars(menu),
                    raw=evidence.raw.link,
                    safe=evidence.safe.link,
                    **(
                        dict(identity=assets.index.key[table.key], owner=table.owner)
                        if view == "strict"
                        else {}
                    ),
                )
            decisions = orders(menu, evidence.raw.link, evidence.safe.link)
            reports[file.stem] = dict(
                sha=digest(file),
                owners=sha(bank.ids),
                base=sha(energy),
                sid=sha(chosen.sid),
                scores={k: sha(v) for k, v in decisions.items()},
                n=len(e.sid),
                added=int((menu.col >= menu.width).sum()),
            )
            print(file, reports[file.stem]["added"], usage.process(), flush=True)
    require(binding() == proof, "changed issuer")
    with (ROOT / "receipt.json").open("x") as f:
        json.dump(dict(binding=proof, reports=reports), f, indent=2)
    print(digest(ROOT / "receipt.json"), flush=True)


def orders(m, raw, safe):
    mid = 0.5 * (raw + safe)
    direct = model.price(m, raw, 0.04)
    return dict(
        base=m.energy,
        direct=direct,
        late=direct[:, : m.width],
        guarded=model.price(m, safe, 0.04),
        half=model.price(m, mid, 0.04),
        low=model.price(m, mid, 0.01),
        high=model.price(m, mid, 0.15),
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        publish()
    print(scope.report(), usage.process())
