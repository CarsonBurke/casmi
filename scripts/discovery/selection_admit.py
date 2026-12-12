"""Apply the same composition prior before admission and on two fixed physical readers."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.inverse import path_marginal
from scripts.discovery import observed_physical_products as offers
from scripts.discovery import observed_search_rank as gate
from scripts.discovery import path_marginal_replay as physical
from scripts.discovery import selection_admit_counts as schema
from scripts.discovery import selection_capture as comparison
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = schema.ROOT / "issued"
TABLE = "7ae2e2e0e9604a2c1aa8bd5e209b8e64013faa3bc874ef1455cce977d759d927"
CAPTURE = "711ab51f566c8c80fca67041a2f13f268eca95c5c9b23e8dc2b895c1c24a5de4"
ROLES = ("history", "prospective")
ARMS = ("products", "density")
PRIMARY = ("both", "activity")


def binding():
    return dict(
        schema="casmi.density.admission.v1",
        producer=digest(__file__),
        table=TABLE,
        comparison=CAPTURE,
        order=offers.PRODUCTS,
        score=physical.PRICE,
        activity=physical.ACTIVITY,
        source=gate.binding(),
        types=list(ROLES),
        helpers={
            m.__name__: digest(m.__file__)
            for m in (gate.early, gate.rank, schema, comparison, physical.source, path_marginal, offers.ext)
        },
        primary=list(PRIMARY),
        allow_promotion=False,
    )


def activity():
    lock = physical.locked.LOCK
    require(digest(lock) == physical.PRICE, "unverified K2 prices")
    hdr = json.loads(lock.read_bytes())["binding"]
    source = physical.source
    require(
        hdr["pressures"] == physical.ACTIVITY
        and hdr["fit"] == source.FIT
        and hdr["source"] == source.CONTROL,
        "unrelated activity posterior",
    )
    doc, tape = source.read(physical.ACTIVITY)
    old, proof = offers.menus()
    controls = {}
    for role in ROLES:
        before = old[role]["products"]
        ref = hdr["roles"][role]
        signed = ref["products"]
        require(
            sha(before.sid) == signed["sid"]
            and sha(before.groups) == signed["groups"]
            and sha(before.scores) == signed["input"]
            and doc["report"][role]["owners"] == proof["reports"][role]["owners"] == ref["owners"],
            "different physical menu",
        )
        terms = dict(zip((*source.ARMS, *source.PEER, *source.FIELDS), tape[role], strict=True))
        effects = np.stack((terms["native"], terms["mix"]))
        initial = before.scores + effects[0]
        final = path_marginal.prices(before.groups, before.scores, effects)
        require(
            sha(initial) == signed["hashes"]["independent"] and sha(final) == signed["hashes"]["marginal"],
            "39551/52 prices changed",
        )
        controls[role] = (before, effects, final, ref["owners"])
    return controls


def fixed(control, d):
    old, effect, integrated, _ = control
    shift = schema.density.project(d, old.groups)
    pre = old.scores + shift
    native = old.scores + effect[0]
    both = path_marginal.prices(old.groups, pre, effect)
    # Formula shifts commute with activity integration up to an owner constant.
    residual = both - integrated - shift
    row = np.arange(len(old.sid))
    center = residual[row, old.valid.argmax(1)]
    error = np.max(abs((residual - center[:, None])[old.valid]), initial=0.0)
    require(error < 1e-10, "formula-dependent activity translation")
    return dict(
        pre=old.scores, post=pre, native=native, density=native + shift, activity=integrated, both=both
    )


def order(role, control, energies, certs, coefficient, d):
    original, _, _, owner = control
    start = perf_counter()
    bank, layout, z, _ = gate.rank.open_all(role, *gate.source.PINS[role])
    routes = bank.search.routes
    require(sha(bank.ids) == owner, "wrong active owners")
    products = gate.model.adjustments(role, routes)["products"]
    increments = dict(products=products, density=products + schema.density.project(d, routes.group))
    opened = perf_counter()
    results, info = gate.early.order(
        bank,
        layout,
        z,
        energies[role],
        energies["public"],
        coefficient,
        certs,
        certs.resolve,
        arms=ARMS,
        adjustment=increments,
    )
    require(
        all(np.array_equal(x[0], getattr(original, name)) for name, x in results.items()),
        "control gate not reproduced",
    )
    fresh = SimpleNamespace(**{k: v[1] for k, v in results.items()}, valid=results["sid"][1] >= 0)
    require(
        not np.isin(fresh.sid, bank.search.banned).any()
        and np.array_equal(fresh.valid, original.valid)
        and np.array_equal(fresh.gate, fresh.scores),
        "invalid density support",
    )
    take = offers.ext.alignment(original, fresh)
    a, b = np.nonzero(take >= 0)
    delta = schema.density.project(d, fresh.groups)
    err = float(np.max(abs(fresh.scores[a, b] - original.scores[a, take[a, b]] - delta[a, b]), initial=0.0))
    require(err < 1e-10, "wrong shared products")
    new = fresh.valid & (take < 0)
    info.update(
        owners=owner,
        observed=int(layout.offsets[-1]),
        load_s=opened - start,
        gate_s=perf_counter() - opened,
        added=int(new.sum()),
        distinct=int(np.unique(fresh.sid[new]).size),
        questions=int(new.any(1).sum()),
        one=int((fresh.sid[:, 0] != original.sid[:, 0]).sum()),
        max_error=err,
    )
    return fresh, info


def issue(scope):
    proof = binding()
    require(not ROOT.exists(), "already issued")
    density = schema.load(TABLE).dense()
    control = activity()
    receipt = comparison.ROOT / "receipt.json"
    require(digest(receipt) == CAPTURE, "wrong density baseline")
    locked = json.loads(receipt.read_bytes())["release"]
    base, _ = schema.market.load(comparison.PIN)
    check = {}
    for role in ROLES:
        group, scores = base[role]
        live = np.isfinite(scores["base"])
        adjusted = scores["tilt"].copy()
        adjusted[live] -= scores["size"][live] - scores["base"][live]
        require(sha(adjusted) == locked["reports"][role]["scores"]["density"], "different 39643 control")
        expected = fixed(control[role], density)["density"]
        valid = live[:, :128]
        check[role] = float(np.max(abs(expected[valid] - adjusted[:, :128][valid]), initial=0))
        require(
            check[role] < 1e-10 and np.array_equal(group[:, :128], control[role][0].groups),
            "wrong density shift",
        )
    del base
    energies = gate.sweep.load(gate.previous.SWEEP)
    certs = gate.bundle.Certificates(gate.sweep.ASSETS / "identity", gate.sweep.PINS["identity"])
    coeff = float(gate.basis.load_weights()[0])
    summary = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "issued"
        stage.mkdir()
        for role in ROLES:
            menu, summary[role] = order(role, control[role], energies, certs, coeff, density)
            path = stage / (role + ".npz")
            np.savez(path, **{k: getattr(menu, k) for k in gate.early.FIELDS})
            scores = fixed(control[role], density)
            summary[role].update(
                file=digest(path), hashes={k: sha(x) for k, x in scores.items()}, verified_density=check[role]
            )
            print(role, {k: v for k, v in summary[role].items() if k not in ("owners", "hashes")}, flush=True)
        doc = dict(binding=proof, reports=summary, scope=scope.report(), usage=usage.process())
        require(binding() == proof, "changed admission code")
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(digest(ROOT / "receipt.json"), usage.process(), scope.report())


def load(pin):
    path = ROOT / "receipt.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "different decision receipt")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding() and tuple(doc["reports"]) == ROLES, "crossed gate decisions")
    control = activity()
    d = schema.load(TABLE).dense()
    result = {}
    for role, info in doc["reports"].items():
        path = ROOT / (role + ".npz")
        require(not path.is_symlink() and digest(path) == info["file"], "different density gate")
        with np.load(path, allow_pickle=False) as f:
            fresh = SimpleNamespace(**dict(f), valid=f["sid"] >= 0)
        scores = fixed(control[role], d)
        require(
            info["hashes"] == {k: sha(v) for k, v in scores.items()} and info["owners"] == control[role][3],
            "changed K2 scores",
        )
        result[role] = (control[role], fresh, scores)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
