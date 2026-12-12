"""Apply one signed composition likelihood per route before the physical top-128 gate."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_bundle as bundle
from scripts.discovery import observed_early_issue as sweep
from scripts.discovery import observed_early_rank as early
from scripts.discovery import observed_early_release as previous
from scripts.discovery import observed_early_table as basis
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as source
from scripts.discovery import observed_search_release as model
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

CONTROL = "0254d786aecb18919ceb8fd8c9aa8f85c8866bd18d4592c20c13043b10164216"
ROOT = model.chemistry.ROOT / "orders"
ARMS = ("full", *model.ARMS)


def binding():
    return dict(
        schema="casmi.discovery.composition.orders.v1",
        control=CONTROL,
        support=previous.binding(),
        head=model.HEAD,
        evidence=model.PIN,
        code=data.digest(__file__),
        adapter=data.digest(model.__file__),
        arms=list(ARMS),
        allow_promotion=False,
    )


def delta_stats(a):
    leaders = a["sid"][:, :, 0]
    groups = a["groups"][:, :, 0]
    return {
        arm: dict(
            changed_leader=int((leaders[j] != leaders[0]).sum()),
            changed_root=int((groups[j] != groups[0]).sum()),
            changed_prefix=int((a["sid"][j] != a["sid"][0]).any(1).sum()),
        )
        for j, arm in enumerate(ARMS)
    }


def issue(stage, role, energies, control, certs, coefficient):
    bank, layout, z, _ = rank.open_all(role, *source.PINS[role])
    routes = bank.search.routes
    increments = model.adjustments(role, routes)
    for v in increments.values():
        model.update(routes, v)
    start = perf_counter()
    values, audit = early.order(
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
    elapsed = perf_counter() - start
    reference = control[role]["full"]
    require(all(np.array_equal(values[k][0], getattr(reference, k)) for k in early.FIELDS), "changed control")
    path = stage / (role + ".npz")
    np.savez(path, **values)
    return dict(
        n=len(bank.ids),
        owners=data.sha(bank.ids),
        checksum=data.digest(path),
        bytes=path.stat().st_size,
        elapsed=elapsed,
        changes=delta_stats(values),
        audit=audit,
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT.parent) as tmp:
        proof = binding()
        control, _ = previous.load(CONTROL)
        energies = sweep.load(previous.SWEEP)
        certs = bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
        coefficient = float(basis.load_weights()[0])
        stage = Path(tmp) / "orders"
        stage.mkdir()
        reports = {}
        for role in source.PINS:
            reports[role] = issue(stage, role, energies, control, certs, coefficient)
            print(role, reports[role], flush=True)
        require(proof == binding(), "changed producer")
        report = dict(binding=proof, roles=reports, usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
        print(data.digest(ROOT / "receipt.json"), report["usage"], report["scope"])


def load(pin):
    path = ROOT / "receipt.json"
    require(ROOT.resolve() == ROOT.absolute() and data.digest(path) == pin, "wrong order release")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding() and tuple(doc["roles"]) == tuple(source.PINS), "different policy")
    result = {}
    for role, info in doc["roles"].items():
        path = ROOT / (role + ".npz")
        require(
            not path.is_symlink()
            and path.stat().st_size == info["bytes"]
            and data.digest(path) == info["checksum"],
            "different scores",
        )
        with np.load(path, allow_pickle=False) as f:
            arrays = {}
            for field, dtype in early.FIELDS.items():
                x = f[field]
                require(
                    x.dtype == dtype and x.shape == (len(ARMS), info["n"], rank.DEPTH), "different menu axes"
                )
                x.flags.writeable = False
                arrays[field] = x
        result[role] = {
            name: SimpleNamespace(**{k: x[j] for k, x in arrays.items()}, valid=arrays["sid"][j] >= 0)
            for j, name in enumerate(ARMS)
        }
    return result, doc


if __name__ == "__main__":
    main()
