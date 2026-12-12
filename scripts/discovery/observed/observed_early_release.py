"""Issue all four decisions together from their frozen common support."""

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
from scripts.discovery import observed_early_table as basis
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release
from scripts.discovery import observed_transfer_issue as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = basis.ROOT / "orders"
SWEEP = "a1ec503074bec64050ff6c9ebbab8e164ceff96123ce410286f418446728912c"


def binding():
    return dict(
        schema="observed.full.order.1",
        sweep=SWEEP,
        source=sweep.binding(),
        issuer=data.digest(__file__),
        orders=data.digest(early.__file__),
        arms=list(early.ARMS),
        depth=rank.DEPTH,
        allow_promotion=False,
    )


def controls(arrays, old, prices):
    require(
        all(np.array_equal(arrays[k][0], getattr(old, k)) for k in ("positions", "sid", "groups", "native"))
        and np.array_equal(arrays["gate"][0], old.scores),
        "different base addresses",
    )
    valid = old.valid
    ref = prices.cross[prices.arms.index("joint")]
    got = arrays["scores"][0]
    diff = (ref - got)[valid]
    maximum = float(np.max(np.abs(diff), initial=0))
    print("old max diff", maximum, flush=True)
    require(np.allclose(ref[valid], got[valid], rtol=1e-6, atol=2e-5), "different conditional score")

    def order(matrix):
        return np.argsort(np.where(valid, -matrix, np.inf), axis=1, kind="stable")

    changes = order(ref) != order(got)
    return dict(
        slots=int(valid.sum()),
        max_abs=maximum,
        std=float(np.std(diff)),
        changed_first=int(changes[:, 0].sum()),
        changed_25=int(changes[:, :25].any(1).sum()),
    )


def changes(arrays):
    valid = arrays["sid"] >= 0
    idx = np.argsort(np.where(valid, -arrays["scores"], np.inf), axis=2, kind="stable")
    leaders = np.take_along_axis(arrays["sid"], idx[:, :, :25], axis=2)
    groups = np.take_along_axis(arrays["groups"], idx[:, :, :1], axis=2)
    report = {}
    for j, name in enumerate(early.ARMS):
        x = leaders[j]
        common = ((x[:, :, None] == leaders[0, :, None, :]) & (x[:, :, None] >= 0)).any(2)
        report[name] = dict(
            orders=int(valid[j, :, 0].sum()),
            changed_first=int((x[:, 0] != leaders[0, :, 0]).sum()),
            changed_formula=int((groups[j] != groups[0]).sum()),
            retained_25=int(common.sum()),
            total_25=int((x >= 0).sum()),
        )
    return report


def issue_role(stage, role, price, old, certs, coeff):
    bank, layout, z, menus = rank.open_all(role, *observed_issue_release.PINS[role])
    start = perf_counter()
    arrays, audit = early.order(bank, layout, z, price[role], price["public"], coeff, certs, certs.resolve)
    elapsed = perf_counter() - start
    control = controls(arrays, menus["evidence"], old[role]["evidence"])
    report = changes(arrays)
    path = stage / f"{role}.npz"
    np.savez(path, **arrays)
    return dict(
        owners=data.sha(bank.ids),
        n=len(bank.ids),
        elapsed=elapsed,
        control=control,
        changes=report,
        audit=audit,
        sha256=data.digest(path),
        bytes=path.stat().st_size,
    )


def publish(scope):
    require(not ROOT.is_symlink() and not ROOT.exists(), "orders already issued")
    proof = binding()
    x = sweep.load(SWEEP)
    old, _ = prior.load(basis.TAPE)
    coeff = float(basis.load_weights()[0])
    certs = bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "orders"
        stage.mkdir()
        reports = {}
        for role in observed_issue_release.PINS:
            reports[role] = issue_role(stage, role, x, old, certs, coeff)
            print(role, reports[role], flush=True)
        require(proof == binding(), "producer changed")
        doc = dict(binding=proof, reports=reports, usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2))
        stage.rename(ROOT)
    print("orders", data.digest(ROOT / "receipt.json"), doc["usage"], doc["scope"])


def load(pin):
    require(ROOT.resolve() == Path.cwd() / ROOT and not ROOT.is_symlink(), "unexpected order path")
    receipt = ROOT / "receipt.json"
    require(data.digest(receipt) == pin, "wrong full orders receipt")
    doc = json.loads(receipt.read_bytes())
    require(
        doc["binding"] == binding() and tuple(doc["reports"]) == tuple(observed_issue_release.PINS),
        "cross-role closure mismatch",
    )
    result = {}
    for role, desc in doc["reports"].items():
        path = ROOT / f"{role}.npz"
        require(
            not path.is_symlink()
            and path.stat().st_size == desc["bytes"]
            and data.digest(path) == desc["sha256"],
            "changed order tape",
        )
        shape = (len(early.ARMS), desc["n"], rank.DEPTH)
        with np.load(path, allow_pickle=False) as x:
            arrays = {k: x[k] for k in early.FIELDS}
        for k, x in arrays.items():
            require(x.shape == shape and x.dtype == early.FIELDS[k], "wrong ordered columns")
            x.flags.writeable = False
        result[role] = {
            arm: SimpleNamespace(**{k: x[j] for k, x in arrays.items()}) for j, arm in enumerate(early.ARMS)
        }
    return result, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
