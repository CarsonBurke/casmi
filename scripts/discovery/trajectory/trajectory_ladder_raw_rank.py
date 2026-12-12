"""Make each physical intervention before and after the 128-public-offer bottleneck."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    observed_bundle,
    observed_early_release,
    observed_early_table,
    observed_issue_release,
    rel_issue,
)
from scripts.discovery import (
    observed_early_issue as sweep,
)
from scripts.discovery import (
    observed_early_rank as early,
)
from scripts.discovery import (
    observed_issue_rank as rank,
)
from scripts.discovery import (
    observed_physical_extend as extend,
)
from scripts.discovery import (
    observed_physical_products as products,
)
from scripts.discovery import (
    observed_search_rank as original,
)
from scripts.discovery import (
    observed_search_release as model,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_ladder_raw_issue as issue
from scripts.discovery.refit_model_data import require

ROOT = issue.arc.source.ROOT / "orders"
ROLES = issue.arc.source.ROLES
POLICIES = ("products", *issue.ARMS)


def binding(pin, source):
    return dict(
        schema="casmi.discovery.raw-ladder-orders.v1",
        issue=pin,
        input=source,
        upstream=issue.binding(source),
        control=products.PRODUCTS,
        source=original.binding(),
        code=data.digest(__file__),
        policies=list(POLICIES),
        depth=rank.DEPTH,
        allow_promotion=False,
    )


def menu(pack, index):
    arrays = {k: pack[k][index] for k in early.FIELDS}
    return SimpleNamespace(**arrays, valid=arrays["sid"] >= 0)


def controls(role):
    """Open the control for just the requested development role."""
    require(role in ROLES, "development only")
    doc = json.loads(rel_issue._read(original.ROOT / "receipt.json", products.PRODUCTS, 1 << 20))
    require(doc["binding"] == original.binding(), "other prior")
    info = doc["roles"][role]
    path = original.ROOT / (role + ".npz")
    require(
        not path.is_symlink()
        and path.stat().st_size == info["bytes"]
        and data.digest(path) == info["checksum"],
        "wrong control menu",
    )
    with np.load(path, allow_pickle=False) as raw:
        pack = {k: raw[k] for k in early.FIELDS}
    return {arm: menu(pack, original.ARMS.index(arm)) for arm in ("full", "products")}, info


def energies(key):
    require(key in (*ROLES, "public"), "unsupported raw role")
    doc = json.loads(rel_issue._read(sweep.ROOT / "receipt.json", observed_early_release.SWEEP, 1 << 20))
    require(doc["binding"] == sweep.binding(), "other graph source")
    desc = doc["files"][key]
    path = sweep.ROOT / (key + ".npy")
    require(not path.is_symlink() and data.digest(path) == desc["sha256"], "different sweep")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    require(x.shape == (desc["length"],) and x.dtype == np.float32, "other graph prices")
    return x


def prices(bank, layout, z, graph, public, coeff, cert, physical, adjustment, *, depth=rank.DEPTH):
    """All arms share one products logit. Physical comparison changes the selection before truncation."""
    r = bank.search.routes
    live = layout.routes
    mass = np.log(r.probability[live]) - np.log(r.visible[live])
    local = public[bank.sid]
    n = len(bank.ids)
    shape = (len(POLICIES), n, depth)
    output = {
        k: np.full(shape, -1 if np.issubdtype(dtype, np.integer) else 0, dtype)
        for k, dtype in early.FIELDS.items()
    }
    require(
        graph.shape == (layout.offsets[-1],) == z[0].shape
        and physical.shape == (len(issue.ARMS), len(graph))
        and adjustment.shape == r.owner.shape,
        "unaligned physical evidence",
    )
    pending = {i: set(range(len(POLICIES))) for i in range(n)}
    excluded = {}
    passes = 0
    while pending:
        passes += 1
        for i, active in pending.items():
            a, b = layout.offsets[i : i + 2]
            left, right = layout.route_off[i : i + 2]
            block = slice(left, right)
            groups = live[block]
            width = r.visible[groups]
            compact = np.arange(a, b) + np.repeat(layout.starts[block] - layout.slot[left:right], width)
            base = early.prices(
                z[0, a:b],
                graph[a:b],
                local[compact],
                coeff,
                width,
                mass[block],
                arms=("products",),
                adjustment={"products": adjustment[groups]},
            )["products"][0]
            stop = layout.slot[left + 1 : right + 1]
            for j in active:
                gate = base if not j else base + physical[j - 1, a:b]
                p = rank.prefix(gate, depth, excluded.setdefault((j, i), set()))
                pos = p + a
                g = np.searchsorted(stop, pos, side="right")
                # scores is the unchanged base for any replacement final reader.
                # gate is the complete physical logit for standalone grading.
                for key, x in (
                    ("positions", pos),
                    ("sid", bank.sid[compact[p]]),
                    ("groups", r.group[groups[g]]),
                    ("scores", base[p]),
                    ("gate", gate[p]),
                    ("native", z[0, pos]),
                ):
                    out = output[key][j, i]
                    out[: len(p)] = x
                    out[len(p) :] = -1 if key in ("positions", "groups", "sid") else 0
        again, ambiguous = rank.repeats(output["sid"].reshape(-1, depth), cert, cert.resolve)
        pending = {}
        for ij, k in again:
            j, i = divmod(ij, n)
            missing = int(output["positions"][j, i, k] - layout.offsets[i])
            require(missing >= 0 and missing not in excluded[j, i], "failed to refill identity")
            excluded[j, i].add(missing)
            pending.setdefault(i, set()).add(j)
    current = menu(output, 0)
    old = np.where(current.valid, current.positions, 0)
    late = np.where(current.valid, current.scores + physical[:, old], 0)
    output["late"] = late
    changed = {}
    for j, arm in enumerate(POLICIES):
        chosen = menu(output, j)
        overlap = extend.alignment(current, chosen)
        valid = overlap >= 0
        owner, slot = np.nonzero(valid)
        require(
            np.array_equal(current.scores[owner, overlap[valid]], chosen.scores[valid])
            and (not j or np.array_equal(late[j - 1, owner, overlap[valid]], chosen.gate[valid])),
            "unstable overlap logit",
        )
        changed[arm] = dict(
            shared=int(valid.sum()),
            novel=int((chosen.valid & ~valid).sum()),
            changed_first=int((current.sid[:, 0] != chosen.sid[:, 0]).sum()),
        )
    return output, dict(
        passes=passes, ambiguous=ambiguous, removed=sum(map(len, excluded.values())), changed=changed
    )


def run(stage, role, physical, public, coeff, cert):
    bank, layout, z, _ = rank.open_all(role, *observed_issue_release.PINS[role])
    reference, proof = controls(role)
    require(proof["owners"] == data.sha(bank.ids), "changed roster")
    delta = model.adjustments(role, bank.search.routes)["products"]
    values, audit = prices(bank, layout, z, energies(role), public, coeff, cert, physical, delta)
    require(
        all(np.array_equal(values[k][0], getattr(reference["products"], k)) for k in early.FIELDS),
        "different original products gate",
    )
    path = stage / (role + ".npz")
    np.savez(path, **values)
    return dict(owners=proof["owners"], n=len(bank.ids), sha256=data.digest(path), audit=audit)


def publish(pin, source, scope):
    proof = binding(pin, source)
    require(not ROOT.is_symlink() and not ROOT.exists(), "already ranked")
    physical = issue.read(pin, source)
    public = energies("public")
    coeff = float(observed_early_table.load_weights()[0])
    cert = observed_bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
    reports = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "orders"
        stage.mkdir()
        for role in ROLES:
            reports[role] = run(stage, role, physical[role], public, coeff, cert)
            print(role, reports[role], flush=True)
        require(proof == binding(pin, source), "issuer changed")
        doc = dict(binding=proof, reports=reports, process=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    print("frozen", data.digest(ROOT / "receipt.json"), doc["process"], doc["scope"])


def read(pin):
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 1 << 20))
    proof = doc["binding"]
    require(
        proof == binding(proof["issue"], proof["input"]) and tuple(doc["reports"]) == tuple(ROLES),
        "different ordering",
    )
    menus = {}
    for role, report in doc["reports"].items():
        path = ROOT / (role + ".npz")
        require(not path.is_symlink() and data.digest(path) == report["sha256"], "changed order")
        with np.load(path, allow_pickle=False) as a:
            values = {k: a[k] for k in (*early.FIELDS, "late")}
        for key, x in values.items():
            expected = (len(issue.ARMS) if key == "late" else len(POLICIES), report["n"], rank.DEPTH)
            require(x.shape == expected and x.dtype == early.FIELDS.get(key, np.float64), "other order axes")
            x.setflags(write=False)
        menus[role] = {name: menu(values, i) for i, name in enumerate(POLICIES)}
        menus[role]["late"] = values["late"]
    return menus, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--issue", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        publish(args.issue, args.input, scope)
