"""Duplex complete raw sweep. Keep post-admission density separate from proposal seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import deployment_regate_issue as release
from scripts.discovery import observed_writer_query as old
from scripts.discovery import selection_admit as selection
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.regate_innovation_prices import BETA

ROOT = Path("data/tmp/discovery_duplex_regate_20261212")
ORDERS = ("late", "products")
gate = release.gate


def balanced(role, db):
    doc = json.loads(checked(release.ROOT / "receipt.json", old.GATE).read_bytes())
    ref = doc["reports"][role]
    require(ref["owners"] == sha(db.owners), "wrong owner order")
    j = doc["binding"]["orders"].index("products")
    path = checked(release.ROOT / f"{role}_balanced.npz", ref["models"]["balanced"]["sha256"])
    with np.load(path, allow_pickle=False) as f:
        m = gate.menu({k: f[k][j] for k in gate.FIELDS})
    require(
        all(np.array_equal(getattr(m, k), getattr(db, k)) for k in ("sid", "groups", "native")),
        "different control",
    )
    return m


def project(prior, current, raw):
    fixed = np.zeros_like(prior.native)
    fixed[prior.valid] = raw[prior.positions[prior.valid]]
    changed = prior.scores + BETA * (fixed.astype(float) - prior.native)
    overlap = gate.overlap(prior, current)
    mask = overlap >= 0
    i = np.nonzero(mask)[0]
    j = overlap[mask]
    error = float(np.abs(current.scores[mask] - changed[i, j]).max(initial=0))
    require(
        error < 1e-10 and np.array_equal(current.native[mask], fixed[i, j]), "unrestricted/fixed discrepancy"
    )
    return dict(fixed=fixed, overlap=overlap), dict(
        common=len(i),
        error=error,
        new=int((current.valid & ~mask).sum()),
        first=int((prior.sid[:, 0] != current.sid[:, 0]).sum()),
    )


def run(fit, issue):
    from scripts.discovery import retrieval_production_issue as source

    sweep = release.IssuingSweep()
    require(sweep.coeffs["joint"] == BETA, "changed operating point")
    dense = selection.schema.load(selection.TABLE).dense()
    results = {}
    for role in io.ROLES:
        root = ROOT / role
        root.mkdir(exist_ok=True, parents=True)
        db, _ = inputs.catalogue(role)
        prior = balanced(role, db)
        bank, layout, native, _ = source.load_full(role, fit, issue)
        require(
            sha(bank.ids) == sha(db.owners)
            and native.shape == (layout.offsets[-1],)
            and native.dtype == np.float32,
            "wrong raw projection",
        )
        products = gate.search.adjustments(role, bank.search.routes)["products"]
        batch, audit = gate.early.order(
            bank,
            layout,
            native[None],
            sweep.read(role),
            sweep.public,
            BETA,
            sweep.certs,
            sweep.resolve,
            arms=ORDERS,
            adjustment={"products": products},
        )
        require(np.array_equal(batch["scores"][1], batch["gate"][1]), "inconsistent admission")
        m = gate.menu({k: batch[k][1] for k in gate.FIELDS})
        release.boundary({"products": m}, layout.offsets)
        edits, support = project(prior, m, native)
        require(
            np.array_equal(db.base, prior.scores + selection.schema.density.project(dense, prior.groups)),
            "wrong control D",
        )
        edits["density"] = selection.schema.density.project(dense, m.groups)
        results[role] = dict(
            owners=sha(bank.ids),
            positions=len(native),
            support=support,
            audit=audit,
            payload=io.save(root / "gate.npz", **batch, **edits),
        )
        print(role, results[role], flush=True)
        del bank, layout, native
    require(sum(r["positions"] for r in results.values()) == 247143324, "different population")
    return dict(
        reports=results,
        fit=fit,
        issue=issue,
        extensions=sweep.extensions,
        authority=digest(source.__file__),
        density=selection.TABLE,
        orders=ORDERS,
        beta=BETA,
        program=digest(__file__),
        catalogue=inputs.CATALOGUE,
    )


def full(role, pin):
    d = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(
        role in io.ROLES
        and tuple(d["orders"]) == ORDERS
        and d["beta"] == BETA
        and d["catalogue"] == inputs.CATALOGUE
        and d["program"] == digest(__file__)
        and not d["promotion"],
        "wrong release",
    )
    x = io.load(ROOT / role / "gate.npz", d["reports"][role]["payload"])
    return {key: gate.menu({k: getattr(x, k)[i] for k in gate.FIELDS}) for i, key in enumerate(ORDERS)}, x


def load(role, pin):
    return full(role, pin)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("issue")
    args = parser.parse_args()
    with usage.Scope() as scope:
        io.publish(ROOT / "receipt.json", scope, **run(args.fit, args.issue))
