"""Close the score-only nominations before looking at any owner answer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import (
    fit_prior_honest,
    fit_routes,
    fit_structure,
    fit_structure_issue_release,
)
from scripts.discovery import (
    fit_routes_sweep as sweep,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = fit_routes.ROOT / "nomination"
TEACHER = "663d21efae0d06751a1f62ccc42fa5ad76a365e9cb4dd5277105d10b4039e4f6"
N = fit_routes.N
K = sweep.KEEP
FIELDS = dict(
    address="int32",
    score="float64",
    native="float32",
    transfer="float32",
    miss="float32",
    flags="uint8",
    mass="float32",
)


def binding(head, products):
    require(
        fit_structure_issue_release.OOF == TEACHER
        and products != sweep.PROFILE_PRODUCTS
        and all(len(p) == 64 and all(c in "0123456789abcdef" for c in p) for p in (head, products)),
        "invalid supervised calibration",
    )
    sources = (
        fit_structure,
        fit_structure_issue_release,
        fit_prior_honest,
        fit_prior_honest.fit,
        sweep.fit_prior,
        sweep.fit_prior.model,
        sweep.observed_early,
        sweep.observed_early.core,
        sweep.rel_issue_oof,
        sweep.refit,
        sweep.products,
        sweep.fit_routes_support,
        sweep,
        sweep.feed,
        sweep.feed.layout,
        sweep.feed.graph,
        sweep.feed.observed_bank,
        fit_routes,
    )
    return dict(
        schema="casmi.discovery.fit.nominations.v1",
        issuer=data.digest(__file__),
        release=fit_routes.fit_projection.RECEIPT_SHA,
        owners=fit_routes.fit_projection.OWNERS_SHA,
        search=TEACHER,
        donor_only=True,
        donor_menu=fit_structure_issue_release.FIT,
        prior=head,
        products=products,
        roles=["fit"],
        projection=sweep.feed.layout.SOURCE,
        plan=sweep.feed.LAYOUT,
        codes=sweep.feed.CODES,
        presence=sweep.feed.PRESENCE,
        slots=K,
        depth=sweep.DEPTH,
        graph_control=True,
        allow_promotion=False,
        sources={m.__name__: data.digest(m.__file__) for m in sources},
    )


def check(arrays):
    require(
        set(arrays) == FIELDS.keys()
        and all(
            a.shape == (N, {"miss": 2, "mass": 7}.get(k, K)) and a.dtype == np.dtype(FIELDS[k])
            for k, a in arrays.items()
        ),
        "changed nomination axes",
    )
    pos = arrays["address"]
    z = arrays["score"]
    mass = arrays["mass"]
    require(
        np.isfinite(mass[:, 0]).all()
        and (mass[:, 1:] <= mass[:, :1] + 1e-5).all()
        and (np.logaddexp.reduce(z, axis=1) <= mass[:, 0].astype(float) + 1e-5).all(),
        "invalid catalogue normalization",
    )
    live = pos >= 0
    require(
        live.any(1).all()
        and (pos >= -1).all()
        and (pos < sweep.feed.layout.N).all()
        and np.array_equal(np.isfinite(z), live)
        and np.isneginf(z[~live]).all()
        and np.array_equal(np.isfinite(arrays["transfer"]), live)
        and np.isneginf(arrays["transfer"][~live]).all()
        and (arrays["flags"] < 64).all()
        and not arrays["flags"][~live].any()
        and np.isfinite(arrays["miss"]).all()
        and np.isfinite(arrays["native"]).all()
        and not arrays["native"][~live].any()
        and (z[:, 1:] <= z[:, :-1]).all()
        and not ((z[:, 1:] == z[:, :-1]) & live[:, 1:] & (pos[:, 1:] <= pos[:, :-1])).any(),
        "invalid or unstable nominations",
    )


def load(pin):
    receipt = ROOT / "receipt.json"
    require(
        receipt.resolve() == receipt.absolute()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "prices.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir())
        and data.digest(receipt) == pin,
        "changed nominations",
    )
    doc = json.loads(receipt.read_bytes())
    policy = doc["binding"]
    prices = ROOT / "prices.npz"
    require(
        policy == binding(policy["prior"], policy["products"]) and data.digest(prices) == doc["sha256"],
        "changed nomination producer",
    )
    with np.load(prices, allow_pickle=False) as tape:
        result = dict(tape)
    check(result)
    return result, policy


def issue(head, products, scope):
    proof = binding(head, products)
    require(not ROOT.exists(), "nominations already frozen")
    selected, stats = sweep.run(fit_structure, TEACHER, fit_prior_honest, head, products, profile=False)
    require(
        stats["physical"] == 89_382_912
        and stats["tiles"] == 10_911
        and stats["owners"] == 1_869_345
        and stats["slots"] == 10_112_994_982
        and stats["rectangle"] == 15_313_674_240
        and proof == binding(head, products),
        "partial, duplicate or foreign exposures",
    )
    arrays = {k: getattr(selected, k).cpu().numpy() for k in FIELDS}
    del selected
    check(arrays)
    with TemporaryDirectory(dir=fit_routes.ROOT) as tmp:
        stage = Path(tmp)
        prices = stage / "prices.npz"
        np.savez(prices, **arrays)
        prices.chmod(0o444)
        receipt = stage / "receipt.json"
        doc = dict(
            binding=proof,
            sha256=data.digest(prices),
            stats=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        receipt.chmod(0o444)
        pin = data.digest(receipt)
        stage.rename(ROOT)
    print("nomination", pin, usage.process(), scope.report(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--products", required=True)
    cli.add_argument("--head", required=True)
    args = cli.parse_args()
    with usage.Scope() as resources:
        issue(args.head, args.products, resources)
