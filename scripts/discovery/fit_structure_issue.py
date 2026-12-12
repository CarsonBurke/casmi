"""Issue 70,902 TRAIN menus from the two Structure models with donor-only negatives."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    fit_projection,
    observed_issue,
    observed_issue_rank,
    rel_bank,
    rel_bank_io,
    rel_bank_keys,
    rel_issue,
)
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue_oof as core
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_fit_structure_issue_20261212")
ROUTES = "d86e28843d4639a606292461a260bc593f47f35d93eed466d4e0cb74429dd949"
PROJECTIONS = 52_155_788


def binding(fit, bank, layout):
    """Verify training and score lineage without opening a single witness column."""
    from scripts.discovery import fit_structure, fit_structure_bank
    from scripts.discovery import fit_structure_issue_release as release

    doc = read_receipt(fit_structure.ROOT / "fit.json", fit)
    spec = fit_structure._contract(fit_structure._plan())
    require(
        doc["profile"] is False
        and doc["contract"] == spec
        and spec["routes"] == ROUTES
        and spec["owners"] == data.sha(bank.owners) == fit_projection.OWNERS_SHA
        and spec["bank"] == release.SUPPORT
        and core.kernel.base.KERNEL == "dense"
        and bank.sha256 == rel_bank.RECEIPT_SHA
        and layout.scores[-1] == rel_bank.COMPARISONS,
        "different model or population",
    )
    authority = fit_structure_bank.receipt(release.SUPPORT)
    require(
        authority["contract"]["policy"] == "donor-witness-only"
        and sum(r["drawn"] for r in authority["draws"]) == 54_003_408
        and all(
            fitted["schedule"]["support"] == support
            and fitted["schedule"]["rotation"] == release.SUPPORT
            and fitted["schedule"]["without_sharing"] == support["drawn"]
            for fitted, support in zip(doc["fits"], authority["draws"], strict=True)
        ),
        "different proposal support",
    )
    return dict(
        schema="casmi.discovery.fit-structure-scores.v1",
        fit=fit,
        support=release.SUPPORT,
        catalogue=bank.sha256,
        projection=fit_projection.RECEIPT_SHA,
        routes=ROUTES,
        owners=spec["owners"],
        shape=[1, rel_bank.COMPARISONS],
        groups=data.sha(bank.group),
        representative=data.sha(bank.rep_start),
        offsets=data.sha(layout.scores),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                fit_structure,
                fit_structure_bank,
                fit_projection,
                core,
                core.kernel,
                core.kernel.stream,
                core.kernel.base,
                core.refit,
                core.refit_spectra,
                observed_issue,
                rel_bank,
                rel_bank_io,
                rel_issue,
                data,
            )
        },
        issuer=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


@torch.inference_mode()
def score(fit, scope):
    from scripts.discovery import fit_structure

    root = ROOT / "oof"
    require(not root.exists() and root.resolve() == root.absolute(), "existing or aliased price release")
    core.kernel.base.configure()
    bank, layout = rel_bank.open_bank()
    proof = binding(fit, bank, layout)
    owners, routes, models = fit_structure.load(fit)
    require(
        np.array_equal(owners, bank.owners)
        and data.sha(routes) == proof["routes"]
        and all(core.kernel.can_share(m) and m.query.out_features == 1024 for m in models),
        "different producer order or arithmetic",
    )
    projections = core.encode(models, core.spectra(owners), routes, layout.order)
    z, timings = core.sweep(projections, rel_bank_io.Stream(bank, layout), layout, [(0, rel_bank.ROWS)])
    groups = np.bincount(bank.group[routes == 0], minlength=len(bank.formula))
    joint = (groups > 0) & (groups < np.bincount(bank.group))
    minimum = rel_bank.ROWS + int(np.diff(bank.off)[joint].sum())
    require(
        timings[0]["parity"] == [True, True]
        and timings[0]["projections"] == minimum == PROJECTIONS
        and proof == binding(fit, *rel_bank.open_bank()),
        "incomplete, changed or redundant projections",
    )
    report = dict(
        binding=proof,
        timings=timings,
        minimum_projected=minimum,
        route_queries=np.bincount(routes).tolist(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    print("Stats", timings, report["allocated_gib"], report["reserved_gib"], flush=True)
    return observed_issue.publish(root, z[None], report, scope)


def tape(fit=None, pin=None):
    """Query-major 360,990,403-price tape, authenticated separately from the menu."""
    from scripts.discovery import fit_structure_issue_release as release

    proof = binding(release.OOF if fit is None else fit, *rel_bank.open_bank())
    root = ROOT / "oof"
    require(root.resolve() == root.absolute(), "aliased price tape")
    prices = core.kernel.open_prices(root, release.TAPE if pin is None else pin, proof)
    return prices[0], proof


def menu_binding(bank, layout, fit, pin):
    return dict(
        schema="casmi.discovery.fit-structure-menu.v1",
        selection=rel_issue.binding("fit", bank, layout, fit, pin),
        issuer=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__) for m in (rel_bank_keys, catalogue, observed_issue_rank)
        },
        skeleton=catalogue.PINS["skel"],
        tables=observed_issue_rank.KEY_TABLES,
        allow_promotion=False,
        allow_evaluation=False,
    )


def boundary(bank, layout, z, sid, scores):
    """Count every higher-ranked position directly, including earlier cutoff ties."""
    for i, g in enumerate(bank.group):
        row = z[layout.scores[i] : layout.scores[i + 1]]
        k = min(len(row), sid.shape[1])
        local = sid[i, :k] - bank.rep_start[g]
        end = local[-1]
        price = row[end]
        require(
            np.array_equal(row[local], scores[i, :k])
            and np.count_nonzero(row > price) + np.count_nonzero(row[: end + 1] == price) == k,
            "wrong selected scores or omitted candidate",
        )


def select(fit, pin, scope):
    root = ROOT / "fit"
    require(not root.exists() and root.resolve() == root.absolute(), "existing or aliased menu")
    bank, layout = rel_bank.open_bank()
    proof = menu_binding(bank, layout, fit, pin)
    z, bound = tape(fit, pin)
    sid, scores = rel_issue.select(z, bank, layout)
    rel_issue.validate(bank.owners, sid, scores, bank)
    boundary(bank, layout, z, sid, scores)
    del z
    for key, digest in observed_issue_rank.KEY_TABLES.items():
        require(catalogue.sha(catalogue.ISO / f"{key}.npy") == digest, "wrong identity lookup")
    proposed = rel_issue.Menu("fit", pin, bank.owners, sid, scores, rel_issue.Packed(bank, sid))
    rel_bank_keys.audit(proposed, catalogue._read("skel"))
    require(proof == menu_binding(bank, layout, fit, pin), "changed selector")
    arrays = dict(owners=bank.owners, sid=sid, scores=scores)
    return observed_issue_rank.publish(root, proof, arrays, bound, scope)


def _open(fit, tape_pin, pin):
    root = ROOT / "fit"
    require(root.resolve() == root.absolute(), "aliased menu root")
    bank, layout = rel_bank.open_bank()
    header = json.loads(rel_issue._read(root / "receipt.json", pin, 64 * 1024))
    require(header["binding"] == menu_binding(bank, layout, fit, tape_pin), "different menu lineage")
    raw = rel_issue._read(
        root / "menu.npz", header["sha256"], 4 * len(bank.owners) * (1 + 2 * rel_issue.DEPTH) + 4096
    )
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        require(sorted(archive.files) == ["owners", "scores", "sid"], "different menu columns")
        owners, sid, scores = (
            np.frombuffer(x.tobytes(), x.dtype).reshape(x.shape)
            for x in (archive["owners"], archive["sid"], archive["scores"])
        )
    rel_issue.validate(owners, sid, scores, bank)
    return rel_issue.Menu("fit", pin, owners, sid, scores, rel_issue.Packed(bank, sid))


def load_fit():
    from scripts.discovery import fit_structure_issue_release as release

    return _open(release.OOF, release.TAPE, release.FIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("issue", "select"))
    parser.add_argument("--fit", required=True)
    parser.add_argument("--tape")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.command == "issue":
            print("Tape", score(args.fit, scope), flush=True)
        else:
            require(args.tape is not None, "signed tape required")
            print("FIT", select(args.fit, args.tape, scope), flush=True)
    print(usage.process(), scope.report())
