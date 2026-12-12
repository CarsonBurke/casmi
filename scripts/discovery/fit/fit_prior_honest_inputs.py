"""Regather the new, sealed FIT positions and write a separate answer file per donor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import (
    fit_projection,
    observed_bundle,
    panel_nested,
    rel_ions,
    rel_site_inputs,
    rel_sites,
    transfer_prior_lookup,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_fit_prior_honest_20261212")
INPUTS = ROOT / "inputs"
PUBLIC = Path("data/tmp/discovery_observed_bundle_20261212/bundle/identity")
IDENTITY = "38fb15b8ba6c68c9c40d0369623042b3dd142ab5b80eb474d568fda3b90f8591"
FOLDS = (1, 2, 3, 4)


def binding():
    from scripts.discovery import fit_structure_issue as issue
    from scripts.discovery import fit_structure_issue_grade as judge
    from scripts.discovery import fit_structure_issue_release as release

    require(all(len(x) == 64 for x in (release.FIT, release.OOF, release.TAPE)), "unpublished search")
    return dict(
        schema="casmi.fit.honest.positions.v1",
        role="fit",
        structure=release.OOF,
        menu=release.FIT,
        tape=release.TAPE,
        owners=70902,
        owner_sha=fit_projection.OWNERS_SHA,
        positions=8848807,
        depth=128,
        ions=rel_ions.FIT,
        graph=rel_sites.GRAPH,
        generation=rel_sites.GENERATION,
        database=rel_sites.DATABASE,
        identity=IDENTITY,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (issue, judge, rel_sites, rel_site_inputs, observed_bundle, transfer_prior_lookup)
        },
        producer=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def distinct(sid, index, count):
    """Invert the existing gather once, proving a one-to-one physical address map."""
    require(
        sid.shape == index.shape
        and index.dtype == sid.dtype == np.int32
        and sid.ndim == 2
        and count > 1
        and np.all((index >= 0) & (index < count)),
        "wrong physical index",
    )
    ids = np.full(count, -1, np.int32)
    ids[index] = sid
    require(
        ids[0] == -1 and np.all(ids[1:] > ids[:-1]) and np.array_equal(ids[index], sid),
        "unaddressed or conflicting graph row",
    )
    return ids


def target(targets, live, rows):
    require(
        live.ndim == 2
        and live.dtype == np.bool_
        and targets.shape == rows.shape == (len(live),)
        and rows.dtype == np.bool_
        and rows.any()
        and targets.dtype.kind == "i"
        and live.shape[1] < 256,
        "invalid donor decisions",
    )
    value = targets[rows]
    width = live.shape[1]
    require(np.all((value >= 0) & (value <= width)), "invalid answer address")
    r = np.flatnonzero(rows)
    keep = value < width
    require(live[r[keep], value[keep]].all(), "target on padding")
    return value.astype(np.uint8)


def save(path, x):
    with path.open("xb") as f:
        f.write(x)
    path.chmod(0o444)
    return data.sha(x)


def emit_targets(stage, menu, labels):
    axis = panel_nested.Plan()._a
    assignment = axis.assignment[axis.family]
    use = assignment != 0
    require(
        np.array_equal(menu.owners, axis.owners[use]) and np.array_equal(labels.family, axis.family[use]),
        "wrong family rosters",
    )
    return {
        str(k): dict(
            owners=data.sha(menu.owners[assignment[use] == k]),
            values=save(stage / f"donor{k}.u8", target(labels.target, menu.valid, assignment[use] == k)),
        )
        for k in FOLDS
    }


def public(ids):
    receipt = json.loads(observed_bundle.verified(PUBLIC / "identity.json", IDENTITY))
    require(receipt["public_source"] == transfer_prior_lookup.provenance(False), "changed public evidence")
    packed = np.zeros((len(ids), 7), dtype=np.uint8)
    packed[1:] = observed_bundle.read_public(PUBLIC, ids[1:], IDENTITY)
    require((packed[:, 6] < 64).all(), "unexpected public column")
    return packed


def project(stage, proof, menu, labels):
    require(
        menu.role == "fit"
        and menu.sha256 == proof["menu"]
        and data.sha(menu.owners) == proof["owner_sha"]
        and menu.sid.shape == (proof["owners"], proof["depth"])
        and menu.valid.sum() == proof["positions"],
        "different composition menus",
    )
    donors = emit_targets(stage, menu, labels)
    site = stage / "sites"
    site.mkdir()
    summary = rel_site_inputs._write(site, menu.sid)
    index = np.fromfile(site / "index", dtype=np.int32).reshape(menu.sid.shape)
    ids = distinct(menu.sid, index, summary["count"])
    require(
        data.sha(ids) == summary["distinct_ids"] and summary["index"] == data.sha(index), "different geometry"
    )
    receipt = site / "receipt.json"
    receipt.write_text(json.dumps(dict(**summary, binding=proof), allow_nan=False))
    for item in site.iterdir():
        item.chmod(0o444)
    pub = save(stage / "public.u8", public(ids))
    return dict(
        binding=proof,
        menu_rows=data.sha(menu.sid),
        prices=data.sha(menu.scores),
        labels=labels.sha256,
        donors=donors,
        sites=data.digest(receipt),
        distinct=len(ids),
        physical=data.sha(ids),
        public=pub,
    )


def publish(scope):
    from scripts.discovery import fit_structure_issue, fit_structure_issue_grade

    start = perf_counter()
    proof = binding()
    require(not INPUTS.exists() and not INPUTS.is_symlink(), "existing projection")
    ROOT.mkdir(exist_ok=True, parents=True)
    menu = fit_structure_issue.load_fit()
    labels = fit_structure_issue_grade.attach(menu)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        report = project(stage, proof, menu, labels)
        require(proof == binding(), "changed physical sources")
        report.update(elapsed=perf_counter() - start, usage=usage.process(), scope=scope.report())
        path = stage / "receipt.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
        path.chmod(0o444)
        stage.rename(INPUTS)
    print(
        "projection",
        data.digest(INPUTS / "receipt.json"),
        report["distinct"],
        report["elapsed"],
        report["usage"],
        report["scope"],
    )


def read(pin):
    require(INPUTS.resolve() == INPUTS.absolute(), "substituted input directory")
    doc = read_receipt(INPUTS / "receipt.json", pin)
    require(
        doc["binding"] == binding() and tuple(doc["donors"]) == tuple(map(str, FOLDS)),
        "different exposure or menu",
    )
    return doc


def raw(path, pin, shape):
    require(
        not path.is_symlink()
        and path.stat().st_nlink == 1
        and path.stat().st_size == np.prod(shape)
        and not path.stat().st_mode & 0o222,
        "changed training input",
    )
    data_bytes = path.read_bytes()
    require(hashlib.sha256(data_bytes).hexdigest() == pin, "changed projection bytes")
    return np.frombuffer(data_bytes, dtype=np.uint8).reshape(shape)


def donor(doc, k, owners):
    require(type(k) is int and k in FOLDS, "unknown direct role")
    binding = doc["donors"][str(k)]
    require(data.sha(owners) == binding["owners"], "different direct targets")
    return raw(INPUTS / f"donor{k}.u8", binding["values"], (len(owners),))


def features(doc, menu):
    proof = doc["binding"]
    require(
        proof["menu"] == menu.sha256
        and proof["owner_sha"] == data.sha(menu.owners)
        and doc["prices"] == data.sha(menu.scores)
        and doc["menu_rows"] == data.sha(menu.sid),
        "different menu prices or positions",
    )
    sites = rel_site_inputs._load(INPUTS / "sites", doc["sites"], proof)
    ids = distinct(menu.sid, sites.index, len(sites.unique))
    require(data.sha(ids) == doc["physical"] and len(ids) == doc["distinct"], "changed drawing axis")
    packed = raw(INPUTS / "public.u8", doc["public"], (len(ids), 7))
    require(not packed[0].any(), "public evidence on padding")
    return sites, packed


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
