"""Issue exact native geometry and measured event codes, without reading labels."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    cross_formula_fit,
    deployment_coordinates,
    deployment_offsets,
    deployment_repeat,
    fit_routes_two,
    path_archive,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_deploy_build as deployment
from scripts.discovery import trajectory_site_deploy_inputs as coordinates
from scripts.discovery import trajectory_site_hybrid_codec as codec
from scripts.discovery import trajectory_site_transfer_build as source
from scripts.discovery.refit_model_data import require

ROOT = source.archive.ROOT / "hybrid"
DEPLOYMENT = "7eaca8286bb4658067cd103bd39caced024a77821dc6f7964f1f6460bea43902"


def binding():
    return dict(
        schema="casmi.deployment.mixed.geometry.v1",
        **deployment_repeat.POLICY,
        native=DEPLOYMENT,
        routes=cross_formula_fit.PATHS,
        supplement=deployment_repeat.PATH,
        issuer=data.digest(__file__),
        producer={
            m.__name__: data.digest(m.__file__)
            for m in (
                codec,
                deployment,
                coordinates,
                source,
                fit_routes_two,
                path_archive,
                deployment_coordinates,
                deployment_offsets,
            )
        },
    )


def supplement(pin):
    target = deployment_offsets.receipt(pin)["binding"]["coordinates"]
    doc = coordinates._doc(deployment_coordinates.ROOT, target)
    spec = deployment_coordinates.layout(5966528, 70662 * 128, doc["stats"])
    fields = coordinates._columns(deployment_coordinates.ROOT, doc["files"], spec, ("events", "off"))
    return fields["events"], fields["off"]


def events(stage, role, files):
    if role == "raw":
        _, cols = fit_routes_two.manifest(cross_formula_fit.PATHS)
        stages = [x for x in cols if x.path.name in ("hits", "off")]
        vals = fit_routes_two._read(stages, None, min(2, grant()))[0]
        targets = (vals["hits"], vals["off"])
    else:
        targets = supplement(deployment_repeat.PATH)
    return codec.incidence(stage, role, *targets, files)


def geometry(stage, fresh, right, files):
    base = path_archive._receipt(deployment.ROOT, DEPLOYMENT, deployment.binding())
    cols = source.columns(deployment.ROOT, base)
    labels = cols["labels"].read()[0]
    left, _, look, _, _ = deployment.previous("fit")
    require([data.sha(left.sid), data.sha(right.sid)] == base["sid"], "different physical roster")
    index = np.zeros((len(fresh.sid), 3), np.int32)
    seen = np.zeros(len(index), bool)
    seen[0] = True
    common = {}
    for key, table, lookup in (("fit", left, look["index"]), ("supplement", right, cols["index"])):
        chosen, spans = source.shared(fresh, fresh, table, table, seen, lookup.read()[0])
        index[chosen] = spans[:, :3]
        common[key] = len(chosen)
    del left, spans, chosen
    start_b = bonds = base["bonds"]
    pairs = base["pairs"]
    degree = base["degree"]
    reuse = {}
    with (stage / "words").open("xb") as stream:
        enc = deployment.Encoder(stream)
        enc.dictionary[: len(labels)] = labels
        enc.size = len(labels)
        # Existing codes keep their exact old ranks. The incremental
        # dictionary only needs its own private hash table.
        for key in ("receiver", "history", "prospective", "routes"):
            n, m, p, d = deployment.borrowed(key, enc, stage, fresh, seen, index, bonds, pairs, files)
            reuse[key] = [n, m, p]
            bonds += m
            pairs += p
            degree = max(degree, d)
        require(
            seen.all()
            and bonds < 2**30
            and pairs < 2**31
            and enc.count == 2 * (bonds - start_b)
            and np.all(index[:, 1] >= np.diff(fresh.cut_off) + np.diff(fresh.ring_off))
            and np.array_equal(enc.dictionary[: len(labels)], labels),
            "incomplete directed extension",
        )
    files.update(
        words=dict(dtype="<u4", shape=[enc.count], sha=enc.digest.hexdigest()),
        labels=source._column(stage, "labels", enc.dictionary[: enc.size]),
        index=source._column(stage, "index", index),
    )
    return dict(
        reuse=reuse,
        common=common,
        bonds=bonds,
        pairs=pairs,
        degree=degree,
        sid=[data.sha(fresh.sid), data.sha(right.sid)],
        native=[base["bonds"], base["pairs"]],
        dictionary=enc.size,
    )


def publish(scope):
    start = perf_counter()
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing hybrid storage")
    proof = binding()
    files = {}
    stats = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        # Check the immutable boundary projection for both origins before
        # allocating storage for the larger measured assignments.
        raw = source.routes()[0]
        extra = coordinates.supplement()
        geo = geometry(stage, raw, extra, files)
        print("Directed", geo, perf_counter() - start, flush=True)
        inventory = codec.Inventory()
        for name, x in (("raw", raw), ("supplement", extra)):
            for kind in ("cuts", "ring"):
                inventory.append(stage, name + "_" + kind, getattr(x, kind), files)
            print(name, inventory.count, perf_counter() - start, flush=True)
        files["inventory"] = source._column(stage, "inventory", inventory.dictionary[: inventory.count])
        del raw, extra, x, inventory
        for key in ("raw", "supplement"):
            stats[key] = events(stage, key, files)
            print(key, stats[key], perf_counter() - start, flush=True)
        require(proof == binding(), "changed physical issuer")
        doc = dict(
            binding=proof,
            geometry=geo,
            files=files,
            stats=stats,
            bytes=sum(p.stat().st_size for p in stage.iterdir()),
            elapsed_s=perf_counter() - start,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for p in stage.iterdir():
            p.chmod(0o444)
        stage.rename(ROOT)
    print("sealed", data.digest(ROOT / "receipt.json"), doc["bytes"], doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
