"""Replay the raw measured neighbors on the original 845 x 41 archive literal axis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory as retrieval
from casmi.inverse import analog_memory_local as local
from casmi.inverse import analog_memory_support as drawing
from scripts.discovery import (
    analog_memory,
    analog_memory_donors,
    analog_memory_local,
    analog_memory_raw,
    analog_memory_raw_release,
    cleavage_base,
    cleavage_issue,
    inverse_live_issue,
    ion_bridge_live,
    ion_bridge_live_release,
    observed_issue_release,
    observed_search,
    rel_ions,
    rel_live_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_raw.ROOT / "historical"
FIT = "815a2128e5d787efc0eaddb77fa69a28de1bcc8aa671d46c7fc2596bd7639dfe"
PRICES = "2e722265c21536548272513780cbc3789669da2390ad200f4e2b69b197ec23fb"


def binding():
    return dict(
        schema="casmi.discovery.analog-archive.v1",
        role="historical",
        menu=ion_bridge_live.HISTORY,
        origins=inverse_live_issue.FEATURES,
        bridge=ion_bridge_live_release.PIN,
        offsets=cleavage_base.HISTORICAL,
        slots=rel_live_inputs.common_e.SLOTS,
        raw=observed_issue_release.PINS["history"][0],
        references=analog_memory_raw_release.PINS["history"],
        learner=FIT,
        prices=PRICES,
        library=analog_memory_local.DONORS,
        names=list(analog_memory_raw.NAMES),
        producer=data.digest(__file__),
        promotion=False,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                retrieval,
                local,
                drawing,
                analog_memory,
                analog_memory_raw,
                analog_memory_donors,
                cleavage_issue,
                ion_bridge_live,
                rel_live_inputs,
                inverse_live_issue,
                observed_search,
            )
        },
    )


def project():
    begin = perf_counter()
    spec = binding()
    history = rel_live_inputs.load(spec["menu"])
    receipt = rel_live_inputs.INPUTS / "receipt.json"
    h = json.loads(rel_live_inputs.checked(receipt, spec["menu"]).read_bytes())
    with np.load(
        rel_live_inputs.checked(rel_live_inputs.INPUTS / "overlay.npz", h["sha256"]), allow_pickle=False
    ) as x:
        owners = np.asarray([rel_live_inputs.source.base.opaque(k) for k in x["ids"]])
        sites = np.zeros((len(x["sites"]) + 1, 48, 8), np.uint8)
        sites[1:] = x["sites"]
    original = inverse_live_issue.load()["pooled"]
    graph = ion_bridge_live.load()
    first = history.selected()
    prior = cleavage_issue.load(PRICES, FIT, "historical")
    valid = first >= 0
    require(
        graph.menu == prior.menu == spec["menu"]
        and graph.sha256 == spec["bridge"]
        and valid.shape == (845, 41)
        and int(valid.sum()) == 34615
        and np.array_equal(np.isfinite(prior.logits[0]), valid)
        and np.array_equal(valid, graph.index > 0)
        and np.array_equal(original.drawing[first[valid]], graph.index[valid] - 1)
        and np.array_equal(sites[graph.index[valid]], history.sites[first[valid]])
        and np.array_equal(history.values, graph.values),
        "historical ordered terms or physical drawings changed",
    )
    source = observed_search.load("history", spec["raw"])
    approved = analog_memory_raw.load("history")
    order = np.argsort(source.ids)
    require(
        np.array_equal(approved.owners, source.ids)
        and len(np.unique(owners)) == len(owners)
        and np.array_equal(source.ids[order], np.sort(owners)),
        "historical owner mapping is not a bijection",
    )
    mapping = order[np.searchsorted(source.ids[order], owners)]
    require(
        np.array_equal(source.ids[mapping], owners)
        and np.array_equal(source.ions.values[mapping], graph.values),
        "historical acquisitions differ, cannot reuse measured neighbors",
    )
    with np.load(analog_memory_raw.ROOT / "history" / "inputs.npz", allow_pickle=False) as x:
        ref = retrieval.Neighbors(x["rows"][mapping], x["features"][mapping], x["assignments"][mapping], None)
    archive = analog_memory_donors.load(spec["library"])
    library = rel_ions.load_fit()
    require(np.array_equal(library.owners, archive.owners), "changed library addresses")
    opened = perf_counter()
    ids = np.arange(len(owners))
    rooted = local.measure(ids, graph, sites, archive, library.values, ref)
    whole = np.zeros((*valid.shape, len(drawing.NAMES)), np.float32)
    bits, counts, _ = analog_memory.references()
    drawing.score_block(ids, graph.index - 1, original.bits, bits, counts, ref.rows, ref.features, whole)
    values = np.concatenate((whole, rooted), axis=-1)
    require(
        not values[~valid].any()
        and not values[ref.rows[:, 0] < 0].any()
        and np.isfinite(values).all()
        and values.min() >= 0
        and values.max() <= 1.00001,
        "invalid archive evidence",
    )
    stats = dict(
        positions=int(valid.sum()),
        mapping=data.sha(mapping),
        physical=h["selection"],
        valid=data.sha(valid),
        active=int((ref.rows[:, 0] >= 0).sum()),
        unique_five=int((rooted[:, :, -1] > 0).any(1).sum()),
        open_s=opened - begin,
        compute_s=perf_counter() - opened,
        channels=np.count_nonzero(values, axis=(0, 1)).tolist(),
    )
    return owners, values, stats


def issue(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing archive projection")
    spec = binding()
    owners, values, stats = project()
    require(spec == binding(), "archive protocol changed")
    count = len(spec["names"])
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "projection"
        stage.mkdir()
        np.savez(
            stage / "inputs.npz", owners=owners, values=values[:, :, :count], controls=values[:, :, count:]
        )
        proof = dict(
            header=spec,
            sha256=data.digest(stage / "inputs.npz"),
            stats=stats,
            scope=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Sealed", data.digest(ROOT / "receipt.json"), stats, flush=True)


def load(*, controls=False):
    from scripts.discovery.analog_memory_historical_release import PIN

    require(
        ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"inputs.npz", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir()),
        "invalid archive",
    )
    raw = (ROOT / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, "changed archive release")
    doc = json.loads(raw)
    require(doc["header"] == binding(), "different original release")
    with (ROOT / "inputs.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "changed archive payload")
        f.seek(0)
        with np.load(f, allow_pickle=False) as x:
            owners = x["owners"]
            values = x["controls" if controls else "values"]
    labels = local.CONTROLS if controls else analog_memory_raw.NAMES
    require(
        owners.shape == (845,) and values.shape == (845, 41, len(labels)) and values.dtype == np.float32,
        "wrong archive shape",
    )
    values.setflags(write=False)
    owners.setflags(write=False)
    return analog_memory.Channels("historical", doc["header"]["menu"], owners, values, tuple(labels), PIN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("issue", "verify"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.mode == "issue":
            issue(scope)
        else:
            frame = load()
            print(frame.sha256, frame.menu, frame.values.shape, frame.names)
    print(usage.process(), scope.report())
