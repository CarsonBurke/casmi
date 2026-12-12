"""Attach FIT-only metric witnesses after the composition and feature release is immutable."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.structure.digests import DigestStore
from casmi.structure.skeleton import check_skeleton
from scripts.discovery import fit_projection as fit
from scripts.discovery import isomer_support_issue as old
from scripts.discovery import panel_targets_issue as labels
from scripts.discovery import refit_catalogue as original
from scripts.discovery import refit_catalogue_build as builder
from scripts.discovery import rel_bank_issue as issuer
from scripts.discovery.refit_catalogue_build import require, sha

OUT = issuer.ROOT / "target"


def inputs(pin):
    proof = json.loads(original._small(issuer.ROOT, "receipt.json", pin))
    require(
        proof["code"] == issuer.sources()
        and proof["teacher"] == [0]
        and proof["fit"] == fit.RECEIPT_SHA
        and proof["allow_promotion"] is proof["allow_evaluation"] is False,
        "different input release",
    )
    path = issuer.ROOT / "layout.npz"
    require(path.stat().st_size < 2**22, "wrong layout size")
    raw = fit._read(path, proof["assignments"], path.stat().st_size)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        layout = {k: f[k] for k in ("owners", "group", "off", "rep_start", "formula")}
    owners, formula = issuer._fit_formula()
    require(
        np.array_equal(owners, layout["owners"])
        and np.array_equal(formula, layout["formula"][layout["group"]]),
        "different fitting owners",
    )
    return layout


def exclusions(layout, slots):
    """Reindex the physical groups into the sampled release's lexicographic groups."""
    groups = layout["group"]
    off = layout["off"]
    hit = slots >= 0
    seq = np.unique(layout["formula"], return_index=True, axis=0)[1]
    lex = np.empty_like(seq, dtype=np.int64)
    lex[seq] = np.r_[0, np.diff(off)[seq].cumsum()[:-1]]
    return np.sort(lex[groups[hit]] + slots[hit] - off[groups[hit]])


def lookup(layout, target_rows, keys):
    """Require a cached exact decision on every same-skeleton candidate."""
    meta = builder.ISO / "meta.json"
    require(sha(meta) == builder.META, "changed isomer metadata")
    check_skeleton(json.loads(meta.read_bytes())["skeleton"], "isomers")
    graph = DigestStore()
    graph.check()
    skels = builder._read("skel")
    require((target_rows >= 0).all() and (target_rows < len(graph)).all(), "bad target row")
    truth = graph.skeleton[target_rows]
    possible = builder._possible(layout, truth, skels)
    index = np.searchsorted(layout["off"], possible, side="right") - 1
    rows = layout["rep_start"][index] + possible - layout["off"][index]
    require(np.array_equal(skels[rows], graph.skeleton[rows]), "candidate skeleton disagreement")
    words, sparse, cold = builder._keys(rows)
    answers, maybe = builder._lookup(layout, possible, words, truth, skels, keys)
    original._answer_axis(answers.tobytes(), layout["group"], layout["off"])
    hit = answers >= 0
    require(
        not maybe.any()
        and not cold
        and np.all(words != b"")
        and np.array_equal(skels[rows[np.searchsorted(possible, answers[hit])]], truth[hit])
        and old._sha(exclusions(layout, answers)) == old.EXCLUDED_SHA
        and hit.sum() == 69_112,
        "unresolved or mismatched owner witness",
    )
    return answers, dict(possible=len(possible), sparse=sparse, cold=cold, found=int(hit.sum()))


def publish(pin):
    require(not OUT.exists() and not OUT.is_symlink(), "existing targets")
    source = sha(Path(__file__))
    require(
        sha(Path(old.__file__)) == "953bb158412033572eff51d9721677d7e813da97b32ee5e2862e41f84d8fe42a"
        and sha(Path(labels.__file__)) == old.SOURCES["panel_targets_issue.py"],
        "changed label path",
    )
    layout = inputs(pin)
    names, keys = labels._source(SimpleNamespace(owners=layout["owners"], pairs=fit.fit_rows()))
    rows = labels._cached(names, keys)
    key = keys.to_numpy().astype("S14")
    require(old._sha(key) == old.BINDING["keys"] and len(np.unique(key)) == len(key), "different metric keys")
    axis, stats = lookup(layout, rows, key)
    with TemporaryDirectory(dir=issuer.ROOT, prefix=".witness-") as tmp:
        root = Path(tmp)
        axis.astype("<i8").tofile(root / "slots.i64")
        record = dict(
            schema="casmi.fit.compositions.witness.v1",
            producer=source,
            teacher=[0],
            catalogue=pin,
            excluded=old.EXCLUDED_SHA,
            keys=old.BINDING["keys"],
            stats=stats,
            slots=sha(root / "slots.i64"),
            allow_promotion=False,
            allow_evaluation=False,
        )
        require(source == sha(Path(__file__)) and record["slots"] == old._sha(axis), "changed witness")
        receipt = builder._record(root / "receipt.json", record)
        root.rename(OUT)
    print("answers", receipt, record, flush=True)


if __name__ == "__main__":
    import sys

    with usage.Scope() as scope:
        publish(sys.argv[1])
    print(usage.process(), scope.report())
