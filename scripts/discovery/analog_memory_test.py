"""Physical parity reference for the visible 400. No answers or outcome columns."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    analog_memory_full,
    analog_memory_full_release,
    analog_memory_raw,
    observed_bridge,
    observed_bridge_issue,
    observed_bridge_release,
    observed_early_release,
    observed_issue_release,
    observed_physical_extend,
    observed_search,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_raw.ROOT / "test-physical"
POLICIES = ("full", "evidence")
MENUS = dict(full=analog_memory_full.MENU, evidence=observed_issue_release.PINS["test"][2])


def binding():
    return dict(
        schema="casmi.discovery.analog-test.v1",
        menus=MENUS,
        policies=list(POLICIES),
        measurements=observed_issue_release.PINS["test"][0],
        graph=observed_bridge_issue.GRAPH_PIN,
        channels=data.sha(observed_bridge.carriers()),
        previous=observed_bridge_release.PINS,
        extension=analog_memory_full_release.PHYSICAL,
        producer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                observed_bridge,
                observed_bridge_issue,
                observed_early_release,
                observed_physical_extend,
                observed_search,
            )
        },
        allow_promotion=False,
    )


def table(sid, stats):
    sources = [observed_bridge_issue.load(role) for role in analog_memory_raw.ROLES]
    overlays, _ = observed_physical_extend.load(analog_memory_full_release.PHYSICAL)
    sources.append(overlays["history"][1].source)
    need = sid[1:]
    for s in sources:
        need = np.setdiff1d(need, s.sid, assume_unique=True)
    stats.update(graphs=len(sid) - 1, novel=len(need))
    if len(need):
        ids = np.r_[np.int32(-1), need]
        with TemporaryDirectory(dir=ROOT.parent) as temp:
            cached, stats["cache"] = observed_bridge_issue._cache(Path(temp), need)
            sites, inv = observed_bridge.drawings(
                observed_bridge_issue.GRAPH, ids, observed_bridge_issue.GRAPH_PIN, cached=cached
            )
            del cached
        sources.append(
            SimpleNamespace(
                sid=ids, sites=sites, whole=inv.whole, cut_off=inv.cut_off, cuts=inv.cuts, mask=inv.mask
            )
        )
    return observed_physical_extend.inventory(sid, sources)


def requested():
    physical = observed_search.load("test", observed_issue_release.PINS["test"][0])
    menus, proof = observed_early_release.load(MENUS["full"])
    full, evidence = menus["test"]["full"], menus["test"]["late"]
    require(
        len(physical.ids) == 400
        and data.sha(physical.ids) == proof["reports"]["test"]["owners"]
        and np.array_equal(physical.banned, observed_search.exclusions("test")),
        "invalid rehearsal input",
    )
    return physical, (full, evidence)


def issue(scope):
    start = perf_counter()
    spec = binding()
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing physical test release")
    measured, menus = requested()
    desired = np.stack([x.sid for x in menus])
    require(
        desired.shape == (2, 400, 128) and not np.isin(desired[desired >= 0], measured.banned).any(),
        "invalid rehearsal positions",
    )
    sid, index, merged, gather = observed_bridge.axes(desired)
    stats = dict(
        positions=np.count_nonzero(desired >= 0, axis=(1, 2)).tolist(),
        shared=int((desired >= 0).sum() - np.count_nonzero(merged)),
    )
    inventory = table(sid, stats)
    drawn = perf_counter()
    off, events = observed_bridge.incidence(merged, measured.ions.values, inventory)
    require(
        np.array_equal(sid[index], desired)
        and np.all(np.diff(off)[merged.ravel() == 0] == 0)
        and np.array_equal((inventory.sites[:, :, 0] != 0).sum(1), np.minimum(inventory.whole[:, 5], 48)),
        "unsupported drawing, site or position",
    )
    stats.update(
        load_s=drawn - start,
        match_s=perf_counter() - drawn,
        events=len(events),
        slot_hashes=[data.sha(x) for x in desired],
        ions=data.sha(measured.ions.values),
        owner=data.sha(measured.ids),
    )
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.savez(
            stage / "physical.npz",
            **vars(inventory),
            index=index,
            gather=gather,
            off=off,
            events=events,
            values=measured.ions.values,
            owners=measured.ids,
            groups=np.stack([x.groups for x in menus]),
            scores=np.stack([x.gate for x in menus]),
            native=np.stack([x.native for x in menus]),
        )
        doc = dict(
            binding=spec,
            sha256=data.digest(stage / "physical.npz"),
            stats=stats,
            process=usage.process(),
            scope=scope.report(),
        )
        require(spec == binding(), "changed physical protocol")
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Sealed", data.digest(ROOT / "receipt.json"), stats)


def load(policy="full"):
    from scripts.discovery.analog_memory_test_release import PIN

    require(
        policy in POLICIES
        and ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "physical.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir()),
        "invalid policy or physical release",
    )
    raw = (ROOT / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, "changed test release")
    doc = json.loads(raw)
    require(doc["binding"] == binding(), "unverified test authority")
    j = POLICIES.index(policy)
    with (ROOT / "physical.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "changed test payload")
        f.seek(0)
        with np.load(f, allow_pickle=False) as stored:
            parts = {
                k: stored[k] for k in ("sid", "sites", "values", "whole", "cut_off", "cuts", "mask", "owners")
            }
            for k in ("index", "groups", "scores", "native"):
                parts[k] = stored[k][j]
            hit_off, hits = observed_bridge._reindex(
                stored["gather"][j].ravel(), stored["off"], stored["events"]
            )
    parts.update(hit_off=hit_off, hits=hits)
    for value in parts.values():
        value.setflags(write=False)
    answer = observed_bridge.Inputs(**parts, role="test", menu=MENUS[policy], sha256=PIN, policy=policy)
    require(data.sha(answer.sid[answer.index]) == doc["stats"]["slot_hashes"][j], "invalid physical ordering")
    return answer


def verify():
    batch, menus = requested()
    for policy, menu in zip(POLICIES, menus, strict=True):
        graph = load(policy)
        require(
            np.array_equal(menu.sid, graph.sid[graph.index])
            and np.array_equal(menu.gate, graph.scores)
            and np.array_equal(menu.native, graph.native)
            and np.array_equal(menu.groups, graph.groups)
            and np.array_equal(batch.ions.values, graph.values)
            and np.array_equal(batch.ids, graph.owners),
            "changed physical or measurement order",
        )
        print(policy, graph.sha256, graph.menu, graph.index.shape, len(graph.hits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("issue", "verify"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.mode == "issue":
            issue(scope)
        else:
            verify()
    print(usage.process(), scope.report())
