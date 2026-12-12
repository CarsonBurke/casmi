"""Frozen raw-development owner observations and menu-conditioned bridge CSR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.molstore import mol_cache
from scripts.discovery import ion_bridge_issue, ion_bridge_source
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release, observed_sites, observed_transfer_inputs
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

GRAPH = Path("data/tmp/discovery_observed_sites_20261212/graph")
GRAPH_PIN = "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b"
ROOT = Path("data/tmp/discovery_observed_bridge_20261212")
ROLES = {"history": 845, "prospective": 1438}
FIELDS = (
    "sid",
    "sites",
    "whole",
    "cut_off",
    "cuts",
    "mask",
    "index",
    "values",
    "owners",
    "native",
    "scores",
    "groups",
    "gather",
    "off",
    "events",
)


def binding(role):
    require(role in ROLES, "unsupported observed bridge role")
    search, tape, menu = observed_issue_release.PINS[role]
    return dict(
        schema="casmi.observed.bridge.v1",
        role=role,
        menu=menu,
        tape=tape,
        search=search,
        policies=list(rank.POLICIES),
        owners=ROLES[role],
        graph=GRAPH_PIN,
        physical=ion_bridge_issue._header("fit"),
        adapters={
            m.__name__: data.digest(m.__file__)
            for m in (bridge, observed_sites, rank, observed_transfer_inputs)
        },
        producer=data.digest(__file__),
        allow_promotion=False,
    )


def _cache(stage, sid):
    store = mol_cache()
    frag = store.columns()
    local, first, off, wide = ion_bridge_source.layout(ion_bridge_source._locations(sid, store, frag), frag)
    require(len(first) > 0, "expected preexisting K1 coverage")
    issued = ion_bridge_source._staged(stage, first, off, wide, frag)
    result = dict(frag_off=off)
    for k in ("frag_lo", "frag_hi"):
        result[k] = np.asarray(np.memmap(stage / k, np.uint64, "r"))
    return (local, result), dict(
        cached=len(first), prefix_bytes=issued, source=store.root.name, generation=store.generation()
    )


def publish(role, scope):
    header = binding(role)
    root = ROOT / role
    require(not root.exists() and not root.is_symlink(), "existing observed bridge release")
    begin = perf_counter()
    arrays = observed_transfer_inputs.extract(role)
    require(
        np.array_equal(bridge.carriers(), bridge.match.carriers()), "different portable carrier convention"
    )
    raw = arrays.pop("sid")
    owners = arrays.pop("ids")
    values = arrays.pop("ions")
    require(
        raw.shape == (len(rank.POLICIES), ROLES[role], rank.DEPTH)
        and len(owners) == len(values) == ROLES[role],
        "unexpected observed menu geometry",
    )
    sid, index, merged, gather = bridge.axes(raw)
    ROOT.mkdir(parents=True, exist_ok=True)
    opened = perf_counter()
    with TemporaryDirectory(dir=ROOT) as tmp:
        cached, stats = _cache(Path(tmp), sid[1:])
        ready = perf_counter()
        sites, inv = bridge.drawings(GRAPH, sid, GRAPH_PIN, cached=cached)
        del cached
    drawn = perf_counter()
    off, events = bridge.incidence(merged, values, inv)
    require(
        np.array_equal(raw, sid[index]) and np.all(np.diff(off)[merged.ravel() == 0] == 0),
        "inconsistent observed assignment",
    )
    counts = np.diff(off)[gather]
    stats.update(
        unique=len(sid) - 1,
        pairs=int(np.count_nonzero(merged)),
        cuts=len(inv.cuts),
        disconnected=int(np.count_nonzero(inv.whole[:, 0])),
        matched=len(events),
        max_atoms=int(inv.whole[:, 5].max()),
        max_cuts=int(np.diff(inv.cut_off).max()),
        positions=np.count_nonzero(index, axis=(1, 2)).tolist(),
        supported=np.count_nonzero(counts, axis=(1, 2)).tolist(),
        hit_counts=counts.sum((1, 2)).tolist(),
        max_hits=int(counts.max()),
        residual_rails=int(
            np.count_nonzero(np.abs(events[:, 4:].copy().view("<i2").astype(np.int32)) >= 32767)
        ),
        opened_s=opened - begin,
        prefix_s=ready - opened,
        graph_s=drawn - ready,
        incidence_s=perf_counter() - drawn,
    )
    arrays.update(
        owners=owners,
        values=values,
        sid=sid,
        index=index,
        gather=gather,
        off=off,
        events=events,
        sites=sites,
        whole=inv.whole,
        cut_off=inv.cut_off,
        cuts=inv.cuts,
        mask=inv.mask,
    )
    require(set(arrays) == set(FIELDS), "different observation fields")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        files = {}
        for k in FIELDS:
            a = arrays[k]
            path = stage / (k + ".npy")
            np.save(path, a, allow_pickle=False)
            files[k] = data.digest(path)
        require(header == binding(role), "changed observed producer")
        doc = dict(
            binding=header,
            files=files,
            stats=stats,
            policies={k: data.sha(s) for k, s in zip(rank.POLICIES, raw, strict=True)},
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        for item in stage.iterdir():
            item.chmod(0o444)
        stage.rename(root)
    print("published", role, data.digest(root / "receipt.json"), json.dumps(stats), usage.process())


def _open(root, pin, proof):
    require(
        len(pin) == 64
        and not root.is_symlink()
        and {p.name for p in root.iterdir()} == {k + ".npy" for k in FIELDS} | {"receipt.json"}
        and all(
            p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 and not p.stat().st_mode & 0o222
            for p in root.iterdir()
        ),
        "aliased observed bridge state",
    )
    with (root / "receipt.json").open("rb") as f:
        text = f.read(32769)
    require(len(text) <= 32768 and hashlib.sha256(text).hexdigest() == pin, "changed observed bridge proof")
    doc = json.loads(text)
    require(doc["binding"] == proof, "changed raw role or graph binding")
    arrays = {}
    for k in FIELDS:
        path = root / (k + ".npy")
        require(data.digest(path) == doc["files"][k], "changed observed bridge field")
        arrays[k] = np.load(path, mmap_mode="r", allow_pickle=False)
    return arrays, doc


def projection(arrays, doc, pin, policy):
    proof = doc["binding"]
    require(policy in rank.POLICIES, "unsupported raw ordering")
    j = rank.POLICIES.index(policy)
    index = arrays["index"][j]
    sid = arrays["sid"]
    require(
        index.shape == (proof["owners"], rank.DEPTH)
        and data.sha(sid[index]) == doc["policies"][policy]
        and sid[0] == -1
        and not arrays["sites"][0].any()
        and not arrays["cut_off"][1],
        "crossed raw physical order",
    )
    off, events = bridge._reindex(arrays["gather"][j].ravel(), arrays["off"], arrays["events"])
    require(len(events) == doc["stats"]["hit_counts"][j], "incorrect event projection")
    off.setflags(write=False)
    events.setflags(write=False)
    return bridge.Inputs(
        sid,
        arrays["sites"],
        arrays["values"],
        arrays["whole"],
        arrays["cut_off"],
        arrays["cuts"],
        arrays["mask"],
        index,
        off,
        events,
        proof["role"],
        proof["menu"],
        pin,
        policy,
        arrays["owners"],
        arrays["groups"][j],
        arrays["scores"][j],
        arrays["native"][j],
    )


def load(role, policy="evidence"):
    from scripts.discovery.observed_bridge_release import PINS

    proof = binding(role)
    root = ROOT / role
    require(root.resolve() == root.absolute(), "noncanonical observed path")
    pin = PINS[role]
    return projection(*_open(root, pin, proof), pin, policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=ROLES)
    with usage.Scope() as scope:
        publish(p.parse_args().role, scope)
    print(scope.report())
