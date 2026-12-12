"""Immutable transition side tables, with separate FIT and receiver roots."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scripts.discovery import (
    catalogue_replay,
    ion_bridge_graph,
    ion_bridge_match,
    ion_bridge_release,
    observed_bridge,
    observed_bridge_issue,
    observed_sites,
    rel_ions,
    rel_issue,
    rel_issue_release,
    rel_sites,
    trajectory_ladder,
    trajectory_ladder_marks,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_trajectory_ladder_20261212")
FIELDS = {
    "fit": {
        "alias": ("<i4", ()),
        "moments": ("u1", (2, trajectory_ladder_marks.DIM)),
    },
    "receiver": {
        "code": ("<i4", ()),
        "cut_off": ("<i4", ()),
        "signature": ("u1", (trajectory_ladder.BYTES,)),
        "mass": ("<i4", ()),
        "entry": ("<i4", (5,)),
        "hit_count": ("<u2", ()),
        "hit_off": ("<i4", ()),
        "hits": ("u1", (8,)),
        "moments": ("u1", (2, trajectory_ladder_marks.DIM)),
    },
}


def binding(role):
    require(role in FIELDS, "invalid projection role")
    issuer = Path(__file__).with_name(f"trajectory_ladder_{role}_build.py")
    return dict(
        schema="casmi.discovery.trajectory-ladder.v1",
        role=role,
        issuer=data.digest(issuer),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                trajectory_ladder,
                trajectory_ladder_marks,
                ion_bridge_graph,
                ion_bridge_match,
                rel_sites,
                rel_ions,
                rel_issue,
                observed_bridge,
                observed_sites,
            )
        },
        reader=data.digest(__file__),
        bridge=getattr(ion_bridge_release, role.upper()),
        menu=getattr(rel_issue_release, role.upper()),
        ions=getattr(rel_ions, role.upper()),
        catalogue=catalogue_replay.RECEIPT_SHA if role == "receiver" else None,
        graph=observed_bridge_issue.GRAPH_PIN if role == "receiver" else None,
        observed_carriers=data.sha(observed_bridge.carriers()),
        allow_promotion=False,
        allow_evaluation=False,
    )


def validate(role, stats, shape):
    n, positions, retained = rel_issue.POPULATION[role]
    require(
        stats["owners"] == n
        and stats["verified"] == retained
        and stats["direct"] == (117920626 if role == "fit" else 29515391)
        and shape["moments"] > 0
        and stats["ladder"] > 0,
        "incomplete bridge comparison",
    )
    if role == "fit":
        require(shape["alias"] == stats["physical"], "wrong FIT transition count")
    else:
        require(
            shape["hit_count"] == positions
            and shape["cut_off"] == catalogue_replay.ROWS + 1
            and shape["signature"] == shape["mass"]
            and shape["entry"] >= n
            and shape["hit_off"] == shape["moments"] + 1
            and shape["code"] == stats["unique_cuts"]
            and shape["hits"] == stats["unique_marks"],
            "wrong receiver shape",
        )


class Sink:
    """Bounded, one-pass authenticated streams. No staging of whole roles in memory."""

    def __init__(self, stage, role):
        self.role = role
        self.root = stage
        self.shape = {name: 0 for name in FIELDS[role]}
        self.sha = {name: hashlib.sha256() for name in self.shape}
        self.stream = {name: (stage / name).open("xb", buffering=1 << 20) for name in self.shape}

    def write(self, name, value):
        dtype, row = FIELDS[self.role][name]
        require(value.dtype == np.dtype(dtype) and value.shape == (len(value), *row), "changed wire layout")
        self.shape[name] += len(value)
        require(self.shape[name] < 2**31, "int32 projection overflow")
        mem = memoryview(np.ascontiguousarray(value))
        if len(value):
            self.sha[name].update(mem)
            self.stream[name].write(mem)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for stream in self.stream.values():
            stream.close()

    def publish(self, proof, stats, process, scope):
        validate(self.role, stats, self.shape)
        require(proof == binding(self.role), "issuer drift")
        check = {}
        for key, stream in self.stream.items():
            require(stream.closed, "incomplete stream")
            path = self.root / key
            path.chmod(0o444)
            st = path.stat()
            check[key] = [
                self.shape[key],
                st.st_dev,
                st.st_ino,
                st.st_size,
                st.st_ctime_ns,
                st.st_mtime_ns,
                self.sha[key].hexdigest(),
            ]
        doc = dict(binding=proof, stats=stats, files=check, process=process, scope=scope)
        receipt = self.root / "receipt.json"
        receipt.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        receipt.chmod(0o444)
        target = ROOT / ("inputs-" + self.role)
        require(not target.exists() and not target.is_symlink(), "existing signed role")
        self.root.rename(target)
        print("Signed", self.role, data.digest(target / "receipt.json"), json.dumps(doc), flush=True)


def load(role, pin, *, verify=False):
    """Attest the source release and immutable inodes. Slow verification rehashes all bytes."""
    require(role in FIELDS and len(pin) == 64, "wrong role or missing pin")
    root = ROOT / ("inputs-" + role)
    require(
        root.resolve() == root.absolute()
        and {f.name for f in root.iterdir()} == {*FIELDS[role], "receipt.json"},
        "unexpected transition package",
    )
    raw = rel_issue._read(root / "receipt.json", pin, 65536)
    doc = json.loads(raw)
    require(doc["binding"] == binding(role) and set(doc["files"]) == set(FIELDS[role]), "wrong source")
    validate(role, doc["stats"], {k: v[0] for k, v in doc["files"].items()})
    fields = {}
    for key, (dtype, tail) in FIELDS[role].items():
        path = root / key
        require(path.is_file() and not path.is_symlink(), "aliased transition role")
        with path.open("rb") as stream:
            st = os.fstat(stream.fileno())
            n, *identity, digest = doc["files"][key]
            require(
                st.st_nlink == 1
                and not st.st_mode & 0o222
                and identity == [st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns]
                and st.st_size == int(np.prod((n, *tail))) * np.dtype(dtype).itemsize,
                "changed physical transition data",
            )
            if verify:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest() == digest, "changed transition digest"
                )
            fields[key] = np.memmap(stream, dtype, "r", shape=(n, *tail))
    return fields, doc
