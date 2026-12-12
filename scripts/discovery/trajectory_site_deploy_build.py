"""Pack the complete FIT and deployment-only B4 graph union losslessly.

Each code stores both low pointer bytes and a dictionary ordinal. The
dictionary includes the upper bits of both pointers, so large or unusual
drawings have the exact same reconstruction guarantee as ordinary ones.
Only new path spans are materialized. Shared spans keep prior coordinates.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.inverse import trajectory_site_inputs
from scripts.discovery import (
    path_archive,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_site_archive as archive,
)
from scripts.discovery import (
    trajectory_site_deploy_inputs as inputs,
)
from scripts.discovery import (
    trajectory_site_fit as fit,
)
from scripts.discovery import (
    trajectory_site_transfer as transfer,
)
from scripts.discovery import (
    trajectory_site_transfer_build as build,
)
from scripts.discovery import (
    trajectory_site_transfer_store as store,
)
from scripts.discovery.refit_model_data import require

ROOT = archive.ROOT / "deployment"
EDGES = 1 << 21


def binding():
    return dict(
        schema="casmi.deployment.geometry.v1",
        **inputs.deployment_repeat.POLICY,
        path=inputs.deployment_repeat.PATH,
        sources={role: fit.PINS[role] for role in build.PREVIOUS},
        cross=transfer.PIN,
        issuer=data.digest(__file__),
        sources_code={
            m.__name__: data.digest(m.__file__)
            for m in (
                inputs,
                build,
                store,
                transfer,
                trajectory_site_inputs,
                archive,
                path_archive,
                inputs.deployment_coordinates,
                inputs.deployment_menu,
                inputs.deployment_offsets,
                inputs.ion_two_cut_reuse,
                inputs.observed_two_channel_issue,
                inputs.observed_physical_extend,
            )
        },
    )


@njit(cache=True, nogil=True)
def _encode(words, ranks, dictionary, size):
    coded = np.empty(len(words), np.uint32)
    mask = ~((255 << 32) | (255 << 49))
    for i in range(len(words)):
        word = np.int64(words[i])
        tag = word & mask
        # Mix the low chemistry word and both high pointer fields.
        mix = tag ^ (tag >> 29)
        pos = ((mix * 2654435761) >> 15) & (len(ranks) - 1)
        while ranks[pos] >= 0 and dictionary[ranks[pos]] != tag:
            pos = (pos + 1) & (len(ranks) - 1)
        if ranks[pos] < 0:
            if size >= len(dictionary):
                raise ValueError("native label alphabet overflow")
            ranks[pos] = size
            dictionary[size] = tag
            size += 1
        coded[i] = ranks[pos] | (((word >> 32) & 255) << 16) | (((word >> 49) & 255) << 24)
    return coded, size


@njit(cache=True, nogil=True)
def _verify(source, coded, dictionary):
    for i in range(len(source)):
        token = np.int64(coded[i])
        value = dictionary[token & 65535] | (((token >> 16) & 255) << 32) | ((token >> 24) << 49)
        if value != source[i]:
            raise ValueError("lossy native graph code")


class Encoder:
    def __init__(self, stream):
        self.output = stream
        self.ranks = np.full(1 << 17, -1, np.int32)
        self.dictionary = np.empty(1 << 16, np.int64)
        self.size = self.count = 0
        self.digest = hashlib.sha256()

    def append(self, block):
        view = block.view(np.int64).reshape(-1)
        view.setflags(write=False)
        for i in range(0, len(view), EDGES):
            source = view[i : i + EDGES]
            coded, self.size = _encode(source, self.ranks, self.dictionary, self.size)
            _verify(source, coded, self.dictionary)
            self.output.write(coded)
            self.digest.update(coded)
            self.count += len(coded)

    def selected(self, source, spans):
        wanted = source.view(np.int64).reshape(-1)
        starts = np.ascontiguousarray(spans[:, 0])
        ends = starts + spans[:, 1]
        starts.setflags(write=False)
        ends.setflags(write=False)
        scratch = np.empty(EDGES, np.int64)
        first = self.count
        for i in range(0, len(wanted), EDGES):
            n = store._gather(starts, ends, i // 2, wanted[i : i + EDGES], scratch, 2)
            if n:
                self.append(scratch[:n])
        require(self.count - first == 2 * spans[:, 1].sum(), "short selected bond projection")


def previous(key):
    if key == "routes":
        proof = path_archive._receipt(build.ROOT, transfer.PIN, build.binding())
        columns = build.columns(build.ROOT, proof)
        axis = build.routes()[0]
        require(data.sha(axis.sid) == proof["sid"], "wrong route addresses")
        prior = np.asarray(list(proof["reuse"].values()), np.int64).sum(0)
        return axis, proof, columns, int(prior[1]), int(prior[2])
    axis = inputs.catalogue(key) if key in archive.TRAIN else inputs.prior_raw(key)
    proof = archive.inspect(key, fit.PINS[key])
    require(data.sha(axis.sid) == proof["sid"], "wrong prior addresses")
    cols = archive._columns(archive.ROOT / key, proof)
    return axis, proof, {c.path.name: c for c in cols}, 0, 0


def borrowed(key, encoder, stage, one, seen, index, bonds, pairs, files):
    old, proof, cols, shift_b, shift_p = previous(key)
    lookup = cols["index"].read()[0]
    chosen, spans = build.shared(one, one, old, old, seen, lookup)
    require(len(chosen) > 0, "no prior geometry")
    words = cols["words"].read()[0]
    if key == "fit":
        # The left corpus is the complete initial segment in its exact
        # original order. A B4 row can reference a left drawing even when
        # a subsequent training policy omits every FIT exposure to it.
        require(bonds == pairs == 0, "unordered left geometry")
        index[chosen] = spans[:, :3]
        encoder.append(words)
        return [len(chosen), proof["bonds"], proof["pairs"], proof["degree"]]
    spans[:, 0] -= shift_b
    spans[:, 2] -= shift_p
    require(
        spans[0, 0] >= 0
        and spans[0, 2] >= 0
        and spans[-1, 0] + spans[-1, 1] <= proof["bonds"] - shift_b
        and spans[-1, 2] + spans[-1, 3] <= proof["pairs"] - shift_p,
        "crossed prior backing store",
    )
    offset = trajectory_site_inputs.prefix(spans[:, 1])
    central = trajectory_site_inputs.prefix(spans[:, 3])
    index[chosen, 0] = bonds + offset[:-1]
    index[chosen, 1] = spans[:, 1]
    index[chosen, 2] = pairs + central[:-1]
    encoder.selected(words, spans)
    files["reuse_" + key] = build._column(stage, "reuse_" + key, spans)
    return [len(chosen), int(offset[-1]), int(central[-1]), proof["degree"]]


def publish(scope):
    start = perf_counter()
    proof = binding()
    require(not ROOT.exists() and not ROOT.is_symlink(), "deployment already staged")
    one = inputs.supplement()
    seen = np.zeros(len(one.sid), bool)
    seen[0] = True
    index = np.zeros((len(one.sid), 3), np.int32)
    bonds = pairs = degree = 0
    reuse, files = {}, {}
    span_digest = hashlib.sha256()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        with (stage / "words").open("xb") as w, (stage / "span").open("xb") as s:
            encoder = Encoder(w)
            for key in (*build.PREVIOUS, "routes"):
                count, m, p, d = borrowed(key, encoder, stage, one, seen, index, bonds, pairs, files)
                reuse[key] = [count, m, p]
                bonds += m
                pairs += p
                degree = max(degree, d)
                require(encoder.count == 2 * bonds, "wrong encoded sequence")
                print(key, reuse[key], encoder.size, perf_counter() - start, flush=True)
            start_p = pairs
            rows = np.flatnonzero(~seen)
            for ids, part in build._rest(one, one, rows):
                require(not seen[ids].any(), "repeated deployment drawing")
                seen[ids] = True
                index[ids, 0] = bonds + part.offset[:-1]
                index[ids, 1] = np.diff(part.offset)
                index[ids, 2] = pairs + part.pairs[:-1]
                bonds += int(part.offset[-1])
                pairs += int(part.pairs[-1])
                degree = max(degree, part.degree)
                encoder.append(part.words)
                s.write(part.span)
                span_digest.update(part.span)
        require(
            seen.all()
            and degree > 0
            and pairs < 2**31
            and bonds < 2**30
            and encoder.count == 2 * bonds
            and np.all(index[:, 1] >= np.diff(one.cut_off) + np.diff(one.ring_off))
            and int(index[:, 1].sum()) + reuse["fit"][1] >= bonds,
            "incomplete deployment graph",
        )
        fit_doc = archive.inspect("fit", fit.PINS["fit"])
        files.update(
            index=build._column(stage, "index", index),
            labels=build._column(stage, "labels", encoder.dictionary[: encoder.size]),
            words=dict(dtype="<u4", shape=[encoder.count], sha=encoder.digest.hexdigest()),
            span=dict(dtype="<u2", shape=[pairs - start_p], sha=span_digest.hexdigest()),
        )
        require(proof == binding(), "changed source")
        doc = dict(
            binding=proof,
            files=files,
            reuse=reuse,
            novel=len(rows),
            degree=degree,
            distinct=fit_doc["n"] + len(one.sid) - 2 - reuse["fit"][0],
            sid=[fit_doc["sid"], data.sha(one.sid)],
            bonds=bonds,
            pairs=pairs,
            dictionary=encoder.size,
            bytes=sum(x.stat().st_size for x in stage.iterdir()),
            elapsed_s=perf_counter() - start,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for p in stage.iterdir():
            p.chmod(0o444)
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"), json.dumps(doc, allow_nan=False), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
