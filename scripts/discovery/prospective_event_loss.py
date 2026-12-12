"""Cost physical K1/K2 support of omitted occurrences on the signed visible 400.

Only presence is projected, per physical occurrence and event family. A
collision here does not imply two learned scores are identical. We do not
read scores or outcomes and issue no candidate-level response for fitting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace

import numba as nb
import numpy as np

from casmi import usage
from casmi.inverse import cleavage, path_reader
from scripts.discovery import observed_ion_pages_issue as pages
from scripts.discovery import observed_path_reference as reference
from scripts.discovery import prospective_observation_loss as prior
from scripts.discovery.prospective_frame import require, sha

INPUT = "86b8293e6a416d2a8dd1232f08d4531e01a6464c22e7de26a7b9969ad7124358"
SECONDARY = "4c1a3f13f3a6bd0fb205048522dfe47240c48fe93c146641b7ed8a0e3bdbcaa9"
ROOT = prior.ROOT / "incidence"
tail = prior.tail


@dataclass(frozen=True)
class Source:
    sid: np.ndarray
    sites: np.ndarray
    whole: np.ndarray
    cut_off: np.ndarray
    cuts: np.ndarray
    mask: np.ndarray
    values: np.ndarray
    index: np.ndarray


def provenance():
    return dict(
        **prior.DENY,
        role="visible 400 occurrence incidence only",
        observations=INPUT,
        version=sha(__file__),
        primary=reference.AUTHORITY,
        secondary=SECONDARY,
        source={
            m.__name__: sha(m.__file__)
            for m in (
                prior,
                reference,
                pages,
                pages.pages,
                pages.pages.paired,
                pages.pages.modal,
                cleavage,
                path_reader,
            )
        },
    )


def measurements():
    docpath = prior.INPUT / "receipt.json"
    require(sha(docpath) == INPUT, "different projection audit")
    info = json.loads(docpath.read_bytes())
    file = prior.INPUT / "occurrences.npz"
    require(info["binding"] == prior.provenance() and sha(file) == info["occurrences"], "changed projection")
    with np.load(file, allow_pickle=False) as raw:
        data = tail.Tail(**dict(raw))
    x, b = prior.panel()
    return x, b, data


def drawings(panel):
    """Read only the native deployment geometry, ignoring all output prices."""
    r = reference.old
    root = r.base.ROOT / "reference"
    last = r.load(r.ROOT / "authority.json", reference.AUTHORITY)
    first = r.load(r.base.ROOT / "authority.json", last["control"])
    doc = r.load(root / "receipt.json", first["reference"])
    physical = r.load(root / "drawing.npz", doc["inputs"]["sha256"])
    menu = root / "profile.npz"
    require(sha(menu) == doc["profile"], "different physical event roster")
    with np.load(menu, allow_pickle=False) as z:
        require(
            np.array_equal(z["ids"], panel.ids) and np.array_equal(z["ions"], panel.ions.values),
            "different observed projection",
        )
        origin = Source(**physical, values=panel.ions.values, index=z["raw"])
        v = r.channel.Conditional(source=origin, **{key: z[key] for key in r.ext.VIRTUAL})
        group = z["groups"]
    support = r.load(reference.ROOT / "secondary.json", SECONDARY)
    require(support["control"] == reference.AUTHORITY, "changed second boundary")
    second = SimpleNamespace(**r.load(reference.ROOT / "secondary.npz", support["sha256"]))
    require(
        np.array_equal(origin.index, v.restore(v.index))
        and origin.index.shape == group.shape == (400, 128)
        and (origin.index > 0).all()
        and (group >= 0).all()
        and len(v.hits) == support["stats"]["primary"]
        and len(second.hits) == support["stats"]["events"],
        "wrong physical menu",
    )
    return v, second, group


@nb.njit(cache=True)
def _pack(table, valid, index, origins, positions, pages, offsets, events, kind):
    for row in range(len(index)):
        loc = pages[row]
        for slot in range(index.shape[1]):
            if index[row, slot] <= 0:
                continue
            flat = positions[origins[row], slot]
            if flat < 0:
                raise ValueError("missing offer")
            col = flat % index.shape[1]
            if kind == 0:
                if valid[loc, col] != 0:
                    raise ValueError("duplicate occurrence group")
                valid[loc, col] = 1
            k = row * index.shape[1] + slot
            for i in range(offsets[k], offsets[k + 1]):
                address = events[i, 0]
                if address >= 96:
                    raise ValueError("invalid occurrence address")
                table[loc, col, kind, address // 8] |= np.uint8(1 << (address % 8))


def masks(v, second, plan, x):
    n, k = v.source.index.shape
    h = np.zeros((n + len(plan.occurrences), k, 2, 12), np.uint8)
    valid = np.zeros(h.shape[:2], np.uint8)
    origin = np.arange(len(v.index))
    require(
        np.array_equal(
            v.position[v.index > 0] // k, np.broadcast_to(v.owner[:, None], v.index.shape)[v.index > 0]
        ),
        "crossed candidate menus",
    )
    for kind, (spans, hits) in enumerate(((v.hit_off, v.hits), (second.off, second.hits))):
        _pack(h, valid, v.index, origin, v.position, v.owner, spans, hits, kind)
    observations = pages.records(v, x, plan)
    count = np.zeros(2, np.int64)
    start = process_time()
    initial = {}
    for s, one, two, _ in pages._parts(v, second, plan, observations):
        for kind, (spans, hits, _) in enumerate((one, two)):
            _pack(h, valid, plan.index[s], plan.origin[s], v.position, plan.page[s] + n, spans, hits, kind)
            count[kind] += len(hits)
        if not initial:
            initial = dict(
                pages=s.stop - s.start, first=len(one[1]), second=len(two[1]), cpu_s=process_time() - start
            )
            print("First retained block", initial, usage.process(), flush=True)
    require(valid.all(), "unaligned physical candidates")
    return h, count, dict(initial=initial, cpu_s=process_time() - start)


def collisions(matrix):
    """Count indistinguishable unordered pairs with no hash collisions."""
    x = np.ascontiguousarray(matrix)
    packed = x.view(np.dtype((np.void, x.shape[1]))).ravel()
    sizes = np.unique(packed, return_counts=True)[1].astype(np.int64)
    return int((sizes * (sizes - 1)).sum() // 2)


def ties(group, head, extra, tags):
    k = len(group)
    same = np.ascontiguousarray(group, dtype=np.int32).view(np.uint8).reshape(k, 4)
    first = np.column_stack([same, head.reshape(k, -1)])
    appendix = extra.transpose(1, 0, 2, 3).reshape(k, -1)
    before = collisions(first)
    record = dict(
        pairs=collisions(same),
        prefix_tied=before,
        tail_distinct=collisions(same) - collisions(np.column_stack([same, appendix])),
        changed=before - collisions(np.column_stack([first, appendix])),
        one_page=before - collisions(np.column_stack([first, appendix[:, :24]])),
    )
    for i, mask in tags.items():
        chosen = extra & np.packbits(mask, axis=1, bitorder="little")[:, None, None, :]
        joined = np.column_stack([first, chosen.transpose(1, 0, 2, 3).reshape(k, -1)])
        record[i] = before - collisions(joined)
    return record


def summarize(h, groups, plan, x, present):
    n = len(groups)
    live = x.retained >= 0
    owner = np.repeat(np.arange(n), ((np.diff(x.offsets) + 95) // 96))
    require(len(owner) == len(plan.occurrences), "different page layout")
    bounds = np.searchsorted(owner, np.arange(n + 1))
    ids = plan.occurrences
    ok = ids >= 0
    flags = x.flags[ids]
    repeat = ok & (flags & tail.REPEAT != 0)
    unanchored = repeat & (flags & tail.RETAINED_PARTNER == 0)
    tags = dict(
        repeat=repeat,
        unanchored=unanchored,
        blind=unanchored & (present[ids] == 0),
        shifted=ok & (flags & tail.SHIFTED != 0),
    )
    data = []
    for q in range(n):
        block = slice(bounds[q], bounds[q + 1])
        data.append(ties(groups[q], h[q], h[n:][block], {k: m[block] for k, m in tags.items()}))
    totals = {k: sum(d[k] for d in data) for k in data[0]}
    denominators = {k: sum(d[k] > 0 for d in data) for k in data[0]}

    def coverage(values, mask):
        hit = np.bitwise_or.reduce(values, axis=2)
        matches = np.unpackbits(hit, axis=-1, bitorder="little")
        count = matches.sum(axis=1)
        return dict(
            occurrences=int(mask.sum()),
            matched=int((mask & (count > 0)).sum()),
            contrast=int((mask & (count > 0) & (count < values.shape[1])).sum()),
            exclusive=int((mask & (count == 1)).sum()),
            slot_support=int(count[mask].sum()),
        )

    support = dict(prefix=coverage(h[:n], live), tail=coverage(h[n:], ok))
    support.update({k: coverage(h[n:], v) for k, v in tags.items()})
    return dict(pair=totals, owners=denominators, support=support)


def cost(v, two, axis, counts):
    primary, secondary = [int(x) for x in counts]
    h, m, d = cleavage.HIDDEN, cleavage.MESSAGE, path_reader.DIM
    # K1 observation, event (twice), send and receive. K2 product, mark and output.
    mac1 = 32 * h + 2 * h + 3 * h * m
    mac2 = 2 * 32 * d + d

    def price(a, b):
        return a * mac1 + b * mac2

    spec = pages.layout(len(v.index), len(axis.index), v.index.shape[1], primary, secondary)
    return dict(
        prefix=[len(v.hits), len(two.hits)],
        appended=[primary, secondary],
        virtual_base=len(v.index),
        virtual_extra=len(axis.index),
        physical_extra=len(axis.occurrences),
        prior_positions=int(np.count_nonzero(v.index)),
        extra_positions=int(np.count_nonzero(axis.index)),
        padded_page_bytes=sum(
            int(np.prod(shape)) * np.dtype(dtype).itemsize for dtype, shape in spec.values()
        ),
        prefix_observed_mac=price(len(v.hits), len(two.hits)),
        added_observed_mac=price(primary, secondary),
        packed_event_bytes=(primary + secondary) * 13 + 2 * (v.source.index.size + 1) * 4,
    )


def run(scope):
    require(not ROOT.exists(), "already measured")
    before = provenance()
    panel, b, x = measurements()
    v, two, formula = drawings(panel)
    print("Verified physical input", len(v.index), usage.process(), flush=True)
    axis = pages.pages.plan(v, b, x)
    print("Pages", len(axis.index), len(axis.occurrences), usage.process(), flush=True)
    h, count, stats = masks(v, two, axis, x)
    present = prior.memberships(panel, b, x)[1]
    result = summarize(h, formula, axis, x, present)
    summary = cost(v, two, axis, count)
    require(before == provenance(), "changed operator")
    with TemporaryDirectory(dir=ROOT.parent) as d:
        out = Path(d) / "incidence"
        out.mkdir()
        np.save(out / "support.npy", h, allow_pickle=False)
        doc = dict(
            binding=before,
            summary=result,
            cost=summary,
            stats=stats,
            support=sha(out / "support.npy"),
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(not ROOT.exists() and not ROOT.is_symlink(), "changed namespace")
        out.rename(ROOT)
    print(sha(ROOT / "receipt.json"), result, summary, doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
