"""Lossless CSR for the observed directed ancestry graph on signed menus.

Each virtual row is divided into the least number of equal contiguous
offer groups whose combined primary + secondary hit counts fit 16 bits.
Rows of the output index the group's primary stream followed by its
secondary stream. A batch can restore both packed addresses by addition.
All input assignments, including ring ones, count toward these addresses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import (
    fit_routes_bridge_graph,
    fit_routes_two,
    fragment_lineage,
    ion_bridge_live,
    ion_two_cut,
    observed_physical_resolve,
    observed_two_channel,
    observed_two_channel_issue,
    observed_two_channel_release,
    path_archive,
    path_reader_fit,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_fragment_lineage_20261212")
FIT = "971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f"
SUPPLIED = ("receiver", "historical")
OBSERVED = observed_two_channel_issue.ROLES
POLICIES = tuple(observed_two_channel_issue.MENUS)


def binding(role, policy=""):
    if role == "fit":
        require(not policy, "unrecognized FIT policy")
        source = dict(paths=FIT)
    elif role in SUPPLIED:
        require(not policy, "unrecognized supplied policy")
        source = path_reader_fit.binding(role)
    else:
        require(role in OBSERVED and policy in POLICIES, "outside released development roles")
        source = dict(
            menu=observed_two_channel_issue.MENUS[policy],
            bridges=observed_physical_resolve.PIN,
            paths=observed_two_channel_release.PIN,
        )
    return dict(
        schema="casmi.discovery.measured-lineage.v1",
        source=source,
        role=role,
        policy=policy,
        issuer=data.digest(__file__),
        geometry=data.digest(fragment_lineage.__file__),
        allow_promotion=False,
    )


def key(role, policy):
    return role + ("-" + policy if policy else "")


def grouping(first, second, width):
    """Group size is a lossless addressing choice. Never drop a tail path."""
    for step in range(width, 0, -1):
        if width % step:
            continue
        total = np.diff(first[::step]) + np.diff(second[::step])
        if total.max() <= 2**16:
            return step
    raise ValueError("slot requires wider addresses")


@njit(cache=True, nogil=True)
def project(start, stop, step, index, values, graph, primary, secondary, maximum):
    whole, cut_off, cuts, mask = graph
    h, first, iso1 = primary
    k, second, iso2 = secondary
    width = index.shape[1]
    scratch = fragment_lineage.workspace(maximum)
    # Every pair strictly decreases m/z, so at most one orientation occurs.
    local = np.empty((max(1, maximum * (maximum - 1) // 2), 2), np.uint16)
    counts = np.zeros(4, np.int64)
    volume = h[stop * width] - h[start * width] + k[stop * width] - k[start * width]
    pairs = np.empty((max(1, volume), 2), np.uint16)
    lengths = np.empty((stop - start) * (width // step), np.int32)
    occupancy = np.empty((0, 0), np.uint64)
    at = ptr = 0
    for q in range(start, stop):
        scans = fragment_lineage.compact(values[q])
        for left in range(q * width, (q + 1) * width, step):
            previous = at
            end = left + step
            n1 = h[end] - h[left]
            if n1 + k[end] - k[left] > 65536:
                raise ValueError("oversized assignment group")
            for slot in range(left, end):
                a, b = h[slot], h[slot + 1]
                c, d = k[slot], k[slot + 1]
                if b - a + d - c < 2:
                    continue
                draw = index[q, slot - q * width]
                n = fragment_lineage.edges(
                    values[q],
                    scans,
                    whole[draw],
                    cut_off[draw],
                    cuts,
                    mask,
                    (first[a:b], iso1[a:b]),
                    (second[c:d], iso2[c:d]),
                    scratch,
                    occupancy,
                    counts,
                    local,
                    0,
                )
                if at + n > len(pairs):
                    enlarged = np.empty((max(2 * len(pairs), at + n), 2), np.uint16)
                    enlarged[:at] = pairs[:at]
                    pairs = enlarged
                x = a - h[left]
                y = n1 + c - k[left] - (b - a)
                for j in range(n):
                    u, v = local[j, 0], local[j, 1]
                    pairs[at + j, 0] = u + (x if u < b - a else y)
                    pairs[at + j, 1] = v + (x if v < b - a else y)
                at += n
            lengths[ptr] = at - previous
            ptr += 1
    return lengths, pairs[:at], counts, volume


def _labels(src):
    if hasattr(src, "isotope"):
        return src.isotope
    # The supplied K1/K2 inventories assign no heavy isotope labels.
    return np.broadcast_to(np.uint8(0), len(src.hits))


def windows(v, t, step, block=64):
    args = (
        v.index,
        v.values,
        (v.whole, v.cut_off, v.cuts, v.mask),
        (v.hit_off, v.hits, _labels(v)),
        (t.off, t.hits, _labels(t)),
    )
    width = v.index.shape[1]

    def window(i):
        stop = min(i + block, len(v.index))
        sel = slice(i * width, stop * width + 1)
        max_hit = int((np.diff(v.hit_off[sel]) + np.diff(t.off[sel])).max())
        return project(i, stop, step, *args, max_hit)

    yield window(0)
    yield from fit_routes_bridge_graph.parallel(window, range(block, len(v.index), block))


def issue(role, policy, v, t, scope):
    recipe = binding(role, policy)
    root = ROOT / key(role, policy)
    require(
        not root.exists()
        and not root.is_symlink()
        and ROOT.resolve() == ROOT.absolute()
        and t.sha256 == recipe["source"]["paths"]
        and (role == "fit" or v.sha256 == recipe["source"]["bridges"] and v.menu == recipe["source"]["menu"])
        and len(v.hit_off) == len(t.off) == v.index.size + 1,
        "existing or crossed lineage projection",
    )
    started = perf_counter()
    step = grouping(v.hit_off, t.off, v.index.shape[1])
    stats = np.zeros(4, np.int64)
    total = volume = ptr = 0
    offset = np.zeros(v.index.size // step + 1, np.int32)
    sha = hashlib.sha256()
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        with (stage / "pairs").open("xb") as f:
            for i, (sizes, pairs, counts, events) in enumerate(windows(v, t, step)):
                require(total + len(pairs) < 2**31, "lineage CSR exceeds int32")
                offset[ptr + 1 : ptr + len(sizes) + 1] = sizes.cumsum(dtype=np.int32) + total
                ptr += len(sizes)
                total += len(pairs)
                volume += events
                stats += counts
                require(offset[ptr] == total, "lost adjacency rows")
                sha.update(pairs)
                pairs.tofile(f)
                if i in (0, 16) or (i + 1) % 320 == 0:
                    print(
                        "profile",
                        role,
                        i,
                        volume,
                        total,
                        perf_counter() - started,
                        usage.process(),
                        flush=True,
                    )
        require(
            volume == len(v.hits) + len(t.hits)
            and stats.sum() == total == offset[-1]
            and ptr + 1 == len(offset)
            and (stage / "pairs").stat().st_size == 4 * total
            and recipe == binding(role, policy),
            "partial lineage projection",
        )
        offset.tofile(stage / "offset")
        doc = dict(
            binding=recipe,
            files=dict(offset=data.sha(offset), pairs=sha.hexdigest()),
            shape=list(v.index.shape),
            primary=len(v.hits),
            secondary=len(t.hits),
            step=step,
            edges=total,
            classes=stats.tolist(),
            elapsed_s=perf_counter() - started,
            scope=scope.report(),
            process=usage.process(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n")
        pin = data.digest(receipt)
        for path in stage.iterdir():
            path.chmod(0o444)
        stage.rename(root)
    print("signed", root, pin, step, total, stats.tolist(), doc["elapsed_s"], flush=True)


def supplied(role, scope):
    if role == "historical":
        v = ion_bridge_live.load()
        issue(role, "", v, ion_two_cut.load(role, v), scope)
    else:
        archive = path_archive.load(role)
        issue(role, "", archive.bridge, archive.paths, scope)


def observed(role, scope):
    rows = observed_physical_resolve.load(role)
    for policy in POLICIES:
        v = rows[policy]
        issue(role, policy, v, observed_two_channel.load(role, policy, bridge=v), scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("fit", *SUPPLIED, *OBSERVED))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        for role in args.roles:
            if role == "fit":
                archive = fit_routes_two.archive(FIT)
                issue(role, "", archive.bridge, archive.paths, scope)
                del archive
            elif role in SUPPLIED:
                supplied(role, scope)
            else:
                observed(role, scope)
    print(scope.report(), usage.process(), flush=True)


if __name__ == "__main__":
    main()
