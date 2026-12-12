"""Sign candidate-conditioned evidence-policy input rows. No answer or grade imports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import observed_bridge_issue, observed_bridge_release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_bridge_channel_20261212")
FIELDS = ("owner", "position", "index", "values", "channel", "heavy", "isotope", "hit_off", "hits")
GROUPS = ("unknown", "declared", "carrier", "isotope")
MEASURES = (
    "precursors",
    "ambiguous_precursors",
    "multi_carrier_precursors",
    "events",
    "ambiguous_events",
    "multi_carrier_events",
    "direct_rail",
    "loss_rail",
    "paired_events",
    "supported_slot_peaks",
    "paired_slot_peaks",
    "duplicate_origins",
)


def binding(role):
    require(role in observed_bridge_issue.ROLES, "different raw role")
    return dict(
        schema="casmi.observed.bridge-channel.v1",
        role=role,
        raw=observed_bridge_release.PINS[role],
        policy="evidence",
        channel=data.digest(channel.__file__),
        issuer=data.digest(__file__),
        assignments=[data.sha(x) for x in channel.channels()],
        allow_promotion=False,
    )


@njit(cache=True, inline="always")
def _class(code, heavy):
    if not code:
        return 0
    if (code & 15) == 1:
        return 1
    return 3 if heavy else 2


@njit(cache=True, inline="always")
def _word(lo, hi):
    value = np.int64(lo) + 256 * np.int64(hi)
    if value >= 32768:
        value -= 65536
    return abs(value)


@njit(cache=True)
def _counts(width, position, values, code, heavy, first, count, off, hits, physical):
    stats = np.zeros((4, 12), np.int64)
    n_candidates = 0
    summary = np.zeros(6, np.int64)
    seen = np.zeros((len(position), 96), np.uint8)
    for i, slot in enumerate(position):
        if slot < 0:
            continue
        q = i // width
        n_candidates += 1
        supported = 0
        for j in range(count[q]):
            p = first[q, j]
            kind = _class(code[q, p], heavy[q, p])
            stats[kind, 0] += 1
            stats[kind, 1] += (code[q, p] & 16) > 0
            stats[kind, 2] += (code[q, p] & 32) > 0
            supported += kind > 0
        summary[0] += supported == 0
        summary[1] += count[q] > 0 and supported == count[q]
        source = slot if physical else i
        any_double = False
        for j in range(off[source], off[source + 1]):
            h = hits[j]
            p = h[0]
            kind = _class(code[q, p], heavy[q, p])
            stats[kind, 3] += 1
            stats[kind, 4] += (code[q, p] & 16) > 0
            stats[kind, 5] += (code[q, p] & 32) > 0
            direct = _word(h[4], h[5])
            loss = _word(h[6], h[7])
            stats[kind, 6] += direct >= 32767
            stats[kind, 7] += loss >= 32767
            tol = max(0.020, 50e-6 * values[q, p, 2]) * 1e5 + 0.5
            paired = max(direct, loss) <= tol
            stats[kind, 8] += paired
            if not seen[i, p]:
                stats[kind, 9] += 1
            elif seen[i, p] & 1 == 0:
                raise ValueError("invalid peak inventory")
            else:
                stats[kind, 11] += 1
            if paired and seen[i, p] < 2:
                stats[kind, 10] += 1
            seen[i, p] |= 1
            if paired:
                seen[i, p] |= 2
                any_double = True
        summary[2] += off[source + 1] > off[source]
        summary[3] += any_double
        summary[4] += supported > 0 and any_double
        summary[5] += supported > 0 and off[source + 1] == off[source]
    return stats, summary, n_candidates, seen


def measurements(virtual):
    row = virtual
    _, start, count = channel._axis(row.values)

    def read(off, hits, physical=False):
        counts, sizes, n, seen = _counts(
            row.index.shape[1],
            row.position.ravel(),
            row.values,
            row.channel,
            row.heavy,
            start,
            count,
            off,
            hits,
            physical,
        )
        by_group = {
            name: dict(zip(MEASURES, values.tolist(), strict=True))
            for name, values in zip(GROUPS, counts, strict=True)
        }
        by_group["all"] = dict(zip(MEASURES, counts.sum(0).tolist(), strict=True))
        by_group["candidates"] = dict(
            zip(
                (
                    "live",
                    "no_route",
                    "all_precursors_fit",
                    "matched",
                    "paired",
                    "eligible_paired",
                    "eligible_unmatched",
                ),
                [n, *sizes.tolist()],
                strict=True,
            )
        )
        return by_group, seen

    raw = row.source
    base, original = read(raw.hit_off, raw.hits, True)
    carrier, _ = read(*channel.bridge.incidence(row.index, row.values, raw))
    joint, final = read(row.hit_off, row.hits)
    require(np.array_equal(row.restore(row.index), raw.index), "incomplete menu roundtrip")
    return dict(
        rows=len(row.owner),
        base=base,
        carrier=carrier,
        joint=joint,
        heavy_retained=int(np.count_nonzero(row.isotope)),
        peaks_gained=int(np.count_nonzero((original == 0) & (final > 0))),
        peaks_lost=int(np.count_nonzero((original > 0) & (final == 0))),
        paired_gained=int(np.count_nonzero((original < 2) & (final > 1))),
        paired_lost=int(np.count_nonzero((original > 1) & (final < 2))),
    )


def publish(role, scope):
    proof = binding(role)
    target = ROOT / role
    require(not target.exists() and not target.is_symlink(), "channel projection already issued")
    raw = observed_bridge_issue.load(role)
    require(raw.sha256 == proof["raw"] and raw.policy == proof["policy"], "wrong observation role")
    virtual = channel.condition(raw)
    stats = measurements(virtual)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "projection"
        stage.mkdir()
        payload = stage / "inputs.npz"
        np.savez(payload, **{k: getattr(virtual, k) for k in FIELDS})
        require(binding(role) == proof, "changed channel producer")
        doc = dict(
            binding=proof,
            sha256=data.digest(payload),
            stats=stats,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for path in stage.iterdir():
            path.chmod(0o444)
        stage.rename(target)
    print("issued", role, data.digest(target / "receipt.json"), stats["joint"]["all"], usage.process())


def load(role):
    from scripts.discovery.observed_bridge_channel_release import PINS

    proof = binding(role)
    root = ROOT / role
    require(
        root.resolve() == root.absolute()
        and {p.name for p in root.iterdir()} == {"receipt.json", "inputs.npz"}
        and all(
            p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 and not p.stat().st_mode & 0o222
            for p in root.iterdir()
        ),
        "aliased channel release",
    )
    receipt = root / "receipt.json"
    require(data.digest(receipt) == PINS[role], "different channel receipt")
    doc = json.loads(receipt.read_text())
    payload = root / "inputs.npz"
    require(doc["binding"] == proof and data.digest(payload) == doc["sha256"], "wrong channel role or inputs")
    raw = observed_bridge_issue.load(role)
    require(raw.sha256 == proof["raw"] and raw.policy == proof["policy"], "wrong underlying evidence")
    with np.load(payload, allow_pickle=False) as z:
        arrays = {k: z[k] for k in FIELDS}
    for value in arrays.values():
        value.setflags(write=False)
    obj = channel.Conditional(raw, **arrays)
    require(np.array_equal(obj.restore(obj.index), raw.index), "incorrect channel ordering")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=observed_bridge_issue.ROLES)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with usage.Scope() as scope:
        if args.verify:
            x = load(args.role)
            print(x.source.role, x.position.shape, len(x.hits), usage.process())
        else:
            publish(args.role, scope)
    print(scope.report())
