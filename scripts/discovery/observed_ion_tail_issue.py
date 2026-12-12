"""Authenticate occurrence addresses against acquisition-only inputs and the signed 96 tuples."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_ion_tail as tail
from scripts.discovery import observed_issue_release, observed_search, panel_spectra, rel_ions
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_ion_tail_20261212/issue")
RAW = ("history", "prospective")
ROLES = (*RAW, "receiver")
EVENTS = (
    "any",
    "fragments",
    "repeat",
    "anchored",
    "different_energy",
    "three_scans",
    "shifted_null",
    "different_anchored",
)
FIELDS = tuple(f.name for f in fields(tail.Tail))


def binding():
    return dict(
        schema="casmi.discovery.ion.tail.1",
        release=rel_ions.RECEIVER,
        roster={k: observed_issue_release.PINS[k][0] for k in RAW},
        measured=panel_spectra.RECEIPT_SHA,
        modules={
            m.__name__: data.digest(m.__file__) for m in (tail, observed_search, rel_ions, panel_spectra)
        },
        issuer=data.digest(__file__),
        allow_promotion=False,
        events=list(EVENTS),
        pairs=list(tail.PAIR_FIELDS),
    )


def raw(role):
    require(role in RAW, "development only")
    projection = observed_search.load(role, observed_issue_release.PINS[role][0])
    scans = np.r_[np.int32(0), projection.observed.cumsum(dtype=np.int32)]
    return projection.batch, scans, projection.ions.values, projection.ids, int(projection.unsupported.sum())


def receiver():
    ions = rel_ions.load_receiver()
    ordered = rel_ions.scan_rows.physical(
        np.frombuffer((rel_ions.ROOT / "receiver" / "pairs").read_bytes(), dtype="<u4").reshape(-1, 2)
    )
    a = s = 0
    for batch in panel_spectra.TrainingSpectra():
        take = np.isin(batch.owners, ions.owners, assume_unique=True, kind="sort")
        if not take.any():
            continue
        mask = np.repeat(take, np.diff(batch.owner_offsets))
        x = s + int(mask.sum())
        b = a + int(take.sum())
        require(
            np.array_equal(ordered[s:x, 0], batch.scan[mask])
            and np.array_equal(ordered[s:x, 1], batch.mol_id[mask])
            and np.array_equal(ions.owners[a:b], batch.owners[take]),
            "crossed receiver physical role",
        )
        n = np.diff(batch.peak_off)[mask]
        off = np.r_[np.int32(0), n.cumsum(dtype=np.int32)]
        addr = np.repeat(batch.peak_off[:-1][mask] - off[:-1], n) + np.arange(off[-1])
        compact = SimpleNamespace(
            peak_off=off,
            mz=batch.mz[addr],
            intensity=batch.intensity[addr],
            precursor_mz=batch.precursor_mz[mask],
            _vocab=batch._vocab,
            ce=batch.ce[mask],
            adduct_id=batch.adduct_id[mask],
        )
        scans = np.r_[np.int32(0), np.diff(batch.owner_offsets)[take].cumsum(dtype=np.int32)]
        del addr
        yield compact, scans, ions.values[a:b], ions.owners[a:b], 0
        a, s = b, x
    require(a == len(ions) and s == len(ordered), "incomplete receiver")


@njit(cache=True)
def _statistics(scans, peaks, flags, power, total, offsets, extra):
    wider = np.zeros(len(flags), np.uint8)
    pages = np.zeros((len(scans) - 1, 2), np.int32)
    for q in range(len(scans) - 1):
        a, b = offsets[q], offsets[q + 1]
        repeated = 0
        for j in range(a, b):
            p = extra[j]
            repeated += bool(flags[p] & tail.REPEAT)
            if j - a < tail.WIDTH:
                wider[p] = 1
        pages[q, 0] = (b - a + tail.WIDTH - 1) // tail.WIDTH
        pages[q, 1] = (repeated + tail.WIDTH - 1) // tail.WIDTH
    scan = np.zeros((len(total), 8, 3), np.int32)
    weighted = np.zeros((8, 3), np.float64)
    for s in range(len(total)):
        for p in range(peaks[s], peaks[s + 1]):
            code = flags[p]
            kept = bool(code & tail.RETAINED)
            weight = power[p] / total[s]
            labels = (
                True,
                bool(code & tail.FRAGMENT),
                bool(code & tail.REPEAT),
                bool(code & tail.RETAINED_PARTNER),
                bool(code & tail.CE_REPEAT),
                bool(code & tail.MULTI),
                bool(code & tail.SHIFTED),
                bool(code & tail.CE_RETAINED_PARTNER),
            )
            for k in range(8):
                if labels[k]:
                    scan[s, k, 0] += 1
                    weighted[k, 0] += weight
                    if kept:
                        scan[s, k, 1] += 1
                        weighted[k, 1] += weight
                    if kept or wider[p]:
                        scan[s, k, 2] += 1
                        weighted[k, 2] += weight
    return scan, weighted, pages


def _manifest(d):
    n, s, m, e = d["owners"], d["scans"], d["occurrences"], d["extra"]
    return dict(
        scans=("<i4", (n + 1,)),
        peaks=("<i4", (s + 1,)),
        total=("<f8", (s,)),
        retained=("<i4", (n, tail.WIDTH)),
        flags=("u1", (m,)),
        partner=("<i4", (m,)),
        offsets=("<i4", (n + 1,)),
        extra=("<i4", (e,)),
        pairs=("<i8", (n, len(tail.PAIR_FIELDS))),
    )


def issue(root, role, blocks):
    root.mkdir()
    stats = []
    roster = []
    counts = np.zeros(len(tail.PAIR_FIELDS), np.int64)
    a = b = e = unsupported = 0
    for i, (batch, scans, source, owners, excluded) in enumerate(blocks):
        x = tail.measure(batch, scans, source)
        stats.append(_statistics(scans, x.peaks, x.flags, batch.intensity, x.total, x.offsets, x.extra))
        roster.append(owners)
        unsupported += excluded
        counts += x.pairs.sum(0)
        increments = dict(scans=a, peaks=b, offsets=e)
        for name in FIELDS:
            value = getattr(x, name)
            if name in increments:
                value = value[int(i > 0) :] + np.int32(increments[name])
            elif b and name in ("retained", "partner", "extra"):
                value = np.where(value >= 0, value + np.int32(b), -1)
            with (root / name).open("ab") as stream:
                value.tofile(stream)
        a += len(x.total)
        b += len(x.flags)
        e += len(x.extra)
    owner = np.concatenate(roster)
    scan = np.concatenate([r[0] for r in stats])
    power = np.sum([r[1] for r in stats], axis=0) / len(scan)
    page = np.concatenate([r[2] for r in stats])
    lost = scan[:, :, 0] - scan[:, :, 1]
    doc = dict(
        owners=len(owner),
        scans=a,
        unsupported=unsupported,
        occurrences=b,
        extra=e,
        roster=data.sha(owner),
        amounts={
            key: dict(
                count=scan[:, i, :].sum(0).tolist(),
                power=power[i].tolist(),
                lost_scans=int((lost[:, i] > 0).sum()),
                lost_q10_50_90=np.quantile(lost[:, i], [0.1, 0.5, 0.9]).tolist(),
            )
            for i, key in enumerate(EVENTS)
        },
        pairs=dict(zip(tail.PAIR_FIELDS, map(int, counts), strict=True)),
        pages=page.sum(0).tolist(),
        page_q50_90_99_100=np.quantile(page, [0.5, 0.9, 0.99, 1], axis=0).tolist(),
        files={},
    )
    for name, (dtype, shape) in _manifest(doc).items():
        path = root / name
        require(path.stat().st_size == np.dtype(dtype).itemsize * np.prod(shape), "changed occurrence extent")
        path.chmod(0o444)
        doc["files"][name] = data.digest(path)
    print(role, {k: doc[k] for k in ("owners", "scans", "occurrences", "pages", "pairs")}, flush=True)
    return doc


def publish(scope):
    require(
        not ROOT.exists() and not ROOT.is_symlink() and ROOT.parent.resolve() == ROOT.parent.absolute(),
        "unexpected output",
    )
    proof = binding()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        reports = {role: issue(stage / role, role, [raw(role)]) for role in RAW}
        reports["receiver"] = issue(stage / "receiver", "receiver", receiver())
        require(proof == binding(), "producer changed")
        receipt = stage / "receipt.json"
        receipt.write_text(
            json.dumps(
                dict(binding=proof, reports=reports, usage=usage.process(), scope=scope.report()),
                allow_nan=False,
                indent=2,
            )
        )
        receipt.chmod(0o444)
        stage.rename(ROOT)
    print("published", data.digest(ROOT / "receipt.json"), usage.process(), scope.report(), flush=True)


def load(role):
    from scripts.discovery.observed_ion_tail_release import PIN

    require(role in ROLES and ROOT.resolve() == ROOT.absolute(), "unknown occurrence role")
    receipt = ROOT / "receipt.json"
    require(not receipt.is_symlink() and data.digest(receipt) == PIN, "changed occurrence receipt")
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == binding(), "unexpected acquisition sources")
    info = doc["reports"][role]
    root = ROOT / role
    require(
        root.resolve() == root.absolute() and {p.name for p in root.iterdir()} == set(FIELDS),
        "unexpected occurrence file",
    )
    cols = {}
    for name, (dtype, shape) in _manifest(info).items():
        path = root / name
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_nlink == 1
            and not path.stat().st_mode & 0o222
            and path.stat().st_size == np.dtype(dtype).itemsize * np.prod(shape)
            and data.digest(path) == info["files"][name],
            "changed occurrence data",
        )
        cols[name] = np.memmap(path, dtype, "r", shape=shape)
    return tail.Tail(**cols)


def observed(role):
    x = load(role)
    batch, scans, source, owners, _ = raw(role)
    require(
        np.array_equal(scans, x.scans)
        and np.array_equal(batch.peak_off, x.peaks)
        and np.array_equal(tail.decode(batch, x, x.retained, np.arange(len(owners))), source),
        "changed raw occurrences",
    )
    return x, batch, owners


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
