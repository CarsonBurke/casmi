"""Carry query-only memory through the 38931 change to the candidate universe."""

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
from casmi.inverse import analog_memory as alignment
from casmi.inverse import analog_memory_local as local
from scripts.discovery import (
    analog_memory,
    analog_memory_donors,
    analog_memory_local,
    analog_memory_raw,
    analog_memory_raw_release,
    observed_bank,
    observed_bridge,
    observed_early_release,
    observed_issue_release,
    observed_physical_extend,
    rel_ions,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_raw.ROOT / "full"
MENU = "0254d786aecb18919ceb8fd8c9aa8f85c8866bd18d4592c20c13043b10164216"


def binding(role, physical):
    require(role in analog_memory_raw.ROLES and len(physical) == 64, "wrong development role")
    return dict(
        schema="casmi.discovery.analog-full.v1",
        role=role,
        policy="full",
        physical=physical,
        menu=MENU,
        prior=analog_memory_raw_release.PINS[role],
        search=observed_issue_release.PINS[role][0],
        names=list(analog_memory_raw.NAMES),
        controls=list(local.CONTROLS),
        library=analog_memory_local.DONORS,
        promotion=False,
        producer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                analog_memory_raw,
                analog_memory,
                analog_memory_donors,
                observed_early_release,
                observed_bank,
                observed_bridge,
                observed_physical_extend,
                local,
            )
        },
    )


def carry(prior, active, older, direct, measured):
    """Copy immutable channels and require bitwise agreement on recomputed controls."""
    require(
        prior.shape == active.shape == measured.shape == older.shape[:2]
        and older.shape == direct.shape
        and older.dtype == direct.dtype == np.float32
        and np.all(prior >= -1)
        and np.all(prior < older.shape[1])
        and np.array_equal(active, (prior >= 0) | measured),
        "invalid alignment domain",
    )
    owner = np.arange(len(active))[:, None]
    shared = prior >= 0
    check = shared & measured
    require(np.array_equal(shared.any(1), check.any(1)), "missing cross-check")
    out = direct.copy()
    out[shared] = older[owner, prior][shared]
    require(np.array_equal(out[check], direct[check]) and not out[~active].any(), "changed retained channels")
    return out


def release(role, physical, menus, doc, measurements, archive, library, scope):
    spec = binding(role, physical)
    start = perf_counter()
    bank = observed_bank.open_bank(role, spec["search"])
    old, new = menus[role]["late"], menus[role]["full"]
    prior, overlay = measurements[role]
    project = overlay.source
    disc = analog_memory_raw.load(role)
    ctr = analog_memory_raw.load(role, controls=True)
    require(
        np.array_equal(bank.ids, disc.owners)
        and np.array_equal(bank.ids, ctr.owners)
        and data.sha(bank.ids) == doc["reports"][role]["owners"]
        and np.array_equal(prior, observed_physical_extend.alignment(old, new))
        and not np.isin(new.sid[new.sid >= 0], bank.search.banned).any()
        and np.array_equal(project.sid[project.index], observed_physical_extend.requested(new, prior)),
        "different early measurements, owner or exclusion mask",
    )
    with np.load(analog_memory_raw.ROOT / role / "inputs.npz", allow_pickle=False) as x:
        reference = alignment.Neighbors(x["rows"], x["features"], x["assignments"], None)
    values = bank.search.ions.values
    ids = np.arange(len(bank.ids))
    opened = perf_counter()
    off, hits = observed_bridge.incidence(project.index, values, project)
    actual = SimpleNamespace(**vars(project), values=values, hit_off=off, hits=hits)
    rooted = local.measure(ids, actual, actual.sites, archive, library.values, reference)
    stats = dict(open_s=opened - start, local_s=perf_counter() - opened, events=len(hits))
    whole = analog_memory_raw.drawing_scores(bank, actual.sid[actual.index], reference, stats)
    direct = np.concatenate((whole, rooted), axis=-1)
    older = np.concatenate((disc.values, ctr.values), axis=-1)
    result = carry(prior, new.sid >= 0, older, direct, project.index > 0)
    require(
        np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1.00001, "invalid full memory"
    )
    stats.update(
        reused=int((prior >= 0).sum()),
        added=int(((project.index > 0) & (prior < 0)).sum()),
        audit=int(((project.index > 0) & (prior >= 0)).sum()),
        slots=data.sha(new.sid),
        old=data.sha(old.sid),
        owner=data.sha(bank.ids),
        elapsed_s=perf_counter() - start,
        support=np.count_nonzero(result, axis=(0, 1)).tolist(),
    )
    target = ROOT / role
    require(
        not target.exists() and not target.is_symlink() and spec == binding(role, physical),
        "existing full evidence or source change",
    )
    width = len(spec["names"])
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.savez(
            stage / "inputs.npz", owners=bank.ids, values=result[:, :, :width], controls=result[:, :, width:]
        )
        proof = dict(
            binding=spec,
            sha256=data.digest(stage / "inputs.npz"),
            stats=stats,
            scope=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
        stage.rename(target)
    print("Sealed", role, data.digest(target / "receipt.json"), stats, flush=True)


def publish(physical, scope):
    menus, doc = observed_early_release.load(MENU)
    measurements, stamp = observed_physical_extend.load(physical)
    require(stamp["binding"]["model_inputs"] == MENU, "wrong proposal extension")
    library = rel_ions.load_fit()
    archive = analog_memory_donors.load(analog_memory_local.DONORS)
    require(np.array_equal(library.owners, archive.owners), "wrong transfer donors")
    for role in analog_memory_raw.ROLES:
        release(role, physical, menus, doc, measurements, archive, library, scope)


def load(role, policy="full", *, controls=False):
    from scripts.discovery.analog_memory_full_release import PHYSICAL, PINS

    require(policy == "full", "wrong menu policy")
    spec = binding(role, PHYSICAL)
    pin = PINS[role]
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"inputs.npz", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "untrusted full channels",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "different full release")
    doc = json.loads(raw)
    require(doc["binding"] == spec, "role or issuer mismatch")
    with (root / "inputs.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "changed full payload")
        f.seek(0)
        with np.load(f, allow_pickle=False) as pack:
            owners = pack["owners"]
            values = pack["controls" if controls else "values"]
    names = local.CONTROLS if controls else analog_memory_raw.NAMES
    require(
        values.shape == (len(owners), 128, len(names)) and values.dtype == np.float32,
        "invalid full channel shape",
    )
    values.setflags(write=False)
    owners.setflags(write=False)
    return analog_memory.Channels(role, MENU, owners, values, tuple(names), pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.physical:
            publish(args.physical, scope)
        else:
            for role in analog_memory_raw.ROLES:
                x = load(role)
                print(role, x.sha256, x.menu, x.values.shape)
    print(usage.process(), scope.report())
