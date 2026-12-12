"""Reissue three frozen transfer margins on instrument-corrected physical inputs.

Only the 1,857 votes with changed instrument IDs enter the models. No targets,
candidate priors or owner roles are read. The unchanged margins are authenticated
copies of the original numerical controls. Use --proof for CPU-only validation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi.data.domains import DOMAIN_INDEX
from casmi.usage import Scope, process
from scripts.v33 import issue_physical as physical
from scripts.v34 import finalists as nn
from scripts.v34.fit_response import digest, read_projection

BASE = Path("data/tmp")
VOTES = BASE / "v34_transfer_20261211"
PHYSICAL = BASE / "v34_issue_physical_20261211"
GRID = BASE / "v34_slate_20261211/physics_domains"
REPAIRED = BASE / "v34_physics_domains_20261211"
OUT = BASE / "v34_domain_transfer_20261211"
RAW = BASE / "v33_masked_20261211/inputs/test.parquet"
RAW_SHA = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
GRID_SHA = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
REPAIR_SHA = "38cf4d55239d5543f18601734e0833817b2d0b1ee8c3e1ec95c0d4a8dc3c772f"
PHYSICAL_SHA = "b35f36adcdb1962c768e3950420b917f24d5271dadffca4391751ed4beaee8b7"
NEURAL_SHA = "0f1782e0631a262374667433ce2331d80b83a2d16066646bf371b4a00780eccf"
ARMS = ("raw", "conditional", "full")
BINDINGS = dict(
    schema="casmi.v34.domain-transfer.v1",
    transfer=nn.TRANSFER,
    physics=REPAIR_SHA,
    grid=GRID_SHA,
    old_physical=PHYSICAL_SHA,
    old_neural=NEURAL_SHA,
    model=nn.MODEL,
    package=physical.PACKAGE,
    edit=nn.EDIT_TRANSFER,
    acquisition=RAW_SHA,
    allow_promotion=False,
    convention="column0-minus-column1",
)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def checked(path, sha):
    require(digest(path) == sha, f"wrong digest: {path}")
    return path


def receipt(folder, sha):
    return json.loads(checked(folder / "receipt.json", sha).read_bytes())


def old_votes():
    out = {}
    for folder, stamp, keys, module in (
        (PHYSICAL, PHYSICAL_SHA, ARMS[:2], physical),
        (nn.DEST, NEURAL_SHA, ARMS[2:], nn),
    ):
        meta = receipt(folder, stamp)
        checked(Path(module.__file__), meta["code"])
        require(meta["transfer"] == nn.TRANSFER and meta["physics"] == nn.PHYSICS_TRANSFER, "other control")
        with np.load(checked(folder / "signed.npz", meta["predictions"]), allow_pickle=False) as src:
            out.update({k: src[k] for k in keys})
    return out


def instrument(names, ids, domain, original, pmz, measured, ce, energies):
    """Use the raw instrument names independently of the repair adapter."""
    require(len(names) == len(domain) == len(original) and not original.any(), "unexpected original domains")
    require(
        set(names) <= {"timstof", "qtof", "orbitrap"}
        and np.array_equal(domain, [DOMAIN_INDEX[k] for k in names]),
        "incorrect instrument mapping",
    )
    require(np.array_equal(pmz, measured), "raw precursor axis mismatch")
    require(len(energies) == len(ce), "wrong CE axis")
    for recorded, actual in zip(ce, energies, strict=True):
        targets = np.full_like(recorded, np.nan)
        if actual is not None:
            targets[: len(actual)] = actual
        require(np.array_equal(recorded, targets, equal_nan=True), "raw CE axis mismatch")
    require(
        ids.ndim == 1 and ids.dtype == np.int64 and ((ids >= 0) & (ids < len(domain))).all(),
        "invalid scan IDs",
    )
    return np.asarray(domain, dtype=np.int64)[ids]


def subset(off, domain, old, new):
    """Prove unchanged observations bitwise. Keep empty segments in the sparse repair."""
    require(
        off.dtype == np.int64
        and off.shape == (len(domain) + 1,)
        and off[0] == 0
        and (np.diff(off) >= 0).all()
        and (np.diff(off) <= 48).all(),
        "wrong offsets",
    )
    changed = domain != 0
    peaks = np.repeat(changed, np.diff(off))
    for key, mask, shape in (("global", changed, (len(changed), 2, 4)), ("obs", peaks, (len(peaks), 2, 16))):
        x, y = old[key], new[key]
        require(x.shape == y.shape == shape and x.dtype == y.dtype == np.float32, "evidence axes")
        same = np.all(x.view(np.uint32) == y.view(np.uint32), axis=(1, 2))
        require(same[~mask].all(), "changed timsTOF observations")
        require(same[mask].size and not same[mask].all(), "empty correction")
    require(np.array_equal(old["obs"][:, :, 0], new["obs"][:, :, 0]), "matched support changed")
    return changed, peaks, np.r_[np.int64(0), np.diff(off)[changed].cumsum()]


def corrected(legacy, observed, changed, values, *, exact):
    """Compare old scores on the exact cells to be replaced before applying a correction."""
    expected = legacy[changed]
    require(
        legacy.shape == changed.shape
        and changed.dtype == bool
        and observed.shape == values.shape == expected.shape,
        "misaligned vote arguments",
    )
    require(
        values.dtype == legacy.dtype == observed.dtype
        and np.isfinite(values).all()
        and np.isfinite(legacy).all(),
        "invalid margins",
    )
    require(
        np.array_equal(np.sign(expected), np.sign(observed))
        and np.allclose(expected, observed, atol=0 if exact else 1e-8, rtol=0),
        "control sign or value drift",
    )
    out = legacy.copy()
    out[changed] = values
    return out


def neural(raw, edit, old, new, peaks, off, checkpoint):
    """Same standardization and fixed batch shapes as the original signed finalists."""
    norm = checkpoint["normalization"]
    view = nn.project(
        off,
        raw["q"][peaks],
        dict(paths=raw["x"][peaks], physics=old["obs"][peaks], edit=edit["obs"][peaks]),
        norm,
    )
    require(list(view.sections) == checkpoint["channels"], "reader channel order")
    reader = nn.ResponseReader(view.features.shape[-1], layers=checkpoint["layers"]).cuda().eval()
    reader.load_state_dict(checkpoint["model"], strict=True)
    ids = torch.arange(len(off) - 1, device="cuda")
    control = nn.predict(reader, view, ids)
    start, end = view.sections["physics"]
    block = torch.from_numpy(new["obs"][peaks]).cuda()
    view.features[:, :, start:end].copy_(nn.standardize(block, *norm["physics"]))
    restored = nn.predict(reader, view, ids)
    require(
        np.array_equal(restored, -nn.predict(reader, view, ids.flip(0), flip=True)[::-1]),
        "reader order drift",
    )
    return control, restored


def run(proof=False):
    raw, _ = read_projection(
        VOTES,
        nn.TRANSFER,
        ("scan_ids", "off", "duel_off", "q", "x", "spectra/domain_id", "spectra/precursor_mz", "spectra/ce"),
    )
    old, _ = read_projection(BASE / "v34_physics_transfer_20261211", nn.PHYSICS_TRANSFER, ("obs", "global"))
    new, meta = read_projection(REPAIRED, REPAIR_SHA, ("obs", "global"))
    edit, em = read_projection(BASE / "v34_edit_transfer_20261211", nn.EDIT_TRANSFER, ("obs",))
    grid = receipt(GRID, GRID_SHA)
    model = receipt(nn.OUTPUT, nn.MODEL)
    nn.validate_axes(model, meta, em)
    require(
        meta["transfer"] == nn.TRANSFER
        and meta["legacy"] == nn.PHYSICS_TRANSFER
        and meta["corrected_grid"] == GRID_SHA
        and grid["raw"] == meta["raw"] == RAW_SHA
        and grid["mapper"] == meta["mapping"]
        and grid["forward"] == physical.FORWARD
        and grid["projection"] == meta["projection"],
        "wrong transfer contract",
    )
    for file, sha in model["code"].items():
        checked(Path(file), sha)
    path = checked(nn.OUTPUT / "full.pt", model["files"]["full.pt"])
    acquisitions = pl.read_parquet(
        checked(RAW, RAW_SHA), columns=["instrument_type", "collision_energy_ev", "precursor_mz"]
    )
    domain = instrument(
        acquisitions["instrument_type"].to_list(),
        raw["scan_ids"],
        grid["domain_id"],
        raw["spectra/domain_id"],
        raw["spectra/precursor_mz"],
        acquisitions["precursor_mz"].to_numpy(),
        raw["spectra/ce"],
        acquisitions["collision_energy_ev"].to_list(),
    )
    changed, peaks, off = subset(raw["off"], domain, old, new)
    duel = raw["duel_off"]
    require(
        np.bincount(domain).tolist() == [7355, 856, 1001]
        and off[-1] == 31736
        and np.array_equal(np.repeat(changed[duel[:-1]], np.diff(duel)), changed)
        and changed[duel[:-1]].sum() == 715,
        "unexpected transfer geometry",
    )
    issuer = physical.PhysicalIssuer.load(PHYSICAL / "conditional.json")

    def paired_scores(src, direction=1):
        return issuer.score(src["obs"][peaks][:, ::direction], src["global"][changed][:, ::direction], off)

    baseline = old_votes()
    control = paired_scores(old)
    fresh = paired_scores(new)
    reverse = paired_scores(new, -1)
    out = {}
    for key in ARMS[:2]:
        require(
            np.array_equal(np.sign(fresh[key]), -np.sign(reverse[key]))
            and np.allclose(fresh[key], -reverse[key], rtol=0, atol=1e-8),
            "physical order drift",
        )
        out[key] = corrected(baseline[key], control[key], changed, fresh[key], exact=key == "raw")
    require(
        np.array_equal(out["raw"], new["global"][:, 0, 0].astype(float) - new["global"][:, 1, 0]),
        "raw sign convention",
    )
    if not proof:
        before, after = neural(
            raw, edit, old, new, peaks, off, torch.load(path, map_location="cuda", weights_only=True)
        )
        out["full"] = corrected(baseline["full"], before, changed, after, exact=True)
        require(not out["full"][np.diff(raw["off"]) == 0].any(), "empty response had a neural vote")
    stats = {
        k: dict(
            changed=int(np.sum(a != baseline[k])),
            signs=int(np.sum(np.sign(a) != np.sign(baseline[k]))),
            reversals=int(np.sum(a * baseline[k] < 0)),
        )
        for k, a in out.items()
    }
    return out, domain, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof", action="store_true")
    args = p.parse_args()
    require(args.proof or not OUT.exists(), "refuse to replace sealed votes")
    with Scope() as scope:
        out, domain, stats = run(args.proof)
    metadata = dict(
        **BINDINGS,
        code=digest(Path(__file__)),
        census=np.bincount(domain).tolist(),
        changes=stats,
        usage=process(),
        scope=scope.report(),
    )
    if args.proof:
        print(json.dumps(metadata))
        return
    with TemporaryDirectory(dir=BASE) as folder:
        stage = Path(folder) / "signed"
        stage.mkdir()
        np.savez(stage / "signed.npz", **out)
        np.save(stage / "domain.npy", domain, allow_pickle=False)
        metadata.update(
            predictions=digest(stage / "signed.npz"),
            domain=digest(stage / "domain.npy"),
            cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        path = stage / "receipt.json"
        path.write_text(json.dumps(metadata, allow_nan=False, indent=2) + "\n")
        sha = digest(path)
        os.rename(stage, OUT)
    print(json.dumps(dict(receipt=sha, **metadata)))


if __name__ == "__main__":
    main()
