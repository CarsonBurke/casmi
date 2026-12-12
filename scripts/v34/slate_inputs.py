"""All retained Direct candidates × their acquisitions, independent of labels and ranking."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path("data/tmp/v34_slate_20261211")
TRANSFER = Path("data/tmp/v34_transfer_20261211")
TRANSFER_SHA = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
SCHEMA = "casmi.v34.slate-inputs.v1"
FIELDS = (
    "start",
    "owner",
    "formula_id",
    "generated",
    "mol_rows",
    "scan_owner",
    "supported",
    "scan_ids",
    "rows",
    "reuse",
    "off",
    "slot_off",
    "slot_instance",
)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"content mismatch for {path}")
    return path


def transfer_spectra(meta):
    from casmi.e2s.kpack import PackedSpectra

    files = {k: v for k, v in meta["files"].items() if k.startswith("spectra/")}
    if set(files) != {str(p.relative_to(TRANSFER)) for p in (TRANSFER / "spectra").glob("*.npy")}:
        raise ValueError("unexpected spectra files")
    for name, digest in files.items():
        checked(TRANSFER / name, digest)
    return PackedSpectra.load(TRANSFER / "spectra")


def load(receipt_sha, root=ROOT):
    """Only inference inputs, no fitted predictions, labels or eligibility masks."""
    receipt = json.loads(checked(root / "receipt.json", receipt_sha).read_bytes())
    if receipt["schema"] != SCHEMA or receipt["transfer"] != TRANSFER_SHA:
        raise ValueError("wrong projection")
    if set(receipt["files"]) != {k + ".npy" for k in FIELDS}:
        raise ValueError("unexpected fields")
    d = {}
    for k in FIELDS:
        name = k + ".npy"
        path = checked(root / name, receipt["files"][name])
        d[k] = np.load(path, mmap_mode="c", allow_pickle=False)
    meta = json.loads(checked(TRANSFER / "receipt.json", TRANSFER_SHA).read_bytes())
    return d, transfer_spectra(meta)


def formula_groups(formula):
    """Do not infer unreported formulas or equate two unknowns."""
    formula = np.asarray(formula)
    groups = np.unique(formula, return_inverse=True)[1].astype(np.int64)
    missing = formula == ""
    groups[missing] = groups.max(initial=-1) + 1 + np.arange(missing.sum())
    return groups


def schedule(owner, mol_rows, scan_owner, n_owner):
    """Assign all scans before deduplication. Keep an inverse for every slot and scan."""
    owner, mol_rows, scan_owner = (np.asarray(v, np.int64) for v in (owner, mol_rows, scan_owner))
    if owner.shape != mol_rows.shape or any(
        (v < 0).any() or (v >= n_owner).any() for v in (owner, scan_owner)
    ):
        raise ValueError("invalid owner mapping")
    count = np.bincount(scan_owner, minlength=n_owner)
    length = np.where(mol_rows >= 0, count[owner], 0)
    slot_off = np.r_[0, length.cumsum()]
    slot = np.repeat(np.arange(len(owner)), length)
    first = (count.cumsum() - count)[owner[slot]]
    sid = np.argsort(scan_owner, kind="stable")[first + np.arange(len(slot)) - slot_off[slot]]
    ordered = np.column_stack((sid, mol_rows[slot]))
    unique, inverse = np.unique(ordered, axis=0, return_inverse=True)
    if not np.array_equal(unique[inverse.ravel()], ordered) or not np.array_equal(
        scan_owner[sid], owner[slot]
    ):
        raise ValueError("broken physical grid order")
    return dict(scan_ids=unique[:, 0], rows=unique[:, 1], slot_off=slot_off, slot_instance=inverse.ravel())


def reuse(grid, old_ids, old_rows):
    """First occurrence of each archived scan and graph as a flat vote × side index."""
    old = np.column_stack((np.repeat(old_ids, 2), old_rows.ravel())).astype(np.int64)
    unique, first = np.unique(old, axis=0, return_index=True)
    keys = np.column_stack((grid["scan_ids"], grid["rows"])).astype(np.int64)
    pair = np.dtype([("scan", np.int64), ("graph", np.int64)])
    pos = np.searchsorted(keys.view(pair).ravel(), unique.view(pair).ravel())
    if (pos >= len(keys)).any() or not np.array_equal(keys[pos], unique):
        raise ValueError("archived instances missing from full grid")
    out = np.full(len(keys), -1, np.int64)
    out[pos] = first
    return out


def aggregate(d, values, *, per_peak=False, supported_only=False):
    """One mean per scan then one mean per slot. Empty peaks contribute zero, absent slots NaN."""
    values = np.asarray(values, np.float64)
    n = len(d["scan_ids"])
    if values.shape != (d["off"][-1] if per_peak else n,) or not np.isfinite(values).all():
        raise ValueError("invalid scalar evidence")
    if per_peak:
        length = np.diff(d["off"])
        sums = np.r_[0.0, np.cumsum(values)][d["off"]]
        values = np.diff(sums) / np.maximum(1, length)
    inst = d["slot_instance"]
    select = d["supported"][d["scan_ids"][inst]] if supported_only else np.ones(len(inst), bool)
    slots = np.repeat(np.arange(len(d["owner"])), np.diff(d["slot_off"]))[select]
    counts = np.bincount(slots, minlength=len(d["owner"]))
    sums = np.bincount(slots, weights=values[inst[select]], minlength=len(counts))
    return np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0), counts


def project():
    from casmi.eval.replay import require
    from casmi.molstore import mol_cache
    from scripts.discovery import ion_transfer_ancestry as audit
    from scripts.discovery import ion_transfer_policy as policy
    from scripts.discovery.choice_observations import slot_hash
    from scripts.v33.ion_teacher_features import observations

    meta = json.loads(checked(TRANSFER / "receipt.json", TRANSFER_SHA).read_bytes())
    sp = transfer_spectra(meta)

    def old(k):
        name = k + ".npy"
        return np.load(checked(TRANSFER / name, meta["files"][name]), allow_pickle=False)

    panel, rows, _, menu, score, _, truth, weight, details = policy.direct()
    _, raw, md, scan_owner, family = audit.query_data(panel)
    train, scans, _ = audit.read_ancestors()
    conditions = set(scans.filter(train["fold"].to_numpy() != 0).select("domain", "adduct").iter_rows())
    supported = np.array([pair in conditions for pair in md.select("domain", "adduct").iter_rows()])
    supported &= md["high_res"].to_numpy() & (md["adduct_id"].to_numpy() >= 0)
    supported &= (md["adduct"] == raw["adduct"]).to_numpy()
    supported &= (np.isfinite(sp.ce) & (sp.ce > 0)).any(1)
    require(len(raw) == len(sp.kept) == 2053 and supported.sum() == 1639, "changed scan support")
    require(np.array_equal(sp.precursor_mz, raw["precursor_mz"].to_numpy()), "different scan order")
    cache = mol_cache()
    require(cache.root.name == meta["store"], "changed graph store")
    found = cache.found(rows["smiles"].unique())
    matched = rows.select("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
    require(not matched.null_count(), "run slate_inputs_fill for uncached drawings")
    mol_rows = matched.to_numpy().astype(np.int64)
    status = cache.columns()["status"][mol_rows]
    mol_rows[status >= 2] = -1
    start, owner = menu.start.astype(np.int64), menu.owner.astype(np.int64)
    require(len(owner) == 34615 and len(start) == len(panel) == 845, "changed support")
    data = dict(
        start=start,
        owner=owner,
        mol_rows=mol_rows,
        formula_id=formula_groups(rows["formula"].to_numpy()),
        generated=rows["generated"].to_numpy(),
        scan_owner=scan_owner.astype(np.int64),
        supported=supported,
    )
    data.update(schedule(owner, mol_rows, scan_owner, len(panel)))
    old_ids, old_rows = old("scan_ids"), old("rows")
    data["reuse"] = reuse(data, old_ids, old_rows)
    require((data["reuse"] >= 0).sum() == 10749 and supported[old_ids].all(), "lost reuse")
    n_peak = np.diff(observations(sp, np.arange(len(scan_owner))).off)
    require(np.array_equal(n_peak[old_ids], np.diff(old("off"))), "peak policy drift")
    data["off"] = np.r_[0, n_peak[data["scan_ids"]].cumsum()]
    judge = dict(
        truth=truth,
        score=score,
        family=family,
        masked=panel["masked_c3"].to_numpy(),
        weight=weight,
        prior_rr=details["rr"],
    )
    with np.load(checked(TRANSFER / "judge.npz", meta["judge"]), allow_pickle=False) as archive:
        for key, value in judge.items():
            np.testing.assert_array_equal(value, archive[key])
        np.testing.assert_array_equal(archive["start"], start)
        np.testing.assert_array_equal(archive["generated"], data["generated"])
    coverage = dict(
        owners=len(start),
        slots=len(owner),
        available=int((mol_rows >= 0).sum()),
        heavy=int((status == 1).sum()),
        missing_formula=int((rows["formula"] == "").sum()),
        scans=len(scan_owner),
        supported=int(supported.sum()),
        supported_owners=len(np.unique(scan_owner[supported])),
        instances=len(data["rows"]),
        peaks=int(data["off"][-1]),
        reused=int((data["reuse"] >= 0).sum()),
        empty=int((n_peak == 0).sum()),
        slots_with_scans=int((np.diff(data["slot_off"]) > 0).sum()),
    )
    info = dict(
        schema=SCHEMA,
        transfer=TRANSFER_SHA,
        store=cache.root.name,
        coverage=coverage,
        slots=slot_hash(rows["uid"], rows["mk"].to_numpy()),
        sources={p.name: sha(p) for p in map(Path, (__file__, policy.__file__, audit.__file__))},
        allow_promotion=False,
    )
    return data, judge, info


def run():
    from casmi.usage import process

    if ROOT.exists():
        raise FileExistsError(ROOT)
    data, judge, info = project()
    with TemporaryDirectory(dir=ROOT.parent) as name:
        target = Path(name)
        for k in FIELDS:
            if data[k].dtype != (np.bool_ if k in ("generated", "supported") else np.int64):
                raise ValueError(f"invalid type for {k}")
            np.save(target / (k + ".npy"), data[k], allow_pickle=False)
        np.savez(target / "judge.npz", **judge)
        info["files"] = {p.name: sha(p) for p in sorted(target.glob("*.npy"))}
        info["judge"] = sha(target / "judge.npz")
        (target / "receipt.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        os.rename(target, ROOT)
    print(sha(ROOT / "receipt.json"), info, process())


if __name__ == "__main__":
    from casmi.usage import Scope

    with Scope() as usage:
        run()
    print(usage.report())
