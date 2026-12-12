"""Conditional diagnostic on already-exposed inventories. Never used by the issuer."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_anatomy as study
from scripts.discovery import observed_anatomy_fit as references
from scripts.discovery import (
    observed_bank,
    observed_bank_io,
    observed_bank_release,
    observed_runtime,
    panel_nested,
    refit_model,
    refit_spectra,
    refit_spectra_features,
)
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_release as release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

RUNTIME = "707069e5593825b7618e3a3edefa68f0444c9449b9a46f2285d538567a0fd267"
ROOT = study.ROOT / "scan"
KINDS = ("pooled", "seen", "supported", "no_mass", "no_context", "fine", "no_fine", "scan")


def variants(idx, freq):
    group = np.searchsorted(refit_spectra_features.BASE, idx, side="right") - 1
    return (
        np.ones(len(idx), bool),
        freq[idx] > 0,
        freq[idx] >= 10,
        group != 4,
        group != 7,
        group < 2,
        group >= 2,
    )


def subset(ptr, selected):
    size = np.diff(ptr)[selected]
    return np.arange(size.sum()) + np.repeat(ptr[selected + 1] - size.cumsum(), size), np.r_[0, size.cumsum()]


def single_scans(search, owner):
    panel = search.batch
    idx = np.cumsum(search.observed > 0)[owner] - 1
    scans, off = subset(panel.owner_offsets, idx)
    peaks, edges = subset(panel.peak_off, scans)
    n = len(scans)
    batch = replace(
        panel,
        scan=panel.scan[scans],
        mol_id=np.arange(n, dtype=np.uint32),
        precursor_mz=panel.precursor_mz[scans],
        adduct_id=panel.adduct_id[scans],
        ce=panel.ce[scans],
        lib_id=panel.lib_id[scans],
        domain_id=panel.domain_id[scans],
        high_res=panel.high_res[scans],
        owner_offsets=np.arange(n + 1),
        peak_off=edges,
        mz=panel.mz[peaks],
        intensity=panel.intensity[peaks],
    )
    ptr, ids, val = refit_spectra_features.encode(batch)
    proton = np.asarray(panel._vocab)[batch.adduct_id] == "[M+H]+"
    single = ((batch.ce == 40).sum(axis=1) == 1) & (np.isfinite(batch.ce).sum(axis=1) == 1)
    return ptr, ids, val, np.repeat(np.arange(len(idx)), np.diff(off)), proton & single


def sparse(search, owner, freq):
    old, ids, val = search.sparse
    loc, ptr = subset(old, owner)
    idx, x = ids[loc], val[loc]
    widths = []
    indices = []
    values = []
    valid = []
    for j, use in enumerate(variants(idx, freq)):
        size = np.add.reduceat(use.astype(np.int64), ptr[:-1])
        ok = size > 0
        use[ptr[:-1][~ok]] = True
        filled = np.maximum(1, size)
        local = x[use].copy()
        if j:
            norm = np.sqrt(np.add.reduceat(local.astype(float) ** 2, np.r_[0, filled.cumsum()[:-1]]))
            local /= np.repeat(norm, filled)
            local[np.repeat(~ok, filled)] = 0
        widths.append(filled)
        indices.append(idx[use])
        values.append(local)
        valid.append(ok)
    sp, si, sv, who, p40 = single_scans(search, owner)
    n = len(owner)
    out = dict(
        indptr=np.r_[0, np.concatenate([*widths, np.diff(sp)]).cumsum()],
        indices=np.concatenate([*indices, si]),
        values=np.concatenate([*values, sv]),
        live=np.concatenate([*valid, np.ones(len(who), bool)]),
        local=np.r_[np.tile(np.arange(n), len(widths)), who],
        kind=np.r_[np.repeat(np.arange(len(widths)), n), np.full(len(who), len(widths))],
        p40=np.r_[np.zeros(n * len(widths), bool), p40],
    )
    require(
        len(widths) + 1 == len(KINDS) and out["indptr"][-1] == len(out["values"]) == len(out["indices"]),
        "changed scan projection",
    )
    return out


def restricted(role, freq):
    bank = observed_bank.open_bank(role, release.PINS[role][0])
    t = references.owners(role)
    owner = t["owner"].to_numpy().astype(np.int64)
    start = t["native_slot"].to_numpy()
    width = t["width"].to_numpy()
    first, which, group = np.unique(start, return_index=True, return_inverse=True)
    group = group.reshape(-1)
    size = width[which]
    off = np.r_[0, size.cumsum()]
    slots = np.arange(off[-1]) + np.repeat(first - off[:-1], size)
    loc = t["target_slot"].to_numpy()
    require(
        np.array_equal(width, size[group])
        and np.all(np.diff(slots) > 0)
        and np.array_equal(bank.sid[start + loc], t["sid"].to_numpy()),
        "misaligned frozen answers",
    )
    a = sparse(bank.search, owner, freq)
    return dict(
        a,
        physical=bank.sid[slots],
        logical=bank.bits.row[slots],
        off=off,
        group=group,
        target=loc,
        owner=owner,
        width=width,
        original=t["start"].to_numpy(),
    )


def prepare(scope):
    root = ROOT / "projection"
    require(not root.exists() and not root.is_symlink(), "already prepared")
    ROOT.mkdir(parents=True, exist_ok=True)
    spec = refit_spectra.load().for_fit(panel_nested.Plan().fit_rows(data.TEACHER))
    freq = np.bincount(spec.indices, minlength=spec.width)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "projection"
        stage.mkdir()
        proof = dict(
            source=data.digest(__file__),
            owners=references.PINS,
            weights=RUNTIME,
            roles={},
            allow_promotion=False,
        )
        for role in references.PINS:
            a = restricted(role, freq)
            path = stage / f"{role}.npz"
            np.savez(path, **a)
            proof["roles"][role] = dict(
                sha256=data.digest(path),
                queries=len(a["local"]),
                positions=int(a["width"][a["local"]].sum()),
                p40=int(a["p40"].sum()),
                unique=len(a["logical"]),
                blocks=len(np.unique(a["logical"] // issue.TILE)),
            )
            print(role, proof["roles"][role], flush=True)
            del a
        proof.update(usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(proof, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    print("Frozen", data.digest(root / "receipt.json"))


def open_role(role, pin):
    root = ROOT / "projection"
    path = root / f"{role}.npz"
    doc = issue.read_receipt(root / "receipt.json", pin)
    require(
        doc["roles"][role]["sha256"] == data.digest(path)
        and doc["owners"] == references.PINS
        and doc["source"] == data.digest(__file__)
        and not doc["allow_promotion"],
        "changed source",
    )
    with np.load(path, allow_pickle=False) as file:
        x = SimpleNamespace(**{k: file[k] for k in file.files})
    ids = np.arange(len(x.local))
    selected = np.ones(len(ids), bool)
    routes = SimpleNamespace(owner=ids, group=x.group[x.local], visible=x.width[x.local], active=selected)
    source = observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    bank = SimpleNamespace(
        ids=ids,
        selected=selected,
        search=SimpleNamespace(ids=ids, routes=routes),
        group=np.arange(len(x.off) - 1),
        off=x.off,
        sid=x.physical,
        bits=observed_bank.Packed(source, x.logical, False),
    )
    return x, bank, issue.Layout(bank)


def adjudicate(role, x, layout, price):
    # Ground truth enters these conditional ranks only after every slot is computed.
    base = issue.ROOT / role / "issue"
    doc = issue.read_receipt(base / "scores.json", release.PINS[role][1])
    ref = issue.round_grade_issue.open_prices(base, release.PINS[role][1], doc["binding"])
    higher = np.empty(len(x.kind), np.int32)
    tied = np.empty(len(x.kind), np.int32)
    win = np.empty(len(x.kind), np.int32)
    mismatch = 0
    difference = 0.0
    for i, j in enumerate(x.local):
        a, b = layout.offsets[i : i + 2]
        p = price[a:b]
        if x.kind[i] == 0:
            original = ref[0, x.original[j] : x.original[j] + b - a]
            require(np.allclose(original, p, atol=2e-5, rtol=1e-6), "changed original scores")
            difference = max(difference, float(np.abs(original - p).max()))
            mismatch += int(original.argmax() != p.argmax())
        gt = x.target[j]
        win[i] = p.argmax()
        above, equal = study.metric.place(p, p[gt])
        higher[i] = above.sum()
        tied[i] = equal.sum() - 1
    return dict(higher=higher, tied=tied, winner=win), dict(maximum=difference, leader_changes=mismatch)


@torch.inference_mode()
def run(profile, pin, scope):
    refit_model.configure()
    root = ROOT / "scores"
    require(not root.exists() and not root.is_symlink(), "existing rank diagnosis")
    asset = observed_runtime.ROOT
    meta = issue.read_receipt(asset / "receipt.json", RUNTIME)
    model = observed_runtime.restore(asset / "structure.pt", meta["weights"])
    report = dict(projection=pin, issuer=data.digest(__file__), roles={}, allow_promotion=False)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "scores"
        stage.mkdir()
        for role in references.PINS:
            x, bank, layout = open_role(role, pin)
            q = issue.encode(model, (x.indptr, x.indices, x.values), layout)
            n = layout.rows
            windows = (
                [(a, a + 16 * issue.TILE) for a in (n // 16, n // 2, 7 * n // 8)]
                if profile and n > 128 * issue.TILE
                else [(0, n)]
            )
            reader = issue.Retiring(observed_bank_io.Stream(bank, layout), bank.bits)
            z, stats = issue.sweep(q, model, reader, layout, windows, progress=True)
            print(role, len(q), layout.rows, layout.offsets[-1], stats, flush=True)
            if not profile:
                measured, parity = adjudicate(role, x, layout, z[0].cpu().numpy())
                path = stage / f"{role}.npz"
                np.savez(path, **measured)
                print(role, parity, flush=True)
                report["roles"][role] = dict(sha256=data.digest(path), parity=parity, stats=stats)
            del z, q, x, bank, layout, reader
        report.update(
            usage=usage.process(), scope=scope.report(), reserve=torch.cuda.max_memory_reserved() / 2**30
        )
        print("Device", report["reserve"])
        if not profile:
            (stage / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
            stage.rename(root)
            print("Conditional", data.digest(root / "receipt.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "profile", "measure"))
    p.add_argument("--pin")
    args = p.parse_args()
    with usage.Scope() as scope:
        if args.command == "prepare":
            prepare(scope)
        else:
            run(args.command == "profile", args.pin, scope)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
