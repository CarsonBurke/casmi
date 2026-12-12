"""Custody side of raw Writer V5 issuance. Only the projected directory goes to inference."""

from __future__ import annotations

import json
import runpy
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi.disk import clone
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery.writer_offers import DATA, ORIGIN, Inputs, _signed, guard_inputs, physical
from scripts.v33.masked_policy import alias_keys, population

ROOT = DATA / "tmp/discovery_20261211"
OUT = ROOT / "raw-v5-clean"
RAW = DATA / "tmp/v33_masked_20261211/inputs"
REF = DATA / "tmp/v33_joint_stage_20261211/dataset/reflib_v2"
BUNDLE = DATA / "tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/bundle"
NATIVE = Path(".worktrees/v6-makefast-p2/kaggle/writer/clean_v5_issuance.py")
BUNDLE_SHA = "6042680f71ecdfdca8e4ee1304cd77044c4c91b33425117de3d7cb4604129899"
NATIVE_SHA = "b0c1107fa5c8efc1aff5f9b3ae7eef0c277b2e727bc9542ebcdac70cea18132b"
RAW_SHA = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
REF_SHA = "74f36871c7280585c70f9c87b122a4921c6fc2626ae96fd768bfc668cf10bf2f"
REF_PINS = {
    "spec_orig_row": "fa2bb46d1af177412f1899c190532227447f85b6a2e317fa577573ec2428815e",
    "spec_mol": "f674701775f72480b56dbcd22f9fc7965ba860120dedbd70d5f5161cdcbd349c",
    "mol_ik14": "43b0b20ba4c39a1fb754b69dae1dfc8c11e87f9bc0592ed0417c7c88c3b70c0e",
    "mol_metric_key": "50cba63c9e813eff6e1c07c86e93521c858eff05d6598c1eac42f6a0c14d52cc",
}


def read(path, stem):
    return np.load(path / f"{stem}.npy", mmap_mode="r", allow_pickle=False)


def prefix(lengths):
    return np.r_[0, np.cumsum(lengths, dtype=np.int64)]


def physical_queries(frame: pl.DataFrame, dest: Path, names: list[str]):
    """Translate only the observable scan columns, preserving physical order."""
    df = frame.with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    roster = df.group_by("molecule_id", maintain_order=True).agg(pl.col("row").alias("spectra"))
    lens = df["ms2_mzs"].list.len()
    require(
        (lens > 0).all()
        and lens.equals(df["ms2_normalized_intensities"].list.len())
        and np.array_equal(roster["spectra"].explode(empty_as_null=False).to_numpy(), np.arange(len(df)))
        and df["spectrum_id"].n_unique() == len(df)
        and df["precursor_mz"].is_finite().all()
        and (df["precursor_mz"] > 0).all(),
        "non-contiguous or invalid raw acquisitions",
    )
    adducts = {token: i for i, token in enumerate(names)}
    require(set(df["adduct"]) <= set(names), f"unseen adducts {set(df['adduct']) - set(names)}")
    meta = df.select(
        mol_id=pl.col("molecule_id").rle_id().cast(pl.Int64),
        precursor_mz=pl.col("precursor_mz").cast(pl.Float64),
        adduct_id=pl.col("adduct").replace_strict(adducts).cast(pl.Int16),
        lib_id=pl.lit(0, pl.Int8),
        domain_id=pl.lit(0, pl.Int8),
        high_res=pl.lit(True),
    )
    dest.mkdir()
    (dest / "adducts.txt").write_text("\n".join(names))
    meta.write_parquet(dest / "meta.parquet")
    np.save(dest / "peak_off.npy", prefix(lens.to_numpy()))
    for col, name, dtype in (
        ("ms2_mzs", "mz", np.float64),
        ("ms2_normalized_intensities", "intensity", np.float32),
    ):
        observed = df[col].explode(empty_as_null=False).to_numpy()
        values = observed.astype(dtype)
        require(np.isfinite(values).all() and np.array_equal(observed, values), "peak precision loss")
        np.save(dest / f"{name}.npy", values)
    ce = np.full((len(df), 6), np.nan, np.float32)
    for row, energies in enumerate(df["collision_energy_ev"].to_list()):
        values = [v for v in energies or [] if v is not None]
        require(len(values) <= 6, "legacy collision energy overflow")
        ce[row, : len(values)] = values
    np.save(dest / "ce.npy", ce)
    return roster


def outside_copies(rows, ids, owner_ids):
    """Apply the common v33 predicate to the part of V4 outside reflib_v2."""
    from types import SimpleNamespace

    from casmi.retrieval.reflib_v2 import (
        COPY_ADDUCT_DELTAS_NEG,
        COPY_ADDUCT_DELTAS_POS,
        COPY_ADDUCT_TOL,
        COPY_PREC,
        Reflib,
        is_query_copy_mask,
        prepare,
    )
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    corpus = DATA / "corpus/spectra_store"
    meta = pl.read_parquet(corpus / "meta.parquet", columns=["mol_id", "mode", "precursor_mz"])
    require(np.array_equal(meta["mol_id"].to_numpy()[ids], owner_ids), "different corpus row owners")
    require(set(meta["mode"][rows]) <= {"positive", "negative"}, "unknown mode")
    bank = SimpleNamespace(
        precursor_mz=meta["precursor_mz"].to_numpy(),
        is_neg=(meta["mode"] == "negative").to_numpy(),
        peak_off=read(corpus, "peak_off"),
        peak_mz=read(corpus, "mz"),
        peak_in=read(corpus, "intensity"),
    )
    bank._sims = Reflib._sims.__get__(bank)
    queries = load_test_bags(checked(RAW / "test.parquet", RAW_SHA))
    require(len(queries) == 845 and sum(len(q.scans) for q in queries) == 2053, "incomplete queries")
    scans = [scan for q in queries for scan in bag_to_reflib_scans(q)]
    q = prepare(scans)
    require(len(q.pmz) == 2053, "raw scan loss")
    matched = set()
    for neg, deltas in ((False, COPY_ADDUCT_DELTAS_POS), (True, COPY_ADDUCT_DELTAS_NEG)):
        candidates = rows[bank.is_neg[rows] == neg]
        candidates = candidates[np.argsort(bank.precursor_mz[candidates])]
        masses = bank.precursor_mz[candidates]
        require(np.isfinite(masses).all(), "missing precursor")
        shifts = np.r_[0.0, -deltas, deltas]
        tol = np.full(len(shifts), COPY_ADDUCT_TOL)
        tol[0] = COPY_PREC
        for i in np.flatnonzero(q.neg == neg):
            centers = q.pmz[i] + shifts
            lo, hi = masses.searchsorted(centers - tol - 1e-9), masses.searchsorted(centers + tol + 1e-9)
            ids = np.unique(np.concatenate([candidates[a:b] for a, b in zip(lo, hi, strict=True)]))
            hits = is_query_copy_mask(bank, q, ids, scan_idx=i)
            matched.update(ids[hits].tolist())
    return np.array(sorted(matched), dtype=np.int64)


def eligibility(inputs, panel, blocked):
    """Cross-check both molecular identity and acquisition IDs on the common corpus."""
    base = ORIGIN + "roles-fit/"
    mapped = {
        name: np.load(checked(REF / f"{name}.npy", pin), mmap_mode="r") for name, pin in REF_PINS.items()
    }
    orig = mapped["spec_orig_row"]
    require(len(np.unique(orig)) == len(orig), "ambiguous reference provenance")
    blocked_scans = orig[blocked]
    spectra = pl.read_parquet(
        inputs.bind(
            base + "pack/spectra.parquet",
            _signed(inputs.roles["inputs"], "wpack2_p128_guarded/spectra.parquet"),
        ),
        columns=["spec_id", "mol"],
    )
    mol = pl.read_parquet(
        inputs.bind(base + "pack/molecules.parquet", inputs.guard["overlays"]["molecules.parquet"]),
        columns=["canonical", "key", "train", "mol_id"],
    )
    ids, owners = spectra["spec_id"].to_numpy(), spectra["mol"].to_numpy()
    train = mol["train"].to_numpy()
    keys = mol["key"].to_numpy().astype("S14")
    donor = np.load(inputs.bind(base + "donor_rows.npy", inputs.roles["outputs"]["donor_rows.npy"]))
    donor = donor[mol["canonical"].to_numpy()[owners[donor]]]
    allowed = read(BUNDLE / "guard/analog", "clean_lib")
    require(
        np.all(train[owners[donor]])
        and np.isin(np.flatnonzero(allowed), owners[donor]).all()
        and len(donor) == 1530315,
        "donor membership",
    )
    # Link raw and metric aliases including conflicts over the full library.
    denied = alias_keys(panel)
    a, b = mapped["mol_ik14"], mapped["mol_metric_key"]
    while True:
        targets = np.array(sorted(denied), dtype="S14")
        matches = np.isin(a, targets) | np.isin(b, targets)
        adjacent = (set(a[matches].tolist()) | set(b[matches].tolist())) - {b""}
        if adjacent <= denied:
            break
        denied.update(adjacent)
    by_alias = np.isin(keys, targets)
    by_scan = np.isin(ids[donor], blocked_scans)
    # Also reject references to any of the 845 identities even on unblocked
    # C1 acquisitions. The old V4 checkpoint's embargo covers all W1 queries.
    by_reference = np.isin(ids[donor], orig[matches[mapped["spec_mol"]]])
    clean = np.array(allowed) & ~by_alias
    clean[owners[donor[by_scan | by_reference]]] = False
    fit = (np.load(inputs.bind(base + "pack/s_role.npy", inputs.guard["overlays"]["s_role.npy"])) & 1) != 0
    extras = np.setdiff1d(ids[fit], orig)
    extra_copies = outside_copies(extras, ids, mol["mol_id"].to_numpy()[owners])
    extra_hit = np.isin(ids[donor], extra_copies)
    clean[owners[donor[extra_hit]]] = False
    audit = {
        "outside_fit_scans": len(extras),
        "outside_fit_copies": len(extra_copies),
        "outside_donor_copies": int(extra_hit.sum()),
        "fit_identity_hits": int((by_alias & train).sum()),
        "fit_global_row_hits": int(np.isin(ids[fit], blocked_scans).sum()),
        "canonical_donor_scans": len(donor),
        "global_row_hits": int(by_scan.sum()),
        "identity_reference_hits": int(by_reference.sum()),
        "preexisting_donors": int(allowed.sum()),
        "kept_donors": int(clean.sum()),
        "global_rows": len(blocked),
        "unmapped_donor_scans": int((~np.isin(ids[donor], orig)).sum()),
        "retained_denied": int(
            (clean[owners[donor]] & (by_scan | by_reference | extra_hit | by_alias[owners[donor]])).sum()
        ),
    }
    print(audit, flush=True)
    require(audit["retained_denied"] == 0 and clean.any(), "prohibited references")
    return clean, audit


def project_spelling(clean, m_sp, sp_off, sp_tok):
    """Only the first canonical sequence is consumed by fill_analog_slots."""
    keep = np.flatnonzero(clean)
    j = m_sp[keep]
    require(np.all(j < m_sp[keep + 1]), "missing donor canonical")
    lengths = np.zeros(len(clean), np.int64)
    lengths[keep] = sp_off[j + 1] - sp_off[j]
    off = prefix(lengths)
    tokens = np.empty(off[-1], dtype=sp_tok.dtype)
    for pos in range(0, len(keep), 8192):
        rows = keep[pos : pos + 8192]
        start, stop = off[rows[0]], off[rows[-1] + 1]
        take = np.arange(start, stop) + np.repeat(sp_off[m_sp[rows]] - off[rows], lengths[rows])
        tokens[start:stop] = sp_tok[take]
    return np.arange(len(clean) + 1, dtype=m_sp.dtype), off.astype(sp_off.dtype), tokens


def project_postings(source, dest, clean):
    """Preserve order within each mass bin. Physically remove blocked spectra."""
    for name, fields in (
        ("cc", ("mz", "w")),
        ("lib", ("mz", "qw", "ent")),
        ("f", ("mol", "mz", "val")),
        ("l", ("mol", "mz", "val")),
    ):

        def get(field, base=name):
            return read(source, f"{base}_{field}")

        off = get("off")
        if name in {"cc", "lib"}:
            lengths = np.diff(off)
            live = np.repeat(clean, 4)
            keep = None if not lengths[~live].any() else np.repeat(live, lengths)
        else:
            mol = get("mol")
            require(mol.min() >= 0 and mol.max() < len(clean), "invalid index owner")
            keep = clean[mol]
            norm = np.array(get("norm"))
            norm.reshape(len(clean), -1)[~clean] = 0
            np.save(dest / f"{name}_norm.npy", norm)
        if keep is None or keep.all():
            for field in ("off", *fields):
                filename = f"{name}_{field}.npy"
                clone(source / filename, dest / filename)
        else:
            require(off[0] == 0 and off[-1] == len(keep), "wrong CSR shape")
            np.save(dest / f"{name}_off.npy", prefix(keep)[off].astype(off.dtype))
            for field in fields:
                np.save(dest / f"{name}_{field}.npy", get(field)[keep])


def prepare():
    require(not OUT.exists(), "raw writer release already exists")
    native = runpy.run_path(str(checked(NATIVE, NATIVE_SHA)))
    analog = BUNDLE / "guard/analog"
    _, checkpoint = native["_bundle"](BUNDLE, BUNDLE_SHA, tuple(x.name for x in analog.glob("*.npy")))
    inputs = Inputs()
    require(checkpoint == inputs.issue["checkpoint"], "different V5 fit")
    guard = guard_inputs(inputs, physical(inputs)[0])
    panel = population(DATA)
    refs = json.loads(checked(RAW / "references.json", REF_SHA).read_bytes())
    require(refs["roster"] == panel["id"].to_list(), "unbound global mask")
    clean, custody = eligibility(inputs, panel, np.asarray(refs["global_rows"], np.int64))
    data = pl.read_parquet(checked(RAW / "test.parquet", RAW_SHA))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp)
        names = (BUNDLE / "adducts.txt").read_text().split("\n")
        roster = physical_queries(data, dest / "raw", names)
        require(roster["molecule_id"].to_list() == refs["roster"], "roster changed")
        roster.write_parquet(dest / "queries.parquet")
        for subdir in ("context", "fit", "formulas", "analog"):
            (dest / subdir).mkdir()
        for filename in (
            "context/vocab.json",
            "context/adduct_deltas.npy",
            "fit/best.pt",
            "formulas/f_mass.npy",
            "formulas/f_formula.npy",
        ):
            clone(BUNDLE / filename, dest / filename)
        ctx = BUNDLE / "context"
        m_sp, off, tok = project_spelling(clean, *(read(ctx, n) for n in ("m_sp", "sp_off", "sp_tok")))
        require(np.array_equal(np.diff(off)[clean], read(analog, "m_canon_len")[clean]), "spelling drift")
        for key, val in (("m_sp", m_sp), ("sp_off", off), ("sp_tok", tok)):
            np.save(dest / f"context/{key}.npy", val)
        for name in ("m_key", "m_mass", "m_e180", "m_canon_len", "m_formula"):
            source, folder = (ctx, "context") if name == "m_formula" else (analog, "analog")
            values = np.array(read(source, name))
            values[~clean] = 0
            np.save(dest / folder / f"{name}.npy", values)
        bank = dest / "analog"
        np.save(bank / "clean_lib.npy", clean)
        clone(analog / "adduct_carrier.npy", bank / "adduct_carrier.npy")
        (bank / "meta.json").write_text("{}")
        for name in ("train_nb", "train_sim"):
            np.save(bank / f"{name}.npy", read(analog, name)[:, :0])
        project_postings(analog, bank, clean)
        names = {str(f.relative_to(dest)): file_digest(f) for f in sorted(dest.rglob("*")) if f.is_file()}
        receipt = {
            "format": "blind-v5-projection-v1",
            "raw": RAW_SHA,
            "references": REF_SHA,
            "ref_inputs": REF_PINS,
            "upstream": BUNDLE_SHA,
            "guard": guard,
            "custody": custody,
            "cohort": inputs.roles["cohort_sha256"],
            "n": len(roster),
            "scans": len(data),
            "builder": file_digest(Path(__file__)),
            "files": names,
        }
        (dest / "manifest.json").write_text(json.dumps(receipt, indent=2))
        print(
            file_digest(dest / "manifest.json"), len(data), sum(v["bytes"] for v in names.values()), process()
        )
        dest.rename(OUT)


if __name__ == "__main__":
    prepare()
