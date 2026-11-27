"""Open the measured reference spectra admitted by the original V4 outer guard."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import parse_adduct
from casmi.forward.refit import physical_rows, signed
from casmi.forward.resident_data import sealed_stamp
from casmi.spectra import LIBS, SpectrumStore
from scripts.aligned.pmi_margin_pack import V4, WITNESS, WITNESS_SHA
from scripts.omni_np.fitrows import CORPUS as STRUCTURES
from scripts.omni_np.fitrows import CORPUS_KEYS, CORPUS_KEYS_SHA, GROUPS, SCAN_META, scan_rows

GUARD = Path("tmp/simdata_20261124/guard-v2/manifest.json")
PEAK_WITNESS = Path("tmp/forward_v3_20261126/fit-peak-features/manifest.json")
PEAK_WITNESS_SHA = "e5399065531d68bd5a9167571d18fbafa465d010739c7c6fa25c769ab1e4d17e"
MEASURED_LIBS = frozenset(LIBS) - {"enveda-180", "unknown"}
METRIC_KEY = re.compile("[A-Z]{14}")


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _signed_digest(path: Path, digest: str) -> Path:
    if receipt.file_digest(path)["sha256"] != digest:
        raise ValueError(f"registered input changed: {path}")
    return path


def _admitted_arrays(data: Path, corpus: dict, guard: dict) -> tuple[SpectrumStore, list[Path]]:
    meta = signed(data / SCAN_META, guard["inputs"][str(SCAN_META)])
    peak_manifest = _signed_digest(data / PEAK_WITNESS, PEAK_WITNESS_SHA)
    peak = _read(peak_manifest)
    root = meta.parent
    if (Path(peak["raw_path"]).resolve() != root.resolve()
            or any(sealed_stamp(root / name) != peak["raw"][name]
                   for name in ("meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy"))):
        raise ValueError("raw peaks differ from the signed Forward-v3 physical store")
    ce = root / "ce.npy"
    signed(ce, guard["inputs"][str(ce.relative_to(data))])
    tc = corpus["report"]["final_owner_mirror_closure"]
    if tc["physical_library_rows"] < tc["blocked_corpus_scans"]:
        raise ValueError("the signed mirror closure has inconsistent physical counts")
    return SpectrumStore(root), [meta, peak_manifest, ce, root / "adducts.txt"]


def library(data: Path, held_keys: set[str]) -> tuple[SpectrumStore, np.ndarray, pl.DataFrame, dict, list[Path]]:
    """Return raw store, admitted physical scan ordinal array, and exact donor structures.

    Every panel key must already be in V4's joint identity, series and copy
    embargo. An extra key outside that seal needs its own copy-closure audit.
    """
    if not held_keys or any(not isinstance(key, str) or METRIC_KEY.fullmatch(key) is None for key in held_keys):
        raise ValueError("provide the nonempty normalized truth keys of the actual panels")

    witness_path = _signed_digest(data / WITNESS.relative_to("data"), WITNESS_SHA)
    witness = _read(witness_path)
    exposure = witness["exposure"]
    if exposure["rekeyed_outer_keys"] != 3406 or not witness["overlap"] or any(witness["overlap"].values()):
        raise ValueError("the outer witness does not cover the registered 3,406 held keys")
    root = data / V4.relative_to("data") / "corpus"
    corpus_path = signed(root / "manifest.json", witness["inputs"]["positive"])
    corpus = _read(corpus_path)
    detail = corpus["report"]
    if (corpus["scope"] != "omni-np-v4-corpus" or not detail["overlap"] or any(detail["overlap"].values())
            or detail["series_scope"] != exposure["series_scope"]
            or detail["final_owner_mirror_closure"]["n_min"] != 1):
        raise ValueError("the V4 positive corpus is outside its series and copy seal")

    guard_path = signed(data / GUARD, corpus["inputs"]["guard"])
    guard = _read(guard_path)
    store, sources = _admitted_arrays(data, corpus, guard)
    owners_path = signed(root / "blocked-owners.npy", corpus["outputs"]["blocked-owners.npy"])
    copy_path = signed(root / "blocked-copy-scans.npy", witness["inputs"]["blocked_copy_scans"])
    blocked_path = signed(root / "blocked-keys.parquet", witness["inputs"]["blocked_keys"])
    if any(witness["inputs"][label] != corpus["outputs"][file]
           for label, file in (("blocked_keys", blocked_path.name), ("blocked_copy_scans", copy_path.name))):
        raise ValueError("outer and V4 embargo arrays differ")
    members_path = signed(root / "members.parquet", corpus["outputs"]["members.parquet"])
    components_path = signed(root / "copy-components.npz", corpus["outputs"]["copy-components.npz"])
    key_path = signed(data / CORPUS_KEYS, guard["inputs"][str(CORPUS_KEYS)])
    if guard["inputs"][str(CORPUS_KEYS)]["sha256"] != CORPUS_KEYS_SHA:
        raise ValueError("the V4 guard must use the registered corrected metric-key atlas")
    structure_path = signed(data / STRUCTURES, guard["inputs"][str(STRUCTURES)])
    drawing_file = GROUPS / "smiles.parquet"
    drawing_path = signed(data / drawing_file, corpus["inputs"][str(drawing_file)])

    blocked = pl.read_parquet(blocked_path, columns=["metric_key"])["metric_key"]
    embargo = set(blocked)
    copies = physical_rows(np.load(copy_path, allow_pickle=False), len(store), "copy embargo")
    if (len(embargo) != len(blocked) or len(embargo) != exposure["blocked_keys"]
            or len(copies) != exposure["blocked_copy_scans"] or None in embargo):
        raise ValueError("registered owner and copy veto counts changed")
    if held_keys - embargo:
        raise ValueError(f"{len(held_keys - embargo)} panel keys lack a signed V4 embargo and copy closure")
    members = pl.read_parquet(members_path, columns=["mol_id", "formula", "row", "spectra"])
    inactive = int((members["spectra"].list.len() == 0).sum())
    members = members.filter(pl.col("spectra").list.len() > 0)
    atlas = (pl.read_parquet(key_path, columns=["mol_id", "metric_key", "formula"])
             .rename({"metric_key": "key"}).cast({"mol_id": pl.Int64}))
    structures = (pl.read_parquet(structure_path, columns=["mol_id", "n_heavy", "mass", "charge"])
                  .cast({"mol_id": pl.Int64}))
    owners = (members.select("mol_id", "formula", "row")
              .join(atlas, on=["mol_id", "formula"], how="left", validate="1:1", maintain_order="left")
              .join(structures, on="mol_id", how="left", validate="1:1", maintain_order="left"))
    forbidden_owners = np.load(owners_path, allow_pickle=False)
    if (len(owners) != detail["fit_owners"] or owners["n_heavy"].null_count() or owners["mass"].null_count()
            or not owners["key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or owners["key"].is_in(blocked.implode()).any()
            or np.isin(owners["mol_id"].to_numpy(), forbidden_owners).any()):
        raise ValueError("V4 owner identities or outer key disjointness changed")

    # The archived member lists and copy rows are store ordinals. Provider
    # spec_id is metadata and need not be consecutive or match that ordinal.
    raw = pl.read_parquet(store.path / "meta.parquet", columns=["mol_id", "lib", "adduct", "mode"])
    if not np.array_equal(raw["mol_id"].to_numpy(), store.mol_id):
        raise ValueError("numeric and signed spectrum owner arrays differ")
    scans, member = scan_rows(members, raw)
    copied = np.zeros(len(store), bool)
    copied[copies] = True
    with np.load(components_path, allow_pickle=False) as components:
        if (len(scans) != detail["fit_scans"] or not np.array_equal(components["scan"], scans)
                or len(components["root"]) != len(scans) or copied[scans].any()):
            raise ValueError("the member rows disagree with the archive or include a withheld copy")

    sources_by_scan = raw["lib"].gather(scans)
    is_synthetic = (sources_by_scan == "enveda-180").to_numpy()
    if len(scans) - int(is_synthetic.sum()) != detail["physical_source"]["public_scans"]:
        raise ValueError("the registered physical synthetic/measured split changed")
    allowed_source = sources_by_scan.is_in(MEASURED_LIBS).fill_null(False).to_numpy()
    enough_atoms = owners["n_heavy"].to_numpy()[member] >= 10
    adduct = store.adduct_id[scans]
    single_ion = np.array([ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1
                           for name in store.adducts.names for ion in [parse_adduct(name)]])
    if (adduct >= len(single_ion)).any():
        raise ValueError("unbound adduct vocabulary")
    absolute = np.maximum(adduct, 0)
    high_res = store.high_res[scans]
    pmz = store.precursor_mz[scans]
    n_peaks = store.peak_off[scans + 1] - store.peak_off[scans]
    allow = (allowed_source & enough_atoms & high_res & (adduct >= 0) & single_ion[absolute]
             & np.isfinite(pmz) & (pmz >= 120.) & (n_peaks >= 3))
    selected_adduct = adduct[allow]
    provisional = raw[scans[allow]]
    expected_adduct = np.asarray(store.adducts.names)[selected_adduct]
    if not np.array_equal(provisional["adduct"].to_numpy(), expected_adduct):
        raise ValueError("admitted single-ion spectra do not match the signed adduct vocabulary")
    expected_mode = np.where(store.adducts.charge[selected_adduct] > 0, "positive", "negative")
    polarity_agrees = provisional["mode"].to_numpy() == expected_mode
    invalid_polarity = int((~polarity_agrees).sum())
    allow[allow] = polarity_agrees
    selected = scans[allow].astype(np.int64, copy=False)
    if not len(selected) or len(np.unique(selected)) != len(selected):
        raise ValueError("empty or duplicated physical donor rows")
    admitted = raw[selected]

    owner_rows = owners[np.unique(member[allow])].join(
        pl.read_parquet(drawing_path, columns=["row", "smiles"]), on="row", how="left", validate="m:1")
    if owner_rows["smiles"].null_count() or not owner_rows["mol_id"].is_unique().all():
        raise ValueError("a donor owner has no unique, signed drawing binding")
    donor_roster = owner_rows.drop("row").sort("mol_id")
    source_counts = admitted.group_by("lib").len().sort("lib").to_dicts()
    report = {
        "outer_metric_keys": exposure["rekeyed_outer_keys"],
        "series_scope": detail["series_scope"],
        "blocked_metric_keys": len(embargo),
        "blocked_copy_scans": len(copies),
        "panel_keys_in_outer_embargo": len(held_keys),
        "admitted_held_metric_key_overlap": 0,
        "admitted_registered_copy_overlap": 0,
        "v4_physical_scans": len(scans),
        "v4_roster_owners_without_fit_scans": inactive,
        "v4_measured_scans": int((~is_synthetic).sum()),
        "source_eligible_scans": int(allowed_source.sum()),
        "excluded_inconsistent_polarity": invalid_polarity,
        "admitted_scans": len(selected),
        "admitted_owners": donor_roster.height,
        "admitted_by_source": source_counts,
    }
    return store, selected, donor_roster, report, [
        witness_path, corpus_path, guard_path, owners_path, copy_path, blocked_path, members_path,
        components_path, key_path, structure_path, drawing_path, *sources,
    ]
