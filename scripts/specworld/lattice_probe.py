"""Formula-disjoint convergence probe outside the complete signed positive tape."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import formula_vector, parse_formula
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, first_fit
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.forward.refit import signed
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specworld.data import _pair_codes_from_bonds
from scripts.iso_rag.c1_census import GUARD as RESERVE_GUARD
from scripts.omni_np.reclose_v3 import registered_copy_components
from scripts.path_ion_full.audit import V4_CORPUS, open_audit
from scripts.simdata.prepare import H1
from scripts.specworld.lattice_batches import project_native, write_stage

SELECTION = Path("tmp/iso_rag_20261124/selection")
SELECTION_SHA = "3b16a288f8700935fb45e8343400a01364c56f3c209f3d769586eebb4b687c05"
FORMULA_DISJOINT_QUERIES = 63
HELD_COPY = Path("tmp/iso_rag_20261124/fit-input/held-copy-witnesses.parquet")
ROW_LEN = 256
TILE_OWNERS = 24
MAX_PEAKS = 128


def guarded_probe(data, audit_path, epoch):
    """Certify untouched physical scans, corrected identities and formulas against V4."""
    seal_path = data / SELECTION / "manifest.json"
    if receipt.file_digest(seal_path)["sha256"] != SELECTION_SHA:
        raise ValueError("independent convergence roster changed")
    seal = json.loads(seal_path.read_text())
    if seal["format"] != "iso-rag-selection-v1":
        raise ValueError("unexpected registered convergence-probe roster")
    roster_path = signed(seal_path.with_name("roster.parquet"), seal["outputs"]["roster.parquet"])
    copies_path = signed(seal_path.with_name("reserved-copy-rows.npy"), seal["outputs"]["reserved-copy-rows.npy"])
    audit = open_audit(audit_path)
    fit = audit["fit_binding"]
    kept = pl.read_parquet(signed(V4_CORPUS / "members.parquet", fit["members"]), columns=["mol_id", "formula"])
    keys = next(Path(p) for p in audit["inputs"] if p.endswith("/corrected_corpus_metric_keys.parquet"))
    keys = pl.read_parquet(signed(keys, audit["inputs"][str(keys)]), columns=["mol_id", "key", "metric_key"])
    fit_keys = keys.join(kept.select("mol_id"), on="mol_id", how="semi")["metric_key"]
    reserve = pl.read_parquet(roster_path).filter(lane="selection")
    copies = np.load(copies_path, mmap_mode="r", allow_pickle=False)
    if (len(reserve) != 358 or reserve["mol_id"].is_in(kept["mol_id"].implode()).any()
            or reserve["metric_key"].is_in(fit_keys.implode()).any()
            or len(np.intersect1d(copies, epoch.roster[:, 1]))):
        raise ValueError("signed selection overlaps V4 fitted owners, corrected keys or scan copies")
    probe = reserve.filter(~pl.col("formula").is_in(kept["formula"].unique().implode())).sort("qid")
    scans = probe["spectra"].explode(empty_as_null=False).to_numpy()
    if (len(probe) != FORMULA_DISJOINT_QUERIES or not len(scans) or len(np.unique(scans)) != len(scans)
            or np.intersect1d(scans, epoch.roster[:, 1]).size):
        raise ValueError("formula-disjoint physical convergence denominator changed")
    corpus = json.loads(signed(V4_CORPUS / "manifest.json", fit["corpus"]).read_text())
    probe, outer = exclude_outer(data, seal, corpus, probe, keys)
    return probe, {
        "selection": receipt.file_digest(seal_path), "probe_roster": receipt.file_digest(roster_path),
        "probe_copy_guard": receipt.file_digest(copies_path), "probe_owners": len(probe),
        "probe_scans": int(probe["spectra"].list.len().sum()), "outer_guard": outer,
        "fit_overlap": {"owners": 0, "keys": 0, "formulas": 0, "scan_copies": 0},
    }


def exclude_outer(data, selection, corpus, probe, keys):
    """Rebind named outer metric keys and their witnesses in the shared copy registry."""
    guard_path = signed(data / RESERVE_GUARD / "manifest.json", selection["inputs"]["guard"])
    guard = json.loads(guard_path.read_text())
    outer = signed(guard_path.with_name("outer-keys.parquet"), guard["outputs"]["outer-keys.parquet"])
    outer_keys = pl.read_parquet(outer)["metric_key"]
    h1 = signed(data / H1, guard["inputs"][str(H1)])
    aliases = pl.read_parquet(h1, columns=["key", "strict_family"])
    veto_keys = pl.concat((outer_keys, aliases["key"], aliases["strict_family"])).drop_nulls().unique()
    source = signed(guard_path.with_name("selection-scans.npy"), guard["outputs"]["selection-scans.npy"])
    rows = np.load(source, allow_pickle=False)
    scanned = probe["spectra"].explode(empty_as_null=False).to_numpy()
    if not np.isin(scanned, rows).all() or guard["outer_mirrors"]["h1_direct_copies"]:
        raise ValueError("probe is absent from the signed outer-copy-clean selection source")
    witness = data / HELD_COPY
    closure, full_w1, _, _, _, signed_inputs = registered_copy_components(data)
    input_digests = {}
    # The V4 audit pins every input to its exact copy-closure generation.
    guard_base = data.resolve().parent
    for path in (*signed_inputs, witness):
        relative = str(path.resolve().relative_to(guard_base))
        candidates = (str(path), relative, str(path.resolve()))
        expected = next((corpus["inputs"][key] for key in candidates if key in corpus["inputs"]), None)
        if expected is None:
            raise ValueError(f"probe copy registry contains an unregistered input: {path}")
        input_digests[relative] = receipt.file_digest(signed(path, expected))
    held = pl.read_parquet(witness, columns=["panel", "fit_row"]).filter(pl.col("panel") != "selection")
    outer_owners = keys.filter(
        pl.col("metric_key").is_in(veto_keys.implode()) | pl.col("key").is_in(veto_keys.implode())
    )["mol_id"].to_numpy()
    raw_meta = signed(data / "corpus/spectra_store/meta.parquet", guard["inputs"]["corpus/spectra_store/meta.parquet"])
    raw_owners = pl.read_parquet(raw_meta, columns=["mol_id"])["mol_id"].to_numpy()
    own_scans = np.flatnonzero(np.isin(raw_owners, outer_owners))
    owned = np.unique(np.r_[full_w1["spectrum"].to_numpy(), own_scans, held["fit_row"].to_numpy()])
    if max(owned.max(), scanned.max()) >= len(closure):
        raise ValueError("probe or held source scan is outside the registered copy namespace")
    offenders = scanned[np.isin(closure[scanned], np.unique(closure[owned]))]
    veto = (pl.col("metric_key").is_in(veto_keys.implode()) | pl.col("key").is_in(veto_keys.implode())
            | pl.col("spectra").list.eval(pl.element().is_in(pl.Series(offenders).implode())).list.any())
    result = probe.filter(~veto)
    if not len(result) or result.filter(veto).height:
        raise ValueError("no zero-overlap independent convergence owners remain")
    return result, {
        "outer_keys": receipt.file_digest(outer), "h1_aliases": receipt.file_digest(h1),
        "selection_source": receipt.file_digest(source), "h1_direct_copies_in_base_guard": 0,
        "copy_inputs": input_digests, "rejected_owners": len(probe) - len(result),
        "registered_outer_scan_witnesses": len(owned), "retained_key_overlap": 0,
        "retained_copy_overlap": 0,
    }


def prepare_probe(data, epoch, audit_path, fit_binding, out, workers):
    probe, binding = guarded_probe(data, audit_path, epoch)
    raw = SpectrumStore(data / "corpus/spectra_store")
    if tuple(raw.adducts.names) != epoch.adducts:
        raise ValueError("convergence spectra and signed V4 adduct vocabulary differ")
    smiles = probe["smiles"]
    cache = mol_cache()
    mol_row = cache.rows(smiles, workers=min(grant(), workers), chunk=128)
    store = MolStore(cache)
    if (np.asarray(mol_row) < 0).any() or (store.status[mol_row] == 2).any():
        raise ValueError("a signed convergence owner has no graph in the shared molecule cache")
    all_scans = probe["spectra"].explode(empty_as_null=False).to_numpy()
    expected = np.repeat(probe["mol_id"].to_numpy(), probe["spectra"].list.len().to_numpy())
    if not np.array_equal(raw.mol_id[all_scans], expected):
        raise ValueError("registered convergence scans do not address their measured owner")
    bounds = range(0, len(probe), TILE_OWNERS)

    def project(idx, match):
        i = bounds[idx]
        frame = probe.slice(i, TILE_OWNERS)
        rows = mol_row[i:i + len(frame)]
        atoms = [store.atoms(int(row)) for row in rows]
        nb = [store.bond_arrays(int(row)) for row in rows]
        bonds, bf = zip(*nb, strict=True)
        code = [_pair_codes_from_bonds(len(atom), bond.astype(np.int64), feat[:, 0].astype(np.int64)).reshape(-1)
                for atom, bond, feat in zip(atoms, bonds, bf, strict=True)]
        scan = frame["spectra"].explode(empty_as_null=False).to_numpy()
        distinct, isp = np.unique(scan, return_inverse=True)
        cond = PackedSpectra._conditions(raw, np.isin(np.arange(len(raw)), distinct))
        mz, w, features = zip(*(PackedSpectra._peaks(raw, int(s), MAX_PEAKS, .5, True, MATCH_PPM, MATCH_ABS)
                                 for s in distinct), strict=True)
        na = np.asarray(list(map(len, atoms)), np.int32)
        row_len = max(ROW_LEN, 1 << int(na.max()).bit_length())
        r, offset = first_fit(na.astype(np.int64) + 1, row_len, len(na))
        formula = np.stack([formula_vector(parse_formula(f)) for f in frame["formula"]]).astype(np.int16)
        arrays = {
            "n": np.array([len(rows), len(scan)], np.int64),
            "m_tok0": (r * row_len + offset).astype(np.int32), "m_atoms": na,
            "m_bonds": np.asarray(list(map(len, bonds)), np.int32),
            "atom_feat": np.concatenate(atoms), "bonds": np.concatenate(bonds),
            "bond_feat": np.concatenate(bf), "code": np.concatenate(code).astype(np.uint8),
            "m_formulas": np.ones(len(rows), np.int32), "formulas": formula,
            "s_adduct": cond["adduct_id"][distinct].astype(np.int32),
            "s_charge": cond["charge"][distinct].astype(np.int8),
            "s_domain": cond["domain_id"][distinct].astype(np.int32),
            "s_ce": cond["ce"][distinct], "s_pmz": cond["precursor_mz"][distinct],
            "s_peaks": np.asarray(list(map(len, mz)), np.int32),
            "p_mz": np.concatenate(mz), "p_w": np.concatenate(w), "p_feat": np.concatenate(features),
            "i_spec": isp.astype(np.int32),
            "i_mol": np.repeat(np.arange(len(rows), dtype=np.int32), frame["spectra"].list.len().to_numpy()),
        }
        return project_native(SimpleNamespace(row_len=row_len), arrays, scan, None, match)

    return write_stage(out, range(len(bounds)), project, epoch.adducts, fit_binding | binding | {"role": "probe"},
                       1, buckets=1)
