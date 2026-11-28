"""Stream graph-only training batches from the signed Forward-v4 physical roles."""

from __future__ import annotations

import json
import os
from itertools import chain
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from casmi import receipt
from casmi.e2s.kpack import rows_id
from casmi.forward.refit import signed
from casmi.spectra import LIB_INDEX, SpectrumStore
from scripts.path_ion_full.audit import V4_CORPUS, open_audit

AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
REBIND = Path("data/tmp/codex_fwd_cascade_20261127/device-rebind.json")
FIT_FEATURES = Path("data/tmp/forward_v3_20261126/fit-peak-features/manifest.json")
RAW = Path("data/corpus/spectra_store")
E180_ID = LIB_INDEX["enveda-180"]
SEED = 2603
GRAPH_FILES = ("atom_feat.npy", "atom_off.npy", "code.npy", "code_off.npy", "packed.json")
CANDIDATE_FIELDS = ("group", "row", "key", "near", "near_proxy", "measured")


def check_roles(owners, positives, negatives, scans, blocked_owners, blocked_keys, blocked_scans):
    """Reject overlap in each physical role, including copy-closed scan IDs."""
    for values, blocked, role in (
        (owners, blocked_owners, "owner"),
        (positives, blocked_keys, "positive key"),
        (negatives, blocked_keys, "rival key"),
        (scans, blocked_scans, "scan copy"),
    ):
        if role.endswith("key"):
            values, blocked = np.asarray(values, dtype="S14"), np.asarray(blocked, dtype="S14")
        if np.isin(values, blocked).any():
            raise ValueError(f"V4 embargoed {role} in NeuralMS fit")


def match_identity(path, expected, witness):
    """Accept the audited device renumbering for a file with all other stat fields intact."""
    actual = receipt.file_identity(path)
    if actual == expected:
        return
    reference, original = witness
    verified = receipt.file_identity(reference)
    live = receipt.raw_file_identity(reference)
    if (verified != original or actual[1:] != expected[1:] or live[1:] != original[1:]
            or actual[0] != live[0] or expected[0] != original[0]):
        raise ValueError(f"V4 physical source changed: {path}")


class SignedFit(NamedTuple):
    members: pl.DataFrame
    candidates: pl.DataFrame
    packed: Path
    raw: SpectrumStore
    pairs: dict[str, np.ndarray]
    binding: dict


def open_signed_fit() -> SignedFit:
    """Open the V4 roster, graph layout, and acquisition-matched donor archive as a unit."""
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    rebind = json.loads(REBIND.read_text())
    audit_path = signed(AUDIT, rebind["manifests"][str(AUDIT.resolve())])
    audit = open_audit(audit_path)
    fit = audit["fit_binding"]
    corpus = json.loads(signed(V4_CORPUS / "manifest.json", fit["corpus"]).read_text())
    rivals_dir = V4_CORPUS.parent / "rivals"
    rival_path = rivals_dir / "manifest.json"
    rivals = json.loads(rival_path.read_text())
    layout = fit["layout"]
    packed = Path(layout["kmine_packed"])
    if (rivals["scope"] != "omni-np-v4-rivals" or rivals["fitrows"] != fit["corpus"]
            or rivals["donor_members"] != corpus["outputs"]["donor-members.parquet"]
            or not rivals["overlap"] or any(rivals["overlap"].values()) or not layout["kmine_prefix_identity"]
            or not rivals["packed_rows"] == layout["kmine_rows_id"] == rows_id(packed)):
        raise ValueError("the signed rival archive does not address the V4 training corpus and drawings")

    policy_dir = V4_CORPUS.parent / "joint-donors"
    proof_path = policy_dir / "pairs.json"
    proof = json.loads(proof_path.read_text())
    joint_path = V4_CORPUS.parent / "joint/manifest.json"
    joint = json.loads(signed(joint_path, proof["fit_binding"]).read_text())
    if (not joint["zero_exposure"] or joint["packed_rows"] != rivals["packed_rows"]
            or joint["inputs"]["positive"] != fit["corpus"]
            or joint["inputs"]["rivals"] != receipt.file_digest(rival_path)
            or joint["training"]["members"] != corpus["outputs"]["donor-members.parquet"]):
        raise ValueError("matched wrong spectra address a different V4 roster")

    raw_meta = signed(RAW / "meta.parquet", audit["inputs"][str(RAW / "meta.parquet")])
    key_path = next(Path(p) for p in audit["inputs"] if p.endswith("/corrected_corpus_metric_keys.parquet"))
    keys = pl.read_parquet(signed(key_path, audit["inputs"][str(key_path)]), columns=["mol_id", "metric_key"])
    keys = keys.rename({"metric_key": "key"})
    members = pl.read_parquet(signed(V4_CORPUS / "members.parquet", fit["members"]),
                              columns=["mol_id", "row", "group", "formula", "spectra"])
    members = members.filter(pl.col("spectra").list.len() > 0)
    members = members.join(keys, on="mol_id", validate="1:1", how="left").sort("mol_id")
    if len(members) != fit["inventory_owners"] or members["key"].str.len_bytes().fill_null(0).ne(14).any():
        raise ValueError("missing V4 owner, metric key, or acquisition")

    def corpus_output(name):
        path = V4_CORPUS / name
        return signed(path, corpus["outputs"][name])

    blocked_owners = np.load(corpus_output("blocked-owners.npy"), allow_pickle=False)
    blocked_scans = np.load(corpus_output("blocked-copy-scans.npy"), allow_pickle=False)
    blocked_keys = pl.read_parquet(corpus_output("blocked-keys.parquet")).rename({"metric_key": "key"})["key"]

    measured = pl.read_parquet(signed(rivals_dir / "cands.parquet", rivals["outputs"]["cands.parquet"]),
                               columns=["kind", "group", "row", "key", "owner"])
    measured = measured.filter(pl.col("kind") == 0).join(
        members.select("group", "row", "key", "mol_id", "formula"),
        left_on=["group", "row", "key", "owner"], right_on=["group", "row", "key", "mol_id"], how="inner",
        validate="m:1",
    ).select("group", "row", "key", near=pl.lit(-1), near_proxy=pl.lit(False), measured=pl.lit(True),
             formula=pl.col("formula"))
    candidates = pl.read_parquet(signed(rivals_dir / "lists.parquet", rivals["outputs"]["lists.parquet"]),
                                 columns=list(CANDIDATE_FIELDS))
    composition_path = signed(rivals_dir / "composition.parquet", rivals["outputs"]["composition.parquet"])
    composition = pl.read_parquet(composition_path, columns=["group", "formula"])
    candidates = candidates.select(CANDIDATE_FIELDS).join(composition, on="group", how="left", validate="m:1")
    candidates = pl.concat((candidates, measured), how="vertical_relaxed")
    candidates = candidates.join(blocked_keys.to_frame(), on="key", how="anti")
    if (not len(candidates) or candidates["key"].str.len_bytes().fill_null(0).ne(14).any()
            or candidates["formula"].null_count()):
        raise ValueError("missing rival formula or ambiguous metric key in the V4 archive")

    scans = members["spectra"].explode(empty_as_null=False).to_numpy()
    if len(scans) != fit["inventory_scans"] or len(np.unique(scans)) != len(scans):
        raise ValueError("V4 positive roster has missing or duplicate physical scans")
    check_roles(members["mol_id"].to_numpy(), members["key"].to_numpy(), candidates["key"].to_numpy(),
                scans, blocked_owners, blocked_keys.to_numpy(), blocked_scans)

    witness = Path(layout["spectra"]) / "off.npy", layout["spectrum_files"]["off.npy"]
    for name in GRAPH_FILES:
        match_identity(packed / name, joint["packed_files"][name], witness)

    feature_path = signed(FIT_FEATURES, rebind["manifests"][str(FIT_FEATURES.resolve())])
    feature = json.loads(feature_path.read_text())
    if Path(feature["raw_path"]).resolve() != RAW.resolve() or set(feature["raw"]) != {
        "meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy",
    }:
        raise ValueError("V4 raw peak receipt addresses another spectrum store")
    for name, identity in feature["raw"].items():
        match_identity(RAW / name, identity, witness)
    signed(RAW / "ce.npy", joint["spectra"]["ce.npy"]["digest"])
    raw = SpectrumStore(RAW)
    packed_path = Path(layout["spectra"])
    acquisitions = {}
    for name in ("adduct_id", "lib_id", "domain_id", "kept"):
        filename = f"{name}.npy"
        match_identity(packed_path / filename, layout["spectrum_files"][filename], witness)
        acquisitions[name] = np.load(packed_path / filename, mmap_mode="r", allow_pickle=False)
    if ((scans < 0).any() or (scans >= len(raw)).any() or not acquisitions["kept"][scans].all()
            or (raw.adduct_id[scans] < 0).any()
            or not np.array_equal(raw.mol_id[scans], np.repeat(members["mol_id"].to_numpy(),
                                                             members["spectra"].list.len().to_numpy()))
            or any(not np.array_equal(values[scans], getattr(raw, name)[scans])
                   for name, values in acquisitions.items() if name != "kept")):
        raise ValueError("signed V4 scan roles disagree with their physical acquisition rows")
    observed_names = pl.scan_parquet(raw_meta).select("adduct_id", "adduct").unique().collect()
    for adduct_id, adduct in observed_names.iter_rows():
        if adduct_id >= 0 and raw.adducts.names[adduct_id] != adduct:
            raise ValueError("raw adduct vocabulary disagrees with the signed acquisition metadata")

    with np.load(signed(policy_dir / "pairs.npz", proof["policy"]), allow_pickle=False) as archive:
        pairs = {name: archive[name] for name in ("scan", "owner")}
    binding = {
        "audit": receipt.file_digest(audit_path), "corpus": fit["corpus"], "rival_archive": joint["inputs"]["rivals"],
        "copy_closure": fit["copy_closure"], "pairs": proof["policy"], "pair_policy": receipt.file_digest(proof_path),
        "packed_rows": rivals["packed_rows"], "packed_graph": {name: joint["packed_files"][name] for name in GRAPH_FILES},
        "raw_peak_receipt": receipt.file_digest(feature_path), "raw_ce": joint["spectra"]["ce.npy"]["digest"],
        "adduct_vocab": receipt.file_digest(RAW / "adducts.txt"),
        "owners": len(members), "scans": len(scans), "rivals": len(candidates),
    }
    return SignedFit(members, candidates, packed, raw, pairs, binding)


def matched_controls(pairs, scan_member, owners, keys, formulas, raw):
    """Select the first signed DiffFrag-compatible donor per scan in archive order."""
    scans, pair_owners = pairs["scan"], pairs["owner"]
    if (scans.ndim != 2 or scans.shape != pair_owners.shape or scans.shape[1] != 2
            or (scans < 0).any() or (scans >= len(raw)).any()):
        raise ValueError("invalid physical matched-control array")
    member = scan_member[scans]
    left, right = member.T
    eligible = ((member >= 0).all(axis=1) & (owners[member] == pair_owners).all(axis=1)
                & (keys[left] != keys[right]) & (formulas[left] == formulas[right])
                & (raw.adduct_id[scans] >= 0).all(axis=1))
    for field in ("adduct_id", "domain_id"):
        ids = getattr(raw, field)
        eligible &= ids[scans[:, 0]] == ids[scans[:, 1]]
    e180 = raw.lib_id == E180_ID
    eligible &= e180[scans[:, 0]] == e180[scans[:, 1]]
    left, right = scans[eligible].T
    source, target = np.r_[left, right], np.r_[right, left]
    source, first = np.unique(source, return_index=True)
    wrong = np.full(len(raw), -1, dtype=np.int32)
    wrong[source] = target[first]
    return wrong


def bag_rows(truth_row, truth_key, preferred, candidates, n_rivals):
    """Select owner-specific neighbors, then same-formula proxies with distinct keys."""
    selected = {truth_key: truth_row}
    seen = {truth_row}
    for row, key in chain(preferred, candidates):
        if len(selected) == n_rivals + 1:
            break
        if key not in selected and row not in seen:
            selected[key] = row
            seen.add(row)
    return selected


class FitBatch(NamedTuple):
    atoms: np.ndarray
    pair_code: np.ndarray
    atom_mask: np.ndarray
    graph_index: np.ndarray
    scan_index: np.ndarray
    rank_valid: np.ndarray
    wrong_valid: np.ndarray
    mz: np.ndarray
    weight: np.ndarray
    ce: np.ndarray
    noise: np.ndarray
    adduct: np.ndarray
    charge: np.ndarray
    carrier: np.ndarray


class FitData:
    def __init__(self):
        from casmi.neuralms.data import GraphStore

        source = open_signed_fit()
        self.raw = source.raw
        self.graphs = GraphStore(source.packed)
        self.binding = source.binding
        members = source.members
        self.owners = members["mol_id"].to_numpy()
        self.groups = members["group"].to_numpy()
        self.formulas = members["formula"].to_numpy()
        self.keys = members["key"].to_numpy()
        self.rows = members["row"].to_numpy()
        self.scan_counts = members["spectra"].list.len().to_numpy().astype(np.int64)
        self.scan_starts = np.r_[0, self.scan_counts.cumsum()[:-1]]
        self.scans = members["spectra"].explode(empty_as_null=False).to_numpy()
        self.scan_member = np.full(len(self.raw), -1, dtype=np.int32)
        self.scan_member[self.scans] = np.repeat(np.arange(len(members), dtype=np.int32), self.scan_counts)
        self.wrong_scan = matched_controls(source.pairs, self.scan_member, self.owners, self.keys,
                                           self.formulas, self.raw)
        self.binding["eligible_wrong_scans"] = int((self.wrong_scan >= 0).sum())
        row_ids = self.rows
        if ((row_ids < 0).any() or (row_ids >= len(self.graphs)).any()
                or (self.graphs.atom_off[row_ids + 1] <= self.graphs.atom_off[row_ids]).any()):
            raise ValueError("signed V4 truth does not have a usable physical graph")
        row_ids = source.candidates["row"].to_numpy()
        if (row_ids < 0).any() or (row_ids >= len(self.graphs)).any():
            raise ValueError("signed V4 rival is outside the physical graph row space")
        available = self.graphs.atom_off[row_ids + 1] > self.graphs.atom_off[row_ids]
        sorted_rivals = source.candidates.filter(available).sort(
            ["near_proxy", "measured", "row"], descending=[True, True, False], maintain_order=True,
        )
        by_group, by_owner = {}, {}
        for group, formula, row, key, owner in sorted_rivals.select(
            "group", "formula", "row", "key", "near",
        ).iter_rows():
            pair = row, key
            by_group.setdefault((group, formula), []).append(pair)
            if owner >= 0:
                by_owner.setdefault((group, formula, owner), []).append(pair)
        self.binding["rivals_with_graph"] = int(available.sum())
        self.candidates = by_group
        self.nearest = by_owner

    def _batch_roles(self, indices, scans, rivals):
        rows = np.broadcast_to(self.rows[indices, None], (len(indices), rivals + 1)).copy()
        rank_valid = np.zeros_like(rows, dtype=np.bool_)
        wrong_valid = np.zeros_like(rows, dtype=np.bool_)
        wrong = self.wrong_scan[scans]
        wrong_member = self.scan_member[wrong.clip(min=0)]
        for b, index in enumerate(indices):
            group = self.groups[index], self.formulas[index]
            preferred = self.nearest.get((*group, self.owners[index]), ())
            selected = bag_rows(self.rows[index], self.keys[index], preferred,
                                self.candidates.get(group, ()), rivals)
            n = len(selected)
            rows[b, :n] = list(selected.values())
            rank_valid[b, :n] = True
            if wrong[b] >= 0:
                wrong_valid[b, :n] = np.asarray(list(selected)) != self.keys[wrong_member[b]]
        return rows, np.stack((scans, np.where(wrong >= 0, wrong, scans)), axis=1), rank_valid, wrong_valid

    def _collate(self, rows, scans, rank_valid, wrong_valid):
        from casmi.neuralms.data import collate_graphs, collate_scans

        graph_rows, graph_index = np.unique(rows, return_inverse=True)
        scan_rows, scan_index = np.unique(scans, return_inverse=True)
        graphs = collate_graphs([self.graphs.graph(row) for row in graph_rows])
        spectra = collate_scans(self.raw, scan_rows)
        return FitBatch(*graphs, graph_index.reshape(rows.shape), scan_index.reshape(scans.shape),
                        rank_valid, wrong_valid, *spectra)

    def batches(self, batch_size, rivals, steps):
        """Draw one V4 scan per owner per epoch, packing graph sizes within shuffled windows."""
        if batch_size <= 0 or rivals < 0 or steps < 0:
            raise ValueError("invalid fit batch geometry")
        rng = np.random.default_rng(SEED)
        produced = 0
        scan_offset = rng.integers(self.scan_counts)
        while produced < steps:
            scans = self.scans[self.scan_starts + scan_offset]
            scan_offset = (scan_offset + 1) % self.scan_counts
            order = rng.permutation(len(self.owners))
            for left in range(0, len(order), 8 * batch_size):
                indices = order[left:left + 8 * batch_size]
                rows, view, rank_valid, wrong_valid = self._batch_roles(indices, scans[indices], rivals)
                widths = (self.graphs.atom_off[rows + 1] - self.graphs.atom_off[rows]).max(axis=1)
                sorted_indices = np.argsort(widths, kind="stable")
                for group in rng.permutation((len(indices) + batch_size - 1) // batch_size):
                    ix = sorted_indices[group * batch_size:(group + 1) * batch_size]
                    yield self._collate(rows[ix], view[ix], rank_valid[ix], wrong_valid[ix])
                    produced += 1
                    if produced == steps:
                        return
