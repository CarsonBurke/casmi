"""Build Writer V5's measured analog index from the signed clean scan projection."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, njit, set_num_threads

from casmi import receipt, usage
from casmi.aligned.analog_store import N_CARRIERS, adduct_carrier_table
from casmi.aligned.pack import ROLE_TRAIN, WriterPack
from casmi.chem import ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.spectra import SpectrumStore
from scripts.aligned.build_analog_store_v4_clean import (
    ADDUCT_SHIFTS,
    MAX_CC_PEAKS,
    _build_cc_chunk,
    _build_ss_index,
    _pack_eval_queries,
    _precompute_lib_norm_peaks,
    _query_batch_clean,
)
from scripts.aligned.writer_v5_v4_roles import V4, _bind, open_roles

FORMAT = "casmi-writer-v5-v4-analogs-v1"
INDEX = ("f_off", "f_mol", "f_mz", "f_val", "f_norm", "l_off", "l_mol", "l_mz", "l_val", "l_norm")
LIBRARY = ("lib_off", "lib_mz", "lib_qw", "lib_ent")
CORE = ("adduct_carrier", "cc_off", "cc_mz", "cc_w", "clean_lib", "m_mass", "m_e180", "m_canon_len",
        "train_nb", "train_sim")
QUERY_CHUNK = 8_192
TRAIN_NOMINATIONS = 128
EVAL_NOMINATIONS = 256
INDEX_PEAKS = 24
TRAIN_SLOTS = 32
EVAL_SLOTS = 16
OUTPUTS = tuple(f"{name}.npy" for name in (*CORE, *INDEX, *LIBRARY)) + ("m_key.npy", "eval_analogs/s1.parquet")


def _read(path, name):
    return np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)


@njit(cache=True, nogil=True)
def _owner_peak_indices(owners, offsets):
    width = N_CARRIERS * len(owners)
    out = np.zeros(width + 1, np.int64)
    for i, owner in enumerate(owners):
        for carrier in range(N_CARRIERS):
            slot = owner * N_CARRIERS + carrier
            j = i * N_CARRIERS + carrier
            out[j + 1] = out[j] + offsets[slot + 1] - offsets[slot]
    m = int(out[-1])
    indices = np.empty(m, np.int64)
    for i, owner in enumerate(owners):
        start = i * N_CARRIERS
        source = owner * N_CARRIERS
        for k in range(out[start], out[start + N_CARRIERS]):
            indices[k] = offsets[source] + k - out[start]
    return out, indices


def _pack_owner_peaks(owners, offsets, *values):
    out, indices = _owner_peak_indices(owners, offsets)
    return out, tuple(value[indices] for value in values)


@njit(cache=True, nogil=True)
def _same_root(offset, root, left, right):
    i, j = offset[left], offset[right]
    while i < offset[left + 1] and j < offset[right + 1]:
        if root[i] == root[j]:
            return True
        if root[i] < root[j]:
            i += 1
        else:
            j += 1
    return False


@njit(cache=True, nogil=True)
def _qualify(mols, scores, owners, key, offset, root, slots):
    out = np.full((len(mols), slots), -1, np.int32)
    sims = np.zeros((len(mols), slots, 2), np.float32)
    for index, found in enumerate(mols):
        current = owners[index]
        n = 0
        for j, donor in enumerate(found):
            if donor < 0:
                continue
            if current >= 0 and (key[current] == key[donor] or _same_root(offset, root, current, donor)):
                continue
            duplicate = False
            for k in range(n):
                duplicate |= key[out[index, k]] == key[donor]
            if duplicate:
                continue
            out[index, n] = donor
            sims[index, n] = scores[index, j]
            n += 1
            if n == slots:
                break
    return out, sims


def _owner_roots(roles, pack):
    receipt_path = V4 / "copy-components.npz"
    members_path = V4 / "members.parquet"
    for path in (receipt_path, members_path):
        _bind(path, roles["inputs"][str(path)])
    members = pl.read_parquet(members_path, columns=["mol_id", "spectra"]).explode("spectra", empty_as_null=False)
    owners = pack.molecules["mol_id"].to_numpy()
    lookup = np.full(int(max(owners.max(), members["mol_id"].max())) + 1, -1, np.int32)
    lookup[owners] = np.arange(len(owners), dtype=np.int32)
    indices = lookup[members["mol_id"].to_numpy()]
    scan = members["spectra"].to_numpy()
    order = np.argsort(scan)
    with np.load(receipt_path, allow_pickle=False) as graph:
        root_indices = np.searchsorted(scan[order], graph["scan"])
        if not np.array_equal(scan[order][root_indices], graph["scan"]):
            raise ValueError("V4 copy groups changed their scan ordinals")
        indices = indices[order[root_indices]]
        use = indices >= 0
        indices, roots = indices[use], graph["root"][use]
    order = np.lexsort((roots, indices))
    indices, roots = indices[order], roots[order]
    unique = np.r_[True, (np.diff(indices) != 0) | (np.diff(roots) != 0)]
    offset = np.r_[0, np.bincount(indices[unique], minlength=len(owners)).cumsum()]
    return offset, roots[unique]


class AnalogIndex:
    def __init__(self, store, index, library, *, threads, owner_roots=None):
        self.path = store
        self.index = index
        self.library = library
        self.threads = threads
        self.roots = owner_roots
        self.keys = _read(store, "m_key")  # shared immutable original keys
        self.mass = _read(store, "m_mass")
        self.e180 = _read(store, "m_e180")
        self.clean = _read(store, "clean_lib")

    def _query(self, query, owners, nominations, slots):
        has_owner = owners >= 0
        excluded = np.where(has_owner, self.keys[owners.clip(min=0)], np.uint64(0))
        candidates, scores = _query_batch_clean(
            *query, excluded, *self.index, *self.library, self.mass, self.keys, self.e180, False,
            nominations, slots + 16, self.threads,
        )
        if self.roots is None:
            if has_owner.any():
                raise ValueError("known owners require fit-side copy group projection")
            offsets, roots = np.zeros(1, np.int64), np.empty(0, np.int64)
        else:
            offsets, roots = self.roots
        selected, scores = _qualify(candidates, scores, owners, self.keys, offsets, roots, slots)
        if not self.clean[selected[selected >= 0]].all():
            raise ValueError("analog query returned an ineligible owner")
        return selected, scores

    def retrieve(self, scans_list, owners=None):
        """Get formula-free admitted donor ordinals and scores from label-free scans."""
        owners = np.full(len(scans_list), -1, np.int32) if owners is None else np.asarray(owners, dtype=np.int32)
        if not len(scans_list) or owners.shape != (len(scans_list),) or owners.min() < -1 or owners.max() >= len(self.keys):
            raise ValueError("analog query needs a valid owner mask and at least one query")
        query = _pack_eval_queries(scans_list, max_s1=32)
        return self._query(query, owners, EVAL_NOMINATIONS, EVAL_SLOTS)


def _bank(pack, rows, carriers):
    n_mols = len(pack.molecules)
    scan_owner = np.asarray(pack.s_mol)[rows]
    ordered = np.argsort(scan_owner, kind="stable")
    rows = rows[ordered].astype(np.int64)
    offsets = np.r_[0, np.bincount(scan_owner, minlength=n_mols).cumsum()]
    counts = np.zeros(n_mols * N_CARRIERS, np.int64)
    mz, weight = [], []
    for a in range(0, n_mols, 16_384):
        b = min(a + 16_384, n_mols)
        counts[a * N_CARRIERS:b * N_CARRIERS], cm, cw = _build_cc_chunk(
            np.arange(a, b, dtype=np.int64), offsets, rows, pack.s_adduct, carriers,
            pack.peak_off, pack.p_mz, pack.p_w, MAX_CC_PEAKS,
        )
        mz.append(cm)
        weight.append(cw)
    return np.r_[0, counts.cumsum()], np.concatenate(mz), np.concatenate(weight)


def _s1_scans(pack, carriers, rows):
    result = []
    for rid in rows[:9]:
        adduct = pack.s_adduct[rid]
        if adduct < 0:
            continue
        a, b = pack.peak_off[rid:rid + 2]
        if b > a:
            result.append((int(carriers[adduct]), pack.p_mz[a:b].astype(np.float32),
                           pack.p_w[a:b].astype(np.float32), float(pack.s_pmz[rid])))
    return result


def _write_train(store, bank, train, sel, scope):
    n = len(train)
    train_nb = np.full((n, TRAIN_SLOTS), -1, np.int32)
    train_sim = np.zeros((n, TRAIN_SLOTS, 2), np.float32)
    owners = np.flatnonzero(train & bank.clean).astype(np.int32)
    for a in range(0, len(owners), QUERY_CHUNK):
        start = time.perf_counter()
        selected = owners[a:a + QUERY_CHUNK]
        ix_off, (ix_mz, ix_w) = _pack_owner_peaks(selected, *sel)
        lib_off, (lib_mz, lib_qw, lib_ent) = _pack_owner_peaks(selected, *bank.library)
        mass = bank.mass[selected]
        query = ix_off, ix_mz, ix_w, lib_off, lib_mz, lib_qw, lib_ent, mass[:, None] + ADDUCT_SHIFTS, mass
        train_nb[selected], train_sim[selected] = bank._query(query, selected, TRAIN_NOMINATIONS, TRAIN_SLOTS)
        if a == 0 or (a // QUERY_CHUNK) % 8 == 7 or a + len(selected) == len(owners):
            print(json.dumps({"train_neighbors": a + len(selected), "owners": len(owners),
                              "batch_wall_s": time.perf_counter() - start,
                              "peak_anon_gib": scope.report()["anon_peak_gb"]}), flush=True)
    np.save(store / "train_nb.npy", train_nb)
    np.save(store / "train_sim.npy", train_sim)
    return int((train_nb[owners, 3] >= 0).sum())


def build(roles_root, threads, scope):
    started = time.perf_counter()
    roles = open_roles(roles_root)
    pack = WriterPack(roles_root / "pack")
    path = roles_root / "analog"
    path.mkdir(parents=False, exist_ok=False)
    stores = SpectrumStore(Path("data/corpus/spectra_store"))
    carriers = adduct_carrier_table(stores.adducts.names)
    donor_rows = _read(roles_root, "donor_rows")
    n_mols = len(pack.molecules)
    train = pack.molecules["train"].to_numpy()
    canon = pack.molecules["canonical"].to_numpy()
    if not np.all((pack.s_role[donor_rows] & ROLE_TRAIN) > 0):
        raise ValueError("analog aggregate includes non-fit acquisitions")
    # Native templates and synthetic context use valid canonical spellings of the same accepted owners.
    donor_rows = donor_rows[canon[pack.s_mol[donor_rows]]]
    cc_off, cc_mz, cc_w = _bank(pack, donor_rows, carriers)
    clean = (np.diff(cc_off[::N_CARRIERS]) > 0) & train
    m_mass = pack.m_formula.astype(np.float64) @ ELEMENT_MASSES
    m_e180 = pack.molecules["e180"].to_numpy()
    m_canon_len = np.zeros(n_mols, np.int16)
    sp0 = pack.m_sp[np.flatnonzero(canon)]
    m_canon_len[canon] = (pack.sp_off[sp0 + 1] - pack.sp_off[sp0]).astype(np.int16)
    for name, arr in (("adduct_carrier", carriers), ("cc_off", cc_off), ("cc_mz", cc_mz), ("cc_w", cc_w),
                      ("clean_lib", clean), ("m_mass", m_mass), ("m_e180", m_e180), ("m_canon_len", m_canon_len)):
        np.save(path / f"{name}.npy", arr)
    (path / "m_key.npy").symlink_to((pack.path / "m_key.npy").resolve())
    library = _precompute_lib_norm_peaks(clean, cc_off, cc_mz, cc_w, m_mass)
    *index, sel_off, sel_mz, sel_w = _build_ss_index(clean, cc_off, cc_mz, cc_w, m_mass, INDEX_PEAKS)
    donor_keys = pack.molecules["key"].to_numpy()[clean].astype("S14")
    if np.isin(donor_keys, _read(roles_root, "forbidden_keys")).any():
        raise ValueError("blocked identity in clean analog library")
    for name, arr in zip(INDEX + LIBRARY, (*index, *library), strict=True):
        np.save(path / f"{name}.npy", arr)
    print(json.dumps({"index_wall_s": time.perf_counter() - started, "clean_lib": int(clean.sum()),
                      "carrier_peaks": len(cc_mz), "postings": len(index[1]) + len(index[6])}), flush=True)
    del cc_mz, cc_w
    bank = AnalogIndex(path, tuple(index), library, threads=threads, owner_roots=_owner_roots(roles, pack))
    neighbors_ge4 = _write_train(path, bank, train, (sel_off, sel_mz, sel_w), scope)
    s1 = pack.queries.filter(set="s1")
    scans = [_s1_scans(pack, carriers, rows) for rows in s1["spectra"].to_list()]
    neighbors, sims = bank.retrieve(scans, owners=s1["mol"].to_numpy())
    selection = path / "eval_analogs" / "s1.parquet"
    selection.parent.mkdir()
    pl.DataFrame({"qid": s1["qid"], "nb_mol": neighbors.tolist(),
                  "sim_frag": sims[:, :, 0].tolist(), "sim_loss": sims[:, :, 1].tolist()}).write_parquet(selection)
    meta = {
        "format": FORMAT, "version": FORMAT, "roles": receipt.file_digest(roles_root / "roles.json"),
        "pack_cohort_sha256": roles["cohort_sha256"], "n_mols": n_mols,
        "clean_lib": int(clean.sum()), "donor_scans": len(donor_rows), "train_neighbors_ge4": neighbors_ge4,
        "held_rows": s1.height, "held_neighbors_ge4": int((neighbors[:, 3] >= 0).sum()),
        "outputs": {name: receipt.file_digest(path / name) for name in OUTPUTS},
        "identities": {name: receipt.file_identity(path / name) for name in OUTPUTS},
        "scope": scope.report(), "seconds": time.perf_counter() - started,
    }
    receipt.write(path / "meta.json", meta)
    open_analog_receipt(roles_root)
    return meta


def open_analog_receipt(roles_root):
    """Verify the clean native bank's signed role and the immutable published files."""
    roles_root = Path(roles_root)
    path = roles_root / "analog"
    meta = json.loads((path / "meta.json").read_text())
    _bind(roles_root / "roles.json", meta["roles"])
    if (meta["format"] != FORMAT or set(meta["outputs"]) != set(OUTPUTS)
            or set(meta["identities"]) != set(OUTPUTS)
            or meta["pack_cohort_sha256"] != json.loads((roles_root / "roles.json").read_text())["cohort_sha256"]):
        raise ValueError("analog bank and fit role signatures disagree")
    for name, identity in meta["identities"].items():
        if receipt.file_identity(path / name) != identity:
            raise ValueError(f"signed immutable analog bank input changed: {name}")
    return meta


def bind_analog_view(original: Path, view: Path) -> dict:
    """Reuse fitted analogs when a newly certified prior is the only changed role."""
    old = open_roles(original)
    new = open_roles(view)
    expected = receipt.file_digest(original / "roles.json")
    files = ("copy_roots.npy", "donor_rows.npy", "forbidden_keys.npy")
    if new.get("narrow_roles") != expected or any(old["outputs"][f] != new["outputs"][f] for f in files):
        raise ValueError("analog reuse requires identical measured copy and donor sources")
    guards = [json.loads((root / "pack/fit_guard.json").read_text())["overlays"] for root in (original, view)]
    measured = ("s_role.npy", "molecules.parquet", "queries.parquet")
    if (any(guards[0][f] != guards[1][f] for f in measured)
            or any(old["pack"][n] != ident for n, ident in new["pack"].items() if n != "fit_guard.json")
            or old["spectra"] != new["spectra"]):
        raise ValueError("analog reuse requires identical pack scan and held-selection inputs")
    old_meta = open_analog_receipt(original)
    path = view / "analog"
    path.mkdir()
    (path / "eval_analogs").mkdir()
    for name in OUTPUTS:
        (path / name).symlink_to((original / "analog" / name).resolve())
    meta = old_meta | {"roles": receipt.file_digest(view / "roles.json"), "pack_cohort_sha256": new["cohort_sha256"],
                       "unchanged_analog_parent": receipt.file_digest(original / "analog/meta.json")}
    receipt.write(path / "meta.json", meta)
    return open_analog_receipt(view)


def load_analog_index(roles_root, threads=None):
    open_analog_receipt(roles_root)
    path = Path(roles_root) / "analog"
    cap = min(grant(), config.NUMBA_NUM_THREADS)
    threads = cap if threads is None else min(int(threads), cap)
    set_num_threads(threads)
    return AnalogIndex(path, tuple(_read(path, name) for name in INDEX),
                       tuple(_read(path, name) for name in LIBRARY), threads=threads)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roles", type=Path, required=True)
    ap.add_argument("--prior-view", type=Path)
    args = ap.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        ap.error("run the clean analog bank through cpujob")
    set_num_threads(grant())
    with usage.Scope(whole=True) as scope:
        meta = bind_analog_view(args.roles, args.prior_view) if args.prior_view else build(args.roles, grant(), scope)
        print(json.dumps(meta, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
