"""Certify far-only measured analog inputs for the clean Writer V5 fit and selection roles."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, njit, prange, set_num_threads

from casmi import receipt, usage
from casmi.aligned.pack import WriterPack
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.structure.graph import CHARGE, HS, graph_cache
from scripts.aligned.writer_v5_v4_analogs import CORE, open_analog_receipt
from scripts.aligned.writer_v5_v4_roles import _bind, open_roles
from scripts.specworld.measure_w1_seed_distance import NEAR, _near_certificate, _tensors

FORMAT = "casmi-np-denovo-far-analogs-v1"
FILTERED = ("train_nb.npy", "train_sim.npy", "eval_analogs/s1.parquet")
SHARED = tuple(f"{name}.npy" for name in CORE if f"{name}.npy" not in FILTERED)
N_ELEMENTS = len(ELEMENTS)
STATE_COUNT = 256


@njit(cache=True, nogil=True)
def _signatures(rows, atom_off, atom, bond_off, bonds, bond_feat):
    """Sorted sparse states for each edit term. Group 0 counts unmatched atoms."""
    offsets = np.empty(len(rows) + 1, np.int64)
    capacity = 0
    for row in rows:
        if row >= 0:
            capacity += 3 * (atom_off[row + 1] - atom_off[row]) + bond_off[row + 1] - bond_off[row]
    states = np.empty(capacity, np.uint32)
    end = 0
    for i, row in enumerate(rows):
        offsets[i] = end
        if row < 0:
            continue
        start = atom_off[row]
        for j in range(start, atom_off[row + 1]):
            element, hydrogen, charge = int(atom[j, 0]), int(atom[j, HS]), int(atom[j, CHARGE])
            states[end] = element
            end += 1
            # Zero labels match the dummy atoms used by coupling.couple_across.
            if hydrogen:
                states[end] = (1 + element) * STATE_COUNT + (hydrogen & 255)
                end += 1
            if charge:
                states[end] = (1 + N_ELEMENTS + element) * STATE_COUNT + (charge & 255)
                end += 1
        for j in range(bond_off[row], bond_off[row + 1]):
            left = int(atom[start + bonds[j, 0], 0])
            right = int(atom[start + bonds[j, 1], 0])
            group = 1 + 2 * N_ELEMENTS + min(left, right) * N_ELEMENTS + max(left, right)
            states[end] = group * STATE_COUNT + int(bond_feat[j, 0])
            end += 1
        states[offsets[i]:end].sort()
    offsets[-1] = end
    return offsets, states[:end]


@njit(cache=True, nogil=True)
def _certified_far(left, right, offsets, states):
    """Lower-bound the aromatic packed edit metric from its independent label marginals.

    A permutation preserves each label multiset. An unmatched atom costs one.
    A bond change can resolve one deletion and one insertion within its fixed
    endpoint element pair; an H or charge change can do so within its element.
    Each group therefore contributes at least max(deletions, insertions), and
    groups live on disjoint variables. Only return true when the bound exceeds
    six. Empty graphs give no certificate.
    """
    li, le = offsets[left], offsets[left + 1]
    ri, re = offsets[right], offsets[right + 1]
    if li == le or ri == re:
        return False
    group = deletions = insertions = bound = 0
    sentinel = np.uint32(1 << 30)
    while li < le or ri < re:
        a = states[li] if li < le else sentinel
        b = states[ri] if ri < re else sentinel
        next_group = min(a, b) // STATE_COUNT
        if next_group != group:
            bound += deletions + insertions if group == 0 else max(deletions, insertions)
            if bound > NEAR:
                return True
            group, deletions, insertions = next_group, 0, 0
        if a == b:
            li += 1
            ri += 1
        elif a < b:
            deletions += 1
            li += 1
        else:
            insertions += 1
            ri += 1
    return bound + (deletions + insertions if group == 0 else max(deletions, insertions)) > NEAR


@njit(cache=True, nogil=True, parallel=True)
def filter_ranked(owners, source_rows, neighbors, scores, by_mol, offsets, states, slots):
    """Compact certified donors in their original order. Never inspect outcomes or reorder ties."""
    n = len(owners)
    donors = np.full((n, slots), -1, np.int32)
    sims = np.zeros((n, slots, 2), np.float32)
    counts = np.zeros((n, 3), np.uint8)  # checked, masked, emitted
    for i in prange(n):
        source = source_rows[i]
        written = checked = masked = 0
        for j in range(neighbors.shape[1]):
            donor = neighbors[source, j]
            if donor < 0:
                continue
            checked += 1
            if not _certified_far(by_mol[owners[i]], by_mol[donor], offsets, states):
                masked += 1
                continue
            donors[i, written] = donor
            sims[i, written] = scores[source, j]
            written += 1
            if written == slots:
                break
        counts[i, 0] = checked
        counts[i, 1] = masked
        counts[i, 2] = written
    return donors, sims, counts


def _project_signatures(rows, columns):
    # Page in the existing cache in physical order and then restore caller row ordinals.
    distinct, inverse = np.unique(rows, return_inverse=True)
    offsets, states = _signatures(distinct, *(columns[name] for name in (
        "atom_off", "atom", "bond_off", "bond", "bond_feat")))
    return offsets, states, inverse


def classify_pairs(left, right, columns):
    """Classify graph cache row pairs as `far`, `near`, or `unresolved` for finite held donor prefixes."""
    n = len(left)
    if len(right) != n:
        raise ValueError("graph pair vectors have different lengths")
    offsets, states, inverse = _project_signatures(np.r_[left, right], columns)
    result = []
    for a, b, i, j in zip(left, right, inverse[:n], inverse[n:], strict=True):
        if _certified_far(i, j, offsets, states):
            status = "far"
        elif a < 0 or b < 0 or offsets[i] == offsets[i + 1] or offsets[j] == offsets[j + 1]:
            status = "unresolved"
        else:
            proof = _near_certificate(_tensors(columns, int(a)), _tensors(columns, int(b)))
            status = "far" if proof.get("lower", 0) > NEAR else (
                "near" if proof.get("upper", NEAR + 1) <= NEAR else "unresolved")
        result.append(status)
    return result


def _core_arrays(pack, source):
    fit = pack.molecules["train"].to_numpy()
    clean = np.load(source / "clean_lib.npy", mmap_mode="r", allow_pickle=False)
    train = np.load(source / "train_nb.npy", mmap_mode="r", allow_pickle=False)
    sim = np.load(source / "train_sim.npy", mmap_mode="r", allow_pickle=False)
    held = pack.queries.filter(set="s1").select("qid", "mol")
    native = pl.read_parquet(source / "eval_analogs/s1.parquet")
    match = held.join(native, on="qid", how="left", validate="1:1", maintain_order="left")
    if (len(held) != len(native) or match["nb_mol"].null_count()
            or train.shape[0] != len(fit) or clean.shape != fit.shape or sim.shape != (*train.shape, 2)
            or (clean & ~fit).any() or ((train[~fit] >= 0).any())):
        raise ValueError("signed analog and writer measured populations disagree")
    test = np.asarray(match["nb_mol"].to_list(), np.int32)
    test_sim = np.stack([np.asarray(match[name].to_list(), np.float32) for name in ("sim_frag", "sim_loss")], -1)
    for rows in (train, test):
        if rows.min() < -1 or rows.max() >= len(clean) or not clean[rows[rows >= 0]].all():
            raise ValueError("analog nomination is outside the clean library")
    return train, sim, held, test, test_sim, fit | clean


def _cached_donor_signatures(pack, active, workers):
    selected = np.flatnonzero(active)
    if not (pack.molecules["spellings"].to_numpy()[selected] > 0).all():
        raise ValueError("far conditioning requires a signed token spelling")
    start = pack.m_sp[selected]
    bounds = zip(pack.sp_off[start], pack.sp_off[start + 1], strict=True)
    smiles = pl.Series("smiles", [pack.vocab.decode(pack.sp_tok[a:b]) for a, b in bounds])
    store = graph_cache()
    rows = store.rows(smiles, workers=workers)
    offsets, states, inverse = _project_signatures(np.r_[-1, rows], store.columns())
    by_mol = np.full(len(active), inverse[0], np.int32)
    by_mol[selected] = inverse[1:]
    return by_mol, offsets, states, {
        "path": str(store.root.resolve()), "generation": store.generation(),
        "distinct_graph_rows": int(len(offsets) - 2), "missing_row_owners": int((rows < 0).sum()),
        "owners_with_graph": int((offsets[by_mol[active] + 1] > offsets[by_mol[active]]).sum()),
    }


def _filter(owners, source_rows, neighbors, scores, by_mol, offsets, states, slots):
    donors, sims, counts = filter_ranked(owners, source_rows, neighbors, scores, by_mol, offsets, states, slots)
    return donors, sims, {"checked": int(counts[:, 0].sum()),
                          "masked_without_far_certificate": int(counts[:, 1].sum()),
                          "owner_count_by_slots": np.bincount(counts[:, 2], minlength=slots + 1).tolist()}


def build(roles: Path, out: Path, slots: int, scope) -> dict:
    start = time.perf_counter()
    if not 1 <= slots <= 32:
        raise ValueError("far analog slot limit must be between 1 and 32")
    source = roles / "analog"
    signed = open_roles(roles)
    open_analog_receipt(roles)
    pack = WriterPack(roles / "pack")
    train, sim, held, test, test_sim, active = _core_arrays(pack, source)
    owners = held["mol"].to_numpy()
    active[owners] = True
    workers = min(grant(), config.NUMBA_NUM_THREADS)
    set_num_threads(workers)
    by_mol, offsets, states, graph = _cached_donor_signatures(pack, active, workers)
    fit_owners = np.flatnonzero(pack.molecules["train"].to_numpy())
    # Preserve full writer ordinals so both native analog readers can open this view.
    train_nb = np.full((len(train), slots), -1, np.int32)
    train_sim = np.zeros((len(train), slots, 2), np.float32)
    train_nb[fit_owners], train_sim[fit_owners], fit = _filter(
        fit_owners, fit_owners, train, sim, by_mol, offsets, states, slots)
    held_nb, held_sim, selection = _filter(owners, np.arange(len(owners)), test, test_sim,
                                          by_mol, offsets, states, slots)
    out.mkdir(parents=True)
    (out / "eval_analogs").mkdir()
    for name in SHARED:
        (out / name).symlink_to((source / name).resolve())
    np.save(out / FILTERED[0], train_nb, allow_pickle=False)
    np.save(out / FILTERED[1], train_sim, allow_pickle=False)
    pl.DataFrame({"qid": held["qid"], "nb_mol": held_nb.tolist(), "sim_frag": held_sim[:, :, 0].tolist(),
                  "sim_loss": held_sim[:, :, 1].tolist()}).write_parquet(out / FILTERED[2])
    meta = {
        "format": FORMAT, "roles": receipt.file_digest(roles / "roles.json"),
        "source_analog": receipt.file_digest(source / "meta.json"), "cohort_sha256": signed["cohort_sha256"],
        "threshold": NEAR, "slots": slots, "graph": graph, "fit": fit, "selection": selection,
        "builder": receipt.file_digest(Path(__file__)), "source": receipt.source_digests(),
        "outputs": {name: receipt.file_digest(out / name) for name in FILTERED},
        "scope": scope.report(), "wall_seconds": time.perf_counter() - start,
    }
    receipt.write(out / "meta.json", meta)
    return meta


def open_far_analogs(roles: Path, out: Path) -> dict:
    """Fail closed on another fit cohort, another analog bank, or a changed donor mask."""
    roles, out = map(check_unsealed, (roles, out))
    meta = json.loads((out / "meta.json").read_text())
    original = open_analog_receipt(roles)
    if (meta["format"] != FORMAT or meta["threshold"] != NEAR
            or meta["cohort_sha256"] != original["pack_cohort_sha256"] or set(meta["outputs"]) != set(FILTERED)):
        raise ValueError("unsupported far-only analog receipt")
    _bind(roles / "roles.json", meta["roles"])
    _bind(roles / "analog/meta.json", meta["source_analog"])
    for name in SHARED:
        if receipt.file_identity(out / name) != original["identities"][name]:
            raise ValueError(f"far analog view has an unrelated immutable array: {name}")
    for name, digest in meta["outputs"].items():
        _bind(out / name, digest)
    return meta


def rebind_clean_writer(roles: Path, out: Path) -> dict:
    """Certify ctime-only changes from clean V5's published serving hard links."""
    from scripts.kaggle.stage_clean_v5 import CONTEXT_SHA256, DECODE_SHA256

    if os.getenv(receipt.IDENTITY_REBIND):
        raise ValueError("build the clean Writer rebind without an active identity override")
    decode_path = roles.parent / "outer-decode/decode.json"
    _bind(decode_path, DECODE_SHA256)
    decode = json.loads(decode_path.read_text())
    native_path = roles / "roles.json"
    bank_path = roles / "analog/meta.json"
    _bind(native_path, decode["inputs"][str(native_path)])
    _bind(bank_path, decode["inputs"][str(bank_path)])
    native, bank = (json.loads(path.read_text()) for path in (native_path, bank_path))
    vocab = Path(decode["vocab"])
    pack = roles / "pack"
    digests = {name: decode["inputs"][str(vocab.with_name(name))] for name in ("f_mass.npy", "f_formula.npy", "vocab.json")}
    digests |= CONTEXT_SHA256 | {"m_key.npy": bank["outputs"]["m_key.npy"],
                                 "fit_guard.json": decode["inputs"][str(pack / "fit_guard.json")]}
    files = {}
    for folder, identities, expected in ((pack, native["pack"], digests),
                                          (bank_path.parent, bank["identities"], bank["outputs"])):
        for name, original in identities.items():
            path = check_unsealed(folder / name)
            current = receipt.raw_file_identity(path)
            if current == original:
                continue
            if current[:4] != original[:4] or name not in expected:
                raise ValueError(f"clean Writer input lacks a ctime-only content witness: {path}")
            content = _bind(path, expected[name])
            entry = {"original": original, "current": current, "content": content}
            if files.setdefault(str(path), entry) != entry:
                raise ValueError(f"clean Writer manifests disagree on the same input: {path}")
    if any(receipt.raw_file_identity(Path(path)) != item["current"] for path, item in files.items()):
        raise ValueError("a clean Writer input changed during ctime verification")
    proof = {"format": "casmi-file-identity-rebind-v1", "boot_id": receipt.BOOT_ID.read_text().strip(),
             "files": files, "outer_decode": receipt.file_digest(decode_path)}
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, proof)
    return {"path": str(out), "verified_files": len(files), "bytes": sum(x["content"]["bytes"] for x in files.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--rebind", action="store_true", help="write the clean Writer ctime-only proof to --out")
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        parser.error("run the far analog census with scripts/host/cpujob")
    roles, out = map(check_unsealed, (args.roles, args.out))
    with usage.Scope(whole=True) as scope:
        report = rebind_clean_writer(roles, out) | {"scope": scope.report()} if args.rebind else build(
            roles, out, args.slots, scope)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
