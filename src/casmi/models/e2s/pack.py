from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import numpy as np
import rdkit
from numpy.lib.format import open_memmap

from casmi.core.chem import ELEMENTS, hill
from casmi.models.e2s.graphs import MAX_ATOMS, READING, STATUS, _graph_chunk, check_reading
from casmi.models.e2s.isomers import N_ELEMENTS, ROOT, STORE, IsomerStore, formula_keys
from casmi.core.structure.digests import DigestStore, _code_digest
from casmi.core.structure.skeleton import check_skeleton

PACK = ROOT / "data/e2s/pack"
CHUNK = 1 << 13
DUPLICATE, ABSENT = 254, 255
IN_MEMORY = ("group_off", "group_rep", "group_formula", "group_mass", "formula_key", "formula_group")
PER_ROW = ("flags", "atoms", "np_likeness", "skel", "ident", "key_rows", "key", "smiles_off", "smiles_heap")
GRAPH = ("g_status", "g_atom_off", "g_atom", "g_bond_off", "g_bond")


class Pack:
    def __init__(self, path: Path | str = PACK):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        check_reading(self.meta.get("graph"), f"the pack at {self.path}")
        check_skeleton(self.meta.get("skeleton"), f"the pack at {self.path}")
        identity = self.meta.get("identity") or {}
        if _code_digest() not in {identity.get("code"), *identity.get("equal_under", ())}:
            raise ValueError(f"the pack at {self.path}: identity digests of other code ({identity}, "
                             f"now {_code_digest()}); run `place_identity`")
        for name in (*IN_MEMORY, *PER_ROW, *GRAPH, "identity"):
            setattr(self, name, np.asarray(np.load(self.path / f"{name}.npy", mmap_mode="r")))
        for name in IN_MEMORY:
            setattr(self, name, np.array(getattr(self, name)))
        self.cols = {"atom": self.g_atom, "atom_off": self.g_atom_off, "bond": self.g_bond, "bond_off": self.g_bond_off}

    def __len__(self) -> int:
        return self.meta["rows"]

    def window(self, mass: float, ppm: float) -> tuple[int, int]:
        lo, hi = np.searchsorted(self.group_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)], side="left")
        return int(lo), int(hi)

    def groups_of(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, np.int16).reshape(-1, N_ELEMENTS)
        key = formula_keys(vectors)
        at = np.minimum(np.searchsorted(self.formula_key, key), len(self.formula_key) - 1)
        group = self.formula_group[at].astype(np.int64)
        return np.where((self.formula_key[at] == key) & (self.group_formula[group] == vectors).all(1), group, -1)

    def group_of(self, rows: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.group_off, rows, side="right") - 1

    def formula(self, group: int) -> str:
        return hill({e: int(c) for e, c in zip(ELEMENTS, self.group_formula[group], strict=True)})

    def smiles(self, rows: np.ndarray) -> list[str]:
        off, heap = self.smiles_off, self.smiles_heap
        return [heap[off[r]:off[r + 1]].tobytes().decode() for r in np.asarray(rows).tolist()]

    def graph_atoms(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        return self.g_atom_off[rows + 1] - self.g_atom_off[rows]

    def stored_keys(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = np.asarray(rows, np.int64)
        at = np.minimum(np.searchsorted(self.key_rows, rows), len(self.key_rows) - 1)
        has = self.key_rows[at] == rows
        return has, np.where(has, self.key[at], b"")


def _chunk_path(out: Path, c: int) -> Path:
    return out / "chunks" / f"{c:05d}.npz"


DIGEST_ROWS = 2048


def digest_rows(n: int) -> np.ndarray:
    return np.linspace(0, n - 1, DIGEST_ROWS).astype(np.int64)


def _digest(status: np.ndarray, n_atoms: np.ndarray, n_bonds: np.ndarray, atom: np.ndarray, bond: np.ndarray) -> str:
    h = hashlib.sha256(f"{READING} rdkit {rdkit.__version__} max_atoms {MAX_ATOMS} elements {','.join(ELEMENTS)}".encode())
    for a, dtype in ((status, np.uint8), (n_atoms, np.int64), (n_bonds, np.int64), (atom, np.int8), (bond, np.uint8)):
        h.update(np.ascontiguousarray(a, dtype).tobytes())
    return h.hexdigest()


def graph_digest(store: IsomerStore) -> str:
    fixed, var = _graph_chunk(store.smiles(digest_rows(len(store))))
    return _digest(fixed["status"], var["atom_off"], var["bond_off"], fixed["atom"], fixed["bond"])


_STORE: IsomerStore | None = None


def _build_chunk(task: tuple[str, str, int]) -> tuple[int, int, float]:
    global _STORE
    store_path, out, c = task
    if _STORE is None:
        _STORE = IsomerStore.open(store_path, unmasked=True)
    start = time.perf_counter()
    rows = np.arange(c * CHUNK, min((c + 1) * CHUNK, len(_STORE)))
    reps = np.asarray(_STORE.ident[rows]) == rows
    fixed, var = _graph_chunk(_STORE.smiles(rows[reps]))
    status = np.full(len(rows), DUPLICATE, np.uint8)
    n_atoms, n_bonds = np.zeros(len(rows), np.uint8), np.zeros(len(rows), np.uint16)
    status[reps], n_atoms[reps], n_bonds[reps] = fixed["status"], var["atom_off"], var["bond_off"]
    path = _chunk_path(Path(out), c)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, status=status, n_atoms=n_atoms, n_bonds=n_bonds, atom=fixed["atom"], bond=fixed["bond"])
    tmp.replace(path)
    return c, int(reps.sum()), time.perf_counter() - start


def window_chunks(store: IsomerStore, masses: np.ndarray, ppm: float) -> np.ndarray:
    lo = np.searchsorted(store.group_mass, masses * (1 - ppm * 1e-6), side="left")
    hi = np.searchsorted(store.group_mass, masses * (1 + ppm * 1e-6), side="left")
    wanted = np.zeros(-(-len(store) // CHUNK), bool)
    for a, b in zip(store.group_off[lo].tolist(), store.group_off[hi].tolist(), strict=True):
        if b > a:
            wanted[a // CHUNK:(b - 1) // CHUNK + 1] = True
    return np.flatnonzero(wanted)


def build_graphs(store_path: Path, out: Path, chunks: np.ndarray, workers: int) -> None:
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    made = out / "chunks" / "graph.json"
    if made.exists() or any((out / "chunks").glob("*.npz")):
        check_reading(json.loads(made.read_text())["graph"] if made.exists() else None, f"the chunks under {out}")
    made.write_text(json.dumps({"graph": READING}) + "\n")
    todo = [int(c) for c in chunks if not _chunk_path(out, int(c)).exists()]
    print(f"chunks: {len(chunks)} wanted, {len(todo)} to build", flush=True)
    start, done, reps, cpu = time.monotonic(), 0, 0, 0.0
    with mp.get_context("forkserver").Pool(workers) as pool:
        for _, n, seconds in pool.imap_unordered(
                _build_chunk, [(str(store_path), str(out), c) for c in todo]):
            done, reps, cpu = done + 1, reps + n, cpu + seconds
            if done % 8 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} chunks, {reps:,} graphs, {time.monotonic() - start:.0f} s wall, "
                      f"{1e3 * cpu / max(reps, 1):.2f} ms a structure and worker", flush=True)


def _place(src: Path, dst: Path, copy: bool) -> None:
    dst.unlink(missing_ok=True)
    if copy:
        shutil.copyfile(src, dst)
    else:
        dst.symlink_to(src.resolve())


def place_identity(store: IsomerStore, out: Path) -> dict:
    digests = DigestStore()
    digests.check()
    if digests.meta.get("store_build") != store.meta["build"] or digests.meta.get("database_rows") != len(store):
        raise ValueError(f"{digests.root}: digests of another store build than {store.path}'s")
    identity = np.asarray(digests.identity[:len(store)])
    if not identity.all():
        raise ValueError(f"{digests.root}: a store row without an identity digest")
    tmp = out / ".identity.npy.tmp"
    with open(tmp, "wb") as f:
        np.save(f, identity)
        os.fsync(f.fileno())
    tmp.replace(out / "identity.npy")
    return {"digests": f"{digests.root.parent.name}/{digests.root.name}", "code": _code_digest()}


def assemble(store_path: Path, out: Path, copy: bool) -> None:
    store = IsomerStore.open(store_path, unmasked=True)
    n, n_chunks = len(store), -(-len(store) // CHUNK)
    built = [c for c in range(n_chunks) if _chunk_path(out, c).exists()]
    status = open_memmap(out / "g_status.npy", "w+", np.uint8, (n,))
    status[:] = ABSENT
    atom_off, bond_off = (open_memmap(out / f"g_{k}_off.npy", "w+", np.int64, (n + 1,)) for k in ("atom", "bond"))
    counts = np.zeros((2, n), np.int64)
    for c in built:
        with np.load(_chunk_path(out, c)) as z:
            lo = c * CHUNK
            status[lo:lo + len(z["status"])] = z["status"]
            counts[0, lo:lo + len(z["status"])], counts[1, lo:lo + len(z["status"])] = z["n_atoms"], z["n_bonds"]
    for off, count in zip((atom_off, bond_off), counts, strict=True):
        off[0] = 0
        np.cumsum(count, out=off[1:])
    atom = open_memmap(out / "g_atom.npy", "w+", np.int8, (int(atom_off[-1]), 3))
    bond = open_memmap(out / "g_bond.npy", "w+", np.uint8, (int(bond_off[-1]), 3))
    for c in built:
        with np.load(_chunk_path(out, c)) as z:
            lo = c * CHUNK
            atom[atom_off[lo]:atom_off[lo] + len(z["atom"])] = z["atom"]
            bond[bond_off[lo]:bond_off[lo] + len(z["bond"])] = z["bond"]
    for a in (status, atom_off, bond_off, atom, bond):
        a.flush()
    for name in (*IN_MEMORY, *PER_ROW):
        _place(store.path / f"{name}.npy", out / f"{name}.npy", copy)
    ok = np.asarray(status) == 0
    made = out / "chunks" / "graph.json"
    check_reading(json.loads(made.read_text())["graph"] if made.exists() else None, f"the chunks under {out}")
    probe = digest_rows(n)
    fixed, var = _graph_chunk(store.smiles(probe))
    off = [np.concatenate([[0], np.cumsum(var[k])]) for k in ("atom_off", "bond_off")]
    held = 0
    for i, r in enumerate(probe.tolist()):
        if status[r] in (DUPLICATE, ABSENT):
            continue
        held += 1
        same = (status[r] == fixed["status"][i]
                and np.array_equal(atom[atom_off[r]:atom_off[r + 1]], fixed["atom"][off[0][i]:off[0][i + 1]])
                and np.array_equal(bond[bond_off[r]:bond_off[r + 1]], fixed["bond"][off[1][i]:off[1][i + 1]]))
        if not same:
            raise RuntimeError(f"store row {r}: the pack's graph is not the one computed now; rebuild its chunk")
    meta = {"format": "casmi.models.e2s.pack.v1", "store": str(store.path.resolve()), "build": store.meta["build"],
            "rows": n, "groups": store.meta["groups"], "identities": store.meta["identities"],
            "skeleton": store.skeleton_definition, "identity": place_identity(store, out), "rdkit": rdkit.__version__, "max_atoms": MAX_ATOMS,
            "graph": READING, "graph_digest": _digest(fixed["status"], var["atom_off"], var["bond_off"], fixed["atom"], fixed["bond"]),
            "digest_rows_held": held, "chunk": CHUNK, "chunks": n_chunks,
            "chunks_built": len(built), "complete": len(built) == n_chunks, "graphs": int(ok.sum()),
            "status": {name: int((np.asarray(status) == i).sum()) for i, name in enumerate(STATUS)},
            "bytes": {p.name: p.stat().st_size for p in sorted(out.glob("*.npy"))}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1), flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("graphs", "assemble"))
    ap.add_argument("--store", type=Path, default=STORE)
    ap.add_argument("--out", type=Path, default=PACK)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--test", type=Path, help="graphs: only the chunks of this test set's windows (`casmi.core.data.test_set`)")
    ap.add_argument("--ppm", type=float, default=10.0, help="graphs --test: the precursor window")
    ap.add_argument("--first", type=float, nargs=2, metavar=("LO", "HI"), help="graphs: build this mass band (Da) first")
    ap.add_argument("--limit", type=int, default=0, help="graphs: at most this many chunks (a timing sample)")
    ap.add_argument("--copy", action="store_true", help="assemble: copy the store's arrays instead of linking them")
    args = ap.parse_args(argv)
    if args.command == "assemble":
        assemble(args.store, args.out, args.copy)
        return
    store = IsomerStore.open(args.store, unmasked=True)
    chunks = np.arange(-(-len(store) // CHUNK))
    if args.test is not None:
        from casmi.core.eval.candidates import query_masses
        from casmi.core.queries import read_queries
        from casmi.core.spectra import SpectrumStore

        meta = SpectrumStore(args.test / "spectra_store").meta.select("adduct", "precursor_mz")
        masses = query_masses(read_queries(args.test / "queries.parquet"), meta)["query_mass"].to_numpy()
        chunks = window_chunks(store, masses, args.ppm)
    if args.first is not None:
        lo, hi = (int(store.group_off[np.searchsorted(store.group_mass, m)]) // CHUNK for m in args.first)
        chunks = chunks[np.argsort((chunks < lo) | (chunks > hi), kind="stable")]
    build_graphs(args.store, args.out, chunks[:args.limit] if args.limit else chunks, args.workers)


if __name__ == "__main__":
    main()
