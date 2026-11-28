"""Stage exactly one positive draw per signed V4 physical spectrum for generative PathIon."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.kpack import COSTS, Costs, PackedSpectra, PackedStore, RaggedCollator, first_fit, first_unique
from casmi.e2s.ktrain import bucket_caps
from casmi.omni.contracts import OmniShape
from casmi.omni.data import fresh
from casmi.omni.startup import STEP_CODEC, Steps, file_identity, step_codec
from scripts.omni_np.v4_likelihood import PLAN_FORMAT, corpus_binding, positive_groups, source_classes

FORMAT = "path-ion-positive-epoch-v1"
V4 = Path("tmp/omni_np_v4_20261125")
N_SCANS = 1_601_698
N_OWNERS = 240_400
ROW_LEN = CHUNK_LEN = 256
LOCALITY = 64
ORDER_SEED = 20261126
OUTPUTS = ("steps.bin", "index.npz", "roster.npy")


@dataclass
class Epoch:
    shapes: tuple[OmniShape, ...]
    steps: Steps
    step_scan_count: np.ndarray
    roster: np.ndarray
    adducts: tuple[str, ...]
    hits: int
    receipt: dict
    source: dict

    def __len__(self) -> int:
        return self.steps.stop


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def open_epoch(path: Path, *, expected_corpus: dict | None = None, expected_scans: int = N_SCANS) -> Epoch:
    """Bind the ordered epoch without reading its compressed bytes on a GPU lease."""
    path = path.resolve()
    manifest = read_json(path / "manifest.json")
    if manifest["format"] != FORMAT or manifest["codec"] != list(STEP_CODEC):
        raise ValueError("incompatible PathIon positive epoch")
    if expected_corpus is not None and manifest["source"]["corpus"] != expected_corpus:
        raise ValueError("epoch and audited positive roster use different V4 corpus manifests")
    if not 0 < expected_scans <= N_SCANS or (expected_scans != N_SCANS and "selection" not in manifest["source"]):
        raise ValueError("a subset epoch needs an explicitly signed physical selection")
    outputs = manifest["outputs"]
    if set(outputs) != set(OUTPUTS):
        raise ValueError("positive epoch is missing an output seal")
    for name, binding in outputs.items():
        if file_identity(path / name) != binding["identity"]:
            raise ValueError(f"positive epoch output changed: {path / name}")
        if name != "steps.bin" and receipt.file_digest(path / name) != binding["digest"]:
            raise ValueError(f"positive epoch output digest mismatch: {path / name}")

    shapes = tuple(OmniShape(**s) for s in manifest["shapes"])
    with np.load(path / "index.npz", allow_pickle=False) as index:
        offsets, bucket, sizes, scan_off = (index[k] for k in ("offsets", "bucket", "sizes", "scan_off"))
    totals = manifest["totals"]
    count = totals["steps"]
    if count < 1 or not shapes or any(x.dtype != np.int64 for x in (offsets, bucket, sizes, scan_off)):
        raise ValueError("invalid positive epoch index types")
    if (bucket.shape != (count,) or sizes.shape != (count,)
            or (bucket < 0).any() or (bucket >= len(shapes)).any()
            or offsets.shape != (count + 1,) or offsets[0] != 0 or (np.diff(offsets) <= 0).any()
            or offsets[-1] != outputs["steps.bin"]["digest"]["bytes"]
            or scan_off.shape != (count + 1,) or scan_off[0] != 0 or (np.diff(scan_off) <= 0).any()
            or scan_off[-1] != totals["scans"] or totals["scans"] != expected_scans):
        raise ValueError("invalid positive epoch index spans")
    if not np.array_equal(sizes, np.asarray([sh.layout()[1] for sh in shapes])[bucket]):
        raise ValueError("positive epoch byte sizes disagree with its shape assignments")

    roster = np.load(path / "roster.npy", mmap_mode="r", allow_pickle=False)
    if roster.shape != (expected_scans, 2) or roster.dtype != np.int64 or np.any(roster < 0):
        raise ValueError("positive epoch physical roster has invalid shape or values")
    if np.unique(roster[:, 1]).size != expected_scans:
        raise ValueError("positive epoch repeats a physical spectrum")
    for sh in shapes:
        if sh.units or sh.queries or sh.raw_peaks or sh.drop or sh.prior_inputs or sh.edits or sh.lattice:
            raise ValueError("generative epoch contains rank features, augmentation or prior inputs")
    return Epoch(shapes, Steps(path, 0, count, offsets, bucket, sizes), np.diff(scan_off), roster,
                 tuple(manifest["adducts"]), manifest["hits"], receipt.file_digest(path / "manifest.json"),
                 manifest["source"])


def ordered_instances(groups) -> tuple[np.ndarray, np.ndarray]:
    """Order local drawing windows deterministically and preserve all of each owner's acquisitions."""
    active = np.flatnonzero(groups.trains)
    by_row = active[np.argsort(groups.row[active], kind="stable")]
    windows = np.arange((len(by_row) + LOCALITY - 1) // LOCALITY)
    windows = np.random.default_rng(ORDER_SEED).permutation(windows)
    order = np.concatenate([by_row[i * LOCALITY:(i + 1) * LOCALITY] for i in windows])
    lengths = np.diff(groups.spec_off)[order]
    start = np.cumsum(lengths) - lengths
    gather = np.repeat(groups.spec_off[order] - start, lengths) + np.arange(len(groups.spec))
    return np.repeat(groups.row[order], lengths), groups.spec[gather]


def lookup_edges(edge_path: Path, i_mol: np.ndarray, i_spec: np.ndarray) -> np.ndarray:
    """Read incumbent counted support for the full physical generation."""
    with np.load(edge_path, allow_pickle=False) as data:
        keys, edges = data["keys"], data["edges"]
    if not len(keys) or edges.shape != keys.shape or (np.diff(keys) <= 0).any() or (edges < 0).any():
        raise ValueError("kinetic counts have invalid keys or edges")
    requested = (i_mol.astype(np.int64) << 32) | i_spec
    pos = np.searchsorted(keys, requested)
    found = keys[np.minimum(pos, len(keys) - 1)] == requested
    if not found.all():
        raise ValueError(f"missing original kinetic edge count for {np.count_nonzero(~found)} positive instances")
    return edges[pos]


def make_plan(store, spectra, i_mol, i_spec, edges, pair_limit, scan_limit, shape_count):
    costs = Costs.of(store, spectra, i_mol, i_spec, edges)
    limits = np.full(len(COSTS), np.iinfo(np.int64).max // 4)
    limits[COSTS.index("pairs")] = pair_limit
    limits[COSTS.index("spectra")] = scan_limit
    limits[COSTS.index("edges")] = 900_000
    ends, totals = costs.pack(limits)
    if not len(ends) or ends[-1] != len(i_spec) or (totals > limits).any():
        raise ValueError("a positive instance exceeds the registered path geometry")
    scan_off = np.r_[np.int64(0), ends]
    # Route capacity is tightly limited in all batches; distinct fragment
    # encoding instead scales with repeated spectra per drawing.
    work = totals[:, COSTS.index("frags")]
    bucket = np.searchsorted(bucket_caps(work, shape_count), work).astype(np.int64)
    layouts = np.empty((len(bucket), 2), dtype=np.int64)
    atoms, frag = np.diff(store.atom_off), np.diff(store.frag_off)
    for i, (lo, hi) in enumerate(zip(scan_off[:-1], scan_off[1:], strict=True)):
        mols = first_unique(i_mol[lo:hi])[0]
        # Next-fit with max 128+1 tokens guarantees at least 128 tokens in
        # each closed row, which also upper-bounds first-fit's row count.
        rows_bound = int((atoms[mols] + 1).sum() // (ROW_LEN // 2)) + 1
        row, _ = first_fit(atoms[mols] + 1, ROW_LEN, rows_bound)
        if (row < 0).any():
            raise ValueError("path positive graphs overflow first-fit token rows")
        row_frags = np.bincount(row, weights=frag[mols]).astype(np.int64)
        layouts[i] = len(row_frags), int((-(-row_frags // CHUNK_LEN)).sum())
    shapes = []
    for b in range(int(bucket.max()) + 1):
        mask = bucket == b
        dims = dict(zip(COSTS, totals[mask].max(axis=0).tolist(), strict=True))
        sh = OmniShape.from_caps(dims, ROW_LEN, CHUNK_LEN)
        rows, chunks = layouts[mask].max(axis=0).tolist()
        shapes.append(replace(sh, rows=rows, atoms=rows * ROW_LEN, chunks=chunks))
    return scan_off, bucket, tuple(shapes), totals


def source_binding(data: Path, corpus: Path, edges: Path) -> dict:
    fit = corpus_binding(corpus)
    if fit["inventory_scans"] != N_SCANS or fit["inventory_owners"] != N_OWNERS:
        raise ValueError("unexpected signed V4 positive population")
    predecessor_path = data / V4 / "mle-plan/manifest.json"
    predecessor = read_json(predecessor_path)
    if predecessor["format"] != PLAN_FORMAT or predecessor["fit_binding"] != fit:
        raise ValueError("the predecessor kinetic count inventory has a different V4 corpus")
    files = predecessor["input_files"]
    base = data / "e2s/kgroups"
    for name, absolute, entries in (("packed", "pack", "packed_files"),
                                    ("spectra", "spectra", "spectrum_files")):
        root = (base / name).resolve()
        if str(root) != fit["layout"][absolute]:
            raise ValueError(f"positive epoch has a different physical {name} store")
        for sub, expected in fit["layout"][entries].items():
            if file_identity(root / sub) != expected:
                raise ValueError(f"positive epoch has a changed physical file: {root / sub}")
    vocabulary = data / "corpus/spectra_store/adducts.txt"
    for path in (edges, vocabulary, data / "corpus/spectra_store/meta.parquet"):
        if files.get(str(path.resolve())) != file_identity(path):
            raise ValueError(f"positive epoch has a changed counted input: {path}")
    return {"corpus": fit, "mle_plan": receipt.file_digest(predecessor_path),
            "kinetic_counts": receipt.file_digest(edges), "adduct_vocabulary": receipt.file_digest(vocabulary)}


def select_instances(i_mol: np.ndarray, i_spec: np.ndarray, scans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project an ordered physical epoch without changing eligible drawings or scan order."""
    if (scans.ndim != 1 or not 0 < len(scans) < len(i_spec) or scans.dtype != np.int64
            or np.any(scans[1:] <= scans[:-1])):
        raise ValueError("subset scans must be distinct, sorted signed physical ordinals")
    keep = np.isin(i_spec, scans)
    if not np.array_equal(np.sort(i_spec[keep]), scans):
        raise ValueError("signed subset scans differ from the inherited physical inventory")
    return i_mol[keep], i_spec[keep]


def stage(data: Path, corpus: Path, edge_path: Path, out: Path, config: dict,
          *, selection: tuple[np.ndarray, dict] | None = None) -> None:
    if out.exists():
        raise FileExistsError(f"a finalized positive epoch already exists at {out}")
    data, corpus, edge_path = data.resolve(), corpus.resolve(), edge_path.resolve()
    out.parent.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    with usage.Scope() as scope, TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        path = Path(temp)
        source = source_binding(data, corpus, edge_path)
        store = PackedStore(data / "e2s/kgroups/packed")
        spectra = PackedSpectra.load(data / "e2s/kgroups/spectra")
        groups = positive_groups(corpus)
        classes = source_classes(data, spectra, groups, source["corpus"])
        i_mol, i_spec = ordered_instances(groups)
        if (np.count_nonzero(groups.trains) != N_OWNERS or len(i_spec) != N_SCANS
                or not np.array_equal(np.sort(i_spec), np.sort(groups.spec))):
            raise ValueError("positive epoch changed or repeated a signed physical spectrum")
        n_owners = N_OWNERS
        if selection is not None:
            scans, binding = selection
            i_mol, i_spec = select_instances(i_mol, i_spec, scans)
            source["selection"] = binding
            n_owners = binding["fit_owners"]
            if np.unique(i_mol).size != n_owners:
                raise ValueError("projected epoch drawings differ from the signed fold owner count")
        edges = lookup_edges(edge_path, i_mol, i_spec)
        scan_off, bucket, shapes, totals = make_plan(store, spectra, i_mol, i_spec, edges, **config)
        n = len(bucket)
        real = totals.sum(axis=0)
        sizes = np.array([sh.layout()[1] for sh in shapes], dtype=np.int64)[bucket]
        counts = {"steps": n, "scans": len(i_spec), "owners": n_owners, "distinct_drawings": len(np.unique(i_mol)),
                  "public": int(classes[0][i_spec].sum()), "public_np": int(classes[1][i_spec].sum()),
                  "public_heavy": int(classes[2][i_spec].sum()), "public_heavy_minor": int(classes[3][i_spec].sum()),
                  "public_ge650": int(classes[4][i_spec].sum()),
                  **{f"real_{name}": int(x) for name, x in zip(COSTS, real, strict=True)}}
        print(json.dumps({"plan": counts, "max_step_bytes": int(sizes.max()), "shapes": [asdict(s) for s in shapes]}),
              flush=True)
        colls = tuple(RaggedCollator(store, spectra, sh) for sh in shapes)
        offsets = np.zeros(n + 1, dtype=np.int64)
        digest = hashlib.sha256()
        workers = max(1, grant() - 1)

        def collate(i):
            lo, hi = scan_off[i:i + 2]
            coll = colls[bucket[i]]
            buf = fresh(coll.nbytes)
            packed = coll(i_mol[lo:hi], i_spec[lo:hi], out=buf)
            if packed["n_spectra"] != hi - lo:
                raise ValueError(f"packed positive step {i} dropped scans")
            return step_codec().compress(buf, asbytes=True)

        with (path / "steps.bin").open("wb") as f, ThreadPoolExecutor(max_workers=workers) as pool:
            width = 2 * workers
            for start in range(0, n, width):
                tasks = range(start, min(start + width, n))
                for i, blob in zip(tasks, pool.map(collate, tasks), strict=True):
                    f.write(blob)
                    digest.update(blob)
                    offsets[i + 1] = offsets[i] + len(blob)
                    if (i + 1) % 100 == 0:
                        print(json.dumps({"staged_steps": i + 1, "of": n, "seconds": time.monotonic() - started}),
                              flush=True)

        np.save(path / "roster.npy", np.column_stack((i_mol, i_spec)), allow_pickle=False)
        np.savez(path / "index.npz", offsets=offsets, bucket=bucket, sizes=sizes, scan_off=scan_off)
        stamps = {}
        for name in OUTPUTS:
            physical = path / name
            sha = ({"sha256": digest.hexdigest(), "bytes": int(offsets[-1])} if name == "steps.bin"
                   else receipt.file_digest(physical))
            stamps[name] = {"identity": file_identity(physical), "digest": sha}

        adducts = (data / "corpus/spectra_store/adducts.txt").read_text().splitlines()
        if not adducts or len(set(adducts)) != len(adducts):
            raise ValueError("invalid physical adduct vocabulary")
        manifest = {
            "format": FORMAT, "codec": list(STEP_CODEC), "source": source, "planning": config,
            "source_code": receipt.file_digest(Path(__file__)), "adducts": adducts, "hits": 17,
            "shapes": [asdict(sh) for sh in shapes], "shape_steps": np.bincount(bucket).tolist(),
            "totals": counts, "storage": {"uncompressed_bytes": int(sizes.sum()), "compressed_bytes": int(offsets[-1])},
            "outputs": stamps, "usage": scope.report(), "seconds": time.monotonic() - started,
        }
        receipt.write(path / "manifest.json", manifest)
        checked = open_epoch(path, expected_corpus=source["corpus"], expected_scans=len(i_spec))
        if len(checked) != n or not np.array_equal(checked.roster[:, 1], i_spec):
            raise RuntimeError("positive epoch did not round trip")
        path.rename(out)
    print(json.dumps({k: manifest[k] for k in ("totals", "shape_steps", "storage", "usage", "seconds")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--edges", type=Path, default=Path("runs/e2s/ktrain/kin_counts/kgroups.npz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair-limit", type=int, default=1_250_000)
    parser.add_argument("--scan-limit", type=int, default=3072)
    parser.add_argument("--shape-count", type=int, default=2)
    args = parser.parse_args()
    cfg = {k: getattr(args, k) for k in ("pair_limit", "scan_limit", "shape_count")}
    stage(args.data, args.corpus or args.data / V4 / "corpus", args.edges, args.out, cfg)


if __name__ == "__main__":
    main()
