"""Project the signed W1 union across its existing kinetic stores into one counted table."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.kpack import CODE_GROUP, PackedSpectra, PackedStore, _copy_rows, rows_id
from casmi.e2s.ktrain import keys_of
from casmi.molstore import GROUPS
from casmi.omni.data import store_peak_counts
from casmi.omni.evaluate import count_basis
from casmi.omni.startup import file_identity
from scripts.setrank.current_w1 import SOURCES

NOMINATION = Path("tmp/setrank_20261124")
KEY = ["qid", "ik14"]
PHYSICAL = ["source", "source_row"]
PAYLOAD = {g: cols for g, cols in GROUPS.items() if g is not None} | {CODE_GROUP: {"code": (np.uint8, ())}}
SPECTRAL_CSR = ("mz", "w", "feat")
SPECTRAL_META = tuple(f.name for f in fields(PackedSpectra) if f.name not in (*SPECTRAL_CSR, "off", "kept"))


def signed(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"{path}: differs from its frozen receipt")
    return path


def load_slates(root: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict, dict]:
    nomination = root / NOMINATION
    union_receipt = nomination / "w1-union.json"
    query_receipt = nomination / "w1-current.json"
    union = json.loads(union_receipt.read_text())
    ready = json.loads(query_receipt.read_text())
    paths = {name: signed(nomination / name, binding) for name, binding in (
        ("w1-union-top128-diagnostic.parquet", union["slate"]),
        ("w1-current-queries.parquet", ready["outputs"]["w1-current-queries"]),
    )}
    slate = pl.read_parquet(paths["w1-union-top128-diagnostic.parquet"]).rename({"row": "source_row"})
    queries = pl.read_parquet(paths["w1-current-queries.parquet"]).select("qid", "metric_key", spectra="scans")
    if (len(slate) != union["rows"] or len(queries) != union["all"]["queries"]
            or slate.select(KEY).is_duplicated().any() or queries["qid"].is_duplicated().any()):
        raise ValueError("frozen W1 candidate or query identities changed")
    if (slate.select("qid", "mkey").is_duplicated().any()
            or slate.group_by("qid").len()["len"].max() > 128
            or not slate["source"].is_in(SOURCES).fill_null(False).all()):
        raise ValueError("frozen W1 table is not an exact-key unique union capped at 128")
    if (queries["spectra"].is_null().any() or queries["metric_key"].is_null().any()
            or (queries["spectra"].list.len() == 0).any()) or queries.filter(
        pl.col("spectra").list.n_unique() != pl.col("spectra").list.len()
    ).height:
        raise ValueError("a frozen W1 acquisition bag is empty or repeats a physical scan")
    binding = union["binding"]["inputs"]
    if any(binding.get(k) != v for k, v in ready["binding"]["inputs"].items()):
        raise ValueError("W1 union and acquisition ledgers bind different source reads")
    inputs = {k: receipt.file_digest(p) for k, p in paths.items()} | {
        "union_receipt": receipt.file_digest(union_receipt), "queries_receipt": receipt.file_digest(query_receipt),
    }
    return slate, queries, binding, inputs


def bind_source(path: Path, name: str, slate: pl.DataFrame, queries: pl.DataFrame, binding: dict) -> pl.DataFrame:
    """Validate the original packed row of every nominee and the exact physical acquisition bag."""
    source_query = signed(path / "queries.parquet", binding[f"{name}_queries"])
    source_table = signed(path / "table.parquet", binding[f"{name}_table"])
    table = pl.scan_parquet(source_table).select(*KEY, "row", "ok", "formula").collect()
    checked = (slate.filter(pl.col("source") == name).join(
        table, on=KEY, how="left", validate="1:1", suffix="_source", maintain_order="left"))
    if not checked.select((pl.col("ok").fill_null(False) & (pl.col("row") == pl.col("source_row"))
                           & (pl.col("formula") == pl.col("formula_source"))).fill_null(False).all()).item():
        raise ValueError(f"{name}: nominated physical rows differ from the signed packed table")
    current = (queries.join(checked.select("qid").unique(), on="qid", how="semi")
               .join(pl.read_parquet(source_query).select("qid", source_spectra="spectra"),
                     on="qid", how="left", validate="1:1"))
    if current.height != checked["qid"].n_unique() or not current.select(
        (pl.col("spectra").list.sort() == pl.col("source_spectra").list.sort()).fill_null(False).all()
    ).item():
        raise ValueError(f"{name}: named source was counted through a different acquisition bag")
    return checked.select(*KEY, *PHYSICAL, "mkey", "formula").join(
        current.select("qid", "spectra"), on="qid", validate="m:1", maintain_order="left",
    )


def byte_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


def same_record(a: PackedStore, i: int, b: PackedStore, j: int) -> bool:
    """Compare every stored graph, formula, kinetic fragment and pair-code byte."""
    if a.status[i] != b.status[j]:
        return False
    for group, cols in PAYLOAD.items():
        a0, a1 = getattr(a, group)[i:i + 2]
        b0, b1 = getattr(b, group)[j:j + 2]
        if a1 - a0 != b1 - b0:
            return False
        if any(not byte_equal(getattr(a, c)[a0:a1], getattr(b, c)[b0:b1]) for c in cols):
            return False
    return True


def row_projection(slate: pl.DataFrame, stores: dict[str, PackedStore]) -> tuple[pl.DataFrame, pl.DataFrame]:
    identity = ["ik14", "mkey", "formula"]
    occurrences = (slate.select(*PHYSICAL, *identity).unique()
                   .with_columns(source_id=pl.col("source").replace_strict(dict(zip(SOURCES, range(len(SOURCES)),
                                                                                 strict=True))))
                   .sort("source_id", "source_row").with_row_index("at").drop("source_id"))
    if occurrences.select(PHYSICAL).is_duplicated().any():
        raise ValueError("a physical graph row has multiple nominated identities")
    for (name,), part in occurrences.partition_by("source", as_dict=True).items():
        rows = part["source_row"].to_numpy()
        s = stores[name]
        if getattr(s, "part", None) is not None:
            raise ValueError(f"{name}: compact source requires a byte-preserving layout implementation")
        if (rows < 0).any() or (rows >= len(s.status)).any():
            raise ValueError(f"{name}: a nominated row does not address its packed source")
    repeated = occurrences.filter(pl.len().over(identity) > 1)
    representative = np.arange(len(occurrences))
    for group in repeated.partition_by(identity):
        unique = []
        for at, name, row in group.select("at", *PHYSICAL).iter_rows():
            for prev, other, existing in unique:
                if same_record(stores[name], row, stores[other], existing):
                    representative[at] = prev
                    break
            else:
                unique.append((at, name, row))

    kept, inverse = np.unique(representative, return_inverse=True)
    mapping = occurrences.select(*PHYSICAL).with_columns(row=pl.Series(inverse, dtype=pl.Int64))
    picked = occurrences[kept].drop("at").with_row_index("row").cast({"row": pl.Int64})
    return mapping, picked


def gather_graphs(out: Path, picked: pl.DataFrame, stores: dict[str, PackedStore], row_id: str) -> int:
    """Copy native CSR payloads in source-row order, including the already-computed pair codes."""
    out.mkdir()
    groups = [(name, stores[name], part["source_row"].to_numpy())
              for (name,), part in picked.partition_by("source", as_dict=True, maintain_order=True).items()]
    starts = np.r_[0, np.cumsum([len(rs) for _, _, rs in groups])]
    offsets = {}
    for group in PAYLOAD:
        lengths = []
        for _, store, rows in groups:
            off = getattr(store, group)
            lengths.append(off[rows + 1] - off[rows])
        offsets[group] = np.r_[0, np.cumsum(np.concatenate(lengths), dtype=np.int64)]
        np.save(out / f"{group}.npy", offsets[group], allow_pickle=False)
    np.save(out / "status.npy", np.concatenate([s.status[rows] for _, s, rows in groups]), allow_pickle=False)

    def write(item) -> int:
        group, name, dtype, shape = item
        off = offsets[group]
        dest = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=(int(off[-1]), *shape))
        width = int(np.prod(shape)) if shape else 1
        for j, (_, store, rows) in enumerate(groups):
            a, b = off[starts[j]], off[starts[j + 1]]
            src = getattr(store, name)
            if src.dtype != dest.dtype or src.shape[1:] != shape:
                raise ValueError(f"{name}: source column differs from its packed schema")
            _copy_rows(dest[a:b].reshape(-1), src.reshape(-1), getattr(store, group), rows, width)
        dest.flush()
        return int(dest.nbytes)

    columns = [(group, name, dtype, shape) for group, cols in PAYLOAD.items()
               for name, (dtype, shape) in cols.items()]
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        payload = sum(pool.map(write, columns))
    receipt.write(out / "packed.json", {"molecules": len(picked), "formulas_sorted_by_mass": True, "rows_id": row_id})
    return payload


def gather_spectra(out: Path, needed: dict[str, np.ndarray], stores: dict[str, PackedSpectra],
                   physical_count: int) -> tuple[PackedSpectra, int]:
    """Merge packed spectra at the original corpus ordinals, requiring equal duplicated acquisitions."""
    names = [name for name in SOURCES if len(needed[name])]
    if not names:
        raise ValueError("the nominated W1 slates have no packed spectra")
    first = stores[names[0]]
    owner = np.zeros(physical_count, dtype=np.uint8)
    lengths = np.zeros(physical_count, dtype=np.int64)
    seen_twice = np.zeros(physical_count, dtype=bool)
    for j, name in enumerate(names, start=1):
        current = stores[name]
        indices = needed[name]
        if len(current.off) != physical_count + 1 or (indices < 0).any() or (indices >= physical_count).any():
            raise ValueError(f"{name}: spectra are not aligned to the original corpus ordinals")
        current.check(indices)
        lens = current.off[indices + 1] - current.off[indices]
        if (lens < 1).any() or any((getattr(current, c) is None) != (getattr(first, c) is None)
                                   for c in SPECTRAL_CSR):
            raise ValueError(f"{name}: incomplete packed peaks for a nominated acquisition")
        live = owner[indices]
        repeated = indices[live > 0]
        for i in repeated:
            prev = stores[names[owner[i] - 1]]
            for c in SPECTRAL_META:
                x, y = getattr(current, c), getattr(prev, c)
                if not byte_equal(x[i:i + 1], y[i:i + 1]):
                    raise ValueError(f"physical spectrum {i} has conflicting {c} in {name}")
            for c in SPECTRAL_CSR:
                x, y = getattr(current, c), getattr(prev, c)
                if x is not None and not byte_equal(x[current.off[i]:current.off[i + 1]], y[prev.off[i]:prev.off[i + 1]]):
                    raise ValueError(f"physical spectrum {i} has conflicting {c} in {name}")
        seen_twice[repeated] = True
        novel = live == 0
        owner[indices[novel]] = j
        lengths[indices[novel]] = lens[novel]

    out.mkdir()
    off = np.r_[0, np.cumsum(lengths)]
    np.save(out / "off.npy", off, allow_pickle=False)
    np.save(out / "kept.npy", owner != 0, allow_pickle=False)
    selected = [(stores[n], np.flatnonzero(owner == j)) for j, n in enumerate(names, start=1)]
    for c in SPECTRAL_META:
        arr = getattr(first, c)
        output = np.lib.format.open_memmap(out / f"{c}.npy", mode="w+", dtype=arr.dtype, shape=arr.shape)
        for store, indices in selected:
            others = getattr(store, c)
            if others.shape != arr.shape or others.dtype != arr.dtype:
                raise ValueError(f"{c}: physical spectrum columns use incompatible layouts")
            output[indices] = others[indices]
        output.flush()
    for c in SPECTRAL_CSR:
        arr = getattr(first, c)
        if arr is None:
            continue
        output = np.lib.format.open_memmap(out / f"{c}.npy", mode="w+", dtype=arr.dtype, shape=(int(off[-1]), *arr.shape[1:]))
        for store, indices in selected:
            other = getattr(store, c)
            for i in indices:
                output[off[i]:off[i + 1]] = other[store.off[i]:store.off[i + 1]]
        output.flush()
    return PackedSpectra.load(out), int(seen_twice.sum())


def remap_counts(path: Path, terms: pl.DataFrame, source_report: dict) -> tuple[np.ndarray, np.ndarray, int, int]:
    old_keys = keys_of(terms["source_row"].to_numpy(), terms["spectra"].to_numpy())
    with np.load(path, allow_pickle=False) as z:
        keys, counts = z["keys"], z["edges"]
        widest, hits = int(z["widest"]), int(z["hits"])
    if (keys.ndim != 1 or counts.shape != keys.shape or len(keys) != source_report["instances"]
            or len(keys) == 0 or (keys[1:] <= keys[:-1]).any() or (counts < 0).any()
            or widest != source_report["widest"] or not 0 <= widest <= hits
            or hits != source_report["basis"]["count_hits"]):
        raise ValueError(f"{path}: archive is not the counted physical instance universe")
    pos = np.searchsorted(keys, old_keys)
    if (pos == len(keys)).any() or not np.array_equal(keys[pos], old_keys):
        raise ValueError(f"{path}: a nominated physical molecule/acquisition pair has no edge count")
    return keys_of(terms["row"].to_numpy(), terms["spectra"].to_numpy()), counts[pos], widest, hits


def combine_counts(chunks: list[tuple[np.ndarray, np.ndarray, int, int]]) -> tuple[np.ndarray, np.ndarray, int, int]:
    keys = np.concatenate([x[0] for x in chunks])
    counts = np.concatenate([x[1] for x in chunks])
    order = np.argsort(keys)
    keys, counts = keys[order], counts[order]
    duplicate = keys[1:] == keys[:-1]
    if np.any(duplicate & (counts[1:] != counts[:-1])):
        raise ValueError("equal packed molecule/acquisition pairs have different counted edges")
    widths = [x[2] for x in chunks]
    caps = {x[3] for x in chunks}
    if len(caps) != 1:
        raise ValueError("source count archives used incompatible hit caps")
    keep = np.r_[True, ~duplicate]
    return keys[keep], counts[keep], max(widths), caps.pop()


def file_stamps(path: Path) -> dict:
    files = [*path.glob("packed/*"), *path.glob("spectra/*"), path / "build.json", path / "count.json",
             path / "edges.npz", path / "table.parquet", path / "queries.parquet"]
    return {str(p.relative_to(path)): file_identity(p) for p in files if p.is_file()}


def build(data: Path, out: Path) -> dict:
    slate, queries, binding, inputs = load_slates(data)
    corpus = data / "corpus/spectra_store"
    signed(corpus / "meta.parquet", binding["scan_meta"])
    raw_off = np.load(corpus / "peak_off.npy", mmap_mode="r", allow_pickle=False)
    physical_count = len(raw_off) - 1
    sources = {name: data / "e2s/omni" / name for name in SOURCES}
    stamps = {name: file_stamps(p) for name, p in sources.items()}
    stores, spectra, authority, adducts = {}, {}, {}, None
    terms, needed = {}, {}
    for name, path in sources.items():
        build_record = json.loads((path / "build.json").read_text())
        count = authority[name] = json.loads((path / "count.json").read_text())
        vocabulary = tuple(count["basis"]["adducts"])
        if count["basis"] != count_basis(path, vocabulary) or (adducts is not None and adducts != vocabulary):
            raise ValueError(f"{name}: edge counts use a different packed build or isotope vocabulary")
        if build_record.get("rows_id") != rows_id(path / "packed"):
            raise ValueError(f"{name}: source table uses an obsolete packed row numbering")
        source_corpus = Path(build_record.get("store", corpus))
        if source_corpus.exists() and source_corpus.resolve() != corpus.resolve():
            raise ValueError(f"{name}: source table used another physical spectrum store")
        if build_record["inputs"]["queries"] != binding["queries"]:
            raise ValueError(f"{name}: source build used another query ledger")
        adducts = vocabulary
        stores[name], spectra[name] = PackedStore(path / "packed"), PackedSpectra.load(path / "spectra")
        selected = bind_source(path, name, slate, queries, binding)
        terms[name] = selected.select(*PHYSICAL, "spectra").explode("spectra", empty_as_null=False)
        needed[name] = terms[name]["spectra"].unique().sort().to_numpy()
        inputs[name] = {"build": receipt.file_digest(path / "build.json"), "count": receipt.file_digest(path / "count.json"),
                        "edges": receipt.file_digest(path / "edges.npz"), "files": stamps[name]}

    mapping, picked = row_projection(slate, stores)
    mapping.write_parquet(out / "row_projection.parquet")
    row_id = hashlib.sha256(json.dumps([receipt.file_digest(out / "row_projection.parquet"), stamps],
                                      sort_keys=True).encode()).hexdigest()[:32]
    chunks = []
    for name, path in sources.items():
        cells = terms[name].join(mapping, on=PHYSICAL, how="left", validate="m:1", maintain_order="left")
        if cells["row"].null_count():
            raise ValueError(f"{name}: not all physical molecules map to the union pack")
        chunks.append(remap_counts(path / "edges.npz", cells, authority[name]))
    keys, edges, widest, hits = combine_counts(chunks)
    n_instances = sum(len(c[0]) for c in chunks)
    del chunks, terms
    packed_spectra, overlap = gather_spectra(out / "spectra", needed, spectra, physical_count)
    np.save(out / "raw_peaks.npy", store_peak_counts(packed_spectra, corpus), allow_pickle=False)
    graph_bytes = gather_graphs(out / "packed", picked, stores, row_id)
    table = slate.join(mapping, on=PHYSICAL, how="left", validate="m:1", maintain_order="left")
    if table["row"].null_count():
        raise ValueError("union table is missing nominated graph rows")
    table = table.join(queries.select("qid", truth_key="metric_key"),
                       on="qid", validate="m:1", maintain_order="left").with_columns(
        ok=pl.lit(True), is_true=(pl.col("mkey") == pl.col("truth_key"))).drop("truth_key")
    table.write_parquet(out / "table.parquet")
    queries.select("qid", "spectra").write_parquet(out / "queries.parquet")
    np.savez(out / "edges.npz", keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(hits))
    if stamps != {name: file_stamps(p) for name, p in sources.items()}:
        raise ValueError("a source changed while projecting the union")
    report = {"rows": len(table), "queries": len(queries), "queries_with_candidates": table["qid"].n_unique(),
              "truths": int(table["is_true"].sum()), "scored_rows": len(table), "records": len(picked),
              "records_reused": len(mapping) - len(picked), "spectra": int(packed_spectra.kept.sum()),
              "spectra_verified_in_multiple_sources": overlap, "instances": len(keys),
              "duplicate_instances_verified": n_instances - len(keys), "graph_payload_bytes": graph_bytes,
              "rows_id": row_id, "store": str(corpus), "inputs": inputs,
              "outputs": {f: receipt.file_digest(out / f) for f in (
                  "row_projection.parquet", "packed/packed.json", "table.parquet", "queries.parquet", "edges.npz",
              )}, "sources": receipt.source_digests()}
    receipt.write(out / "build.json", report)
    receipt.write(out / "count.json", {"instances": len(keys), "widest": widest, "basis": count_basis(out, adducts),
                                       "output": receipt.file_digest(out / "edges.npz")})
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".w1-pack-") as tmp:
        stage = Path(tmp) / "packed-table"
        stage.mkdir()
        with usage.Scope() as scope:
            report = build(args.data.resolve(), stage)
        summary = {k: v for k, v in report.items() if k not in ("inputs", "outputs", "sources")}
        receipt.write(stage / "projection.json", summary | {"usage": scope.report()})
        stage.rename(args.out)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
