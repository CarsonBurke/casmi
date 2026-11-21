"""Prepare the writer's held-guarded pack views, S1 read and exact F worklist."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit, prange

from casmi import receipt, usage
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, key_ids
from casmi.aligned.score import Candidates
from casmi.aligned.synth import (
    AS_DOMAIN,
    AS_LIB,
    I_O,
    adduct_lines,
    draw_conditions,
    graph_record,
    precursor_mz,
    save_whole,
)
from casmi.aligned.wdata import (
    STREAMS,
    SYNTH_BUCKETS,
    TEMPLATE_WINDOW,
    bucket_of,
    draw_rows,
    draw_synth_conditions,
    spectra_counts,
)
from casmi.aligned.writer import WriterConfig
from casmi.cache import _lookup, cached_values
from casmi.chem import ELEMENT_MASSES
from casmi.data.domains import DOMAIN_INDEX
from casmi.eval.candidates import metric_keys
from casmi.forward.refit import stamp
from casmi.spectra import LIB_INDEX, SpectrumStore
from casmi.structure.graph import MAX_ATOMS, graph_cache
from scripts.bench.refit_rank_data import (
    REASONS,
    RING_LABEL,
    CandidateGuard,
    guard_paths,
    heavy_formula,
    structure_chunk,
    veto,
)
from scripts.bench.refit_rank_graph import core_hash, reference_cores
from scripts.bench.refit_writer import (
    IONS,
    NORMALIZED,
    NORMALIZED_SHA,
    PHASES,
    SEED,
    SOURCE,
    SOURCE_SHA,
    Protection,
    bound,
    bucket_shares,
    first_support_of,
    full_support,
    guarded_queries,
    guarded_scans,
    phase_work,
    prior_base,
    protection,
)


def candidate_guard(data: Path, held: Protection) -> CandidateGuard:
    guard = CandidateGuard.read(data)
    heavy = held.identity_formulas.rename("hill").to_frame().select(heavy_formula())["hill"]
    return replace(guard, held=pl.concat([guard.held, held.keys]).unique(),
                   held_formulas=pl.concat([guard.held_formulas, heavy]).unique())


def audit_metric_keys(smiles: list[str], workers: int, *, cache: Path) -> pl.DataFrame:
    """Reuse a complete, consistent committed read without waiting for a cache append."""
    schema = {"smiles": pl.String, "key": pl.String}
    want = pl.Series("smiles", smiles, dtype=pl.String).unique()

    def parts() -> tuple:
        return tuple((p.name, stamp(p)) for p in sorted(cache.glob("*.parquet")))

    try:
        before = parts()
        found = _lookup(cache, schema, "smiles", want, deduplicate=False)
        complete = found.group_by("smiles").agg(pl.col("key").n_unique())
        if len(complete) == len(want) and (complete["key"] == 1).all() and parts() == before:
            return found.unique("smiles", keep="first", maintain_order=True)
    except (OSError, pa.ArrowInvalid):
        pass  # A concurrently replaced part is read through the original locked implementation.
    return metric_keys(smiles, workers, cache=cache)


def exact_drawing_status(guard: CandidateGuard, smiles: pl.Series, workers: int, *, audit: bool = False) -> pl.DataFrame:
    schema = {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    fields = cached_values(guard.cache / "murcko_stereo_free_v1", smiles.unique().to_list(), structure_chunk,
                           schema, workers)
    known = fields.filter(pl.col("parsed_scaffold").is_not_null() & pl.col("parsed_hill").is_not_null())
    source = replace(guard, held_drawings=None)
    drawings = known.select("smiles", formula="parsed_hill")
    status = (source.resolve(source.prepare(drawings, workers), workers, key_lookup=audit_metric_keys)
              if audit else source.assess(drawings, workers))
    return status.join(known.select("smiles", "parsed_scaffold"), on="smiles", validate="1:1").with_columns(
        series_scaffold=pl.col("series_scaffold") | pl.col("parsed_scaffold").is_in(guard.core_held.implode()))


@njit(parallel=True, cache=True)
def snapshot_cores(rows, atom, bond, atom_off, bond_off):
    """A zero marks a row or nested pointer outside the opened CSR snapshot."""
    out = np.zeros(len(rows), dtype=np.uint64)
    for i in prange(len(rows)):
        r = int(rows[i])
        if r < 0 or r + 1 >= len(atom_off) or r + 1 >= len(bond_off):
            continue
        a, z = atom_off[r], atom_off[r + 1]
        b, y = bond_off[r], bond_off[r + 1]
        if not (0 <= a < z <= len(atom) and 0 <= b <= y <= len(bond) and z - a <= MAX_ATOMS and y - b < 1 << 14):
            continue
        valid = True
        for j in range(b, y):
            if not (0 <= bond[j, 0] < z - a and 0 <= bond[j, 1] < z - a):
                valid = False
                break
        if valid:
            out[i] = core_hash(atom[a:z], bond[b:y])
    return out


def scaffold_block(rows: pl.DataFrame, graphs, cols: dict, targets: np.ndarray, guard: CandidateGuard,
                   workers: int) -> tuple[np.ndarray, dict]:
    annotated = rows.join(guard.measured.select("smiles", "scaffold"), on="smiles", how="left", validate="m:1")
    todo = annotated.filter(pl.col("scaffold").is_null()).select("row", "smiles")
    found = graphs.found(todo["smiles"]).sort("row")
    screened = 0
    if len(found):
        sig = snapshot_cores(found["row"].to_numpy(), cols["atom"], cols["bond"], cols["atom_off"], cols["bond_off"])
        rejected = found.filter(pl.Series((sig != 0) & ~np.isin(sig, targets)))
        todo = todo.join(rejected.select("smiles"), on="smiles", how="anti")
        screened = len(rejected)
    missing = np.empty(0, dtype=np.uint32)
    if len(todo):
        schema = {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
        fields = cached_values(guard.cache / "murcko_stereo_free_v1", todo["smiles"].to_list(), structure_chunk,
                               schema, workers)
        parsed = todo.join(fields, on="smiles", how="left", validate="m:1")
        missing = parsed.filter(pl.col("parsed_scaffold").is_null())["row"].to_numpy()
        annotated = pl.concat([annotated.filter(pl.col("scaffold").is_not_null()),
                               parsed.select("row", "smiles", scaffold="parsed_scaffold")])
    held = annotated.filter(pl.col("scaffold").is_in(guard.core_held.implode()))["row"].to_numpy()
    return np.union1d(missing, held), {"screened": screened, "cache_lookups": len(todo), "matched": len(held),
                                       "unresolved": len(missing)}


def original_scaffolds(source: Path, data: Path, guard: CandidateGuard, pack: WriterPack, bad: np.ndarray,
                       workers: int, stride: int = 1, blocks: Path | None = None) -> dict:
    """Veto signed multicycle cores with a packed-graph screen and exact, persistent parse fallback."""
    from numba import get_num_threads, set_num_threads

    graphs = graph_cache(data / "cache")
    cols = graphs.columns()
    targets = reference_cores(guard.core_held)
    if (targets == 0).any():
        raise ValueError("one protected scaffold has no typed graph")
    native = np.load(pack.path / "prior_key.npy", mmap_mode="r")
    a, sampled = 0, 0
    stats = dict.fromkeys(("screened", "cache_lookups", "matched", "unresolved"), 0)
    buffer: list[pl.DataFrame] = []
    buffered = 0
    set_num_threads(min(get_num_threads(), workers))

    def classify(rows: pl.DataFrame) -> None:
        ordinals = rows["row"].to_numpy()
        chunk = blocks / f"{ordinals[0]:08d}-{ordinals[-1]:08d}" if blocks is not None else None
        marker = chunk / "manifest.json" if chunk else None
        row_binding = hashlib.sha256(ordinals.tobytes()).hexdigest()
        if marker is not None and marker.exists():
            previous = json.loads(marker.read_text())
            path = chunk / "veto.npy"
            if previous["ordinals"] != row_binding or previous["veto"] != receipt.file_digest(path):
                raise ValueError("saved scaffold block does not match its physical prior ordinals")
            veto_rows = np.load(path, allow_pickle=False)
            if not np.isin(veto_rows, ordinals).all():
                raise ValueError("saved scaffold block vetoes rows outside its physical subset")
            report = previous["counts"]
        else:
            veto_rows, report = scaffold_block(rows, graphs, cols, targets, guard, workers)
            if chunk is not None:
                chunk.mkdir(parents=True, exist_ok=True)
                path = chunk / "veto.npy"
                save_whole(path, veto_rows)
                receipt.write(marker, {"ordinals": row_binding, "veto": receipt.file_digest(path), "counts": report})
        bad[veto_rows] = True
        for name in stats:
            stats[name] += report[name]

    for arrow in pq.ParquetFile(source).iter_batches(batch_size=1 << 17, columns=["ik14", "smiles", "excluded"],
                                                   use_threads=False):
        included = pl.from_arrow(arrow).filter(~pl.col("excluded")).with_row_index("row", offset=a)
        b = a + len(included)
        if b > len(bad) or not np.array_equal(key_ids(included["ik14"]), native[a:b]):
            raise ValueError("the immutable corpus spellings do not align to native prior ordinals")
        bad[a:b] |= included["ik14"].is_in(guard.held.implode()).to_numpy()
        multicycle = pl.col("smiles").str.replace_all(r"\[[^\]]*\]", "").str.count_matches(RING_LABEL) >= 4
        rows = included.filter(~pl.Series(bad[a:b]), pl.col("row") % stride == 0, multicycle).select("row", "smiles")
        buffer.append(rows)
        buffered += len(rows)
        sampled += len(rows)
        if buffered >= 1 << 19:
            classify(pl.concat(buffer, rechunk=True))
            buffer.clear()
            buffered = 0
        a = b
    if buffered:
        classify(pl.concat(buffer, rechunk=True))
    if a != len(bad):
        raise ValueError("the scaffold scan did not address every original writer prior row")
    return {"stride": stride, "potential_multicycle": sampled, **stats}


def saved_scaffolds(path: Path, source: Path, data: Path, guard: CandidateGuard, pack: WriterPack, bad: np.ndarray,
                    cohort: str, workers: int) -> dict:
    """Preserve the expensive structural scan while other shared candidate caches are contended."""
    path.mkdir(exist_ok=True)
    report = path / "manifest.json"
    mask_path = path / "prior_veto.npy"
    scope = {"cohort": cohort, "prior": SOURCE_SHA, "baseline_mask": hashlib.sha256(bad.tobytes()).hexdigest(),
             "physical_key_order": receipt.file_digest(pack.path / "prior_key.npy"),
             "parser": receipt.file_digest(Path(sys.modules[structure_chunk.__module__].__file__)),
             "classifier": receipt.file_digest(Path(__file__))}
    receipt.require(path / "scope.json", scope)
    if report.exists():
        previous = json.loads(report.read_text())
        if previous["scope"] != scope or previous["mask"] != receipt.file_digest(mask_path):
            raise ValueError("saved scaffold classification belongs to another writer prior or guard")
        mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if mask.dtype != np.dtype(bool) or mask.shape != bad.shape or (bad & ~mask).any():
            raise ValueError("saved scaffold classification lost an existing embargo")
        bad[:] = mask
        return previous["result"]
    result = original_scaffolds(source, data, guard, pack, bad, workers, blocks=path / "blocks")
    save_whole(mask_path, bad)
    receipt.write(report, {"scope": scope, "mask": receipt.file_digest(mask_path), "result": result})
    return result


def added_guard(data: Path, guard: CandidateGuard, pack: WriterPack, bad: np.ndarray, held: np.ndarray,
                first: int, workers: int) -> dict:
    """Classify the actual first writer spelling of every appended truth."""
    added = pl.read_parquet(data / "aligned/wpack2/prior_added.parquet")
    mols = added["mol"].to_numpy()
    if not np.array_equal(added["key"].to_numpy(), pack.molecules["key"].to_numpy()[mols]):
        raise ValueError("the appended truth owner does not match the pack")
    rows = np.arange(first, len(bad))
    smiles = [pack.vocab.decode(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]) for r in rows]
    fmt = pl.DataFrame({"row": rows, "smiles": smiles})
    allowed = exact_drawing_status(guard, fmt["smiles"], workers).filter(~veto()).select("smiles")
    cut = fmt.join(allowed, on="smiles", how="anti")["row"].to_numpy()
    bad[cut] = True
    bad[rows[held[mols]]] = True
    return {"appended": len(rows), "vetoed_appended": int(bad[first:].sum())}


def guarded_selection(data: Path, guard: CandidateGuard, pack: WriterPack, queries: pl.DataFrame,
                      workers: int) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Limit checkpoint selection to clean, scoreable native S1 rows with an extant truth and rival."""
    store_path = data / "aligned/cands_s1"
    built = json.loads((store_path / "build.json").read_text())
    bound(data / "e2s/ksel/lists.parquet", built["lists_sha256"])
    table = pl.read_parquet(store_path / "table.parquet")
    s1 = queries.filter(set="s1").select(pl.col("qid").cast(table.schema["qid"]))
    work = table.join(s1, on="qid", how="inner", maintain_order="left", validate="m:1")
    store = Candidates(store_path)
    which = store.rows(work["ik14"])
    work = work.filter(pl.Series(store.canonical[which]))
    which = which[store.canonical[which]]
    if tuple(store.vocab) != pack.vocab.tokens:
        raise ValueError("S1 selection and fit spellings disagree on vocabulary")
    spellings = store.sp[which]
    smiles = [pack.vocab.decode(store.tok[a:b]) for a, b in zip(store.off[spellings], store.off[spellings + 1], strict=True)]
    work = work.with_columns(smiles=pl.Series(smiles))
    allowed = exact_drawing_status(guard, work["smiles"], workers).filter(~veto()).select("smiles")
    kept = work.join(allowed, on="smiles", how="semi", maintain_order="left")
    qids = kept.group_by("qid").agg(truths=pl.col("is_true").sum(), candidates=pl.len()).filter(
        (pl.col("truths") == 1) & (pl.col("candidates") >= 2))["qid"]
    if not len(qids):
        raise ValueError("no guarded S1 lists retain a truth and a rival")
    kept = kept.filter(pl.col("qid").is_in(qids.implode())).select(table.columns)
    query = queries.filter((pl.col("set") != "s1") | pl.col("qid").is_in(qids.implode()))
    return query, kept, {"source_rows": len(table), "scoreable_guarded_queries": len(qids), "guarded_rows": len(kept)}


def fit_view(source: Path, selection: Path, out: Path, role: np.ndarray, queries: pl.DataFrame, selected: pl.DataFrame,
             blocked_owner: np.ndarray, prior: np.ndarray, cohort: str) -> dict:
    """Bind small role/prior/list overlays without copying any native spectrum or spelling tensor."""
    out.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.name not in {"s_role.npy", "molecules.parquet", "queries.parquet"}:
            (out / path.name).symlink_to(path.resolve())
    roles = pl.read_parquet(source / "spectra.parquet", columns=["mol"])["mol"].to_numpy()
    train = np.zeros(len(blocked_owner), dtype=bool)
    train[roles[(role & ROLE_TRAIN) > 0]] = True
    mols = pl.read_parquet(source / "molecules.parquet")
    if (train & blocked_owner).any() or (train & ~mols["train"].to_numpy()).any():
        raise ValueError("prepared role mask admits a blocked or historically non-training molecule")
    mols.with_columns(train=pl.Series(train)).write_parquet(out / "molecules.parquet")
    queries.write_parquet(out / "queries.parquet")
    np.save(out / "s_role.npy", role)
    np.save(out / "prior_held.npy", prior)
    (out / "selection").mkdir()
    for name in ("cands.parquet", "c_sp.npy", "sp_off.npy", "sp_tok.npy", "vocab.json", "build.json"):
        (out / "selection" / name).symlink_to((selection / name).resolve())
    table = out / "selection/table.parquet"
    selected.write_parquet(table)
    overlays = {name: receipt.file_digest(out / name) for name in
                ("s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet")}
    native = [p for p in out.iterdir() if p.is_symlink()]
    native += [p for p in (out / "selection").iterdir() if p.is_symlink()]
    immutables = {str(p.relative_to(out)): {"source": str(p.resolve()), "stamp": stamp(p)} for p in native}
    guard = {"format": 1, "cohort_sha256": cohort, "selection": receipt.file_digest(table)["sha256"],
             "overlays": overlays, "native": immutables}
    receipt.write(out / "fit_guard.json", guard)
    return {str(p.relative_to(out)): receipt.file_digest(p) for p in
            (out / "fit_guard.json", out / "s_role.npy", out / "prior_held.npy", out / "molecules.parquet",
             out / "queries.parquet", table)}


def condition_draws(phase, eligibility: np.ndarray, pack: WriterPack, horizon: int, share: np.ndarray,
                    counts: np.ndarray, slots: np.ndarray, fit_slots: np.ndarray) -> int:
    """Reproduce the native two-condition stream without running a forward model or reading peaks."""
    bucket = bucket_of(np.diff(pack.prior_off), SYNTH_BUCKETS)
    rows = [np.flatnonzero((bucket == b) & eligibility) for b in range(len(SYNTH_BUCKETS))]
    natural = [r[pack.prior_np[r]] for r in rows]
    conds = np.arange(2)
    selected = 0
    for n in range(horizon):
        b = int(np.random.default_rng([SEED, 0, n, STREAMS.index("bucket")]).choice(len(SYNTH_BUCKETS), p=share))
        rng = np.random.default_rng([SEED, 0, n, STREAMS.index("synth")])
        for row in draw_rows(rng, rows[b], natural[b], SYNTH_BUCKETS[b].synth, phase.np_share):
            choice = draw_synth_conditions(rng, counts, conds)
            slots[row, choice] = True
            if n < phase.updates:
                fit_slots[row, choice] = True
            selected += len(choice)
            for _ in choice:
                rng.integers(TEMPLATE_WINDOW)
                rng.gumbel(size=IONS)
    return selected


def map_graphs(data: Path, source: Path, first: int, rows: np.ndarray) -> np.ndarray:
    """Resolve the sampled drawings through the same database ordinals as native synthesis."""
    base = rows[rows < first]
    added = pl.read_parquet(data / "aligned/wpack2/prior_added.parquet", columns=["key"])["key"]
    key = (pl.scan_parquet(source).filter(~pl.col("excluded")).select("ik14").with_row_index("row")
           .join(pl.DataFrame({"row": base}).lazy(), on="row", how="semi", maintain_order="left")
           .collect(engine="streaming"))
    if not np.array_equal(key["row"].to_numpy(), base):
        raise ValueError("the synthesis worklist does not align to archived usable prior keys")
    key = pl.concat([key["ik14"], added.gather(rows[rows >= first].astype(np.int64) - first).alias("ik14")])
    if key.n_unique() != len(rows):
        raise ValueError("the synthesis worklist contains multiple prior rows of one database key")
    db = (pl.scan_parquet(data / "db/structures.parquet").select("ik14").with_row_index("db_row")
          .join(key.to_frame().lazy(), on="ik14", how="semi").collect(engine="streaming"))
    matches = key.to_frame().join(db, on="ik14", validate="1:1", how="left", maintain_order="left")["db_row"]
    if matches.null_count():
        raise ValueError("a synthesis drawing cannot be resolved through the native database")
    projection = np.load(data / "e2s/isomers/db_to_row.npy", mmap_mode="r", allow_pickle=False)
    graph = projection[matches.to_numpy()]
    if (graph < 0).any() or len(np.unique(graph)) != len(graph):
        raise ValueError("cached structural eligibility disagrees with exact distinct drawing ordinals")
    native_keys = np.load(data / "e2s/isomers/ik14.npy", mmap_mode="r", allow_pickle=False)
    expected = np.asarray(key.to_list(), dtype="S14")
    if not np.array_equal(native_keys[graph], expected):
        raise ValueError("the native acquisition drawing's key does not match its physical prior label")
    return graph.astype(np.uint32)


def audit_graph_drawings(data: Path, prepared: Path, workers: int) -> dict:
    """Close the guard on the exact native F drawings, including changed DB representatives."""
    from casmi.structure.graph import HeapStrings
    from scripts.bench.refit_writer_synth import load_arrays, open_plan

    plan, binding = open_plan(prepared, require_drawing_audit=False)
    if Path(plan["data"]) != data:
        raise ValueError("drawing audit must use the writer plan's released stores")
    corpus = bound(data / SOURCE, SOURCE_SHA)
    source_manifest = json.loads((corpus.parent / "manifest.json").read_text())
    source_sha = source_manifest["sources"]["mined"]["sha256"]
    mined = bound(data / "tmp/mined/db.parquet", source_sha)
    source_graph = Path(plan["graph"]["path"]) / "database.json"
    isomer = data / "e2s/isomers"
    store = json.loads((isomer / "meta.json").read_text())
    db = json.loads(source_graph.read_text())
    if db["store_build"] != store["build"]:
        raise ValueError("the isomer drawing heap does not match the frozen packed graphs")
    heap = HeapStrings(np.load(isomer / "smiles_heap.npy", mmap_mode="r", allow_pickle=False),
                       np.load(isomer / "smiles_off.npy", mmap_mode="r", allow_pickle=False))
    rows, graph = load_arrays(prepared, ("rows", "graph"))
    original = len(np.load(prepared / "wpack/prior_off.npy", mmap_mode="r", allow_pickle=False)) - 1
    base = int(np.searchsorted(rows, original))
    selected = pl.DataFrame({"row": rows[:base], "graph": graph[:base]})
    ordinals = (pl.scan_parquet(corpus).filter(~pl.col("excluded")).select("erow", "ik14").with_row_index("row")
                .join(selected.lazy(), on="row", how="inner", validate="1:1").collect(engine="streaming").sort("erow"))
    if len(ordinals) != base or ordinals["erow"].n_unique() != base or (graph >= db["rows"]).any():
        raise ValueError("selected writer drawings do not bind one mined source row and one native graph each")
    erow, mapped = ordinals["erow"].to_numpy(), ordinals["graph"].to_numpy()
    prior_rows = ordinals["row"].to_numpy()
    original_keys = ordinals["ik14"]
    guard = candidate_guard(data, protection(data))
    checked = 0
    failures = []

    def classify_drawings(literals: list[tuple[int, int, str]]) -> None:
        nonlocal checked
        if not literals:
            return
        needed = pl.DataFrame(literals, schema={"prior_row": pl.UInt32, "native_graph": pl.UInt32, "smiles": pl.String},
                              orient="row")
        status = exact_drawing_status(guard, needed["smiles"], workers, audit=True)
        marked = needed.join(status, on="smiles", how="left", validate="m:1")
        failed = marked.with_columns(unresolved=pl.col("unresolved").fill_null(True)).filter(veto())
        if len(failed):
            failures.append(failed.select("prior_row", "native_graph", *REASONS))
        checked += len(literals)

    offset = 0
    pending = []
    for arrow in pq.ParquetFile(mined).iter_batches(batch_size=1 << 18, columns=["ik14", "smiles"], use_threads=False):
        a, b = np.searchsorted(erow, [offset, offset + len(arrow)])
        if b > a:
            batch = pl.from_arrow(arrow)[erow[a:b].astype(np.int64) - offset]
            if not batch["ik14"].equals(original_keys[a:b]):
                raise ValueError("the de novo corpus was not derived from the registered mined drawing lane")
            native = [heap[int(graph_id)] for graph_id in mapped[a:b]]
            # The guarded original writer spelling is RDKit canonicalization after stereo removal of this
            # literal. It already certifies the key and typed stereo-free scaffold when the raw drawing agrees.
            pending.extend((int(row), int(graph_id), actual) for row, graph_id, actual, raw in
                           zip(prior_rows[a:b], mapped[a:b], native, batch["smiles"], strict=True) if actual != raw)
            if len(pending) >= 1 << 17:
                classify_drawings(pending)
                pending.clear()
        offset += len(arrow)
    if (erow >= offset).any():
        raise ValueError("the mined source does not contain every sampled original drawing")
    pending.extend((int(row), int(graph_id), heap[int(graph_id)]) for row, graph_id in zip(rows[base:], graph[base:], strict=True))
    classify_drawings(pending)
    rejections = {}
    if failures:
        rejected = pl.concat(failures).sort("prior_row")
        rejected.write_parquet(prepared / "graph-audit-rejected.parquet")
        rejections = {"rows": len(rejected), "by_reason": rejected.select(pl.col(*REASONS).sum()).row(0, named=True),
                      "receipt": receipt.file_digest(prepared / "graph-audit-rejected.parquet")}
    return {"format": 1, "writer_plan": binding, "native_drawings": len(rows), "same_mined_literal": len(rows) - checked,
            "exact_drawing_lookups": checked, "mined": {"sha256": source_sha, "bytes": mined.stat().st_size},
            "graph": plan["graph"], "source": receipt.file_digest(Path(__file__)),
            "rejections": rejections,
            "isomer_heap": {name: stamp(isomer / name) for name in ("meta.json", "smiles_heap.npy", "smiles_off.npy")}}


def use_guarded_prior_drawings(data: Path, prepared: Path, workers: int) -> dict:
    """Replace rejected database representatives with their exact guarded writer literals."""
    from scripts.bench.refit_writer_synth import load_arrays, open_plan, verify

    plan, binding = open_plan(prepared, require_drawing_audit=False)
    blocker = prepared / "graph-audit-blocked.json"
    audit = json.loads(blocker.read_text())
    if (Path(plan["data"]) != data or audit["writer_plan"] != binding or audit["graph"] != plan["graph"]
            or not audit["rejections"]):
        raise ValueError("the native graph exceptions do not belong to this guarded writer plan")
    errors = pl.read_parquet(verify(prepared / "graph-audit-rejected.parquet", audit["rejections"]["receipt"]))
    rows, original = load_arrays(prepared, ("rows", "graph"))
    ids = errors["prior_row"].to_numpy()
    loc = np.searchsorted(rows, ids)
    if (len(ids) != audit["rejections"]["rows"] or (loc >= len(rows)).any() or (loc[1:] <= loc[:-1]).any()
            or not np.array_equal(rows[loc], ids) or not np.array_equal(original[loc], errors["native_graph"].to_numpy())):
        raise ValueError("the graph exceptions do not address unique physical worklist rows")
    pack = WriterPack(prepared / "wpack2")
    literals = pl.Series("smiles", [pack.vocab.decode(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]) for r in ids])
    guard = candidate_guard(data, protection(data))
    status = exact_drawing_status(guard, literals, workers, audit=True)
    if literals.n_unique() != len(status) or status.filter(veto()).height:
        raise ValueError("one original prior spelling is itself unresolved or held and needs replanning")
    graphs = graph_cache(data / "cache")
    generation = graphs.generation()
    if generation != plan["graph"]["generation"]:
        raise ValueError("the writer's graph store changed before its guarded drawing substitutions")
    replacements = graphs.rows(literals, workers=workers, chunk=128).astype(np.uint32)
    columns = graphs.columns()
    ao, bo = columns["atom_off"], columns["bond_off"]
    if (replacements >= min(len(ao), len(bo)) - 1).any():
        raise ValueError("the substituted drawings did not commit to the bound graph generation")
    for prior, graph in zip(ids, replacements, strict=True):
        a, b = slice(ao[graph], ao[graph + 1]), slice(bo[graph], bo[graph + 1])
        record, _ = graph_record(columns["atom"][a], columns["bond"][b], columns["bond_feat"][b], pack.prior_formula[prior])
        if record is None:
            raise ValueError("a replacement drawing differs in formula or has unusable native fragments")
    effective = np.array(original)
    effective[loc] = replacements
    if np.unique(effective).size != len(effective):
        raise ValueError("replacement graphs require a new cross-drawing condition deduplication plan")
    path = prepared / "graph-overrides.npy"
    save_whole(path, np.column_stack((loc, original[loc], replacements)).astype(np.uint32))
    return audit | {"rejections": {}, "database_rejections": receipt.file_digest(blocker), "repaired_drawings": len(ids),
                    "overrides": receipt.file_digest(path), "replacement_source": receipt.file_digest(Path(__file__))}


def acquisition(inputs: Path, out: Path, ids: np.ndarray, role: np.ndarray, pack: WriterPack,
                rows: np.ndarray, graph: np.ndarray, slots: np.ndarray, fit_slots: np.ndarray) -> dict:
    """Draw from guarded Enveda-180 role-1 acquisitions and count unique native F input conditions."""
    spectra = SpectrumStore(inputs / "corpus/spectra_store")
    adducts = spectra.adducts
    train = ids[(role & ROLE_TRAIN) > 0]
    pool = train[(spectra.adduct_id[train] >= 0) & (spectra.lib_id[train] == LIB_INDEX[AS_LIB])
                 & (spectra.domain_id[train] == DOMAIN_INDEX[AS_DOMAIN])]
    pool = pool[np.abs(adducts.charge[spectra.adduct_id[pool]]) == 1]
    templates = int(pack.molecules["e180"].to_numpy()[pack.s_mol[(role & ROLE_TRAIN) > 0]].sum())
    if templates < TEMPLATE_WINDOW:
        raise ValueError("the guarded template pool cannot reproduce the native condition RNG stride")
    lines = adduct_lines(adducts)
    picks = draw_conditions([pool], [1.0], adducts.water[np.maximum(spectra.adduct_id, 0)],
                            pack.prior_formula[rows, I_O], 2, np.random.default_rng([SEED, 1]))
    adduct = spectra.adduct_id[picks].astype(np.int16)
    energy = spectra.ce[picks].astype(np.float32)
    mass = np.empty(len(rows), dtype=np.float64)
    for a in range(0, len(rows), 1 << 17):
        b = min(len(rows), a + (1 << 17))
        mass[a:b] = pack.prior_formula[rows[a:b]].astype(np.float64) @ ELEMENT_MASSES
    pmz = precursor_mz(lines, adduct, mass[:, None])
    identical = ((adduct[:, 0] == adduct[:, 1]) & (pmz[:, 0] == pmz[:, 1])
                 & np.all((energy[:, 0] == energy[:, 1]) | (np.isnan(energy[:, 0]) & np.isnan(energy[:, 1])), axis=1))
    fits = slots[rows].copy()
    duplicate = identical & fits.all(1)
    fits[duplicate, 1] = False
    out.mkdir()
    for name, val in (("rows", rows), ("graph", graph), ("cond_donor", picks.astype(np.uint32)), ("cond_adduct", adduct),
                      ("cond_energies", energy), ("cond_ce", energy[..., 0]), ("cond_pmz", pmz),
                      ("adduct_line", lines), ("selected", slots[rows]), ("simulate", fits)):
        np.save(out / f"{name}.npy", val)
    used = fit_slots[rows]
    return {"condition_donors": len(pool), "templates": templates, "selected_slots": int(slots.sum()),
            "within_drawing_duplicates": int(duplicate.sum()), "work_conditions": int(fits.sum()), "drawings": len(rows),
            "fit_drawings": int(used.any(1).sum()),
            "fit_work_conditions": int(used.sum() - (identical & used.all(1)).sum())}


def prepare(data: Path, out: Path, workers: int, scaffolds: Path | None = None) -> dict:
    """Stage and sign a CPU-only writer plan from public, guarded sources."""
    out.mkdir()
    source = bound(data / SOURCE, SOURCE_SHA)
    normalized = bound(data / NORMALIZED, NORMALIZED_SHA)
    packs = {name: WriterPack(data / "aligned" / name) for name in ("wpack", "wpack2")}
    held = protection(data)
    signatures = {name: receipt.file_digest(path) for name, path in guard_paths(data).items()}
    for panel in ("enveda-series", "np-series"):
        name = f"{panel}/processed-guard-v2/manifest.json"
        signatures[name] = receipt.file_digest(data / "bench" / name)
    signatures.update(held.descriptor)
    cohort = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()
    guard = candidate_guard(data, held)
    bad, first = prior_base(data, normalized, source, packs, held.keys, held.formula_vectors)
    first_count = int(bad.sum())
    structure = saved_scaffolds(scaffolds or out / "original-prior", source, data, guard, packs["wpack"], bad[:first],
                                cohort, workers)
    print(json.dumps({"native_prior_scaffolds": structure}), flush=True)
    pack = packs["wpack2"]
    ids, owners, role = guarded_scans(pack, held.owners, held.scans, held.scan_owners)
    appended = added_guard(data, guard, pack, bad, owners, first, workers)
    queries, selected, selection = guarded_selection(data, guard, pack, guarded_queries(pack, owners, role), workers)
    print(json.dumps({"guarded_s1": selection, "appended_prior": appended}), flush=True)
    support = full_support(data / "aligned/synth2/state.npy", len(bad)) & ~bad
    first_support = first_support_of(support, first)
    views = {}
    for name, p in packs.items():
        check = guarded_scans(p, held.owners, held.scans, held.scan_owners)
        if not all(np.array_equal(x, y) for x, y in zip(check, (ids, owners, role), strict=True)):
            raise ValueError("the legacy measured packs do not share physical acquisition roles")
        views[name] = fit_view(p.path, data / "aligned/cands_s1", out / name, role, queries, selected, owners,
                               bad[:len(p.prior_np)], cohort)
        p.s_role, p.queries = role, queries
    eligibility = {"wpack": first_support, "wpack2": support}
    for name, val in eligibility.items():
        np.save(out / f"{name}_eligible.npy", val)
    slots = np.zeros((len(bad), 2), dtype=bool)
    fit_slots = np.zeros_like(slots)
    phases = {}
    counts = spectra_counts(pack)[:WriterConfig().spectra + 1]
    counts /= counts.sum()
    prior = np.zeros(len(bad), dtype=bool)
    for phase in PHASES:
        p, eligible = packs[phase.pack], eligibility[phase.pack]
        share = bucket_shares(p)
        requested, counts_phase = phase_work(phase, p, eligible, share)
        counts_phase["condition_draws"] = condition_draws(phase, eligible, p, counts_phase["exclusive_horizon"], share,
                                                         counts, slots, fit_slots)
        counts_phase["bucket_shares"] = share.tolist()
        prior[:len(requested)] |= requested
        phases[phase.name] = counts_phase
    if not np.array_equal(prior, slots.any(1)):
        raise ValueError("condition planning lost a native sampled drawing")
    rows = np.flatnonzero(prior).astype(np.uint32)
    graph = map_graphs(data, source, first, rows)
    forward = acquisition(data, out / "acquisition", ids, role, pack, rows, graph, slots, fit_slots)
    native_graph = graph_cache(data / "cache")
    graph_origin = {"path": str(native_graph.root), "generation": native_graph.generation(),
                    "database": receipt.file_digest(native_graph.root / "database.json")}
    assets = (source, normalized, data / "aligned/wpack2/prior_added.parquet", data / "aligned/synth2/state.npy",
              data / "corpus/spectra_store/ce.npy", data / "corpus/spectra_store/adducts.txt",
              data / "e2s/isomers/db_to_row.npy", data / "aligned/synth2/build.json")
    return {"format": 1, "data": str(data), "cohort_sha256": cohort, "guard": signatures,
            "inputs": {str(p.relative_to(data)): receipt.file_digest(p) for p in assets},
            "source": {str(p): receipt.file_digest(p) for p in (Path(__file__), Path(sys.modules[structure_chunk.__module__].__file__))},
            "views": views, "graph": graph_origin, "selection": selection, "structures": structure | appended | {"key_formula_veto": first_count,
            "total_prior_veto": int(bad.sum())}, "phases": phases, "forward": forward,
            "assets": {str(p.relative_to(out)): receipt.file_digest(p) for p in
                       (*out.glob("*_eligible.npy"), *(out / "acquisition").glob("*.npy"))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--price-scaffolds", action="store_true", help="price the actual classifier on every 64th prior row")
    parser.add_argument("--scaffolds", type=Path, help="reuse the exact original-prior checkpoint from an interrupted plan")
    parser.add_argument("--audit-graphs", action="store_true", help="verify the actual F drawings in an existing plan")
    parser.add_argument("--repair-graphs", action="store_true", help="use verified legal prior spellings for DB-only exceptions")
    args = parser.parse_args()
    with usage.Scope(whole=True) as scope:
        data = args.data.resolve()
        if args.repair_graphs:
            report = use_guarded_prior_drawings(data, args.out.resolve(), args.workers)
        elif args.audit_graphs:
            report = audit_graph_drawings(data, args.out.resolve(), args.workers)
        elif args.price_scaffolds:
            args.out.mkdir()
            held = protection(data)
            guard = candidate_guard(data, held)
            packs = {name: WriterPack(data / "aligned" / name) for name in ("wpack", "wpack2")}
            source = bound(data / SOURCE, SOURCE_SHA)
            mask, first = prior_base(data, bound(data / NORMALIZED, NORMALIZED_SHA), source, packs, held.keys,
                                     held.formula_vectors)
            report = original_scaffolds(source, data, guard, packs["wpack"], mask[:first], args.workers, stride=64)
        else:
            report = prepare(data, args.out.resolve(), args.workers, args.scaffolds and args.scaffolds.resolve())
    report["scope"] = scope.report()
    name = "manifest.json"
    if args.audit_graphs or args.repair_graphs:
        name = "graph-audit-blocked.json" if report["rejections"] else "graph-guard.json"
    receipt.write(args.out / name, report)
    print(json.dumps(report, indent=2))
    if args.audit_graphs and report["rejections"]:
        raise SystemExit("the graph audit found unresolved or forbidden native F drawings")


if __name__ == "__main__":
    main()
