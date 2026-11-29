"""Bind signed V4 offer tapes to exact packed three-cut drawings."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import disk, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedStore, append_records, pack_store
from casmi.molstore import MAX_FRAGMENTS, MolStore, _columns, mol_cache
from casmi.specworld.data import check_unsealed
from casmi.structure.graph import clipped, graph_cache
from scripts.specworld.fragment_reader_roster import POOLS, open_fold, open_near_first
from scripts.specworld.lattice_batches import ordered_map
from scripts.specworld.pack_fragment_reader_overflow import (
    FORMAT as OVERFLOW_FORMAT,
)
from scripts.specworld.pack_fragment_reader_overflow import (
    ROSTER_ROOT,
    exact_record,
    sealed_roster_fold,
)
from scripts.specworld.pack_fragment_reader_overflow import (
    prepare as prepare_overflow,
)
from scripts.specworld.physics_data import open_signed_fit

FORMAT = "casmi-specreader-frag-quarter-drawings-v1"
FULL_FORMAT = "casmi-specreader-frag-v4-drawings-v1"
NEAR_FORMAT = "casmi-specreader-frag-near-first-drawings-v1"
DEFAULT_OVERFLOW = Path("data/tmp/specreader_frag_20261128/fold0-overflow")
QUARTER_BANK = Path("data/tmp/specreader_frag_quarter_20261128/drawings")
PROPOSAL_REPAIRS = "proposal-repairs.parquet"
ARRAYS = {
    "qids": np.int64,
    "truth_rows": np.int64,
    "offsets": np.int64,
    "proposal_rows": np.int64,
    "flags": np.uint8,
    "proposal_keys": np.dtype("S14"),
    "proposal_positions": np.int64,
}


@dataclass(frozen=True)
class PreparedDrawings:
    store: PackedStore
    qids: np.ndarray
    truth_rows: np.ndarray
    offsets: np.ndarray
    proposal_rows: np.ndarray
    flags: np.ndarray
    proposal_ranks: np.ndarray | None
    proposal_keys: np.ndarray
    proposal_positions: np.ndarray
    binding: dict


@dataclass(frozen=True)
class RepairedDrawings:
    store: PackedStore
    rows: pl.DataFrame
    binding: dict


def choose_proposals(negatives: pl.DataFrame, per_source: tuple[int, int, int]) -> pl.DataFrame:
    """Take source-local proposals and return their union in canonical owner/key order."""
    if any(n < 2 for n in per_source):
        raise ValueError("the rotating pool needs at least two positions per available source")
    order = negatives.select("qid", "source_flags", "catalogue_rank", "writer_rank", "edit_moves")
    order = order.with_row_index("position")
    lanes = []
    ranks = ("catalogue_rank", "writer_rank", "edit_moves")
    for index, ((source, bit), limit, rank) in enumerate(zip(POOLS.items(), per_source, ranks, strict=True)):
        lane = order.filter((pl.col("source_flags") & bit) != 0)
        if lane[rank].null_count():
            raise ValueError(f"sealed {source} proposal has no source-native rank")
        priority = pl.col(rank).cast(pl.Int32)
        if index == 0:
            head = (limit + 1) // 2
            priority = (pl.when(priority <= head).then(priority)
                        .when(priority > 32).then(priority - 32 + head)
                        .otherwise(priority + 40))
        lanes.append(lane.group_by("qid").agg(
            pl.col("position").sort_by(priority, "position").head(limit),
        )["position"].explode(empty_as_null=False).to_numpy())
    keep = np.unique(np.concatenate(lanes))
    return negatives[keep].with_columns(position=pl.Series(keep))


def load_truth_repairs(path: Path, packed_rows, fold: int = 0) -> tuple[PackedStore, dict[int, int], dict]:
    stamp = check_unsealed(path / "manifest.json")
    manifest = json.loads(stamp.read_text())
    if (manifest["format"] != OVERFLOW_FORMAT or manifest["fold"] != fold
            or manifest["fit"]["packed_rows"] != packed_rows):
        raise ValueError("the exact repair artifact uses a different truth row space")
    packed = check_unsealed(path / "packed")
    for name, wanted in manifest["packed"].items():
        if not receipt.matches_file_identity(check_unsealed(packed / name), wanted):
            raise ValueError(f"the sealed truth repair changed: {name}")
    bridge = pl.read_parquet(require_digest(check_unsealed(path / "row-map.parquet"), manifest["row_map"]))
    store = PackedStore(packed)
    if len(bridge) != len(store) or bridge["row"].n_unique() != len(store) or np.any(store.status):
        raise ValueError("bad exact truth repair mapping")
    return store, dict(bridge.iter_rows()), receipt.file_digest(stamp)


def previous_repairs(bank: Path, roster_root: Path, fold: int, packed_rows) -> RepairedDrawings:
    """Read the exact overflow records already present in a sealed drawing bank."""
    bank = check_unsealed(bank)
    manifest = json.loads((bank / "manifest.json").read_text())
    roster = check_unsealed(roster_root / f"fold-{fold}")
    sealed, _ = sealed_roster_fold(roster, fold)
    if (manifest["inputs"]["roster"]["manifest"] != sealed["parts"][fold]["manifest"]
            or manifest["inputs"]["signed_fit"]["packed_rows"] != packed_rows):
        raise ValueError("the previous drawing bank uses different signed V4 inputs")
    data = open_drawings(bank, fold=fold)
    if PROPOSAL_REPAIRS in manifest["outputs"]:
        paths = manifest["outputs"]
        rows = pl.read_parquet(require_digest(check_unsealed(bank / PROPOSAL_REPAIRS), paths[PROPOSAL_REPAIRS]))
    elif fold == 0:
        # The existing quarter bank sealed proposal positions before it had a
        # separate repair bridge. Project its archived keys and exact drawings.
        large = np.diff(data.store.frag_off)[data.proposal_rows] > MAX_FRAGMENTS
        wanted = pl.DataFrame({"position": data.proposal_positions[large], "row": data.proposal_rows[large],
                               "metric_key": data.proposal_keys[large].astype("U14")})
        path = check_unsealed(roster / "negatives.parquet")
        require_digest(path, sealed["inputs"][str(path)])
        selected = (pl.scan_parquet(path).with_row_index("position").select(
            pl.col("position").cast(pl.Int64), "smiles", "metric_key",
        ).join(wanted.lazy(), on=["position", "metric_key"], how="inner").collect(engine="streaming"))
        if len(selected) != len(wanted):
            raise ValueError("the quarter bank's exact proposal offsets disagree with its sealed roster")
        rows = selected.select("smiles", "row").unique()
    else:
        raise ValueError("a full-data drawing bank must release its exact proposal repair map")
    order = rows["row"].to_numpy()
    if (rows["smiles"].n_unique() != len(rows) or (order < 0).any() or (order >= len(data.store)).any()
            or (np.diff(data.store.frag_off)[order] <= MAX_FRAGMENTS).any()):
        raise ValueError("the sealed repair bridge contains ambiguous or incomplete drawing rows")
    return RepairedDrawings(data.store, rows, data.binding)


def native_drawings(native: PackedStore, names: pl.Series) -> tuple[np.ndarray, dict]:
    """Recover exact SMILES matches against existing kmine2 geometry."""
    paths = [check_unsealed(native.path.parent / name) for name in ("smiles.parquet", "pool.parquet")]
    candidates = pl.concat([pl.scan_parquet(p).select("smiles", "row") for p in paths])
    wanted = names.to_frame().lazy()
    matches = (candidates.filter(pl.col("row").is_between(0, len(native) - 1))
               .join(wanted, on="smiles", how="semi").unique().collect(engine="streaming"))
    status = native.status[matches["row"].to_numpy()]
    matches = (matches.with_columns(status=pl.Series(status)).sort("status", "row")
               .unique("smiles", keep="first").select("smiles", "row"))
    rows = names.to_frame().join(matches, on="smiles", how="left", maintain_order="left")["row"]
    return rows.fill_null(-1).to_numpy(), {str(path): receipt.file_digest(path) for path in paths}


def exact_proposal_repairs(path: Path, names: pl.Series, stores: list[MolStore], refs: np.ndarray, workers: int):
    """Re-enumerate only drawn candidates whose cached geometry used fewer cuts."""
    cache = graph_cache()
    graph_rows = cache.rows(names, workers=workers)
    graphs = cache.columns()

    def build_one(index):
        graph = graph_rows[index]
        a, b = graphs["atom_off"][graph:graph + 2]
        u, v = graphs["bond_off"][graph:graph + 2]
        atom, bond, bond_feat = graphs["atom"][a:b], graphs["bond"][u:v], graphs["bond_feat"][u:v]
        source, row = refs[index]
        store = stores[source]
        if store.status[row] == 1:
            old_bond, old_feat = store.bond_arrays(row)
            if (not np.array_equal(store.atoms(row), clipped(atom)) or not np.array_equal(old_bond, bond)
                    or not np.array_equal(old_feat, bond_feat)):
                raise ValueError("proposal repair changed the original drawing's atom or bond indexing")
        return _columns([exact_record(atom, bond, bond_feat)])

    pack_store([], path, threads=1)
    append_records(path, ordered_map(build_one, range(len(names)), workers), batch=32 << 20, threads=workers)
    return PackedStore(path), {"root": str(cache.root.resolve()), "generation": cache.generation(), "rows": len(names)}


def build(out: Path, roster_path: Path, overflow_path: Path, per_source: tuple[int, int, int], *,
          fold: int = 0, reuse: tuple[Path, ...] = (), near_first: tuple[int, int] | None = None) -> dict:
    """Pack one fold's truths and admitted proposals with exact three-cut geometry.

    Proposal drawings already repaired in a sealed `reuse` bank are copied, not re-enumerated. `near_first`
    (depth, validation depth) takes Arm B's near-first rivals instead of the bounded per-source challengers.
    """
    workers = min(8, grant())
    signed = open_signed_fit(read_peak_features=False)
    native = PackedStore(signed.packed)
    roster = open_fold(Path("data"), roster_path, fold)
    owners = roster.owners.select("qid", "truth_key").join(
        signed.members.select(qid="mol_id", row="row", key="key"), on="qid", how="left", validate="1:1",
        maintain_order="left",
    )
    if owners["row"].null_count() or not owners["key"].equals(owners["truth_key"].rename("key")):
        raise ValueError("the proposal roster and exact V4 truth drawing identities disagree")
    qids, truth_native = owners["qid"].to_numpy(), owners["row"].to_numpy()
    repair, truth_bridge, truth_seal = load_truth_repairs(overflow_path, signed.binding["packed_rows"], fold)
    truth_ref = np.column_stack((np.zeros(len(owners), np.int64), truth_native))
    for i in np.flatnonzero(native.status[truth_native]):
        truth_ref[i] = 1, truth_bridge[int(truth_native[i])]

    if near_first is None:
        selected = choose_proposals(roster.negatives, per_source)
        roster_binding, offered, near_binding = roster.binding, len(roster.negatives), None
    else:
        selected, near_binding = open_near_first(Path("data"), fold, *near_first)
        if not np.array_equal(selected["qid"].unique().sort().to_numpy(), qids):
            raise ValueError("near-first rivals do not cover exactly the signed fold owners")
        roster_binding, offered = roster.binding, int(selected.height)
    del roster
    names = selected["smiles"].unique().sort()
    matched, native_binding = native_drawings(native, names)
    cache = mol_cache()
    generation = cache.generation()
    missing = np.flatnonzero(matched < 0)
    print(f"Admitted {len(selected):,} proposal cells across {len(names):,} distinct drawings; "
          f"{len(names) - len(missing):,} reuse kmine2 rows", flush=True)
    cache_rows = cache.rows(names.gather(missing), workers=workers) if len(missing) else np.empty(0, np.int64)
    cached = MolStore(cache)
    if cache.generation() != generation or (cache_rows < 0).any():
        raise ValueError("the shared molecule cache changed row space during resolution")

    stores = [native, repair, cached]
    candidates = np.column_stack((np.zeros(len(names), np.int64), matched))
    candidates[missing, 0] = 2
    candidates[missing, 1] = cache_rows
    status = np.empty(len(names), np.int8)
    for source, store in enumerate(stores):
        where = candidates[:, 0] == source
        status[where] = store.status[candidates[where, 1]]
    for i in np.flatnonzero((candidates[:, 0] == 0) & (status != 0)):
        replacement = truth_bridge.get(int(candidates[i, 1]))
        if replacement is not None:
            candidates[i] = 1, replacement
            status[i] = 0

    data = selected.select("qid", "source_flags", "metric_key", "position", "smiles",
                           *(["rank"] if near_first is not None else []))
    lookup = names.to_frame().with_row_index("drawing")
    data = data.join(lookup, on="smiles", how="left", validate="m:1", maintain_order="left")
    reused = []
    for bank in reuse:
        bank_fold = json.loads(check_unsealed(bank / "manifest.json").read_text())["fold"]
        previous = previous_repairs(bank, roster_path.parent, bank_fold, signed.binding["packed_rows"])
        hit = lookup.join(previous.rows, on="smiles", how="inner")
        hit = hit.filter(pl.Series(status[hit["drawing"].to_numpy()] != 0))
        if len(hit):
            at = hit["drawing"].to_numpy()
            candidates[at] = np.column_stack((np.full(len(at), len(stores)), hit["row"].to_numpy()))
            status[at] = 0
            stores.append(previous.store)
        reused.append({"bank": previous.binding, "drawings": len(hit)})
    refs, inverse = np.unique(np.concatenate((truth_ref, candidates)), axis=0, return_inverse=True)
    repaired = np.flatnonzero(status != 0)
    print(f"Fold {fold} uses {len(owners):,} owners, {len(selected):,} proposal cells, "
          f"{len(names):,} unique proposal drawings, {len(missing):,} cache lookups, "
          f"{sum(r['drawings'] for r in reused):,} reused and {len(repaired):,} new repairs", flush=True)

    disk.mkdir_uncompressed(out)
    packed = out / "packed"
    with TemporaryDirectory(prefix=".overflow-", dir=out) as work:
        overflow_binding = None
        if len(repaired):
            exact, overflow_binding = exact_proposal_repairs(
                Path(work), names.gather(repaired), stores, candidates[repaired], workers,
            )
            destination = inverse[len(owners) + repaired]
            refs[destination, 0] = len(stores)
            refs[destination, 1] = np.arange(len(repaired))
            stores.append(exact)
        pack_store([(stores[source], int(row)) for source, row in refs], packed, threads=workers)

    store = PackedStore(packed)
    truth_rows, row_of_drawing = np.split(inverse, [len(owners)])
    proposal_rows = row_of_drawing[data["drawing"].to_numpy()]
    counts = data.group_by("qid").len().sort("qid")
    if not np.array_equal(counts["qid"].to_numpy(), qids):
        raise ValueError("proposal selection lost a signed owner or owner ordering")
    counts = counts["len"].to_numpy()
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    if (len(store) != len(refs) or np.any(store.status) or
            not np.array_equal(np.repeat(qids, counts), data["qid"].to_numpy())):
        raise ValueError("the local packed drawings do not describe the admitted fold")
    formulas = store.formula_counts()[store.formula_off[1:] - 1]
    if not np.array_equal(formulas[proposal_rows], np.repeat(formulas[truth_rows], counts, axis=0)):
        raise ValueError("the candidate's exact packed neutral formula differs from its owner's")
    table = {
        "qids": qids, "truth_rows": truth_rows, "offsets": offsets, "proposal_rows": proposal_rows,
        "flags": data["source_flags"].to_numpy(), "proposal_keys": data["metric_key"].to_numpy(),
        "proposal_positions": data["position"].to_numpy(),
    }
    if near_first is not None:
        table["proposal_ranks"] = data["rank"].to_numpy()
    outputs = {}
    for name, array in table.items():
        dest = out / f"{name}.npy"
        np.save(dest, np.asarray(array, dtype=ARRAYS.get(name, np.int16)), allow_pickle=False)
        outputs[dest.name] = receipt.file_digest(dest)
    # Release every exact proposal repair, reused or new, so a later fold copies it.
    exact = (candidates[:, 0] >= 3) | np.isin(np.arange(len(names)), repaired)
    exact &= np.diff(store.frag_off)[row_of_drawing] > MAX_FRAGMENTS
    bridge = pl.DataFrame({"smiles": names.filter(pl.Series(exact)), "row": row_of_drawing[exact].astype(np.int64)})
    bridge.write_parquet(out / PROPOSAL_REPAIRS)
    outputs[PROPOSAL_REPAIRS] = receipt.file_digest(out / PROPOSAL_REPAIRS)
    flags = table["flags"]
    return {
        "format": NEAR_FORMAT if near_first is not None else FORMAT if fold == 0 and not reuse else FULL_FORMAT,
        "near_first": near_binding, "fold": fold, "reused_repairs": reused, "owners": len(owners), "offered": offered, "proposals": len(data),
        "drawings": len(store), "unrepaired": 0, "right_acquisitions": int(signed.members.filter(
            pl.col("mol_id").is_in(owners["qid"].implode()),
        ).select(pl.col("spectra").list.len().sum()).item()),
        "per_source": dict(zip(POOLS, per_source, strict=True)),
        "selected_source_rows": {name: int(np.count_nonzero(flags & bit)) for name, bit in POOLS.items()},
        "inputs": {
            "roster": roster_binding, "signed_fit": signed.binding, "truth_repairs": truth_seal,
            "native_drawing_maps": native_binding, "proposal_repairs": overflow_binding,
            "shared_cache": {"root": str(cache.root.resolve()), "generation": generation, "rows": len(missing)},
        },
        "outputs": outputs, "packed": {p.name: receipt.file_identity(p) for p in packed.iterdir()},
        "packed_bytes": sum(p.stat().st_size for p in packed.iterdir()),
        "source": receipt.file_digest(Path(__file__)),
    }


def open_drawings(directory: Path, *, fold: int | None = None) -> PreparedDrawings:
    """Open the sealed array view used by the live native loader."""
    path = check_unsealed(directory / "manifest.json")
    info = json.loads(path.read_text())
    if (info["format"] not in (FORMAT, FULL_FORMAT, NEAR_FORMAT) or info["format"] == FORMAT and info["fold"] != 0
            or info["fold"] not in range(4) or fold is not None and info["fold"] != fold):
        raise ValueError("invalid fragment reader training drawings")
    packed = check_unsealed(directory / "packed")
    for name, identity in info["packed"].items():
        if not receipt.matches_file_identity(check_unsealed(packed / name), identity):
            raise ValueError(f"packed training drawing changed: {name}")
    arrays = {}
    for name, dtype in ARRAYS.items():
        key = f"{name}.npy"
        file = require_digest(check_unsealed(directory / key), info["outputs"][key])
        # Roster columns are a few MB and read per owner on every tile: hold them, not their maps.
        arrays[name] = np.load(file, allow_pickle=False)
        arrays[name].flags.writeable = False
        if arrays[name].dtype != np.dtype(dtype) or arrays[name].ndim != 1:
            raise ValueError(f"invalid drawing roster column: {name}")
    ranks = None
    if info["format"] == NEAR_FORMAT:
        ranks = np.load(require_digest(check_unsealed(directory / "proposal_ranks.npy"),
                                       info["outputs"]["proposal_ranks.npy"]), allow_pickle=False)
        ranks.flags.writeable = False
    owners, rivals = info["owners"], info["proposals"]
    offsets, qids = arrays["offsets"], arrays["qids"]
    store = PackedStore(packed)
    if (len(store) != info["drawings"] or np.any(store.status)
            or len(qids) != owners or (np.diff(qids) <= 0).any()
            or len(offsets) != owners + 1 or offsets[0] != 0 or offsets[-1] != rivals
            or (np.diff(offsets) <= 0).any() or not np.all((arrays["flags"] > 0) & (arrays["flags"] <= 7))
            or any(len(arrays[name]) != rivals for name in ("flags", "proposal_keys", "proposal_positions"))
            or ranks is not None and (len(ranks) != rivals or ranks.dtype != np.int16 or (ranks < 0).any())
            or len(arrays["truth_rows"]) != owners or len(arrays["proposal_rows"]) != rivals
            or any((arrays[name] < 0).any() or (arrays[name] >= len(store)).any()
                   for name in ("truth_rows", "proposal_rows"))):
        raise ValueError("sealed drawing rows do not describe the fold proposal ranges")
    return PreparedDrawings(store=store, binding=receipt.file_digest(path), proposal_ranks=ranks, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--roster-root", type=Path, default=ROSTER_ROOT)
    parser.add_argument("--overflow", type=Path,
                        help="sealed truth repairs for the fold; built beside OUT when absent (fold 0: the quarter's)")
    parser.add_argument("--reuse", type=Path, nargs="*", default=None,
                        help="sealed banks whose exact proposal repairs are copied (default: the quarter bank)")
    parser.add_argument("--per-source", type=int, nargs=3, default=(4, 4, 3), metavar=("CATALOGUE", "WRITER", "EDITS"))
    parser.add_argument("--near-first", type=int, nargs=2, metavar=("DEPTH", "VALIDATION_DEPTH"),
                        help="take Arm B's nearest rivals per owner instead of per-source challengers")
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    roster = check_unsealed(args.roster_root / f"fold-{args.fold}")
    overflow = args.overflow or (DEFAULT_OVERFLOW if args.fold == 0 else out.parent / f"fold{args.fold}-overflow")
    if not overflow.exists():
        prepare_overflow(overflow, fold=args.fold, roster_root=args.roster_root)
    reuse = tuple(map(check_unsealed, (() if args.fold == 0 else (QUARTER_BANK,)) if args.reuse is None else args.reuse))
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "drawings"
        result = build(stage, roster, check_unsealed(overflow), tuple(args.per_source), fold=args.fold, reuse=reuse,
                       near_first=None if args.near_first is None else tuple(args.near_first))
        receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
        open_drawings(stage, fold=args.fold)
        stage.rename(out)


if __name__ == "__main__":
    main()
