"""Read guarded physical Iso-RAG analogs for a formula-exact clean-z edit audit."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.analog_ctx.alignment import align_peaks, exclusive_pairs
from casmi.analogs import TOL_DA, _clean
from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.forward.refit import selection_copy_mask
from casmi.isoformer.library import PEAK_FIELDS
from casmi.spectra import SpectrumStore

POOLS = ("z_np", "z_other")
WIDTH = 4
JOINT = Path("tmp/simdata_20261124/guard-v2/manifest.json")
ATLAS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
STORE_ROLES = {"query_store": Path("corpus/spectra_store"), "reference_store": Path("library/spectra_store")}
READ_FILES = ("meta.parquet", "adducts.txt", "peak_off.npy", "mz.npy", "intensity.npy")


@dataclass(frozen=True, slots=True)
class ShiftQuery:
    qid: int
    pool: str
    formula: str
    spectra: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PeakPairs:
    query_mz: np.ndarray
    donor_mz: np.ndarray
    weight: np.ndarray

    def __len__(self) -> int:
        return len(self.weight)


@dataclass(frozen=True, slots=True)
class ShiftDonor:
    qid: int
    rank: int
    mol_id: int
    metric_key: str
    smiles: str
    formula: str
    query_row: int
    ref_row: int
    sim: float
    formula_delta: float
    measured_delta: float
    query_adduct: str
    ref_adduct: str
    query_precursor: float
    ref_precursor: float
    compatible: bool
    direct: PeakPairs
    shifted: PeakPairs
    generic_loss_count: int
    generic_loss_only_count: int


@dataclass(frozen=True, slots=True)
class ShiftInputs:
    queries: tuple[ShiftQuery, ...]
    donors: dict[int, tuple[ShiftDonor, ...]]
    binding: dict


def signed(path: Path, stamp: dict) -> Path:
    return require_digest(path, {name: stamp[name] for name in ("bytes", "sha256")})


def shift_pairs(query: np.ndarray, donor: np.ndarray, delta: float, measured_delta: float,
                query_adduct: str, donor_adduct: str) -> tuple[bool, PeakPairs, PeakPairs]:
    """Match strictly comparable monomers and separate exclusive direct and exact shifts."""
    q_ion, d_ion = parse_adduct(query_adduct), parse_adduct(donor_adduct)
    compatible = bool(q_ion and d_ion and q_ion.n_mol == d_ion.n_mol == 1 and abs(q_ion.charge) == 1
                      and q_ion.charge == d_ion.charge and q_ion.delta == d_ion.delta
                      and np.isfinite(delta) and abs(measured_delta - delta) <= TOL_DA)
    qi = di = np.empty(0, np.int32)
    which = np.empty(0, bool)
    if compatible:
        if abs(delta) > 2 * TOL_DA:
            qi, di, which = exclusive_pairs(query[:, 0], donor[:, 0], delta)
        else:
            forward = align_peaks(query[:, 0], donor[:, 0], None, None).donor[:, 0]
            reverse = align_peaks(donor[:, 0], query[:, 0], None, None).donor[:, 0]
            qi = np.flatnonzero(forward >= 0)
            qi = qi[reverse[forward[qi]] == qi]
            di = forward[qi]
            which = np.zeros(len(qi), bool)
    weight = np.sqrt(query[qi, 1] * donor[di, 1])
    direct, shifted = (PeakPairs(query[qi[mask], 0], donor[di[mask], 0], weight[mask]) for mask in (~which, which))
    return compatible, direct, shifted


def generic_counts(keys: np.ndarray, peaks: np.ndarray, valid: np.ndarray, direct: np.ndarray) -> dict:
    """Count the signed Iso-RAG raw neutral-loss channel by bag, acquisition and donor slot."""
    if (keys.shape != (len(peaks), 3) or peaks.shape != (len(keys), WIDTH, len(PEAK_FIELDS))
            or valid.shape != (len(keys), WIDTH) or direct.shape != valid.shape
            or np.any(keys < 0) or len(np.unique(keys, axis=0)) != len(keys)):
        raise ValueError("The signed Iso-RAG peak keys and channels disagree")
    on = peaks[..., PEAK_FIELDS.index("neutral_loss_sqrt_i")] > 0
    expected_direct = peaks[..., PEAK_FIELDS.index("direct_sqrt_i")] > 0
    if np.any(on & ~valid) or not np.array_equal(expected_direct & valid, direct):
        raise ValueError("The Iso-RAG mask differs from its signed peak channels")
    result = {}
    if len(keys):
        split = np.flatnonzero(np.r_[True, np.any(keys[1:, :2] != keys[:-1, :2], axis=1)])
        losses, alone = (np.add.reduceat(mask.astype(np.int32), split, axis=0) for mask in (on, on & ~direct))
        for (bag, scan), both, only in zip(keys[split, :2], losses, alone, strict=True):
            if (int(bag), int(scan)) in result:
                raise ValueError("Iso-RAG peak keys are not contiguous by physical acquisition")
            result[int(bag), int(scan)] = tuple(zip(map(int, both), map(int, only), strict=True))
    return result


def verify_bags(bags: pl.DataFrame, queries: pl.DataFrame, owners: np.ndarray) -> None:
    if bags["bag_id"].n_unique() != len(bags) or not (bags["bag_id"] == bags["qid"]).all():
        raise ValueError("Iso-RAG needs the original clean-z query ID as its bag key")
    if bags.join(queries.select("qid", "spectra"), on=["qid", "spectra"], how="anti").height:
        raise ValueError("Iso-RAG changed the signed ordered query acquisitions")
    for qid, rows in queries.select("qid", "spectra").iter_rows():
        if (rows is None or len(rows) != len(set(rows)) or any(r is None or not 0 <= r < len(owners) for r in rows)
                or (rows and not np.all(owners[rows] == qid))):
            raise ValueError("A clean-z acquisition does not address the signed corpus query owner")


def verify_donors(donors: pl.DataFrame, bags: pl.DataFrame, original: pl.DataFrame, atlas: pl.DataFrame,
                  ref_owners: np.ndarray, blocked_rows: np.ndarray, blocked_keys: pl.Series) -> pl.DataFrame:
    """Validate signed rank/key/physical identity and bind reference drawings to donor rows."""
    if (any(donors.null_count().row(0)) or donors["exact_eligible"].any()
            or donors.select("bag_id", "key").is_duplicated().any()
            or donors.select("bag_id", "lib_row").is_duplicated().any()
            or not donors["key"].str.contains(r"^[A-Z]{14}$").all()
            or not donors["sim"].is_finite().all()):
        raise ValueError("Iso-RAG donor ledger has invalid or exact-identity entries")
    donors = donors.rename({"bag_id": "qid"}).sort("qid", "rank")
    ranks = donors["rank"].to_numpy()
    desired = donors.select(pl.col("rank").cum_count().over("qid") - 1).to_series().to_numpy()
    if (ranks >= WIDTH).any() or not np.array_equal(ranks, desired):
        raise ValueError("Iso-RAG donor ranks are not contiguous within each query")
    at = donors["lib_row"].to_numpy()
    if (len(at) and ((at < 0).any() or (at >= len(ref_owners)).any())) or blocked_rows[at].any():
        raise ValueError("An Iso-RAG reference crosses the physical copy embargo")
    if donors["key"].is_in(blocked_keys.implode()).any():
        raise ValueError("An Iso-RAG reference crosses the held metric-key embargo")
    joined = donors.join(bags.select("qid", "spectra"), on="qid", how="left", validate="m:1", maintain_order="left")
    if not joined.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item():
        raise ValueError("An Iso-RAG donor points at a different physical query acquisition")
    joined = (joined.with_columns(pl.Series("mol_id", ref_owners[at].astype(np.int64)))
              .join(atlas, on=["mol_id", "key", "formula"], how="left", validate="m:1", maintain_order="left"))
    if joined["smiles"].null_count():
        raise ValueError("An Iso-RAG donor differs from its signed reference owner or formula")
    identity = ["qid", "query_row", "lib_row", "mol_id", "key", "formula", "smiles", "sim"]
    origin = original.select(*identity, c3_rank=pl.col("rank"))
    joined = joined.join(origin, on=identity, how="left", validate="1:1", maintain_order="left")
    if joined["c3_rank"].null_count() or joined.filter(pl.col("c3_rank").diff().over("qid") <= 0).height:
        raise ValueError("Iso-RAG donor order differs from the signed candidate-blind C3 search")
    return joined.drop("spectra", "c3_rank")


def shard_input(iso: Path, stage: Path, name: str, stamp: dict, c3_query: dict, donor_receipt: dict,
                ref_stamp: dict, stores: dict) -> tuple[pl.DataFrame, pl.DataFrame, dict, dict]:
    source = stage / name / "input.json"
    meta = read_json(signed(source, stamp))
    if (meta["format"] != "iso-rag-input-v1" or meta["parents"]["c3_acquisitions"] != c3_query
            or meta["parents"]["donor_receipt"] != donor_receipt
            or meta["tables"]["reference_structures"]["digest"] != ref_stamp
            or {role: meta["stores"][role] for role in STORE_ROLES} != stores):
        raise ValueError(f"Iso-RAG shard {name} differs from its parent donor or spectrum receipt")
    side = iso / "clean-z-sidecars" / name
    side_path = side / "manifest.json"
    side_meta = read_json(side_path)
    if (side_meta["format"] != "iso-rag-sidecar-v1" or side_meta["width"] != WIDTH
            or side_meta["inputs"]["origin"] != stamp
            or any(side_meta["inputs"][f"{role}.parquet"] != meta["tables"][role]["digest"]
                   for role in ("bags", "donors", "reference_structures"))):
        raise ValueError(f"Iso-RAG generic peaks for {name} bind a different donor roster")
    arrays = [np.load(signed(side / file, side_meta["outputs"][file]), mmap_mode="r", allow_pickle=False)
              for file in ("peak_keys.npy", "peak.npy", "peak_valid.npy", "direct.npy")]
    bags, donors = (pl.read_parquet(signed(stage / name / table["path"], table["digest"]))
                    for table in (meta["tables"]["bags"], meta["tables"]["donors"]))
    if len(arrays[0]):
        scan = pl.DataFrame(arrays[0][:, :2], schema=["bag_id", "query_row"], orient="row").unique()
        allowed = bags.select(pl.col("bag_id").cast(pl.Int64), "spectra").explode("spectra", empty_as_null=False)
        if scan.join(allowed.rename({"spectra": "query_row"}), on=["bag_id", "query_row"], how="anti").height:
            raise ValueError("Iso-RAG generic alignment contains an unknown physical acquisition")
    sources = {"input": stamp, "sidecar": receipt.file_digest(side_path)}
    return bags.cast({"qid": pl.Int64, "bag_id": pl.Int64}), donors.cast({"bag_id": pl.Int64}), generic_counts(*arrays), sources


@lru_cache(maxsize=4096)
def exact_mass(formula: str) -> float:
    return formula_mass(parse_formula(formula))


def read_shift_inputs(data: Path, c3: Path, iso: Path, pools: tuple[str, ...] = POOLS) -> ShiftInputs:
    """Load physical evidence for the full clean-z roster without opening truth labels."""
    if not pools or len(pools) != len(set(pools)) or not set(pools).issubset(POOLS):
        raise ValueError("Select distinct signed clean-z pools")
    release = c3 / "manifest.json" if c3.is_dir() else c3
    if release.name == "manifest.json":
        c3_path = release.parent / "panels.json"
        signed(c3_path, read_json(release)["inputs"][str(c3_path.resolve())])
    else:
        c3_path = release
    c3 = c3_path.parent
    policy = read_json(c3_path)
    q_path = signed(c3 / "queries.parquet", policy["outputs"]["queries.parquet"])
    queries = pl.read_parquet(q_path, columns=["panel", "qid", "pool", "formula", "spectra"]).filter(
        (pl.col("panel") == "clean_z") & pl.col("pool").is_in(pools)).drop("panel").sort("qid")
    if (queries["qid"].n_unique() != len(queries)
            or dict(queries.group_by("pool").len().iter_rows()) != {p: policy["stats"]["panel_sizes"][p] for p in pools}):
        raise ValueError("The C3 query denominator differs from the signed policy")
    stage = iso / "clean-z-stage"
    manifest = stage / "clean-z.json"
    meta = read_json(manifest)
    donor_receipt = meta["inputs"]["donors"]
    q_digest = receipt.file_digest(q_path)
    if meta["inputs"]["c3_queries"] != q_digest:
        raise ValueError("Iso-RAG donors address another C3 acquisition roster")
    coverage_path = signed(stage / "coverage.parquet", meta["outputs"]["coverage.parquet"])
    coverage = pl.read_parquet(coverage_path).filter(pl.col("pool").is_in(pools)).sort("qid")
    if not coverage.select(queries.columns).equals(queries):
        raise ValueError("Iso-RAG coverage changed the full signed clean-z denominator")
    refs = signed(stage / "reference_structures.parquet", meta["outputs"]["reference_structures.parquet"])
    ref_stamp = receipt.file_digest(refs)
    analogue_path = require_digest(c3 / "analogs.json", donor_receipt["analog"])
    analogue = read_json(analogue_path)
    if analogue["inputs"][str(q_path.resolve())] != q_digest:
        raise ValueError("The C3 analog retrieval used another query roster")
    for file in ("guard_rows.npy", "guard_keys.parquet"):
        if any(policy["outputs"][file][field] != donor_receipt["outputs"][file][field] for field in ("bytes", "sha256")):
            raise ValueError(f"Iso-RAG used a different C3 embargo in {file}")
        signed(c3 / file, donor_receipt["outputs"][file])
    original_path = require_digest(c3 / "analogs.parquet", donor_receipt["outputs"]["analogs.parquet"])
    signed(original_path, analogue["outputs"]["analogs.parquet"])
    original = (pl.scan_parquet(original_path).filter((pl.col("panel") == "clean_z") & (pl.col("source") == "analog_any"))
                .select("qid", "query_row", "lib_row", "mol_id", key="mkey", formula="formula", smiles="smiles",
                        sim="score", rank="rank").collect())

    shard_stamps = meta["outputs"]["shards"]
    if not shard_stamps:
        raise ValueError("Iso-RAG clean-z manifest has no signed input shards")
    name = next(iter(shard_stamps))
    first = read_json(require_digest(stage / name / "input.json", shard_stamps[name]))
    stores = {role: first["stores"][role] for role in STORE_ROLES}
    for role, rel in STORE_ROLES.items():
        root = data / rel
        if Path(stores[role]["path"]).resolve() != root.resolve():
            raise ValueError(f"Iso-RAG binds another physical {role}")
        if policy["inputs"][str((root / "meta.parquet").resolve())] != stores[role]["files"]["meta.parquet"]:
            raise ValueError(f"C3 and Iso-RAG address distinct {role} metadata generations")
        for file in READ_FILES:
            require_digest(root / file, stores[role]["files"][file])
    qs, rs = (SpectrumStore(data / rel) for rel in STORE_ROLES.values())

    all_bags, all_donors, generic, shapes = [], [], {}, {}
    for name, stamp in sorted(shard_stamps.items()):
        pool = "z_np" if name == "z-np" else "z_other"
        if pool not in pools:
            continue
        bags, donors, local, shapes[name] = shard_input(iso, stage, name, stamp, q_digest, donor_receipt, ref_stamp, stores)
        expected = coverage.filter((pl.col("native") == name) & (pl.col("status") == "native_compatible"))
        if not bags.select("qid", "spectra").sort("qid").equals(expected.select("qid", "spectra")) or generic.keys() & local.keys():
            raise ValueError(f"Iso-RAG shard {name} differs from its signed physical coverage")
        all_bags.append(bags)
        all_donors.append(donors)
        generic.update(local)
    if not all_bags:
        raise ValueError("There are no signed Iso-RAG shards for the selected clean-z pools")
    bags, donors = pl.concat(all_bags), pl.concat(all_donors)
    verify_bags(bags, queries, qs.mol_id)
    joint_receipt = donor_receipt["joint_reference_guard"]
    joint_path = require_digest(data / JOINT, joint_receipt["guard"])
    joint = read_json(joint_path)
    protected = pl.concat([
        pl.read_parquet(c3 / "guard_keys.parquet", columns=["mkey"])["mkey"].rename("key"),
        pl.read_parquet(require_digest(joint_path.parent / "outer-keys.parquet", joint["outputs"]["outer-keys.parquet"]),
                        columns=["metric_key"])["metric_key"].rename("key"),
    ]).unique()
    if protected.null_count() or (protected.str.len_bytes() != 14).any():
        raise ValueError("The signed metric-key embargo is incomplete")
    held_rows = np.load(c3 / "guard_rows.npy", mmap_mode="r", allow_pickle=False)
    q_scans = queries["spectra"].explode(empty_as_null=False).to_numpy()
    if len(held_rows) and (held_rows[0] < 0 or held_rows[-1] >= len(rs) or np.any(np.diff(held_rows) <= 0)):
        raise ValueError("The C3 physical row embargo indexes another library")
    reference_meta = rs.meta.select("spec_id", "mol_id")
    qs_meta = qs.meta.select("spec_id", "mol_id")
    if not qs_meta.equals(reference_meta.head(len(qs_meta))):
        raise ValueError("Clean-z physical query rows are not a prefix of this reference release")
    processed_path = require_digest(data / "tmp/mirror_20261120/c1_rows.parquet", joint_receipt["processed_copy_input"])
    processed = (pl.read_parquet(processed_path, columns=["row", "kind"]).filter(kind="processed")
                 ["row"].to_numpy())
    if (processed < 0).any() or (processed >= len(rs)).any():
        raise ValueError("The processed copy embargo indexes another library")
    seeds = np.unique(np.r_[held_rows, q_scans, processed])
    blocked, mirror = selection_copy_mask(data, reference_meta, seeds)
    if any(mirror[key] != joint_receipt["mirrors"][key] for key in ("arrays", "serving_meta", "n_min")):
        raise ValueError("Iso-RAG physical copy closure uses another registered mirror generation")
    reference = pl.read_parquet(refs).rename({"metric_key": "key"})
    donors = verify_donors(donors, bags, original, reference, rs.mol_id, blocked, protected)
    selected_owners = donors.select("mol_id", "smiles", "formula", "key").unique()
    structures = require_digest(data / "library/structures.parquet", joint["inputs"]["library/structures.parquet"])
    cols = ["mol_id", "smiles", "formula", "key"]
    actual = pl.read_parquet(structures, columns=cols).cast({"mol_id": pl.Int64})
    if selected_owners.join(actual, on=cols, how="anti").height:
        raise ValueError("An observed donor points at a different physical reference drawing")
    archive = require_digest(data / ATLAS, joint["inputs"][str(ATLAS)])
    archived = (pl.scan_parquet(archive).select("smiles", key="metric_key")
                .join(selected_owners.select("smiles").unique().lazy(), on="smiles", how="semi").collect().unique())
    known = selected_owners.join(archived, on="smiles", validate="m:1")
    if (known["key"] != known["key_right"]).any():
        raise ValueError("An observed donor differs from the signed corrected reference metric identity")
    # Tail owners are not in the corpus key archive. Their exact keys are signed in the Iso-RAG donor table.
    roster = tuple(ShiftQuery(q, p, f, tuple(r)) for q, p, f, r in queries.iter_rows())
    by_query = {q.qid: q for q in roster}

    @lru_cache(maxsize=4096)
    def physical(is_query: bool, row: int) -> tuple[float, str, np.ndarray]:
        store = qs if is_query else rs
        precursor, i = float(store.precursor_mz[row]), int(store.adduct_id[row])
        if not np.isfinite(precursor) or precursor <= 0:
            raise ValueError("An observed donor references a nonphysical precursor")
        adduct = store.adducts.names[i] if i >= 0 else ""
        return precursor, adduct, _clean(*store.peaks(row), precursor)

    result: dict[int, list[ShiftDonor]] = {q.qid: [] for q in roster}
    for row in donors.iter_rows(named=True):
        qid, qr, rr, rank = (row[key] for key in ("qid", "query_row", "lib_row", "rank"))
        qp, qa, qpk = physical(True, qr)
        rp, ra, rpk = physical(False, rr)
        delta = exact_mass(by_query[qid].formula) - exact_mass(row["formula"])
        compatible, direct, shifted = shift_pairs(qpk, rpk, delta, qp - rp, qa, ra)
        losses, loss_only = generic.get((qid, qr), ((0, 0),) * WIDTH)[rank]
        result[qid].append(ShiftDonor(qid, rank, row["mol_id"], row["key"], row["smiles"], row["formula"], qr, rr,
                                      row["sim"], delta, qp - rp, qa, ra, qp, rp, compatible, direct, shifted, losses, loss_only))
    binding = {"c3": receipt.file_digest(c3_path), "queries": q_digest, "iso": receipt.file_digest(manifest),
               "guard": joint_receipt["guard"], "guards": donor_receipt["outputs"], "stores": stores,
               "processed_copies": joint_receipt["processed_copy_input"],
               "shards": shapes, "mirror": mirror, "tolerance_da": TOL_DA, "pools": list(pools),
               "width": WIDTH, "scope": "signed native top-four intersection, all C3 query denominators"}
    return ShiftInputs(roster, {qid: tuple(rows) for qid, rows in result.items()}, binding)
