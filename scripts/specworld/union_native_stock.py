"""Read native acquisitions for exposure-guarded stock V4 likelihood scoring."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra
from casmi.specworld.data import check_unsealed
from scripts.forward_v3.peak_features import PEAK_LAW_SOURCE, PeakFeatureSidecar
from scripts.specworld.score_union_physics_v5 import (
    H1_QUERY_ROOT,
    H1_ROOT,
    _physical_stamps,
    _pinned,
    _ref,
    _signed,
    query_views,
)
from scripts.specworld.union_spectrum_views import MAX_SCANS, open_np500_archive, open_v4_slots

PLATEAU_SCOPE = "stock_plateau"
NP500_RAW_SCOPE = "stock_external_np500_raw_fixed"
NP500_NULL_SCOPE = "stock_external_np500_candidate_null"
NP500_NULL_FORMAT = "casmi-union-candidate-null-bank-v1"
NP500_NULL_ROOT = H1_ROOT / "candidate-null/np500"
NP500_ARCHIVE = Path("tmp/verifier_20261122/np500")
HELD_SCOPES = {
    "stock_external_h1": ("h1-k128", "h1-k128", "eval-bounded", 154),
    "stock_external_np500": ("np500-k128", "np500-table", "eval-bounded", 500),
    "stock_external_w1_disj": ("w1", "w1", "eval", 1713),
}
SCOPES = frozenset(HELD_SCOPES) | {PLATEAU_SCOPE, NP500_RAW_SCOPE, NP500_NULL_SCOPE}
SELECTION_SHA = "76ce72fced1fbc54cb354f5b00829e66c1119f15bcf216f3ecd23d07b0f2999f"
QUERY_EXPORT_SHA = "db0ca1451566ebff55b4de50a588442232125cb5dae781102bd206ea0b4b393e"
STOCK_RELEASES = {
    "physics-v5": ("tmp/specworld_physics_v5_20261127",
                   "cab5396c38ba227b4c807bbab7685ae46b84931a12e4fce0feddeb8cb8a10e06"),
    "forward-v4.0": ("tmp/codex_fwd_cascade_20261127",
                     "408ea55f3472412005701eaac536f1af6484edd664cfcae3434b14019d4b2641"),
}


@dataclass(frozen=True)
class PhysicalSource:
    views: pl.DataFrame
    bags: pl.DataFrame
    wrong_slots: pl.DataFrame | None
    swap_binding: dict | None
    spectra: PackedSpectra
    sidecar: PeakFeatureSidecar
    binding: dict
    exposure: pl.DataFrame | None = None


def _stock_endpoint(data: Path, ckpt: Path, proof: Path, producer: str):
    from casmi.forward.model import ForwardModel
    from scripts.specworld.forward_v4_fold import ARCHIVED_INPUTS

    root, want = STOCK_RELEASES[producer]
    release_path = _pinned(data / root / "held-scores/scores.json", want)
    release = json.loads(release_path.read_text())
    if producer == "physics-v5":
        from casmi.specworld.packed_physics import PackedHybridFragPhysics
        from scripts.specworld.train_physics_v5 import checked_v5_endpoint

        model_type, verify = PackedHybridFragPhysics, checked_v5_endpoint
        endpoint = data / root / "fit/ema_fixed.pt"
        matching = "isotope"
    else:
        from scripts.fwd_cascade.train import checked_endpoint

        model_type, verify = ForwardModel, checked_endpoint
        endpoint = data.parent / "runs/forward/v4-cascade-normuon/ema_fixed.pt"
        matching = "monoisotopic"
    guard = _pinned(data / "tmp/path_ion_full_20261126/audit.json", ARCHIVED_INPUTS["full_audit"])
    endpoint = _signed(data, {"path": str(endpoint), **release["binding"]["checkpoint"]})
    if ckpt != endpoint or proof != guard or release["binding"]["guard"] != receipt.file_digest(proof):
        raise ValueError("stock native replay requires the pinned complete full-V4 endpoint and audit")
    if release["binding"]["matching_law"] != matching:
        raise ValueError("stock native replay uses a different matching law")
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(data / H1_ROOT / "physics-v5/device-rebind.json")))
    for name in ("result.json", "schedule.npy"):
        check_unsealed(ckpt.parent / name)
    saved, finish = verify(ckpt.parent, guard)
    config = saved["config"]
    if (config.get("matching_law", "monoisotopic") != matching
            or release["binding"]["checkpoint"] != finish["checkpoint"]
            or config["fit_peak_features"]["sha256"] != ARCHIVED_INPUTS["fit_peak_features"]
            or release["binding"]["fit_result"] != receipt.file_digest(ckpt.parent / "result.json")):
        raise ValueError("stock replay endpoint changed the archived fit or native peak law")
    return model_type, saved, finish, release_path, release


def _exact_external_bags(queries: pl.DataFrame, archived: pl.DataFrame, count: int) -> pl.DataFrame:
    ids = {"qid": pl.Int64, "bag_id": pl.Int64}
    fields = ("qid", "bag_id", "spectra")
    queries = queries.select(fields).cast(ids).sort("qid")
    archived = archived.select(fields).cast(ids).rename({"spectra": "archive"})
    compared = queries.join(archived, on=["qid", "bag_id"], how="left", validate="1:1")
    if (len(queries) != count or queries["qid"].n_unique() != count
            or compared.filter((pl.col("spectra") != pl.col("archive")).fill_null(True)).height):
        raise ValueError("stock held physical bags differ from the signed archive")
    return queries.drop("bag_id")


def _query_stamps(raw: Path, stamps: dict) -> None:
    for name, stamp in stamps.items():
        path = check_unsealed(raw / name)
        if stamp not in (receipt.raw_file_identity(path), receipt.file_identity(path)):
            raise ValueError("signed label-free raw acquisition store changed")


def np500_raw_bags(data: Path, right: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Map fixed right owners to the official raw donor bags and retain ragged widths."""
    root = check_unsealed(data / NP500_ARCHIVE)
    wrong, binding = open_np500_archive(root)
    right = right.select("qid", "spectra").sort("qid")
    signed_right = check_unsealed(root / "table/queries.parquet")
    if (receipt.file_digest(signed_right) != binding["inputs"]["right"]
            or not pl.read_parquet(signed_right, columns=right.columns).cast(right.schema).sort("qid").equals(right)):
        raise ValueError("NP500 fixed raw replay requires the official signed right acquisitions")
    wrong = wrong.select(right.columns).cast(right.schema).sort("qid")
    scans = wrong["spectra"].explode(empty_as_null=False)
    if (not wrong["qid"].equals(right["qid"]) or wrong["spectra"].null_count() or scans.null_count()
            or scans.min() < 0 or wrong.filter((pl.col("spectra").list.len() == 0)
                                               | (pl.col("spectra").list.n_unique()
                                                  != pl.col("spectra").list.len())).height):
        raise ValueError("malformed signed NP500 donor acquisition bag")
    return wrong, binding


def _external(data: Path, scope: str, release: Path, stock: dict, vocab: tuple[str, ...]) -> PhysicalSource:
    raw_fixed = scope == NP500_RAW_SCOPE
    panel, peak_panel, stage_group, count = HELD_SCOPES["stock_external_np500" if raw_fixed else scope]
    query_manifest = _pinned(data / H1_QUERY_ROOT / "manifest.json", QUERY_EXPORT_SHA)
    query_export = json.loads(query_manifest.read_text())
    recipient = query_export["panels"][panel]
    queries = _signed(query_manifest.parent, {"path": f"{panel}/queries.parquet",
                                              **recipient["outputs"]["queries.parquet"]})
    marker = _signed(release.parent, {"path": f"{panel}.json", **stock["panels"][panel]})
    binding = json.loads(marker.read_text())["binding"]
    if binding["panel"] != panel or any(binding[name] != value for name, value in stock["binding"].items()):
        raise ValueError("stock held physical evidence uses a different release or panel")
    stage = _signed(data, {"path": f"tmp/path_ion_fit_20261126/{stage_group}/{panel}/manifest.json",
                           **binding["stage"]})
    stage_data = json.loads(stage.read_text())
    peaks = _signed(data, {"path": f"tmp/forward_v3_20261126/held-peak-features/{peak_panel}/manifest.json",
                           **binding["peaks"]})
    peak_data = json.loads(peaks.read_text())
    raw = check_unsealed(Path(recipient["raw_store"]))
    path = check_unsealed(Path(stage_data["spectra"]))
    if (stage_data["panel"] != panel or tuple(stage_data["adducts"]) != vocab
            or check_unsealed(Path(peak_data["packed_path"])) != path
            or check_unsealed(Path(peak_data["raw_path"])) != raw):
        raise ValueError("stock held physical archives disagree on spectra or adduct vocabulary")
    _physical_stamps(path, stage_data["spectra_stamps"], {p.name for p in path.glob("*.npy")})
    _physical_stamps(stage.parent, {"bags.parquet": stage_data["outputs"]["bags.parquet"]}, {"bags.parquet"})
    # Both receipts identify the same physical bytes. Use the signed array stamps and boot rebind.
    _physical_stamps(raw, peak_data["raw"], {"intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy"})
    _query_stamps(raw, recipient["physical"])
    fields = ["qid", "bag_id", "spectra"]
    archived = check_unsealed(stage.parent / "bags.parquet")
    bags = _exact_external_bags(pl.read_parquet(queries, columns=fields),
                                pl.read_parquet(archived, columns=fields), count)
    sources = {"recipients": _ref(query_manifest), "queries": _ref(queries), "replay": _ref(marker),
               "stage": _ref(stage), "spectra": stage_data["spectra_stamps"]}
    if raw_fixed:
        bags, sources["raw_permutation"] = np500_raw_bags(data, bags)
        views = bags.select("qid", right=pl.col("spectra").list.sort())
    else:
        views = query_views(bags, None)
    return PhysicalSource(views, bags, None, None, PackedSpectra.load(path),
                          PeakFeatureSidecar.open(peaks.parent, path), sources)


def _plateau_veto(fit: pl.DataFrame, reserve: pl.DataFrame, scans: np.ndarray, copy_veto: np.ndarray,
                  fit_scans: np.ndarray) -> None:
    if (len(np.unique(scans)) != len(scans) or not np.isin(scans, copy_veto).all()
            or np.isin(scans, fit_scans).any()
            or any(reserve[name].is_in(fit[name].unique().implode()).any()
                   for name in ("qid", "metric_key", "group", "family"))):
        raise ValueError("plateau recipient overlaps stock fit identity, family, copy or acquisition roles")


def _compact_bank(raw_path: Path, scans: np.ndarray, vocab: tuple[str, ...], digest: dict,
                  shift: np.ndarray | None = None):
    from casmi.spectra import SpectrumStore

    raw = SpectrumStore(raw_path)
    if tuple(raw.adducts.names) != vocab or scans.min() < 0 or scans.max() >= len(raw):
        raise ValueError("compact scans are outside the stock adduct vocabulary or raw acquisition map")

    def peaks(i):
        mz, intensity = raw.peaks(scans[i])
        return (mz if shift is None else mz + shift[i]), intensity

    compact = SimpleNamespace(
        adducts=raw.adducts, peaks=peaks,
        **{name: getattr(raw, name)[scans] for name in ("ce", "precursor_mz", "adduct_id", "lib_id", "domain_id")},
    )
    if (np.any(compact.adduct_id < 0) or not np.isfinite(compact.precursor_mz).all()
            or (compact.precursor_mz <= 0).any()):
        raise ValueError("compact replay requires measured precursor and native acquisition context")
    if shift is not None:
        compact.precursor_mz += shift
        if not np.isfinite(compact.precursor_mz).all() or (compact.precursor_mz <= 0).any():
            raise ValueError("aligned candidate-null precursor must stay finite and positive")
    packed = PackedSpectra.build(compact, max_peaks=128, power=.5, features=True)
    if (np.diff(packed.off) <= 0).any() or not np.isfinite(packed.feat).all() or not np.isfinite(packed.w).all():
        raise ValueError("signed compact bank has a scan outside the stock retained-peak law")
    if shift is not None and (not np.isfinite(packed.mz).all() or (packed.mz <= 0).any()):
        raise ValueError("aligned candidate-null retained product m/z must stay finite and positive")
    sidecar = PeakFeatureSidecar(packed.off, packed.feat, digest)
    return replace(packed, feat=None), sidecar


def _plateau_bank(raw_path: Path, scans: np.ndarray, vocab: tuple[str, ...], source: dict):
    return _compact_bank(raw_path, scans, vocab, {
        "selection": source, "scan_ids": receipt.frame_digest(pl.DataFrame({"scan": scans})),
        "peak_law": "stock native14, top 128 measured, sqrt intensity",
    })


def _null_layout(physical: pl.DataFrame, bags: pl.DataFrame, owners: pl.DataFrame, slate: pl.DataFrame) -> None:
    if (not 0 < len(physical) <= MAX_SCANS or any(physical.null_count().row(0))
            or physical.schema != {"null_scan": pl.Int64, "source_scan": pl.Int64, "precursor_shift": pl.Float64}
            or not np.array_equal(physical["null_scan"].to_numpy(), np.arange(len(physical)))
            or physical["source_scan"].min() < 0 or not physical["precursor_shift"].is_finite().all()
            or physical.select("source_scan", "precursor_shift").is_duplicated().any()):
        raise ValueError("invalid bounded candidate-null physical scan ordinals or transform")
    qids = bags.select("qid")
    if (bags.schema != {"qid": pl.Int64, "spectra": pl.List(pl.Int64)} or bags.is_empty()
            or any(bags.null_count().row(0)) or bags["qid"].min() < 0 or not bags["qid"].is_sorted()
            or bags["qid"].is_duplicated().any() or not owners.equals(qids) or not slate.select("qid").equals(qids)
            or any(slate.null_count().row(0)) or not slate.schema["isomer_row"].is_integer()
            or slate["isomer_row"].min() < 0 or not slate["metric_key"].str.contains(r"^[A-Z]{14}$").all()):
        raise ValueError("candidate-null bags, owners and drawing slate must bind the same exact ordered keys")
    widths = bags["spectra"].list.len()
    used = bags["spectra"].explode(empty_as_null=False)
    if (widths.min() < 1 or widths.max() > 8 or used.null_count()
            or not widths.equals(bags["spectra"].list.n_unique())
            or not np.array_equal(used.unique().sort().to_numpy(), physical["null_scan"].to_numpy())):
        raise ValueError("candidate-null bags must consume all virtual scans with one to eight distinct rows each")


def _candidate_null(data: Path, vocab: tuple[str, ...]) -> PhysicalSource:
    from scripts.specworld.forward_v4_fold import ARCHIVED_INPUTS

    root = check_unsealed(data / NP500_NULL_ROOT)
    manifest = check_unsealed(root / "manifest.json")
    spec = json.loads(manifest.read_text())
    if spec["format"] != NP500_NULL_FORMAT or not isinstance(spec["inputs"], dict) or not spec["inputs"]:
        raise ValueError("candidate-null read requires the canonical signed NP500 bank")
    for name, digest in spec["inputs"].items():
        path = Path(name)
        if not path.is_absolute() or set(digest) != {"bytes", "sha256"}:
            raise ValueError("candidate-null bank must bind its absolute input receipts")
        check_unsealed(path)
    fields = {
        "physical": ["null_scan", "source_scan", "precursor_shift"], "queries": ["qid", "spectra"],
        "slate": ["qid", "metric_key", "isomer_row"], "query_owners": ["qid"],
    }
    paths = {role: _signed(root, {"path": f"{role}.parquet", **spec["outputs"][f"{role}.parquet"]}) for role in fields}
    frames = {role: pl.read_parquet(paths[role], columns=cols) for role, cols in fields.items()}
    physical, bags = frames["physical"], frames["queries"]
    _null_layout(physical, bags, frames["query_owners"], frames["slate"])
    peak = _pinned(data / "tmp/forward_v3_20261126/fit-peak-features/manifest.json", ARCHIVED_INPUTS["fit_peak_features"])
    basis = json.loads(peak.read_text())
    if receipt.file_digest(PEAK_LAW_SOURCE) != basis["peak_law"]:
        raise ValueError("candidate-null replay requires the archived native14 peak extraction law")
    source = spec["physical_source"]
    raw = check_unsealed(Path(source["raw"]))
    required = {"meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "adducts.txt"}
    if (raw != check_unsealed(data / "corpus/spectra_store") or raw != check_unsealed(Path(basis["raw_path"]))
            or not required.issubset(source["files"])
            or any(receipt.raw_file_identity(check_unsealed(raw / name)) != stamp
                   for name, stamp in source["files"].items())):
        raise ValueError("candidate-null bank has a changed signed raw corpus source")
    _physical_stamps(raw, basis["raw"], {"intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy"})
    bindings = {"candidate_null_bank": _ref(manifest), "stock_peak_source": _ref(peak), "spectra": source["files"],
                **{role: _ref(path) for role, path in paths.items()}}
    scans, shift = (physical[col].to_numpy() for col in ("source_scan", "precursor_shift"))
    packed, sidecar = _compact_bank(raw, scans, vocab, {
        "candidate_null_bank": bindings["candidate_null_bank"], "physical": bindings["physical"],
        "peak_law": "stock native14, top 128 shifted measured peaks, sqrt intensity",
        "peak_law_source": basis["peak_law"],
        "transform": "add the signed shift to precursor and product m/z",
    }, shift)
    views = bags.select("qid", right=pl.col("spectra").list.sort())
    return PhysicalSource(views, bags, None, None, packed, sidecar, bindings)


def _plateau(data: Path, proof: Path, vocab: tuple[str, ...]) -> PhysicalSource:
    from scripts.specworld.union_selection_roles import SELECTION, SELECTION_SHA256

    root = data / H1_ROOT
    reserve = root / "selection-roles"
    manifest = _pinned(reserve / "manifest.json", SELECTION_SHA)
    selection = json.loads(manifest.read_text())
    paths = {
        "keys": _signed(reserve, {"path": "keys.parquet", **selection["outputs"]["keys.parquet"]}),
        "bags": _signed(reserve, {"path": "queries.parquet", **selection["outputs"]["queries.parquet"]}),
        "family_routes": _signed(root, {"path": "family-routes/manifest.json", **selection["inputs"]["family_routes"]}),
        "family_keys": _signed(root, {"path": "family-routes/keys.parquet", **selection["inputs"]["family_keys"]}),
        "copy_veto": _signed(data / SELECTION, {"path": "reserved-copy-rows.npy",
                                               **selection["inputs"]["selection_copy_veto"]}),
    }
    guard = _pinned(data / SELECTION / "manifest.json", SELECTION_SHA256)
    if receipt.file_digest(guard) != selection["inputs"]["selection_manifest"]:
        raise ValueError("plateau selection changed its signed original source")
    epoch_ref = json.loads(proof.read_text())["epoch"]
    epoch_root = check_unsealed(Path(epoch_ref["path"]))
    epoch_stamp = _signed(epoch_root, {"path": "manifest.json", **epoch_ref["manifest"]})
    epoch = json.loads(epoch_stamp.read_text())
    if epoch["totals"]["scans"] != epoch_ref["scans"]:
        raise ValueError("the signed stock fit epoch changed its scan roster")
    paths["fit_roster"] = _signed(epoch_root, {"path": "roster.npy", **epoch_ref["roster"]})
    routes = json.loads(paths["family_routes"].read_text())
    paths["fit_routes"] = _signed(paths["family_routes"].parent,
                                  {"path": "routes.parquet", **routes["outputs"]["routes.parquet"]})
    roles = pl.read_parquet(paths["keys"], columns=["qid", "metric_key", "group", "family", "fold"]).sort("qid")
    bags = pl.read_parquet(paths["bags"], columns=["qid", "spectra"]).sort("qid")
    scans = bags["spectra"].explode(empty_as_null=False).cast(pl.Int64).to_numpy()
    if len(bags) != 134 or len(scans) != 364 or not bags.select("qid").equals(roles.select("qid")):
        raise ValueError("stock plateau requires the independent exact 134 owners and 364 measured scans")
    fit_scans = np.load(paths["fit_roster"], mmap_mode="r", allow_pickle=False)[:, 1]
    routed = pl.read_parquet(paths["fit_routes"], columns=["scan", "mol_id"])
    fit = pl.read_parquet(paths["family_keys"], columns=["qid", "metric_key", "group", "family"])
    if (any(routes["overlap"].values()) or any(routes["inherited_v4_overlap"].values())
            or not np.array_equal(routed["scan"].sort().to_numpy(), np.sort(fit_scans))
            or not routed["mol_id"].unique().sort().cast(pl.Int64).equals(fit["qid"].sort())):
        raise ValueError("stock fit roster changed the signed V4 acquisition and owner map")
    _plateau_veto(fit, roles, scans, np.load(paths["copy_veto"], mmap_mode="r", allow_pickle=False), fit_scans)
    recipient = root / "formula-recipients"
    wrong, swap = open_v4_slots(recipient, reserve, 4)
    exact = _signed(recipient, {"path": "fold4.parquet", **swap["queries"]})
    if not bags.equals(pl.read_parquet(exact, columns=["qid", "spectra"]).sort("qid")):
        raise ValueError("independent plateau view differs from the signed recipient bags")
    raw = check_unsealed(Path(swap["raw"]))
    _query_stamps(raw, swap["physical"])
    selected = np.sort(scans)
    packed, sidecar = _plateau_bank(raw, selected, vocab, receipt.file_digest(manifest))
    compact_scans = {int(scan): i for i, scan in enumerate(selected)}
    aliases = bags.with_columns(pl.col("spectra").list.eval(pl.element().replace_strict(compact_scans)))
    wrong = wrong.with_columns(pl.col("condition_scan", "peak_scan").replace_strict(compact_scans))
    inputs = {name: _ref(path) for name, path in paths.items()}
    return PhysicalSource(query_views(aliases, None), aliases, wrong, swap, packed, sidecar, {
        "recipients": _ref(manifest), "queries": _ref(paths["bags"]), "spectra": swap["physical"],
        "plateau_veto": inputs, "fit_epoch": _ref(epoch_stamp),
    }, exposure=fit.select("group", "family").unique().sort("group", "family"))


def open_stock(data: Path, ckpt: Path, proof: Path, producer: str, scope: str):
    if scope not in SCOPES:
        raise ValueError("unsupported stock V4 physical scope")
    model_type, saved, finish, release, stock = _stock_endpoint(data, ckpt, proof, producer)
    vocab = tuple(saved["config"]["adducts"])
    if scope == PLATEAU_SCOPE:
        physical = _plateau(data, proof, vocab)
    elif scope == NP500_NULL_SCOPE:
        physical = _candidate_null(data, vocab)
    else:
        physical = _external(data, scope, release, stock, vocab)
    return model_type, saved, finish, physical, _ref(release)
