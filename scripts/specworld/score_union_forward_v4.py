"""Count and score a signed V4 candidate shard with native Forward-v4.0 or Physics-v5.

The input JSON names a fold and digest references for slate, drawing_map,
checkpoint and fit_proof. It also names the packed_graph accepted by the Physics
reader. The verified fold fixes its recipient observations, spectrum geometry
and peak features. Both modes require mlq and gpuscope.

The slate contains sorted (qid, metric_key, isomer_row) offers. The drawing map
carries (isomer_row, metric_key, packed_row) from the same issued catalogue
generation. Use shards of at most MAX_PAIRS physical candidate/scan instances.
The count mode emits a separate monoisotopic receipt for that exact input JSON.
The score mode requires that receipt and emits right_forward_v4_0 on the same
keys. The paired input format additionally names a producer and a signed
ordered query_owners parquet (qid only) for the complete shard. Its right
and recipient-conditioned wrong cells share one native count universe per
producer. Missing partners have null wrong scores. Full-V4 checkpoints use
fold 4 plus an explicit checkpoint_scope. The signed plateau scope is paired.
Signed external study scopes use only the archived right acquisitions.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.specworld.score_union_physics_v5 import (
    DRAWING,
    H1_ROOT,
    CountedPairs,
    _native_kernel,
    _native_reader,
    _packed_store,
    _physical_stamps,
    _pinned,
    _ref,
    _signed,
    aggregate,
    bounded_chunks,
    h1_order,
    pair_instances,
    query_views,
)
from scripts.specworld.union_spectrum_views import open_v4_slots, paired_bank

REQUEST = "casmi-union-forward-v4-0-right-request-v1"
PAIRED_REQUEST = "casmi-union-native-paired-request-v1"
COUNTS = "casmi-union-forward-v4-0-monoisotopic-counted-v1"
SCORED = "casmi-union-forward-v4-0-right-scored-v1"
SESSION = "casmi-union-native-session-v1"
PAIRED_COUNTS = "casmi-union-native-paired-counted-v1"
PAIRED_SCORED = "casmi-union-native-paired-scored-v1"
MATCHING = "monoisotopic"
PRODUCERS = {"forward-v4.0": (MATCHING, "forward_v4_0"), "physics-v5": ("isotope", "physics_v5")}
MAX_PAIRS = 500_000
RECIPIENT_SHA = "4da759de861514938e123c421aca790f0ab146787bd37c7c115197206a4e33e7"


def _recipient_views(data: Path, fold: int, selection: dict, ancestry: Path):
    route_path = check_unsealed(data / H1_ROOT / "family-routes/manifest.json")
    routes = _signed(route_path.parent, {"path": route_path.name, **selection["family_routes"]})
    route = json.loads(routes.read_text())
    roles_path = _signed(routes.parent, {"path": "keys.parquet", **route["outputs"]["keys.parquet"]})
    roles = pl.read_parquet(roles_path, columns=["qid", "fold", "group", "family"])
    roles = roles.filter(pl.col("fold") == fold).drop("fold").sort("qid")
    roster_path = check_unsealed(data / H1_ROOT / "formula-recipients/manifest.json")
    if receipt.file_digest(roster_path)["sha256"] != RECIPIENT_SHA:
        raise ValueError("Forward-v4.0 requires the verified first physical recipient views")
    roster = json.loads(roster_path.read_text())
    if roster["inputs"].get(str(routes)) != selection["family_routes"]:
        raise ValueError("Forward-v4.0 recipient and endpoint family routes differ")
    name = f"fold{fold}.parquet"
    expected = roster["outputs"][name]
    queries_path = _signed(roster_path.parent, {"path": name, **expected["digest"]})
    queries = pl.read_parquet(queries_path, columns=["qid", "spectra"]).sort("qid")
    if (not queries.select("qid").equals(roles.select("qid"))
            or len(queries) != expected["owners"] or queries["spectra"].list.len().sum() != expected["scans"]):
        raise ValueError("Forward-v4.0 recipient acquisitions differ from their signed fold")
    queries = queries.hstack(roles.select("group", "family"))
    views = query_views(queries, pl.read_parquet(ancestry, columns=["group", "family"]))
    return views, roster_path, queries_path, check_unsealed(Path(roster["raw"]))


def _ordered_keys(slate: Path, bridge: pl.DataFrame, views: pl.DataFrame, *, locality: bool = False) -> np.ndarray:
    keys = np.empty(MAX_PAIRS, dtype=np.int64)
    n = 0
    for rows in bounded_chunks(slate, bridge, views):
        mol, scan, _, _ = pair_instances(rows)
        end = n + len(scan)
        if end > MAX_PAIRS:
            raise ValueError("Forward-v4.0 shard exceeds its physical pair cap")
        if ((mol >= (1 << 31)) | (scan >= (1 << 32))).any():
            raise ValueError("Forward-v4.0 physical pair cannot be encoded in a count key")
        block = (mol << 32) | scan
        keys[n:end] = block[h1_order(mol, scan)] if locality else block
        n = end
    if not n:
        raise ValueError("Forward-v4.0 shard has no physical candidate pairs")
    return keys[:n]


def _check_counts(count_spec: dict, inputs: dict, count_root: Path, *, law: str = MATCHING,
                  format_: str = COUNTS) -> CountedPairs:
    if (count_spec["format"] != format_ or count_spec["matching_law"] != law
            or count_spec["inputs"] != inputs):
        raise ValueError(f"expected {law} counts for the exact Forward-v4.0 input shard or paired native shard")
    return CountedPairs.open(count_root, count_spec["counts"], matching_law=law)


def _slice_owner_bags(all_owners: pl.DataFrame, part: Path) -> pl.DataFrame:
    shard = pl.read_parquet(part, columns=["qid"])
    if (shard.is_empty() or shard["qid"].null_count() or not shard["qid"].is_sorted()
            or shard["qid"].is_duplicated().any() or shard.schema["qid"] != all_owners.schema["qid"]):
        raise ValueError("expected the sorted signed owner slice of a native paired shard")
    first = int(np.searchsorted(all_owners["qid"].to_numpy(), shard["qid"][0]))
    bags = all_owners.slice(first, len(shard))
    if not bags.select("qid").equals(shard):
        raise ValueError("native paired owner shard must be contiguous in the signed recipient fold")
    return bags


@dataclass(frozen=True)
class FoldSource:
    views: pl.DataFrame
    bags: pl.DataFrame | None
    wrong_slots: pl.DataFrame | None
    swap_binding: dict | None
    spectra: object
    sidecar: object
    model_type: type
    saved: dict
    finish: dict
    binding: dict
    exposure: pl.DataFrame | None = None


def _open_fold_source(data: Path, ckpt: Path, proof: Path, key: tuple[str, int, str]) -> FoldSource:
    from casmi.e2s.kpack import PackedSpectra
    from casmi.forward.model import ForwardModel
    from scripts.forward_v3.peak_features import PeakFeatureSidecar
    from scripts.specworld.forward_v4_fold import ARCHIVED_INPUTS

    producer, fold, scope = key
    if scope.startswith("stock_"):
        from scripts.specworld.union_native_stock import open_stock

        model, saved, finish, physical, archive = open_stock(data, ckpt, proof, producer, scope)
        binding = {**physical.binding, "checkpoint": finish["checkpoint"], "proof": receipt.file_digest(proof),
                   "ancestry": _ref(proof), "stock_archive": archive, "checkpoint_scope": scope,
                   "vocabulary": list(saved["config"]["adducts"])}
        return FoldSource(physical.views, physical.bags, physical.wrong_slots, physical.swap_binding,
                          physical.spectra, physical.sidecar, model, saved, finish, binding, physical.exposure)
    paired = scope == "fold_paired"
    law, _ = PRODUCERS[producer]
    if ckpt.name != "ema_fixed.pt":
        raise ValueError("native scorer needs a completed fold checkpoint")
    if producer == "physics-v5":
        from casmi.specworld.packed_physics import PackedHybridFragPhysics
        from scripts.specworld.physics_v5_fold import checked_fold_endpoint

        model_type = PackedHybridFragPhysics
    else:
        from scripts.specworld.forward_v4_fold import checked_fold_endpoint

        model_type = ForwardModel
    saved, finish = checked_fold_endpoint(ckpt.parent, proof, data)
    if finish["checkpoint"] != receipt.file_digest(ckpt) or saved["config"]["matching_law"] != law:
        raise ValueError(f"{producer} requires its signed {law} checkpoint")
    selection = json.loads(proof.read_text())["selection"]
    if selection["held_fold"] != fold:
        raise ValueError("Forward-v4.0 checkpoint held fold differs from the recipient fold")
    ancestry = check_unsealed(ckpt.parent / "ancestry.parquet")
    views, roster, queries, raw = _recipient_views(data, fold, selection, ancestry)
    audit = _pinned(data / "tmp/path_ion_full_20261126/audit.json", ARCHIVED_INPUTS["full_audit"])
    layout = json.loads(audit.read_text())["fit_binding"]["layout"]
    spectra_path = check_unsealed(Path(layout["spectra"]))
    _physical_stamps(spectra_path, layout["spectrum_files"], {p.name for p in spectra_path.glob("*.npy")})
    peak_path = _pinned(data / "tmp/forward_v3_20261126/fit-peak-features/manifest.json",
                        ARCHIVED_INPUTS["fit_peak_features"])
    peak = json.loads(peak_path.read_text())
    if check_unsealed(Path(peak["raw_path"])) != raw:
        raise ValueError("Forward-v4.0 recipient and peak sidecar raw acquisitions differ")
    sidecar = PeakFeatureSidecar.open(peak_path.parent, spectra_path)
    spectra = PackedSpectra.load(spectra_path)
    bags = wrong_slots = swap_binding = None
    if paired:
        bags = pl.read_parquet(queries, columns=["qid", "spectra"]).sort("qid")
        wrong_slots, swap_binding = open_v4_slots(roster.parent, data / H1_ROOT / "family-routes", fold)
    binding = {
        "checkpoint": finish["checkpoint"], "proof": receipt.file_digest(proof),
        "ancestry": _ref(ancestry), "recipients": _ref(roster), "queries": _ref(queries),
        "spectra": layout["spectrum_files"], "vocabulary": list(saved["config"]["adducts"]),
    }
    return FoldSource(views, bags, wrong_slots, swap_binding, spectra, sidecar, model_type, saved, finish, binding)


def _count_rows(law, device, vocabulary):
    if law == "isotope":
        from casmi.omni.train import isotope_counter

        return isotope_counter(device, tuple(vocabulary))
    return None


class NativeSession:
    """Keep one producer/fold's physical source, model and largest live shapes resident."""

    def __init__(self):
        self.source = self.fold_key = self.fold_files = None
        self.graph_generation = self.store_spec = self.store = self.mol_source = self.rows_identity = None
        self.count_shape = self.counter = self.count_rows = None
        self.model = self.score_shape = self.score_kernel = self.score_hits = None
        self.part_key = self.part_view = None
        self.cuda_initialized = False

    @staticmethod
    def _fold_files(root, spec):
        files = []
        for name in ("checkpoint", "fit_proof"):
            ref = spec[name]
            path = check_unsealed(root / ref["path"])
            files.append((path, ref["sha256"], ref["bytes"], receipt.raw_file_identity(path)))
        return files

    def open_fold(self, data, root, spec, key):
        files = self._fold_files(root, spec)
        if self.source is None:
            ckpt, proof = (_signed(root, spec[name]) for name in ("checkpoint", "fit_proof"))
            self.source = _open_fold_source(data, ckpt, proof, key)
            self.fold_key, self.fold_files = key, files
        elif key != self.fold_key or files != self.fold_files:
            raise ValueError("a native session cannot change its producer, held fold or immutable endpoint")
        return self.source

    def open_store(self, root, spec):
        kind = spec.get("kind", "packed")
        if kind == "cache_view":
            from casmi.molstore import MolStore, mol_cache

            if self.mol_source is None:
                cache = mol_cache()
                self.mol_source = cache, MolStore(cache)
            path = check_unsealed(root / spec["rows"]["path"])
            normalized = {**spec, "rows": {**spec["rows"], "path": str(path)}}
            physical = receipt.raw_file_identity(path)
            generation = (kind, spec["generation"])
        else:
            path = check_unsealed(root / spec["path"])
            normalized = {**spec, "path": str(path)}
            _physical_stamps(path, spec["stamps"], {"packed.json"})
            physical = None
            generation = (kind, normalized)
        if self.graph_generation is not None and self.graph_generation != generation:
            raise ValueError("a native session cannot change its exact drawing store generation")
        if normalized != self.store_spec or physical != self.rows_identity:
            self.store = _packed_store(root, normalized, self.mol_source)
            self.store_spec, self.rows_identity = normalized, physical
        self.graph_generation = generation
        return self.store

    def paired_view(self, part: Path, part_ref: dict):
        key = (part, part_ref)
        if key != self.part_key:
            self.part_view = None
            self.part_view = _paired_view(self.source, part)
            self.part_key = key
        return self.part_view

    def count(self, store, spectra, keys, cfg, archive, device):
        from casmi.e2s.gpumatch import EdgeCount
        from casmi.e2s.ktrain import count_universe
        from casmi.omni.shapes import ShapeFamily, fit_count

        def fit(costs):
            _, shape = fit_count(ShapeFamily({}, count=self.count_shape), costs, cfg)
            self.count_shape = shape
            return shape

        def get_counter(shape):
            if self.counter is None or self.counter.shape != shape:
                self.counter = None
                if self.count_rows is None:
                    law = PRODUCERS[self.fold_key[0]][0]
                    self.count_rows = _count_rows(law, device, self.source.binding["vocabulary"])
                rows = None if self.count_rows is None else lambda _: self.count_rows
                self.counter = EdgeCount(shape, device, rows)
            return self.counter

        return count_universe(store, spectra, keys, cfg, archive, lambda msg: print(msg, flush=True),
                              fit=fit, counter_of=get_counter)

    def scorer(self, shape, store, spectra, sidecar, counts, device):
        from casmi.e2s.kpack import READ_SNAPPED, canonical
        from casmi.forward.model import ForwardConfig
        from casmi.omni.shapes import merge, read_hits

        if self.model is None:
            saved = self.source.saved
            self.model = self.source.model_type(ForwardConfig(**saved["config"]["model"])).to(device).eval()
            self.model.load_state_dict(saved["weights"], strict=True)
        shape = canonical(shape, READ_SNAPPED)
        shape = shape if self.score_shape is None else merge(self.score_shape, shape)
        hits = max(self.score_hits or 0, read_hits(counts.hits))
        if self.score_kernel is None or shape != self.score_shape or hits != self.score_hits:
            self.score_kernel = None
            law = PRODUCERS[self.fold_key[0]][0]
            self.score_kernel = _native_kernel(self.model, shape, hits, self.source.binding["vocabulary"], device,
                                               isotope_matching=law == "isotope")
            self.score_shape, self.score_hits = shape, hits
        return shape, self.score_kernel(store, spectra, sidecar, counts)


def _paired_view(source: FoldSource, part: Path):
    bags = _slice_owner_bags(source.bags, part)
    wrong_slots = source.wrong_slots.join(bags.select("qid"), on="qid", how="semi", maintain_order="left")
    bank, views = paired_bank(source.spectra, source.sidecar, bags, wrong_slots)
    return bags, wrong_slots, bank, views


def _check_candidate_null_request(root: Path, spec: dict, binding: dict) -> None:
    for role in ("candidate_null_bank", "slate", "query_owners"):
        ref = spec.get(role)
        if ref is None or {**ref, "path": str(check_unsealed(root / ref["path"]))} != binding[role]:
            raise ValueError(f"candidate-null request changed its signed {role} alignment")


def run(data: Path, request: Path, out: Path, counts_receipt: Path | None = None, *,
        session: NativeSession | None = None) -> dict:
    import torch

    from casmi.compile_cache import grant
    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.e2s.kpack import Costs, RaggedShape
    from casmi.e2s.ktrain import KConfig, count_universe
    from casmi.forward.model import ForwardConfig
    from scripts.specworld.union_native_stock import NP500_NULL_SCOPE, NP500_RAW_SCOPE, PLATEAU_SCOPE, SCOPES

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("Forward-v4.0 CUDA work requires mlq and gpuscope")
    data, request, out = map(check_unsealed, (data, request, out))
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(request.read_text())
    native = spec["format"] == PAIRED_REQUEST
    scope = spec.get("checkpoint_scope", "fold_paired" if native else "fold_right")
    stock = scope in SCOPES
    paired = scope in {"fold_paired", PLATEAU_SCOPE}
    producer = spec.get("producer", "forward-v4.0")
    if (spec["format"] not in (REQUEST, PAIRED_REQUEST) or type(spec["fold"]) is not int
            or spec["fold"] not in ((4,) if stock else range(4))
            or scope not in ({"fold_paired"} | SCOPES if native else {"fold_right"})
            or producer not in PRODUCERS or (not native and producer != "forward-v4.0")
            or (native and "producer" not in spec)
            or (scope == NP500_NULL_SCOPE) != ("candidate_null_bank" in spec)
            or "swap_context" in spec or "queries" in spec):
        raise ValueError("expected one native request on a held V4 fold")
    law, feature = PRODUCERS[producer]
    count_format = PAIRED_COUNTS if native else COUNTS
    root = request.parent
    slate, drawing_map = (_signed(root, spec[name]) for name in ("slate", "drawing_map"))
    if "swap_qid" in pq.read_schema(slate).names:
        raise ValueError("native scorer requires a fixed right candidate slate")
    fold_key = (producer, spec["fold"], scope)
    source = (_open_fold_source(data, _signed(root, spec["checkpoint"]), _signed(root, spec["fit_proof"]), fold_key)
              if session is None else session.open_fold(data, root, spec, fold_key))
    if scope == NP500_NULL_SCOPE:
        _signed(root, spec["candidate_null_bank"])
        _check_candidate_null_request(root, spec, source.binding)
    views = source.views
    spectra, sidecar = source.spectra, source.sidecar
    saved, finish = source.saved, source.finish
    store, graph = (_packed_store(root, spec["packed_graph"]) if session is None else
                    session.open_store(root, spec["packed_graph"]))
    bridge = pl.read_parquet(drawing_map, columns=[*DRAWING, "packed_row"])
    view_binding = {}
    if native:
        part = _signed(root, spec["query_owners"])
        view_binding = {"query_owners": _ref(part)}
    if paired:
        bags, wrong_slots, bank, views = (_paired_view(source, part) if session is None else
                                          session.paired_view(part, spec["query_owners"]))
        spectra, sidecar = bank.spectra, bank.sidecar
        view_binding.update(swap=source.swap_binding, view="recipient_conditioned", bank=sidecar.digest)
    elif stock:
        bags = _slice_owner_bags(source.bags, part)
        views = source.views.join(bags.select("qid"), on="qid", how="semi", maintain_order="left")
        view_binding["view"] = {
            NP500_RAW_SCOPE: "archive_raw_donor", NP500_NULL_SCOPE: "candidate_null_aligned",
        }.get(scope, "archived_right_acquisitions")
    ordered = _ordered_keys(slate, bridge, views, locality=native)
    keys = np.unique(ordered)
    mol, scan = keys >> 32, keys & 0xFFFFFFFF
    if (mol[-1] >= len(store) or np.any(store.status[mol] == 2)
            or scan.max() >= len(spectra.kept) or not spectra.kept[scan].all()
            or (sidecar.off[scan + 1] <= sidecar.off[scan]).any()):
        raise ValueError("a signed Forward-v4.0 candidate drawing or spectrum is unavailable")

    inputs = {**source.binding, "request": receipt.file_digest(request), "graph": graph,
              "peak_sidecar": sidecar.digest, **view_binding}
    counts = None
    if counts_receipt is not None:
        counts_receipt = check_unsealed(counts_receipt)
        counts = _check_counts(json.loads(counts_receipt.read_text()), inputs, counts_receipt.parent,
                               law=law, format_=count_format)
        if not np.array_equal(keys, counts.keys):
            raise ValueError("Forward-v4.0 count receipt does not cover the exact requested pair universe")

    if session is None or not session.cuda_initialized:
        use_expandable_segments()
        use_blocking_sync()
        if session is not None:
            session.cuda_initialized = True
    device = torch.device("cuda")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp, usage.Scope() as profile:
        stage = Path(tmp) / "sealed"
        stage.mkdir()
        result = {"matching_law": law, "inputs": inputs, "fold": spec["fold"],
                  "physical_pairs": len(ordered), "distinct_pairs": len(keys)}
        if native:
            result["producer"] = producer
        if stock:
            result["checkpoint_scope"] = scope
        if counts is None:
            archive = stage / "edges.npz"
            cfg = KConfig(count_pairs=1_000_000, count_hits=32, workers=min(2, grant()))
            if session is None:
                rows = _count_rows(law, device, inputs["vocabulary"])
                stats = count_universe(store, spectra, keys, cfg, archive, lambda msg: print(msg, flush=True), rows=rows)
            else:
                stats = session.count(store, spectra, keys, cfg, archive, device)
            result.update(format=count_format, counts={"archive": _ref(archive, out / archive.name),
                                                      "widest": stats["widest"], "matching_law": law}, stats=stats)
        else:
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("native Forward-v4.0 BF16 inference is required")
            torch.set_float32_matmul_precision("high")
            mol, scan = ordered >> 32, ordered & 0xFFFFFFFF
            costs = Costs.of(store, spectra, mol, scan, edges=counts.lookup(mol, scan))
            shape = RaggedShape.fit(costs, pair_budget=375_000, quantile=.975)
            if session is None:
                model = source.model_type(ForwardConfig(**saved["config"]["model"])).to(device).eval()
                model.load_state_dict(saved["weights"], strict=True)
                scorer = _native_reader(model, shape, store, spectra, sidecar, counts, inputs["vocabulary"], device,
                                        isotope_matching=law == "isotope")
            else:
                shape, scorer = session.scorer(shape, store, spectra, sidecar, counts, device)
            n_edges = n_tiles = n_candidates = 0
            writer = None
            with ExitStack() as stack:
                for block in bounded_chunks(slate, bridge, views):
                    mol, scan, cell, wrong = pair_instances(block)
                    if native:
                        order = h1_order(mol, scan)
                        mol, scan, cell, wrong = mol[order], scan[order], cell[order], wrong[order]
                    ll, edges, tiles = scorer(mol, scan)
                    table = aggregate(block, ll, cell, wrong, feature=feature).to_arrow()
                    if writer is None:
                        writer = stack.enter_context(pq.ParquetWriter(stage / "scores.parquet", table.schema,
                                                                       compression="zstd"))
                    writer.write_table(table)
                    n_edges += edges
                    n_tiles += tiles
                    n_candidates += len(block)
            result.update(format=PAIRED_SCORED if native else SCORED, shape=asdict(shape),
                          counts_receipt=_ref(counts_receipt), edges=n_edges,
                          tiles=n_tiles, candidates=n_candidates, score_profile=scorer.profile,
                          outputs={"scores": receipt.file_digest(stage / "scores.parquet")})
            if native:
                issued = bags.select("qid")
                if paired:
                    partners = wrong_slots.select("qid", "swap_qid").unique()
                    issued = issued.join(partners, on="qid", how="left", validate="1:1", maintain_order="left")
                else:
                    issued = issued.with_columns(swap_qid=pl.lit(None, pl.Int64))
                issued = issued.with_columns(checkpoint=pl.lit(finish["checkpoint"]["sha256"]))
                issued.write_parquet(stage / "issued.parquet")
                result["outputs"]["issued"] = receipt.file_digest(stage / "issued.parquet")
            if source.exposure is not None:
                exposed = source.exposure.with_columns(checkpoint=pl.lit(finish["checkpoint"]["sha256"]))
                exposed.write_parquet(stage / "ancestry.parquet")
                result["outputs"]["ancestry"] = receipt.file_digest(stage / "ancestry.parquet")
        result.update(scope=profile.report(), vram_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                      source=receipt.source_digests())
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def _check_sealed_part(request: Path, counted: Path, scored: Path) -> tuple[str, int, str]:
    """Reopen an existing part only when its complete outputs still match the signed input."""
    spec = json.loads(request.read_text())
    count = json.loads(check_unsealed(counted / "manifest.json").read_text())
    paired = spec["format"] == PAIRED_REQUEST
    producer = spec.get("producer", "forward-v4.0")
    role = (producer, spec["fold"], spec.get("checkpoint_scope", "fold_paired" if paired else "fold_right"))
    if (count["format"] != (PAIRED_COUNTS if paired else COUNTS)
            or count.get("producer", producer) != producer or count["fold"] != role[1]
            or count["matching_law"] != PRODUCERS[producer][0]
            or count["inputs"]["request"] != receipt.file_digest(request)):
        raise ValueError("partial native session count receipt belongs to a different shard or matching law")
    _signed(counted, count["counts"]["archive"])
    if scored.exists():
        score = json.loads(check_unsealed(scored / "manifest.json").read_text())
        if (score["format"] != (PAIRED_SCORED if paired else SCORED)
                or score.get("producer", producer) != producer or score["fold"] != role[1]
                or score["matching_law"] != count["matching_law"] or score["inputs"] != count["inputs"]
                or score["counts_receipt"] != _ref(counted / "manifest.json")):
            raise ValueError("partial native session score receipt differs from its count or request")
        for name, digest in score["outputs"].items():
            _signed(scored, {"path": f"{name}.parquet", **digest})
    return role


def run_session(data: Path, plan: Path, out: Path, *, resume: bool = False) -> dict:
    """Count then score each signed shard in one bounded warm process."""
    plan, out = map(check_unsealed, (plan, out))
    spec = json.loads(plan.read_text())
    if spec["format"] != SESSION or not spec["requests"] or (out.exists() and not resume):
        raise ValueError("expected a signed native session plan and a fresh or explicit resumable output")
    out.mkdir(parents=True, exist_ok=True)
    origin = out / "session-plan.json"
    origin_ref = _ref(plan)
    if origin.exists():
        if json.loads(check_unsealed(origin).read_text()) != origin_ref:
            raise ValueError("native session cannot resume under a different signed plan")
    else:
        receipt.write(origin, origin_ref)
    session = NativeSession()
    finished = []
    prior = None
    for i, ref in enumerate(spec["requests"]):
        request = _signed(plan.parent, ref)
        part = out / f"part-{i:06d}"
        counted, scored = part / "count", part / "score"
        if not counted.exists():
            if scored.exists():
                raise ValueError("existing native score lost its count receipt")
            run(data, request, counted, session=session)
        elif resume:
            verified = _check_sealed_part(request, counted, scored)
            if prior is not None and prior != verified:
                raise ValueError("resumed native outputs use inconsistent producer or fold roles")
            prior = verified
        if not scored.exists():
            run(data, request, scored, counted / "manifest.json", session=session)
        if prior is not None and session.fold_key is not None and prior != session.fold_key:
            raise ValueError("resumed native output differs from the active producer or fold")
        finished.append({"request": _ref(request), "count": _ref(counted / "manifest.json"),
                         "score": _ref(scored / "manifest.json")})
    producer, fold, scope = session.fold_key or prior
    paired = scope in ("fold_paired", "stock_plateau")
    seal = {"format": SESSION, "plan": _ref(plan), "producer_fold": [producer, fold, paired], "parts": finished}
    if scope.startswith("stock_"):
        seal["checkpoint_scope"] = scope
    receipt.write(out / "manifest.json", seal)
    return seal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=Path)
    mode.add_argument("--session", type=Path, help="ordered signed shard requests for one producer and fold")
    parser.add_argument("--counts", type=Path, help="sealed native counts manifest for a one-shot score")
    parser.add_argument("--resume-session", action="store_true", help="reopen and verify completed shards first")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.session is not None and args.counts is not None:
        parser.error("--counts is only for --request")
    if args.resume_session and args.session is None:
        parser.error("--resume-session requires --session")
    result = (run_session(args.data, args.session, args.out, resume=args.resume_session) if args.session is not None else
              run(args.data, args.request, args.out, args.counts))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
