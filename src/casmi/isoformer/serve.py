"""Omni and IsoFormer on one packed shortlist and one backbone forward pass.

The caller supplies a counted Omni table and, if needed, a view of that table's
unique (qid, ik14) rows. Neither structures nor edge counts are rebuilt.
Run as `python -m casmi.isoformer.serve` on the serving host. The default
autocast is fp16, matching the T4 deployment precision.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import polars as pl
import torch

from casmi import compile_cache, receipt, usage
from casmi.batchbuf import views
from casmi.cache import release_random
from casmi.cuda_graph import GraphedForward, StaticBatch, use_expandable_segments
from casmi.device import cuda_autocast, require_fp32_matmul
from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.backbone import (
    BackboneOut,
    carrier_product_metadata,
    extract_backbone,
    load_frozen_omni,
    native_fragment_routes,
    peak_evidence_offset,
)
from casmi.isoformer.checkpoints import checkpoint_digest
from casmi.isoformer.data import (
    PrecomputedBagCPU,
    adduct_carrier_array,
    build_peak_bag,
    denoise_packed_spectra_with_raw_peaks,
    precompute_peak_bag_cpu,
    transfer_precomputed,
)
from casmi.isoformer.eval import (
    _pack_read_batches,
    bag_absent_probabilities,
    load_isoformer,
    load_scoring_models,
)
from casmi.isoformer.library import LibraryEvidence
from casmi.isoformer.library_data import LibrarySidecar, move_library, project_library
from casmi.isoformer.library_route_plan import stage_native_routes
from casmi.isoformer.model import IsoFormer, IsoFormerConfig, IsoFormerOut
from casmi.omni import data as odata
from casmi.omni import evaluate as oeval
from casmi.omni.contracts import OmniOut, OmniShape, cell_sum
from casmi.omni.model import OmniModel
from casmi.omni.readout import list_post, list_stats

if TYPE_CHECKING:
    from casmi.isoformer.fp_sidecar import FpSidecar

KEY = ("qid", "ik14")
SCORE_NAMES = ("score", "ll_weighted", "r_iso", "w_ll")
ABSENT_NAMES = ("z_absent", "p_absent")
EV_CHANNELS = ("ana_wmean", "lib_sim_max", "writer_pmi", "s1p_xe")
DEFAULT_MAX_CANDIDATES = 128
MAX_CANDIDATES = 512


class SharedRead(NamedTuple):
    omni: OmniOut
    backbone: BackboneOut


class CandidateMeta(NamedTuple):
    formula: torch.Tensor
    evidence: torch.Tensor | None
    evidence_valid: torch.Tensor | None

    def to(self, device: torch.device) -> CandidateMeta:
        return CandidateMeta(*(x.to(device, non_blocking=True) if x is not None else None for x in self))


@torch.no_grad()
def shared_backbone(net: OmniModel, v: dict[str, torch.Tensor], shape: OmniShape, hits: int,
                    carrier: torch.Tensor, *, carrier_product: bool = False,
                    intensity_physics: bool = False, fragment_routes: bool = False) -> SharedRead:
    """Tap the native Omni forward at S and Q and expose the activations ISO reads."""
    if net.training or net.cfg.emission != "kinetics" or net.query is None or net.readout is None:
        raise ValueError("shared serving needs an evaluation-mode Omni kinetics, query and readout backbone")
    inputs, tokens, queries = [], [], []

    def structure_inputs(_module, args):
        inputs.append((args[0], args[3]))

    def tokens_out(_module, _args, result):
        tokens.append(result[0])

    def query_out(_module, _args, result):
        queries.append(result)

    with ExitStack() as stack:
        stack.callback(net.structure.register_forward_pre_hook(structure_inputs).remove)
        stack.callback(net.structure.encoder.mol.register_forward_hook(tokens_out).remove)
        stack.callback(net.query.register_forward_hook(query_out).remove)
        out = net.forward_parts(v, shape, hits, read=True)
    if len(inputs) != 1 or len(tokens) != 1 or len(queries) != 1:
        raise RuntimeError("the shared read requires exactly one structure, molecule and query forward")
    if out.e.table is None or out.s.row_state is None or out.log_rho is None:
        raise ValueError("the Omni checkpoint does not expose IsoFormer activations")

    batch, index = inputs[0]
    fmol = index["formula_mol"].long()
    fvec = batch["formula_vec"]
    fvalid = batch["formula_valid"].bool()
    n_mols, n_elements = out.s.glob.size(0), fvec.size(1)
    valid = fvalid & (fmol >= 0) & (fmol < n_mols)
    # Mask padding values before reducing, avoiding dynamic indexing and host sync.
    mol_fvec = torch.zeros((n_mols, n_elements), dtype=torch.int16, device=fvec.device)
    mol_fvec.scatter_reduce_(0, fmol.clamp(0, n_mols - 1)[:, None].expand_as(fvec),
                             torch.where(valid[:, None], fvec, 0).to(torch.int16), reduce="amax")
    bb = BackboneOut(
        tok_h=tokens[0], glob=out.s.glob, pair_code=batch["pair_code"].to(torch.uint8), mol_tok=batch["mol_tok"],
        mol_atoms=batch["mol_atoms"], n_mols=v["n"][0].long(), row_state=out.s.row_state,
        spec_ll=out.e.spec_ll.float(), gate=queries[0].gate.float(), log_rho=out.log_rho.float(),
        table=out.e.table, peak_u=batch["peak_u"].long(), peak_w=batch["peak_w"].float(),
        peak_spec=batch["peak_spec"].long(), inst_spec=batch["inst_spec"].long(), u_valid=batch["u_valid"],
        up_spec=batch["up_spec"].long(), up_valid=batch["up_valid"], formula_mol=fmol, formula_vec=fvec.float(),
        mol_formula_vec=mol_fvec, slot_formula=index["slot_formula"].long(), frag_lo=batch["frag_lo"],
        frag_hi=batch["frag_hi"], frag_base=batch["frag_base"].long(), chunk_row=batch["chunk_row"].long(),
        frag_mol=batch["frag_mol"].long(), tok_mol=batch["tok_mol"].long(), tok_kind=batch["tok_kind"].long(),
        edge_overflow=out.e.edge_overflow, adduct_carrier=carrier, formula_valid=fvalid,
        fragment_routes=native_fragment_routes(batch, v) if fragment_routes else None,
        omni_r_cell=out.readout.detach().float() if out.readout is not None else None,
        instance_ordered_peaks=True,
        **(
            carrier_product_metadata(net, v, batch, index, queries[0].gate)
            if carrier_product
            else ({"peak_evidence_offset": peak_evidence_offset(net, batch, queries[0].gate)} if intensity_physics else {})
        ),
    )
    return SharedRead(out, bb)


@torch.no_grad()
def iso_head(model: IsoFormer, bb: BackboneOut, v: dict[str, torch.Tensor], shape: OmniShape,
             pre: PrecomputedBagCPU, meta: CandidateMeta | None = None, *,
             active_rows: torch.Tensor | None = None, edge_limit: int | None = None,
             library_features: LibraryEvidence | None = None,
             p_max: int | None = None) -> IsoFormerOut:
    """Apply the native readout with the same peak cap and hard-context mask as eval."""
    cfg = model.cfg
    eff_p_max = cfg.p_max if p_max is None else p_max
    bag, _ = build_peak_bag(v, bb, shape, p_max=eff_p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k,
                           compute_ann=cfg.use_subformula_ann, peak_dropout=0.0, pre=pre)
    if meta is not None:
        bag = bag._replace(cand_formula_id=meta.formula, cand_ev=meta.evidence, cand_ev_valid=meta.evidence_valid)
    route_kw = {"route_plan": pre.route_plan} if pre.route_plan is not None else {}
    return model(bb, bag, active_rows=active_rows, edge_limit=edge_limit, library_features=library_features, **route_kw)


def load_guarded_evidence(directory: Path, manifest_sha: str, table: Path, slate: Path | None, n_channels: int
                          ) -> tuple[pl.DataFrame, dict]:
    """Load channel values from a trusted, independently verified holdout proof.

    The receipt binds the guard-audited channel file to the exact filled slate and
    packed acquisitions. The caller pins the digest issued by that audit.
    """
    proof = directory / "evidence.json"
    stamp = receipt.file_digest(proof)
    if stamp["sha256"] != manifest_sha:
        raise ValueError("candidate evidence does not match the trusted guard receipt SHA-256")
    manifest = json.loads(proof.read_text())
    audit = manifest.get("guard", {})
    if (manifest.get("format") != "isoformer-candidate-evidence-v1"
            or not audit.get("sha256") or audit.get("overlap") != {"key": 0, "series": 0, "copy": 0}):
        raise ValueError("candidate evidence requires a key, series and copy holdout audit")
    if (manifest.get("queries") != receipt.file_digest(table / "queries.parquet")
            or manifest.get("slate") != receipt.file_digest(slate or table / "table.parquet")):
        raise ValueError("candidate evidence binds a different slate or a different packed acquisition table")
    path = directory / "channels.parquet"
    if manifest.get("channels") != receipt.file_digest(path):
        raise ValueError("candidate evidence channels differ from the guard receipt")
    columns = pl.read_parquet_schema(path)
    names = [name for name in EV_CHANNELS[:n_channels] if name in columns]
    return pl.read_parquet(path, columns=[*KEY, *names]), stamp


def candidate_metadata(rows: pl.DataFrame, evidence: pl.DataFrame | None, n_channels: int) -> CandidateMeta:
    # IDs only enter the model through valid same-formula equality, as in score-bags.
    fids = torch.from_numpy(rows.select(
        pl.col("formula").rank("dense").cast(pl.Int64).sub(1).fill_null(-1)
    ).to_series().to_numpy().copy())
    if evidence is None:
        return CandidateMeta(fids, None, None)
    names = EV_CHANNELS[:n_channels]
    keys = evidence.select(KEY).cast(rows.select(KEY).schema)
    if keys.is_duplicated().any() or not keys.sort(KEY).equals(rows.select(KEY).sort(KEY)):
        raise ValueError("guarded evidence must cover exactly the nominated (qid, ik14) rows")
    if not any(name in evidence.columns for name in names):
        return CandidateMeta(fids, None, None)
    values = rows.select(KEY).join(
        evidence.with_columns(keys.get_columns()), on=KEY, how="left", validate="1:1", maintain_order="left"
    ).select([
        pl.col(name).cast(pl.Float32) if name in evidence.columns else pl.lit(None, pl.Float32).alias(name)
        for name in names
    ]).to_numpy()
    if len(names) < n_channels:
        values = np.pad(values, ((0, 0), (0, n_channels - len(names))), constant_values=np.nan)
    observed = np.isfinite(values)
    return CandidateMeta(fids, torch.from_numpy(np.where(observed, values, 0.0)), torch.from_numpy(observed))


def batch_metadata(meta: CandidateMeta, shape: OmniShape, ci: np.ndarray, gi: np.ndarray,
                   pin: bool = False) -> CandidateMeta:
    """Project cell metadata onto the collator's padded candidate grid."""
    size = shape.units * shape.members, shape.cands
    tensors = []
    for source, fill in zip(meta, (-1, 0, False), strict=True):
        if source is None:
            tensors.append(None)
            continue
        grid = torch.full((size[0] * size[1], *source.shape[1:]), fill, dtype=source.dtype, pin_memory=pin)
        grid[gi] = source[ci]
        tensors.append(grid.reshape(*size, *source.shape[1:]))
    return CandidateMeta(*tensors)


def _iso_columns(out: IsoFormerOut) -> tuple[torch.Tensor, ...]:
    columns = (out.score, out.ll_weighted, out.r_iso, out.w_ll[:, None].expand_as(out.score))
    z = getattr(out, "z_absent", None)
    if z is None:
        return columns
    return (*columns, z[:, None].expand_as(out.score))


def select_slate(t: pl.DataFrame, queries: pl.DataFrame, slate: pl.DataFrame | None, per_formula: bool, *,
                 max_candidates: int = DEFAULT_MAX_CANDIDATES,
                 ) -> tuple[pl.DataFrame, odata.QueryCells, int]:
    """Fix candidate order, exact acquisition rows, and complete comparative units."""
    if type(max_candidates) is not int or not 1 <= max_candidates <= MAX_CANDIDATES:
        raise ValueError(f"max_candidates must be an integer in [1, {MAX_CANDIDATES}]")
    if t.select(KEY).is_duplicated().any() or queries["qid"].is_duplicated().any():
        raise ValueError("packed table or query identities repeat")
    if slate is not None:
        selected = slate.select(KEY).cast(t.select(KEY).schema)
        if selected.is_empty() or selected.select(KEY).is_duplicated().any():
            raise ValueError("slate must give distinct (qid, ik14) rows")
        t = selected.join(t, on=KEY, how="left", validate="1:1", maintain_order="left")
        if t["ok"].null_count():
            raise ValueError("slate contains rows missing from the packed table")
    if not t["ok"].all() or (t["row"] < 0).any():
        raise ValueError("comparative slate contains unpackable rows")
    q = queries.select("qid", "spectra").cast({"qid": t.schema["qid"]})
    t = t.with_row_index("cell").join(q, on="qid", how="left", validate="m:1", maintain_order="left")
    if t.is_empty() or t["spectra"].is_null().any() or (t["spectra"].list.len() == 0).any():
        raise ValueError("every comparative slate row requires a measured query")
    keys = ("qid", "formula") if per_formula else ("qid",)
    if per_formula and t["formula"].is_null().any():
        raise ValueError("formula-unit grouping requires a formula on every candidate")
    units = (t.group_by(keys).agg(nc=pl.len(), ns=pl.col("spectra").list.len().first())
             .sort("ns", "nc", *keys).with_row_index("unit"))
    cands = int(units["nc"].max())
    if cands > max_candidates:
        raise ValueError(f"a comparative unit exceeds {max_candidates} candidates; supply a narrower shortlist")
    cells = (t.select("cell", "row", "spectra", *keys)
             .join(units.select("unit", *keys), on=keys, validate="m:1", maintain_order="left")
             .explode("spectra", empty_as_null=False))
    return t.drop("cell", "spectra"), odata.QueryCells.of_terms(
        *(cells[k].to_numpy() for k in ("cell", "unit", "row", "spectra"))), cands


def packed_hits(path: Path, net: OmniModel) -> int:
    """Refuse a count from different graph/spectrum data or checkpoint vocabulary."""
    if not (path / "edges.npz").is_file():
        raise ValueError(f"{path} has no existing kinetic edge counts")
    count = json.loads((path / "count.json").read_text())
    if count.get("basis") != oeval.count_basis(path, net.cfg.adducts):
        raise ValueError("edge counts do not bind this packed table and checkpoint vocabulary")
    return int(count["widest"])


def library_query_map(inputs: Path, rows: pl.DataFrame, queries: pl.DataFrame, cells: odata.QueryCells,
                      query_key: str = "qid", bag_ids: Sequence[int] | None = None,
                      *, allow_subset: bool = False) -> np.ndarray:
    """Bind selected query rosters to the signed bags in the runtime's compact unit order."""
    roster = (*KEY, "row", "formula")
    selected = rows.select(roster)
    qids = selected.select("qid").unique()
    if query_key not in ("qid", "bag_id"):
        raise ValueError("library query key must be qid or bag_id")
    lists = pl.scan_parquet(inputs / "lists_s3.parquet").with_row_index("_signed_row")
    rank = "rank" if "rank" in lists.collect_schema() else "_signed_row"
    lists = lists.select("bag_id", *roster, "ok", rank).filter("ok")
    if bag_ids is not None:
        ids = pl.Series(bag_ids, dtype=lists.collect_schema()["bag_id"])
        if ids.len() != qids.height or ids.n_unique() != ids.len():
            raise ValueError("library bag IDs must name one distinct signed bag per selected query")
        lists = lists.filter(pl.col("bag_id").is_in(ids.implode()))
    signed = lists.collect()
    signed = signed.with_columns(qid=pl.col(query_key)).cast(selected.schema).join(qids, on="qid", how="semi")
    if allow_subset:
        missing = selected.join(signed.select(roster), on=list(roster), how="anti")
        if missing.height:
            raise ValueError("library sidecar subset contains candidates absent from the signed roster")
    else:
        if not signed.select(roster).sort(KEY).equals(selected.sort(KEY)):
            raise ValueError("library sidecar needs the complete signed candidate roster for each selected query")
        if not signed.sort("qid", rank).select(roster).equals(selected.sort("qid", maintain_order=True)):
            raise ValueError("library sidecar needs the signed native candidate order inside each query")
    query_bags = signed.select("qid", "bag_id").unique()
    if query_bags["qid"].is_duplicated().any() or query_bags["bag_id"].is_duplicated().any():
        raise ValueError("each selected query needs exactly one signed library bag")
    spectra = (pl.read_parquet(inputs / "bags.parquet", columns=["bag_id", "spectra"])
               .join(query_bags, on="bag_id", validate="1:1")
               .select("qid", pl.col("spectra").cast(pl.List(pl.Int64)).list.sort()).sort("qid"))
    chosen = (queries.cast(qids.schema).join(qids, on="qid", how="semi")
              .select("qid", pl.col("spectra").cast(pl.List(pl.Int64)).list.sort()).sort("qid"))
    if not spectra.equals(chosen):
        raise ValueError("library sidecar acquisitions differ from the counted queries")
    bag_by_cell = rows.select("qid").join(query_bags, on="qid", validate="m:1", maintain_order="left")["bag_id"]
    query_to_bag = np.full(len(cells.spec_off) - 1, -1, dtype=np.int64)
    query_to_bag[cells.query] = bag_by_cell.to_numpy()[cells.cell]
    return query_to_bag


def _omni_batch(out: OmniOut, net: OmniModel, v: dict[str, torch.Tensor], shape: OmniShape, *,
                unique_scans: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ll = out.e.spec_ll.float()
    weight = torch.ones_like(ll) if out.rho is None else out.rho
    r_cell = torch.zeros(shape.cells, device=ll.device) if out.readout is None else out.readout.float()
    cells = cell_sum(ll * weight, v["i_cell"], shape.cells)
    r_list = torch.zeros_like(r_cell)
    if out.readout_list is not None:
        inp = out.readout_list
        if unique_scans:
            # There is one instance per (candidate, scan), and a peak slot
            # already identifies its unit, scan and position.
            stats = list_stats(inp.key, inp.log_mass, inp.explained, shape.upeaks)
            r_list = net.readout.lists(inp.cell, inp.log_mass, inp.explained, inp.own, inp.w, stats, shape.cells)
        else:
            live = inp.cell < shape.cells
            ids, listed = list_post(net.readout.lists, inp.cell[live].long(), inp.key[live].long(),
                                    inp.log_mass[live], inp.explained[live], inp.own[live], inp.w[live])
            r_list[ids] = listed
    return cells + r_cell, r_cell, r_list


def _same_backbone(stored: Path, requested: Path | None, expected_sha: str | None) -> Path:
    if requested is None or requested.resolve() == stored.resolve():
        return stored if requested is None else requested
    if expected_sha is None and stored.is_file():
        expected_sha = receipt.file_digest(stored)["sha256"]
    if expected_sha is None or receipt.file_digest(requested)["sha256"] != expected_sha:
        raise ValueError("relocated backbone must match the ISO checkpoint's Omni SHA-256")
    if stored.is_file() and receipt.file_digest(stored)["sha256"] != expected_sha:
        raise ValueError("requested backbone differs from the original Omni checkpoint")
    return requested


def _scoring_models(ckpt: Path, device: torch.device, backbone: Path | None, backbone_sha: str | None,
                    allow_tuned_backbone: bool) -> tuple[IsoFormer, IsoFormerConfig, OmniModel, Path]:
    if allow_tuned_backbone:
        if backbone is None or backbone_sha is None or receipt.file_digest(backbone)["sha256"] != backbone_sha:
            raise ValueError("tuned serving requires the trusted SHA-256 of its exact base Omni backbone")
        model, cfg, net = load_scoring_models(ckpt, device, backbone_ckpt=backbone)
        return model, cfg, net, backbone
    model, cfg, recorded = load_isoformer(ckpt, device, frozen_only=True)
    backbone = _same_backbone(recorded, backbone, backbone_sha)
    return model, cfg, load_frozen_omni(backbone, device), backbone


def _bound_fingerprints(sidecar: Path, sha: str, packed: Path, records: int,
                        selected: np.ndarray) -> tuple[FpSidecar, dict]:
    from casmi.inverse.fingerprint import FP_DIM
    from casmi.isoformer.fp_sidecar import FpSidecar

    manifest_path = sidecar / "manifest.json"
    witness = receipt.file_digest(manifest_path)
    if witness["sha256"] != sha:
        raise ValueError("fingerprint sidecar manifest does not match the trusted SHA-256")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("packed") != receipt.file_digest(packed / "packed.json"):
        raise ValueError("fingerprint sidecar does not bind the trusted counted graph pack")
    outputs = manifest.get("outputs", {})
    for name in ("row_to_local.npy", "fp_off.npy", "fp_idx.npy", "fp_val.npy"):
        if outputs.get(name) != receipt.file_digest(sidecar / name):
            raise ValueError(f"fingerprint sidecar array does not match its manifest: {name}")
    fp = FpSidecar(sidecar)
    if fp.n_packed_mols != records or fp.fp_dim != FP_DIM:
        raise ValueError("fingerprint rows or dimensions differ from the counted graph pack")
    if (fp.row_to_local.ndim != 1 or fp.fp_off.ndim != 1 or fp.fp_idx.ndim != 1 or fp.fp_val.ndim != 1
            or not len(fp.fp_off) or fp.fp_off[0] != 0 or np.any(fp.fp_off[1:] < fp.fp_off[:-1])
            or fp.fp_off[-1] != len(fp.fp_idx) or len(fp.fp_idx) != len(fp.fp_val)):
        raise ValueError("fingerprint sidecar has malformed CSR coordinates")
    if ((selected < 0) | (selected >= records)).any():
        raise ValueError("fingerprint candidates lie outside the counted graph pack")
    locals_ = fp.row_to_local[selected]
    if ((locals_ < 0) | (locals_ >= len(fp.fp_off) - 1)).any():
        raise ValueError("fingerprint sidecar lacks one or more nominated molecules")
    return fp, witness


@torch.no_grad()
def score_packed(ckpt: Path, table: Path, output: Path, *, slate: Path | None = None,
                 backbone: Path | None = None, backbone_sha: str | None = None,
                 allow_tuned_backbone: bool = False,
                 per_formula: bool = False, workers: int = 2, max_units: int = 2,
                 compile_iso: bool = True, compare: Path | None = None, native_parity: bool = False,
                 guarded_evidence: Path | None = None, guarded_evidence_sha: str | None = None,
                 library_sidecar: Path | None = None, library_inputs: Path | None = None,
                 library_sha: str | None = None, library_query_key: str = "qid",
                 library_topology_sha: str | None = None,
                 library_bag_ids: Sequence[int] | None = None,
                 library_allow_subset: bool = False,
                 fp_sidecar: Path | None = None, fp_sidecar_sha: str | None = None,
                 graph_backbone: bool = False,
                 p_max_eval: int | None = None,
                 max_candidates: int = DEFAULT_MAX_CANDIDATES,
                 also_norag: bool = False,
                 tta_mode: str | None = None) -> dict:
    """Joint fp16 read and optional numeric comparison to a native score table.

    Report timing by head with CUDA events, device/host peaks, preprocessing wall
    time and whole-call wall time. A nominated slate can bound the measured workload.
    The width limit validates whole units and never truncates the comparative context.
    """
    from casmi.isoformer.tta import E2E_TTA_MODES

    if tta_mode is not None and tta_mode not in E2E_TTA_MODES:
        raise ValueError(f"unknown tta_mode={tta_mode!r}; expected None or one of {E2E_TTA_MODES}")
    if tta_mode is not None:
        graph_backbone = False
        native_parity = False
    if p_max_eval is not None and (isinstance(p_max_eval, bool) or not isinstance(p_max_eval, int) or p_max_eval <= 0):
        raise ValueError("p_max_eval must be a positive integer when provided")
    if (guarded_evidence is None) != (guarded_evidence_sha is None):
        raise ValueError("candidate evidence requires both its directory and the trusted guard receipt SHA-256")
    if (library_sidecar, library_inputs, library_sha).count(None) not in (0, 3):
        raise ValueError("library evidence requires a sidecar, signed input directory and trusted manifest SHA-256")
    if (library_bag_ids is not None or library_topology_sha is not None) and library_sidecar is None:
        raise ValueError("library bag IDs and topology require signed library evidence")
    if library_sidecar is not None and per_formula:
        raise ValueError("library evidence requires whole-query units")
    if (fp_sidecar is None) != (fp_sidecar_sha is None):
        raise ValueError("fingerprint evidence requires both its directory and the trusted manifest SHA-256")
    model_identity = checkpoint_digest(ckpt)
    use_expandable_segments()
    torch._dynamo.config.recompile_limit = 32
    dev = torch.device("cuda")
    require_fp32_matmul(dev)
    started = time.perf_counter()
    build = json.loads((table / "build.json").read_text())
    if build.get("rows_id") != rows_id(table / "packed"):
        raise ValueError("the table's rows belong to another graph pack")
    t = pl.read_parquet(table / "table.parquet", columns=[*KEY, "formula", "row", "ok"])
    queries = pl.read_parquet(table / "queries.parquet", columns=["qid", "spectra"])
    unique_scans = queries.select((pl.col("spectra").list.len() == pl.col("spectra").list.n_unique()).all()).item()
    rows, cells, cands = select_slate(t, queries, pl.read_parquet(slate) if slate else None, per_formula,
                                     max_candidates=max_candidates)
    store, spectra = PackedStore(table / "packed"), PackedSpectra.load(table / "spectra")
    raw_path = table / "raw_peaks.npy"
    source = Path(build["store"]) if build.get("store") else None
    raw = np.load(raw_path) if raw_path.is_file() else odata.store_peak_counts(spectra, source)

    model, cfg, net, backbone = _scoring_models(ckpt, dev, backbone, backbone_sha, allow_tuned_backbone)
    orig_local_idx = None
    denoise_mode = str(getattr(cfg, "denoise_mode", "raw"))
    if denoise_mode != "raw":
        spectra, orig_local_idx, raw, _dn_stats = denoise_packed_spectra_with_raw_peaks(spectra, raw, denoise_mode)
    if cands > DEFAULT_MAX_CANDIDATES:
        # build_peak_bag caps serving context at cfg.ctx_k over this entire unit.
        # The wider eval APIs can instead supply arbitrary pinned context masks.
        for layer in model.ax_layers:
            if layer.cand is not None:
                layer.cand.context_size = cfg.ctx_k
    if cfg.mol_contrastive_fp != (fp_sidecar is not None):
        raise ValueError("fingerprint evidence requires a matching checkpoint and signed fingerprint sidecar")
    fp, fp_proof = (None, None) if fp_sidecar is None else _bound_fingerprints(
        fp_sidecar, fp_sidecar_sha, table / "packed", len(store), rows["row"].unique().to_numpy()
    )
    absent = getattr(cfg, "use_absent_head", False)
    with_evidence = getattr(cfg, "use_cand_ev", False)
    stage3 = absent or with_evidence or getattr(cfg, "use_fit_summary", False)
    if stage3 and per_formula:
        raise ValueError("Stage 3 requires one intact mixed-formula query per unit")
    evidence = evidence_proof = None
    if guarded_evidence is not None:
        if not with_evidence:
            raise ValueError("the checkpoint has no candidate evidence head")
        evidence, evidence_proof = load_guarded_evidence(guarded_evidence, guarded_evidence_sha,
                                                        table, slate, cfg.n_ev_channels)
    library = library_proof = topology_proof = query_to_bag = None
    if library_sidecar is not None:
        if not cfg.library_analog or with_evidence:
            raise ValueError("library evidence requires a library-enabled IsoFormer without scalar candidate evidence")
        manifest = library_sidecar / "manifest.json"
        library_proof = receipt.file_digest(manifest)
        if library_proof["sha256"] != library_sha:
            raise ValueError("library evidence does not match the trusted sidecar manifest SHA-256")
        if cfg.library_topology != (library_topology_sha is not None):
            raise ValueError("library topology requires a matching checkpoint and trusted companion SHA-256")
        if cfg.library_topology:
            topology_proof = receipt.file_digest(library_sidecar / "topology" / "manifest.json")
            if topology_proof["sha256"] != library_topology_sha:
                raise ValueError("library topology does not match the trusted companion SHA-256")
        library = LibrarySidecar.open(library_sidecar, library_inputs, table / "spectra", table / "packed",
                                      donor_readout=cfg.library_donor_readout, flash_analog=cfg.library_flash_analog,
                                      topology=cfg.library_topology)
        query_to_bag = library_query_map(library_inputs, rows, queries, cells, library_query_key, library_bag_ids,
                                         allow_subset=library_allow_subset)
    meta = candidate_metadata(rows, evidence, getattr(cfg, "n_ev_channels", 0)) if stage3 else None
    names = SCORE_NAMES + (ABSENT_NAMES[:1] if absent else ())
    if per_formula and net.cfg.readout_list:
        raise ValueError("the Omni list head requires an entire query in one unit")
    if compile_iso:
        model.compile_hot_blocks()
    hits = packed_hits(table, net)
    ct = CostTables(store, spectra, table / "edges.npz")
    rs = odata.QueryReadSet(table.name, store, spectra, cells, cands=cands)
    edge_counts = ct.instance_edges(rs.i_mol, rs.i_spec)
    assert edge_counts is not None
    # Eager serving avoids Inductor/CUDA-graph overhead per bucket, while capping non-wide slates at 6
    # buckets keeps cold Triton `tl.constexpr` JIT compilations low on Kaggle T4 (vs 16 for wide slates).
    if compile_iso or graph_backbone:
        bucket_count = 3
    elif cands > DEFAULT_MAX_CANDIDATES:
        bucket_count = 16
    else:
        bucket_count = 6
    shapes, buckets = _pack_read_batches(rs, ct, cands, max_units=max_units, edge_counts=edge_counts,
                                         eval_pairs=750_000 if cands > 64 else 1_100_000, n_buckets=bucket_count)
    bounds = rs.item_off[np.r_[0, rs.ends]]
    edge_limits = np.add.reduceat(edge_counts, bounds[:-1])
    collators = [odata.QueryReadCollator(store, spectra, shape, raw) for shape in shapes]
    layouts = [shape.layout()[0] for shape in shapes]
    masses = adduct_carrier_array(net)
    carrier = torch.from_numpy(masses)
    graphs = ()
    if graph_backbone:
        pool_handle = torch.cuda.graph_pool_handle()
        graphs = tuple(GraphedForward(
            net, lambda v, shape=shape: shared_backbone(net, v, shape, hits, carrier,
                                                        carrier_product=cfg.use_carrier_product,
                                                        intensity_physics=cfg.intensity_physics),
            StaticBatch(shape, dev), torch.float16, pool=lambda: pool_handle,
        ) for shape in shapes)
    del t, queries, ct
    prep_seconds = time.perf_counter() - started

    eff_p_max = cfg.p_max if p_max_eval is None else p_max_eval

    def collate(i):
        bucket = int(buckets[i])
        collated = collators[bucket](rs, i, include_physical_slots=library is not None, include_mols=fp is not None)
        cpu = collated["buf"]
        pre = precompute_peak_bag_cpu(cpu, shapes[bucket], p_max=eff_p_max, s_max=cfg.s_max,
                                      peak_dropout=0.0, compute_ann=cfg.use_subformula_ann,
                                      adduct_carrier=masses, layout=layouts[bucket],
                                      precompute_cell_slots=unique_scans, fp_sidecar=fp, mol_rows=collated.get("mols"))
        ci, gi = rs.cells_of(i)
        grid = batch_metadata(meta, shapes[bucket], ci, gi, pin=True) if meta is not None else None
        features = None
        if library is not None:
            features = project_library(
                library, rs, i, query_to_bag, collated["slot_spec"], pre,
                orig_local_idx=orig_local_idx, spectra_off=spectra.off if orig_local_idx is not None else None,
            )
            if cfg.library_route_events != "none":
                a, z = rs.instances(i)
                pre = pre._replace(route_plan=stage_native_routes(
                    views(cpu, layouts[bucket]), shapes[bucket], pre, features, instance_edges=edge_counts[a:z],
                ))
            features = LibraryEvidence(*(None if x is None else x.pin_memory() for x in features))
        pinned = PrecomputedBagCPU(*(x.pin_memory() if x is not None and hasattr(x, "pin_memory") else x for x in pre))
        width = views(cpu, layouts[bucket])["q_n"]
        active = torch.nonzero((width > 0) & pre.bag_valid.any(-1)).flatten().pin_memory()
        return bucket, cpu.pin_memory(), pinned, ci, torch.from_numpy(gi).pin_memory(), grid, active, features

    n = rows.height
    ids, iso, iso_nr_list, omni, rc, rl, raw_ll, mol_ids, priors, timing = [], [], [], [], [], [], [], [], [], []
    emit_norag = bool(also_norag and library is not None)
    overflow = torch.zeros((), dtype=torch.int64, device=dev)
    checked_buckets = {}
    last_in_bucket = {int(bucket): i for i, bucket in enumerate(buckets)}
    loader_wait_s = parity_wall_s = 0.0
    copy_stream = torch.cuda.Stream(device=dev)
    # Asynchronous enqueue can otherwise make the allocator retain every batch
    # until its recorded consumer stream catches up.
    completion = [torch.cuda.Event() for _ in range(3)]
    queue_wait_s = 0.0
    workers = compile_cache.pool_size(workers)
    with ThreadPoolExecutor(max_workers=workers) as pool, cuda_autocast(dev, torch.float16):
        depth = min(2 * workers, len(rs.ends))
        pending = deque(pool.submit(collate, i) for i in range(depth))
        for i in range(len(rs.ends)):
            wait_at = time.perf_counter()
            bk, cpu, pre_cpu, ci, gi, grid, active_cpu, features = pending.popleft().result()
            loader_wait_s += time.perf_counter() - wait_at
            if i + depth < len(rs.ends):
                pending.append(pool.submit(collate, i + depth))
            fence = completion[i % len(completion)]
            if i >= len(completion):
                queue_at = time.perf_counter()
                fence.synchronize()
                queue_wait_s += time.perf_counter() - queue_at
            shape = shapes[bk]
            with torch.cuda.stream(copy_stream):
                device_buf = cpu.to(dev, non_blocking=True)
                pre = transfer_precomputed(pre_cpu, dev)
                gpu_meta = grid.to(dev) if grid is not None else None
                gpu_library = move_library(features, dev)
                active_rows = active_cpu.to(dev, non_blocking=True)
                pos = gi.to(dev, non_blocking=True)
            compute = torch.cuda.current_stream(dev)
            compute.wait_stream(copy_stream)
            for tensor in (device_buf, *pre, *(gpu_meta or ()), *(gpu_library or ()), active_rows, pos):
                if isinstance(tensor, torch.Tensor):
                    tensor.record_stream(compute)
            if pre.route_plan is not None and pre.route_plan.active_count:
                for tensor in pre.route_plan:
                    if tensor.is_cuda:
                        tensor.record_stream(compute)
            v = views(device_buf, layouts[bk])
            begin, midpoint, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            with cuda_autocast(dev, torch.float16):
                begin.record()
                if tta_mode is not None:
                    from casmi.isoformer.tta import score_e2e_tta_prod_v1

                    midpoint.record()
                    cfid = gpu_meta.formula if gpu_meta is not None else None
                    out = score_e2e_tta_prod_v1(
                        net,
                        model,
                        v,
                        shape,
                        hits,
                        pre,
                        enabled=True,
                        mode=tta_mode,
                        p_max=eff_p_max,
                        library_features=gpu_library,
                        route_plan=pre.route_plan,
                        cand_formula_id=cfid,
                    )
                    columns = _iso_columns(out)
                    columns_nr = None
                    if emit_norag:
                        pre_nr = pre._replace(route_plan=None) if pre.route_plan is not None else pre
                        out_nr = score_e2e_tta_prod_v1(
                            net,
                            model,
                            v,
                            shape,
                            hits,
                            pre_nr,
                            enabled=True,
                            mode=tta_mode,
                            p_max=eff_p_max,
                            library_features=None,
                            route_plan=None,
                            cand_formula_id=cfid,
                        )
                        columns_nr = _iso_columns(out_nr)
                    read = a = b = c = None
                    end.record()
                else:
                    read = (graphs[bk](device_buf) if graphs else
                            shared_backbone(net, v, shape, hits, carrier, carrier_product=cfg.use_carrier_product,
                                            intensity_physics=cfg.intensity_physics))
                    a, b, c = _omni_batch(read.omni, net, v, shape, unique_scans=unique_scans)
                    midpoint.record()
                    limit = int(edge_limits[i])
                    out = iso_head(model, read.backbone, v, shape, pre, gpu_meta, active_rows=active_rows, edge_limit=limit,
                                   library_features=gpu_library, p_max=eff_p_max)
                    columns = _iso_columns(out)
                    columns_nr = None
                    if emit_norag:
                        pre_nr = pre._replace(route_plan=None) if pre.route_plan is not None else pre
                        out_nr = iso_head(model, read.backbone, v, shape, pre_nr, gpu_meta, active_rows=active_rows,
                                          edge_limit=limit, library_features=None, p_max=eff_p_max)
                        columns_nr = _iso_columns(out_nr)
                    end.record()
            if read is not None:
                overflow += read.omni.e.edge_overflow + read.omni.e.hit_overflow
                overflow += (read.backbone.table.n > limit).to(overflow.dtype)
            timing.append((bk, begin, midpoint, end))
            ids.append(ci)
            if len(columns) != len(names):
                raise RuntimeError("checkpoint did not supply its configured ABSENT output")
            iso.append(torch.stack(columns, dim=-1).reshape(-1, len(names))[pos])
            if emit_norag:
                assert columns_nr is not None
                iso_nr_list.append(torch.stack(columns_nr, dim=-1).reshape(-1, len(names))[pos])
            if read is not None:
                omni.append(a[pos])
                rc.append(b[pos])
                rl.append(c[pos])
                ia, ie = rs.instances(i)
                raw_ll.append(read.omni.e.spec_ll[:ie - ia].float().clone())
                mols, _ = odata.first_unique(rs.i_mol[ia:ie])
                mol_ids.append(mols)
                priors.append(read.omni.prior[:len(mols)].float().clone())
            replay = bool(graphs and graphs[bk].graph is not None)
            probe = native_parity and bk not in checked_buckets and (not graphs or replay or i == last_in_bucket[bk])
            if probe:
                with cuda_autocast(dev, torch.float16):
                    parity_at = time.perf_counter()
                    ref = extract_backbone(net, v, shape, hits, read=True, carrier_product=cfg.use_carrier_product,
                                           intensity_physics=cfg.intensity_physics, omni_readout=cfg.use_omni_readout)
                    answer = iso_head(model, ref, v, shape, pre._replace(cell_slot_inst=None), gpu_meta,
                                      library_features=gpu_library, p_max=eff_p_max)
                    valid = v["q_prior"].reshape(out.score.shape).bool()
                    diffs = {}
                    for name, actual, expected in zip(names, columns, _iso_columns(answer), strict=True):
                        actual, expected = actual[valid], expected[valid]
                        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.0005, msg=name)
                        diffs[name] = float((actual - expected).abs().max())
                    if unique_scans and read.omni.readout_list is not None:
                        _, _, native_list = _omni_batch(read.omni, net, v, shape)
                        torch.testing.assert_close(c, native_list, atol=0.002, rtol=0.0005, msg="Omni list")
                        diffs["omni_r_list"] = float((c - native_list).abs().max())
                    checked_buckets[bk] = {"graph_replay": replay, "max_abs": diffs}
                    parity_wall_s += time.perf_counter() - parity_at
                    del ref, answer
            del read, a, b, c, out, columns, v, device_buf, pre, pre_cpu, cpu, grid, gpu_meta, active_rows
            del features, gpu_library
            fence.record(compute)
            if (i + 1) % 128 == 0:
                release_random()

    if int(overflow):
        raise RuntimeError(f"shared read overflowed {int(overflow)} kinetic edges or window hits")
    ci = np.concatenate(ids)
    if not np.array_equal(np.sort(ci), np.arange(n)):
        raise RuntimeError("joint read did not score every candidate exactly once")
    restore = np.argsort(ci)
    iso_cols = torch.cat(iso).cpu().numpy()[restore]
    if not np.isfinite(iso_cols).all():
        raise RuntimeError("joint read produced a nonfinite score")
    if tta_mode is not None:
        result = rows.select(*KEY).with_columns(
            **{name: pl.Series(iso_cols[:, i]) for i, name in enumerate(names)}
        )
    else:
        score0, cell, listed = [torch.cat(k).cpu().numpy()[restore].astype(np.float64) for k in (omni, rc, rl)]
        if not np.isfinite(score0 + listed).all():
            raise RuntimeError("joint read produced a nonfinite score")
        original = oeval.channels(rows, rs.i_cell, {
            "score": score0 + listed, "r_cell": cell, "r_list": listed,
            "prior": dict(zip(np.concatenate(mol_ids).tolist(), torch.cat(priors).cpu().tolist(), strict=True)),
            "ll": torch.cat(raw_ll).cpu().numpy(),
        })
        result = original.rename({k: f"omni_{k}" for k in original.columns if k not in KEY}).with_columns(
            **{name: pl.Series(iso_cols[:, i]) for i, name in enumerate(names)}
        )
    if absent:
        qids = rows["qid"].to_numpy()
        _, first = np.unique(qids, return_index=True)
        logits = dict(zip(qids[first].tolist(), iso_cols[first, -1].tolist(), strict=True))
        _, probabilities = bag_absent_probabilities(iso_cols[:, 0], qids, logits)
        result = result.with_columns(p_absent=pl.Series(probabilities.astype(np.float32)))
    if emit_norag:
        nr_cols = torch.cat(iso_nr_list).cpu().numpy()[restore]
        if not np.isfinite(nr_cols).all():
            raise RuntimeError("joint read produced a nonfinite norag score")
        result = result.with_columns(score_norag=pl.Series(nr_cols[:, 0]))
        if absent:
            qids = rows["qid"].to_numpy()
            _, first = np.unique(qids, return_index=True)
            nr_logits = dict(zip(qids[first].tolist(), nr_cols[first, -1].tolist(), strict=True))
            _, nr_probs = bag_absent_probabilities(nr_cols[:, 0], qids, nr_logits)
            result = result.with_columns(p_absent_norag=pl.Series(nr_probs.astype(np.float32)))
    parity = None
    if compare is not None:
        ref = pl.read_parquet(compare, columns=[*KEY, *SCORE_NAMES, *(ABSENT_NAMES if absent else ())])
        parity = score_parity(result, ref)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(output)
    first, steady = np.zeros(2), np.zeros(2)
    seen = set()
    for bk, a, b, c in timing:
        target = steady if bk in seen else first
        target += (a.elapsed_time(b) / 1000, b.elapsed_time(c) / 1000)
        seen.add(bk)
    return {
        "rows": n, "units": len(rs), "batches": len(rs.ends), "max_candidates": cands, "max_units": max_units,
        "precision": "fp16", "grouping": "formula" if per_formula else "query",
        "graph_backbone": graph_backbone,
        "prep_s": prep_seconds, "wall_s": time.perf_counter() - started,
        "omni_event_s": float(first[0] + steady[0]), "iso_event_s": float(first[1] + steady[1]),
        "first_bucket_omni_s": float(first[0]), "first_bucket_iso_s": float(first[1]),
        "steady_omni_s": float(steady[0]), "steady_iso_s": float(steady[1]),
        "steady_batches": len(timing) - len(seen), "loader_wait_s": loader_wait_s, "queue_wait_s": queue_wait_s,
        "native_parity_wall_s": parity_wall_s,
        "allocated_bytes": torch.cuda.max_memory_allocated(), "reserved_bytes": torch.cuda.max_memory_reserved(),
        "parity": parity,
        "native_bucket_max_abs": {bk: probe["max_abs"] for bk, probe in checked_buckets.items()},
        "native_bucket_graph_replay": {bk: probe["graph_replay"] for bk, probe in checked_buckets.items()},
        "model": model_identity, "backbone": receipt.file_digest(backbone),
        "candidate_limit": max_candidates,
        "packed_buckets": len(shapes),
        **({"allow_tuned_backbone": True} if allow_tuned_backbone else {}),
        **({"p_max_eval": eff_p_max} if p_max_eval is not None else {}),
        **({"fp_sidecar": fp_proof} if fp_proof is not None else {}),
        "table_build": receipt.file_digest(table / "build.json"),
        "edge_count": receipt.file_digest(table / "count.json"),
        "slate": receipt.file_digest(slate) if slate else None,
        "guarded_evidence": evidence_proof,
        "library_sidecar": library_proof,
        **({"library_topology": topology_proof} if topology_proof is not None else {}),
        "library_query_key": library_query_key if library_proof is not None else None,
    }


def score_parity(result: pl.DataFrame, ref: pl.DataFrame) -> dict:
    """Measure absolute differences and fail on missing candidates or divergent scores."""
    names = SCORE_NAMES + (ABSENT_NAMES if "z_absent" in result.columns else ())
    ref = ref.cast({k: result.schema[k] for k in KEY})
    if ref.select(KEY).is_duplicated().any() or len(ref) != len(result):
        raise ValueError("reference must contain exactly the shared slate")
    paired = result.select(*KEY, *names).join(
        ref, on=KEY, how="left", validate="1:1", maintain_order="left", suffix="_native"
    )
    a, b = paired.select(names).to_numpy(), paired.select(f"{k}_native" for k in names).to_numpy()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("reference and shared scoring must cover the same finite rows")
    np.testing.assert_allclose(a, b, atol=0.002, rtol=0.0005)
    return {"bitwise": bool(np.array_equal(a, b)),
            "max_abs": dict(zip(names, np.abs(a - b).max(0).tolist(), strict=True))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--table", required=True, type=Path, help="counted Omni packed table directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--slate", type=Path, help="frozen parquet of exact (qid, ik14) nominees")
    parser.add_argument("--backbone", type=Path, help="relocated copy of the ISO checkpoint's Omni weights")
    parser.add_argument("--backbone-sha256")
    parser.add_argument("--allow-tuned-backbone", action="store_true",
                        help="apply the IsoFormer checkpoint's trained overlay to the SHA-bound Omni base")
    parser.add_argument("--fp-sidecar", type=Path, help="directory containing the signed CountFP arrays")
    parser.add_argument("--fp-sidecar-sha256", help="trusted CountFP sidecar manifest SHA-256")
    parser.add_argument("--guarded-evidence", type=Path, help="directory containing trusted evidence.json and channels.parquet")
    parser.add_argument("--guarded-evidence-sha256", help="guard audit's independently pinned evidence.json SHA-256")
    parser.add_argument("--library-sidecar", type=Path, help="directory containing the signed library evidence arrays")
    parser.add_argument("--library-inputs", type=Path, help="the sidecar's signed bags and candidate lists")
    parser.add_argument("--library-sha256", help="independently pinned library sidecar manifest SHA-256")
    parser.add_argument("--library-topology-sha256", help="trusted native library topology companion SHA-256")
    parser.add_argument("--library-query-key", choices=("qid", "bag_id"), default="qid",
                        help="signed input column used as the packed table's query ID")
    parser.add_argument("--compare", type=Path, help="native fp16 eval scores on the exact same units")
    parser.add_argument("--native-parity", action="store_true",
                        help="check each bucket against a separate native forward, preferring captured replays")
    parser.add_argument("--per-formula", action="store_true", help="reproduce native formula units")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-units", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES,
                        help=f"maximum intact comparative unit width (up to {MAX_CANDIDATES})")
    parser.add_argument("--p-max-eval", type=int, default=None, help="override evaluation peak budget (default: cfg.p_max)")
    parser.add_argument("--graph-backbone", action="store_true", help="capture fixed-shape Omni backbone buckets")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = score_packed(args.ckpt, args.table, args.out, slate=args.slate, backbone=args.backbone,
                              backbone_sha=args.backbone_sha256, allow_tuned_backbone=args.allow_tuned_backbone,
                              fp_sidecar=args.fp_sidecar, fp_sidecar_sha=args.fp_sidecar_sha256,
                              per_formula=args.per_formula,
                              compare=args.compare, workers=args.workers, max_units=args.max_units,
                              native_parity=args.native_parity, guarded_evidence=args.guarded_evidence,
                              guarded_evidence_sha=args.guarded_evidence_sha256, graph_backbone=args.graph_backbone,
                              library_sidecar=args.library_sidecar, library_inputs=args.library_inputs,
                              library_sha=args.library_sha256, library_query_key=args.library_query_key,
                              library_topology_sha=args.library_topology_sha256,
                              p_max_eval=args.p_max_eval, max_candidates=args.max_candidates)
    print(json.dumps({**report, "usage": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
