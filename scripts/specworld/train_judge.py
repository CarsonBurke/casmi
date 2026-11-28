"""Fit and read ComplexJudge on registered V4 DB+generated bags.

The immutable JSON plan binds a local backend module (``provider``), the
V4 role audit, and the ordered candidate/query ledgers in ``splits``.
Each file binding is {"path": "...", "digest": {"sha256": "...", "bytes": N}}.
The backend exports `open_judge_data(plan, cfg, device)` and returns an
object whose `batches(split, epoch)` iterator emits `(qids, JudgeBatch)`.
It computes or gathers shared trunk and physics outputs on the admitted
device, with no persistent per-query-by-candidate atom-state cache.
Candidate slots are zero-based within qid. Padded slots follow valid ones.

The confidence run supervises exact metric keys on the same signed roles.
Its backend emits host `slot_rows` addressing candidates in the sorted
per-split ledger. The raw `generator_rollouts` ledger has
`split, qid, draw, ik14, key, valid, issued` columns. `issued` identifies the
usable distinct proposals after deduplication and budget selection. The
`generator_rollout_receipt` binds the `generator_checkpoint` input digest
and `generator_rollouts` output digest.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import statistics
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi import compile_cache, receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig
from casmi.specworld.training import V4_EPOCH_OWNERS, FitThroughput
from scripts.compset_align.read import _rhos
from scripts.frontier_autopsy.ranking import Layout
from scripts.iso_unified.evaluate import paired
from scripts.path_ion_full.audit import V4_CORPUS, open_audit

FORMAT = "casmi-specworld-judge-plan-v1"
AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
WITNESSES = Path("data/tmp/codex_frontier_autopsy_20261126/copy-qualified")
PANEL_RECEIPTS = {
    "np500-table": ("37917b9cea5a79de3ff1f36ba56c66aefa60a05726d52bc281fa9c56eec4748a", 500, 29),
    "w1-disjoint": ("236f2a4d38a9df074dfed5f9d0106aa7017e46dfb78cf1e3dead1f7351cf71ac", 1713, 55),
    "h1-k128": ("0b315993b0f3f5776e05978ea12cd5227f1489523de32298683e5f21be7640af", 154, 33),
}
PERM = "np500-table_perm"
PANELS = (*PANEL_RECEIPTS, PERM)
TRAIN_SPLITS = ("fit", "source-calibration")
PERM_CAP, RHO_CAP = .095, .15
QUERY_COLUMNS = ("qid", "family", "truth_key", "heavy")
CANDIDATE_COLUMNS = ("qid", "slot", "ik14", "key", "from_db", "is_true", "baseline")
_MOL_STATE_FIELDS = tuple(field.name for field in fields(MolState))
TARGET_IDS = ("qid", "slot", "ik14", "key", "is_true", "from_db")
CONFIDENCE_CONFIG = {
    "target": "exact-metric-key",
    "tanimoto_residual_weight": 0.,
    "weight": 1.,
    "swap_weight": 1.,
    "rank_weight": 1.,
    "isodiff_weight": 1.,
    "rank_cov_weight": 1.,
    "rho_cap": .12,
}
PHYSICS_RELEASES = {"casmi-specworld-physics-v3", "casmi-specworld-physics-v4"}


def confidence_protocol(stage_a_null_weight: float = 0., isodiff_atom_interaction: bool = False) -> dict:
    if not np.isfinite(stage_a_null_weight) or stage_a_null_weight < 0.:
        raise ValueError("Stage A null weight must be finite and nonnegative")
    config = CONFIDENCE_CONFIG.copy()
    if stage_a_null_weight:
        config["stage_a_null_weight"] = stage_a_null_weight
    if isodiff_atom_interaction:
        config["isodiff_atom_interaction"] = True
    return config


@dataclass(frozen=True)
class JudgeBatch:
    """One already-admitted fixed tensor bucket from the shared modules."""

    mol: MolState
    spec: SpecAnalogState
    physics: PhysicsOut
    correct: torch.Tensor
    from_db: torch.Tensor
    source_feat: torch.Tensor
    wrong_spec: SpecAnalogState | None = None
    wrong_physics: PhysicsOut | None = None
    wrong_valid: torch.Tensor | None = None
    slot_rows: np.ndarray | None = None  # Flat (qid, slot) ordinals on host; -1 for padding.
    wrong_rows: torch.Tensor | None = None


class JudgeData(Protocol):
    def batches(self, split: str, epoch: int) -> Iterator[tuple[np.ndarray, JudgeBatch]]: ...


@dataclass(frozen=True)
class Split:
    queries: Path
    candidates: Path


@dataclass(frozen=True)
class Plan:
    provider: str
    splits: dict[str, Split]
    upstream_inputs: dict[str, Path]
    bindings: dict
    witnesses: dict[str, pl.Series]
    confidence_roles: dict[str, ConfidenceRoles] | None = None


def _slot_layout(queries: pl.DataFrame, rows: pl.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray]:
    ids = queries["qid"].to_numpy()
    if not len(ids) or queries["qid"].n_unique() != len(ids) or queries["qid"].null_count():
        raise ValueError(f"{split}: query roster must contain unique qids")
    qids = rows["qid"].to_numpy()
    q_lookup = np.searchsorted(ids, qids)
    if (q_lookup == len(ids)).any() or not np.array_equal(ids[q_lookup], qids):
        raise ValueError(f"{split}: candidates address another query roster")
    ends = np.r_[0, np.bincount(q_lookup, minlength=len(ids)).cumsum()]
    if not np.array_equal(rows["slot"].to_numpy(), np.arange(len(rows)) - ends[q_lookup]):
        raise ValueError(f"{split}: candidate slots must be unique and contiguous")
    if not rows["is_true"].equals(
        rows["key"].eq(queries["truth_key"].gather(q_lookup)).fill_null(False)
    ):
        raise ValueError(f"{split}: candidate labels differ from the registered metric key")
    return ids, ends


@dataclass(frozen=True)
class ConfidenceRoles:
    qids: np.ndarray
    ends: np.ndarray
    exact: np.ndarray
    from_db: np.ndarray

    @classmethod
    def open(cls, split: str, roles: Split) -> ConfidenceRoles:
        queries = pl.read_parquet(roles.queries, columns=["qid", "truth_key"]).sort("qid")
        rows = pl.read_parquet(roles.candidates, columns=TARGET_IDS).sort("qid", "slot")
        ids, ends = _slot_layout(queries, rows, split)
        if (rows.is_empty() or rows.select("ik14", "key", "is_true", "from_db").null_count().row(0) != (0, 0, 0, 0)
                or rows.schema["from_db"] != pl.Boolean):
            raise ValueError(f"{split}: confidence requires complete signed candidate roles")
        return cls(ids, ends, rows["is_true"].to_numpy(), rows["from_db"].to_numpy())

    def slots(self, qids: np.ndarray, batch: JudgeBatch) -> tuple[np.ndarray, np.ndarray]:
        if batch.slot_rows is None:
            raise ValueError("confidence backend must bind actual tensor candidates via slot_rows")
        groups = np.searchsorted(self.qids, qids)
        if not np.array_equal(self.qids[groups.clip(max=len(self.qids) - 1)], qids):
            raise ValueError("confidence batch addresses an unregistered query")
        batch_size, width = batch.mol.cand_valid.shape
        counts = self.ends[groups + 1] - self.ends[groups]
        if batch_size != len(qids) or (counts > width).any():
            raise ValueError("confidence batch lacks registered candidate slots")
        cols = np.arange(width)[None, :]
        valid = cols < counts[:, None]
        slots = np.where(valid, self.ends[groups, None] + cols, -1)
        if not np.array_equal(slots, batch.slot_rows):
            raise ValueError("confidence batch candidate order differs from the signed slot ledger")
        return valid, slots[valid]

    def pack(self, qids: np.ndarray, batch: JudgeBatch) -> tuple[torch.Tensor, int, int]:
        valid, take = self.slots(qids, batch)
        label = np.zeros((3, *valid.shape), dtype=bool)
        label[0] = valid
        label[1, valid] = self.exact[take]
        label[2, valid] = self.from_db[take]
        db = int(self.from_db[take].sum())
        return torch.from_numpy(label).to(batch.correct.device, non_blocking=True), db, len(take) - db


def _unsealed(path: Path) -> Path:
    """Reject both declared and symlink-resolved access to the sealed panel."""
    def check(candidate: Path) -> None:
        if any(part.lower().startswith("h2_frozen_") for part in candidate.parts):
            raise ValueError("SpecWorld judge inputs cannot address a sealed H2 artifact")

    check(path)
    bound = path.resolve()
    check(bound)
    return bound


def _bind(entry: dict, *, expected_path: Path | None = None) -> Path:
    path = _unsealed(Path(entry["path"]))
    if expected_path is not None and path != expected_path.resolve():
        raise ValueError(f"unexpected registered input path: {path}")
    if receipt.file_digest(path) != entry["digest"]:
        raise ValueError(f"changed registered input: {path}")
    return path


def _read(path: Path) -> dict:
    return json.loads(_unsealed(path).read_text())


def _witnesses(split: Split, name: str) -> pl.Series:
    root = "np500-table" if name == PERM else name
    proof = WITNESSES / f"{root}.json"
    digest, count, cases = PANEL_RECEIPTS[root]
    if receipt.file_digest(proof)["sha256"] != digest:
        raise ValueError(f"frontier receipts changed for {name}")
    query_file, pair_file = (
        _bind({"path": str(path), "digest": expected})
        for path, expected in zip(
            (WITNESSES / f"{root}-queries.parquet", WITNESSES / f"{root}-pairs.parquet"),
            _read(proof)["inputs"]["outputs"], strict=True,
        )
    )
    archived = pl.read_parquet(query_file, columns=["qid", "family"]).sort("qid")
    actual = pl.read_parquet(split.queries, columns=["qid", "family"]).sort("qid")
    if len(actual) != count or not archived.equals(actual.cast(archived.schema)):
        raise ValueError(f"{name} query and family roster differs from the archived frontier")
    severe = (
        pl.read_parquet(pair_file, columns=["qid", "engine", "same_formula", "shared_miss_5"])
        .filter(pl.col("engine") == "consensus", "same_formula", "shared_miss_5")["qid"].unique()
    )
    if len(severe) != cases:
        raise ValueError(f"{name} archived shared misses changed")
    return severe.cast(actual.schema["qid"])


def _verify_wrong_scans(queries: pl.LazyFrame, members: pl.LazyFrame, owner_keys: pl.LazyFrame) -> None:
    has_declared_keys = "wrong_keys" in queries.collect_schema()
    scans = queries.select(
        pl.col("owner").cast(pl.Int64),
        "truth_key",
        pl.col("scans").cast(pl.List(pl.Int64)),
        pl.col("wrong_scans").cast(pl.List(pl.Int64)),
        *(("wrong_keys",) if has_declared_keys else ()),
    ).with_row_index("_query")
    invalid = scans.filter(
        pl.col("wrong_scans").is_null()
        | (pl.col("wrong_scans").list.len() == 0)
        | pl.col("wrong_scans").list.eval(pl.element().is_null()).list.any()
        | (pl.col("wrong_scans").list.set_intersection("scans").list.len() > 0)
    ).select(pl.len()).collect(engine="streaming").item()
    if invalid:
        raise ValueError("confidence fit requires nonempty wrong scans disjoint from the observed scans")
    scan_owners = members.select(
        wrong_owner=pl.col("owner"), wrong_scans=pl.col("measured")
    ).explode("wrong_scans", empty_as_null=False).drop_nulls("wrong_scans")
    wrong_keys = owner_keys.select(wrong_owner="owner", wrong_key="measured_key")
    measured_pairs = (
        scans.explode("wrong_scans", empty_as_null=False)
        .join(scan_owners, on="wrong_scans", how="left")
        .join(wrong_keys, on="wrong_owner", how="left")
    )
    collisions = (
        measured_pairs
        .select(
            (pl.col("owner") == pl.col("wrong_owner")).any().alias("owner"),
            (pl.col("truth_key") == pl.col("wrong_key")).any().alias("key"),
            pl.col("wrong_key").is_null().any().alias("missing"),
        )
        .collect(engine="streaming").row(0, named=True)
    )
    if collisions["owner"]:
        raise ValueError("confidence fit right and wrong scans must have different measured owners")
    if collisions["key"]:
        raise ValueError("confidence fit right and wrong scans must have different metric keys")
    if collisions["missing"]:
        raise ValueError("confidence fit wrong scans must bind a measured metric key")
    if has_declared_keys:
        mismatches = (
            measured_pairs.group_by("_query").agg(
                measured=pl.col("wrong_key").unique().sort(),
                declared=pl.col("wrong_keys").first().list.sort(),
            )
            .filter(~pl.col("measured").eq(pl.col("declared")).fill_null(False))
            .select(pl.len()).collect(engine="streaming").item()
        )
        if mismatches:
            raise ValueError("declared wrong-spectrum masks differ from measured donor keys")


def _train_roles(splits: dict[str, Split], corpus: dict, audit: dict, *, confidence: bool = False) -> None:
    """Verify all measured fit roles and close held owners, keys and scan copies."""
    def corpus_file(name):
        return _bind({"path": str(V4_CORPUS / name), "digest": corpus["outputs"][name]})

    fit = audit["fit_binding"]
    key_path, key_digest = next(
        (name, digest) for name, digest in audit["inputs"].items()
        if name.endswith("/corrected_corpus_metric_keys.parquet")
    )
    owner_keys = pl.scan_parquet(_bind({"path": key_path, "digest": key_digest})).select(
        owner=pl.col("mol_id").cast(pl.Int64), measured_key=pl.col("metric_key")
    )
    members = pl.scan_parquet(_bind({
        "path": str(V4_CORPUS / "members.parquet"), "digest": fit["members"],
    })).select(owner=pl.col("mol_id").cast(pl.Int64), measured=pl.col("spectra").cast(pl.List(pl.Int64)))
    blocked_keys = pl.scan_parquet(corpus_file("blocked-keys.parquet")).select(
        pl.col("metric_key").alias("key")
    )
    blocked_scans = np.load(corpus_file("blocked-copy-scans.npy"), mmap_mode="r", allow_pickle=False)
    blocked_owners = np.load(corpus_file("blocked-owners.npy"), mmap_mode="r", allow_pickle=False)
    families = []
    owners = []
    for name in TRAIN_SPLITS:
        split = splits[name]
        q = pl.scan_parquet(split.queries)
        identity = q.select("qid", "family", "owner", "truth_key").collect(engine="streaming")
        if (identity.is_empty() or identity.null_count().row(0) != (0, 0, 0, 0)
                or identity["qid"].n_unique() != len(identity)
                or np.isin(identity["owner"].to_numpy(), blocked_owners).any()):
            raise ValueError(f"{name}: invalid or held query roles")
        represented = identity.lazy().cast({"owner": pl.Int64}).join(owner_keys, on="owner", how="left")
        if represented.filter(
            pl.col("measured_key").is_null() | (pl.col("truth_key") != pl.col("measured_key"))
        ).select(pl.len()).collect().item():
            raise ValueError(f"{name}: truth key differs from the V4 measured owner")
        scans = q.select(
            "qid", pl.col("owner").cast(pl.Int64), pl.col("scans").cast(pl.List(pl.Int64))
        ).join(members, on="owner", how="left", validate="m:1")
        invalid = scans.filter(
            pl.col("measured").is_null() | pl.col("scans").is_null() | (pl.col("scans").list.len() == 0)
            | (pl.col("scans").list.set_difference("measured").list.len() > 0)
        ).select(pl.len()).collect().item()
        if invalid:
            raise ValueError(f"{name}: query scans are outside their V4 measured owner")
        if confidence and name == "fit":
            _verify_wrong_scans(q, members, owner_keys)
        for col in ("scans", "donor_scans", *(("wrong_scans",) if name == "fit" else ())):
            active = q.select(pl.col(col).explode().drop_nulls().unique()).collect(engine="streaming")[col]
            if np.isin(active.to_numpy(), blocked_scans).any():
                raise ValueError(f"{name}: held physical scan in {col}")
            if col != "scans":
                v4_scans = members.select(
                    pl.col("measured").explode().drop_nulls().unique().alias(col)
                )
                outside_v4 = active.to_frame().lazy().cast({col: pl.Int64}).join(
                    v4_scans, on=col, how="anti"
                ).select(pl.len()).collect(engine="streaming").item()
                if outside_v4:
                    raise ValueError(f"{name}: non-V4 physical scan in {col}")
        keys = pl.scan_parquet(split.candidates).select("key").unique()
        for source in (keys, q.select(pl.col("truth_key").alias("key")).unique()):
            overlap = source.join(blocked_keys, on="key", how="semi").select(pl.len()).collect(engine="streaming").item()
            if overlap:
                raise ValueError(f"{name}: embargoed metric key in judge training")
        families.append(set(identity["family"]))
        owners.append(set(identity["owner"]))
    if families[0] & families[1] or owners[0] & owners[1]:
        raise ValueError("fit and source calibration share a family or measured owner")


def _verify_rollouts(
    splits: dict[str, Split], upstream: dict[str, Path], bindings: dict, *, corpus: dict | None = None,
) -> None:
    from scripts.specworld.judge_rollouts import (
        TRAIN_IDS,
        _verify_tape_receipt,
        open_rollouts,
        verify_projection,
    )

    required = {"generator_rollouts", "generator_checkpoint", "generator_rollout_receipt", "generator_training_queries"}
    if not required <= upstream.keys():
        raise ValueError("confidence fit requires the bound generator checkpoint, draw ledger, query sidecar and receipt")
    proof = _read(upstream["generator_rollout_receipt"])
    _verify_tape_receipt(proof, bindings)
    rollouts = open_rollouts(
        upstream["generator_rollouts"], upstream["generator_training_queries"], proof, expected_corpus=corpus,
    )
    queries = {
        name: pl.read_parquet(split.queries, columns=[
            *(TRAIN_IDS[1:] if name in TRAIN_SPLITS else ("qid", "truth_key")),
            *(("generator_scans", "wrong_scans") if name == "fit" else ()),
        ])
        for name, split in splits.items()
    }
    candidates = {
        name: pl.read_parquet(split.candidates, columns=["qid", "ik14", "key", "from_db"])
        for name, split in splits.items()
    }
    verify_projection(rollouts, queries, candidates)


def _verify_perm_generated(splits: dict[str, Split]) -> None:
    identities = ("qid", "ik14", "key")

    def generated(name: str) -> pl.DataFrame:
        return (
            pl.read_parquet(splits[name].candidates, columns=[*identities, "from_db"])
            .filter(~pl.col("from_db")).select(identities).sort(identities)
        )

    right, wrong = generated("np500-table"), generated(PERM)
    if right.is_empty() or not right.equals(wrong.cast(right.schema)):
        raise ValueError("confidence SwapGuard requires the same nonempty generated drawings on both NP500 lanes")


def open_plan(path: Path, *, confidence: bool = False) -> Plan:
    path = _unsealed(path)
    plan = _read(path)
    if plan["format"] != FORMAT or set(plan["splits"]) != {*PANELS, *TRAIN_SPLITS}:
        raise ValueError("judge plan must bind a V4 fit, independent source calibration and the four held lanes")
    audit_path = _bind(plan["v4_audit"], expected_path=AUDIT)
    audit = open_audit(audit_path)
    fit = audit["fit_binding"]
    corpus = _read(_bind({"path": str(V4_CORPUS / "manifest.json"), "digest": fit["corpus"]}))
    provider = plan["provider"]["module"]
    found = importlib.util.find_spec(provider)
    if found is None or found.origin is None:
        raise ValueError(f"judge backend {provider} is unavailable")
    _bind(plan["provider"], expected_path=Path(found.origin))
    upstream = {name: _bind(entry) for name, entry in plan["upstream_inputs"].items()}
    if not upstream:
        raise ValueError("judge plans must bind their upstream module inputs")
    splits = {
        name: Split(_bind(roles["queries"]), _bind(roles["candidates"]))
        for name, roles in plan["splits"].items()
    }
    _train_roles(splits, corpus, audit, confidence=confidence)
    witnesses = {name: _witnesses(splits[name], name) for name in PANELS}
    bindings = {"plan": receipt.file_digest(path), "v4_audit": plan["v4_audit"]["digest"]}
    targets = None
    if confidence:
        _verify_rollouts(splits, upstream, plan["upstream_inputs"], corpus=fit["corpus"])
        _verify_perm_generated(splits)
        targets = {name: ConfidenceRoles.open(name, splits[name]) for name in (*TRAIN_SPLITS, *PANELS)}
        bindings["confidence"] = CONFIDENCE_CONFIG.copy()
    return Plan(provider, splits, upstream, bindings, witnesses, targets)


def static_candidate_bag(mol: MolState) -> None:
    """Specialize K so finalist count stays constant, with atom and peak widths dynamic."""
    torch._dynamo.mark_static(mol.h_atom, 1)
    torch._dynamo.mark_static(mol.psi_slots, 2)


class Objective(nn.Module):
    """Fit pure spectrum logits, including wrong-spectrum finalists and absence."""

    def __init__(
        self, judge: nn.Module, pair_weight: float, *, confidence: bool = False, stage_a_null_weight: float = 0.,
    ):
        super().__init__()
        self.judge = judge
        self.pair_weight = pair_weight
        self.confidence = confidence
        self.stage_a_null_weight = stage_a_null_weight

    def forward(
        self, batch: JudgeBatch, keep: torch.Tensor, correct: torch.Tensor,
    ) -> torch.Tensor:
        from casmi.specworld.judge import complex_judge_loss

        mol = replace(batch.mol, cand_valid=keep)
        wrong_mol = mol
        if (rows := batch.wrong_rows) is not None:
            wrong_mol = replace(mol, **{
                name: value.index_select(0, rows)
                for name in _MOL_STATE_FIELDS if (value := getattr(mol, name)) is not None
            })
        if batch.wrong_valid is not None:
            wrong_mol = replace(wrong_mol, cand_valid=wrong_mol.cand_valid & batch.wrong_valid)
        stage_a = perm_stage_a = None
        if self.stage_a_null_weight:
            output, stage_a = self.judge.with_stage_a(mol, batch.spec, batch.physics)
            wrong, perm_stage_a = self.judge.with_stage_a(wrong_mol, batch.wrong_spec, batch.wrong_physics)
        else:
            output = self.judge(mol, batch.spec, batch.physics)
            wrong = self.judge(wrong_mol, batch.wrong_spec, batch.wrong_physics)
        if self.confidence:
            return complex_judge_loss(
                output, correct, perm=wrong, perm_rows=batch.wrong_rows, pair_weight=self.pair_weight,
                stage_a=stage_a, perm_stage_a=perm_stage_a, stage_a_null_weight=self.stage_a_null_weight,
                confidence_weight=CONFIDENCE_CONFIG["weight"],
                confidence_swap_weight=CONFIDENCE_CONFIG["swap_weight"],
                isodiff_weight=CONFIDENCE_CONFIG["isodiff_weight"],
                rank_cov_weight=CONFIDENCE_CONFIG["rank_cov_weight"],
                tanimoto_residual_weight=CONFIDENCE_CONFIG["tanimoto_residual_weight"],
            )
        return complex_judge_loss(output, correct, perm=wrong, pair_weight=self.pair_weight)


def train(judge: nn.Module, backend: JudgeData, args, throughput: FitThroughput,
          *, targets: ConfidenceRoles | None = None) -> list[dict]:
    from casmi.specworld.judge import truth_deleted_valid

    optimizer = torch.optim.AdamW(judge.parameters(), lr=args.lr, fused=True)
    objective = torch.compile(
        Objective(judge, args.pair_weight, confidence=args.confidence, stage_a_null_weight=args.stage_a_null_weight),
        dynamic=True, fullgraph=True,
    )
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    report = []
    updates = 0
    pipeline_start, begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    for epoch in range(args.epochs):
        judge.train()
        epoch_start = time.monotonic()
        aggregate = torch.zeros((), device="cuda")
        count = 0
        timings = []
        wall = []
        source_db = source_gen = 0
        mismatches = torch.zeros((), device="cuda", dtype=torch.int32) if targets is not None else None
        wrong_roles = torch.zeros_like(mismatches) if mismatches is not None else None
        query_visits = 0
        batches = iter(backend.batches("fit", epoch))
        while True:
            tick = time.perf_counter()
            timed = count >= 5 and (args.profile or (count + 1) % 1000 == 0)
            if timed:
                pipeline_start.record()
            item = next(batches, None)
            if item is None:
                break
            qids, batch = item
            query_visits += len(qids)
            if batch.wrong_spec is None or batch.wrong_physics is None:
                raise ValueError("registered V4 fit must supply matched wrong spectra and their physics")
            if timed:
                begin.record()
            static_candidate_bag(batch.mol)
            keep = truth_deleted_valid(batch.mol.cand_valid, batch.correct, batch.from_db, generator=generator)
            if targets is not None:
                if batch.wrong_valid is None or batch.wrong_valid.shape != keep.shape:
                    raise ValueError("confidence fit requires a matched wrong-spectrum role mask")
                labels, db_count, gen_count = targets.pack(qids, batch)
                source_db += db_count
                source_gen += gen_count
                # Report role errors before writing an artifact without syncing each CUDA batch.
                valid, exact, from_db = labels.unbind(0)
                bad_role = ((batch.correct != exact) | (batch.from_db != from_db)) & valid
                mismatches += (bad_role | (batch.mol.cand_valid != valid)).sum(dtype=torch.int32)
                wrong_roles += (keep & batch.wrong_valid).sum(dtype=torch.int32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(batch, keep, batch.correct & keep)
            loss.backward()
            optimizer.step()
            aggregate += loss.detach()
            count += 1
            updates += 1
            if timed:
                end.record()
                end.synchronize()
                timings.append(begin.elapsed_time(end))
                wall.append(1e3 * (time.perf_counter() - tick))
                throughput.record(updates, pipeline_start, end, warmup=5,
                                  graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"])
            if getattr(args, "profile", False) and count >= 25:
                break
            if count % 1000 == 0:
                print(json.dumps({"epoch": epoch + 1, "step": count,
                                  "mean_loss": float(aggregate / count),
                                  "compiled_graphs": torch._dynamo.utils.counters["stats"]["unique_graphs"]}),
                      flush=True)
        if count == 0:
            raise ValueError("registered judge fit split emitted no batches")
        mean_loss = float(aggregate / count)
        if not np.isfinite(mean_loss):
            raise ValueError("judge fit produced a nonfinite objective")
        if targets is not None:
            if int(mismatches):
                raise ValueError("confidence fit emitted labels or masks inconsistent with the signed slots")
            if not source_db or not source_gen:
                raise ValueError("confidence fit streamed no DB rows or no generated rows")
            if not int(wrong_roles):
                raise ValueError("confidence fit streamed no usable wrong-spectrum roles")
        summary = {
            "epoch": epoch + 1, "steps": count, "query_visits": query_visits, "mean_loss": mean_loss,
            "compiled_graphs": torch._dynamo.utils.counters["stats"]["unique_graphs"],
            "wall_ms_per_step": 1e3 * (time.monotonic() - epoch_start) / count,
        }
        if timings:
            summary.update(median_judge_update_ms=statistics.median(timings),
                           median_pipeline_ms=statistics.median(wall),
                           measured_steps=len(timings))
        if targets is not None:
            summary.update(confidence_db_roles=source_db, confidence_generated_roles=source_gen,
                           confidence_wrong_roles=int(wrong_roles))
        report.append(summary)
        print(json.dumps(summary), flush=True)
    return report


class ComponentEmit(nn.Module):
    """Expose the local physical component's signed frozen states without duplicate peak encoding."""

    def __init__(self, component: nn.Module, *, max_cuts: int = 2):
        super().__init__()
        self.component = component
        self.shared_trunks = hasattr(component, "mol_trunk")
        self.max_cuts = max_cuts

    def encode_molecules(self, inputs):
        """Share the structure trunk and cut cascade across spectrum-only views."""
        mol = inputs.mol
        if not self.shared_trunks:
            return self.component.adapter.molecules(mol), None
        state = self.component.mol_trunk(mol)
        fragments = self.component.physics.encode_fragments(
            state, mol.frag_mass, mol.frag_mask, mol.frag_valid, inputs.frag_counts, mol,
        )
        return state, fragments

    def forward(self, inputs, state: MolState | None = None, *, fragments=None, rows=None, query=None) -> tuple[
        MolState, SpecAnalogState, PhysicsOut,
    ]:
        if state is None:
            state, fragments = self.encode_molecules(inputs)
        if self.shared_trunks:
            if query is None:
                query = self.component.spec_trunk(inputs.spec)
            if rows is None:
                result = self.component.emit(state, inputs, query=query, atom_map=True, fragments=fragments)
            else:
                result = self.component.emit(state, inputs, rows, query=query, atom_map=True, fragments=fragments)
            return state, query, result
        from casmi.specworld.physics import PhysicsChemistry

        mol, spec = inputs.mol, inputs.spec
        query = self.component.adapter.spectra(spec, inputs.scan_charge, inputs.scan_delta, inputs.native_ce)
        chemistry = PhysicsChemistry(
            frag_counts=inputs.frag_counts, peak_scan_id=spec.peak_scan_id, scan_charge=inputs.scan_charge,
            scan_pmz=spec.scan_pmz, scan_delta=inputs.scan_delta,
        )
        result = self.component.physics(state, query, mol.frag_mass, mol.frag_mask, mol.frag_valid, chemistry=chemistry)
        return state, query, result


def open_component(
    path: Path, device: torch.device, *, fit_binding: dict | None = None, held_report: Path | None = None,
):
    """Load the registry's in-house V4 physics component and its input contract."""
    from scripts.specworld import train_physics

    path = _unsealed(path)
    fit_path = _unsealed(path.with_name("fit.json"))
    proof = _read(fit_path)
    release = proof["format"]
    model_options = {}
    if release == "casmi-specworld-physics-v4":
        loader = getattr(train_physics, "load_fit_checkpoint", None)
        if loader is None:
            raise ValueError("physics v4 requires its released checkpoint reader")
        ckpt, proof, digest, version = loader(path)
        if version != 4 or proof["format"] != release:
            raise ValueError("physics v4 checkpoint and selected epoch receipt disagree")
        model_options["head_version"] = version
    else:
        digest = receipt.file_digest(path)
        if release != train_physics.FORMAT or proof["checkpoint"] != digest:
            raise ValueError("physics checkpoint differs from its signed V4 fit")
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if (ckpt["format"] != release or ckpt["fit_binding"] != proof["fit_binding"]
            or (fit_binding is not None and ckpt["fit_binding"] != fit_binding)):
        raise ValueError("physics checkpoint does not bind the current V4 measured roles")
    max_cuts = ckpt.get("max_cuts", 2)
    if release == "casmi-specworld-physics-v3" and (
        ckpt["encoders"] != train_physics.ENCODERS or proof["encoders"] != train_physics.ENCODERS
        or max_cuts != proof["max_cuts"]
        or "profile" in proof or ckpt["steps"] != proof["steps"]
        or ckpt["config"] != proof["config"] or ckpt["physics_width"] != proof["physics_width"]
        or not ckpt["primary_acquisitions"] == proof["primary_acquisitions"] == proof["epoch_owner_visits"]
    ):
        raise ValueError("judge requires the completed signed full-owner physics v3 fit")
    if held_report is not None:
        held = _read(_unsealed(held_report))
        held_inputs = held.get("inputs", {})
        if (held.get("format") != release or held.get("checkpoint") != digest
                or held.get("max_cuts", 2) != max_cuts or held.get("encoders") != proof.get("encoders")
                or held_inputs.get(str(fit_path.resolve())) != receipt.file_digest(fit_path)
                or held_inputs.get(str(AUDIT.resolve())) != ckpt["fit_binding"].get("audit")
                or {"w1", "h1-k128", "np500-table", PERM} - set(held.get("panels", {}))):
            raise ValueError("physics held report does not bind the released checkpoint and required lanes")
    cfg = SpecWorldConfig(**ckpt["config"])
    component = train_physics.PhysicsComponent(cfg, ckpt["physics_width"], **model_options)
    component.load_state_dict(ckpt["model"])
    emit = ComponentEmit(component, max_cuts=max_cuts).to(device).eval().requires_grad_(False)
    return cfg, emit, digest


class ComponentFitData:
    """Isolated signed V4 catalogue fit and matched wrong scans. No generated fit rows."""

    def __init__(self, data, emit, args):
        self.data, self.args = data, args
        self.emit = torch.compile(emit, dynamic=True, fullgraph=True)
        self.encode = torch.compile(emit.encode_molecules, dynamic=True, fullgraph=True)
        eligible = data.scans[data.wrong_scan[data.scans] >= 0]
        self.owners = data.scan_member[eligible]
        order = np.argsort(self.owners, kind="stable")
        self.scans = eligible[order]
        starts = np.r_[True, self.owners[order][1:] != self.owners[order][:-1]]
        self.starts = np.flatnonzero(starts)
        self.owners = self.owners[order][self.starts]
        if len(self.owners) < args.batch_size:
            raise ValueError("too few signed V4 owners with matched wrong spectra")
        self.counts = np.diff(np.r_[self.starts, len(self.scans)])

    def _physical(self, epoch: int):
        from scripts.specworld.physics_data import Caps

        rng = np.random.default_rng(self.args.seed + epoch)
        layout_rng = np.random.default_rng([self.args.seed, epoch, 1])
        caps = Caps(atoms=self.args.atoms, fragments=self.args.fragments, peaks=self.args.peaks)
        size = self.args.batch_size
        emitted = 0
        while emitted < self.args.steps:
            sample = self.scans[self.starts + rng.integers(self.counts)]
            order = rng.permutation(len(self.owners))
            if self.args.bucket_fragments:
                take = min(len(order) // size, self.args.steps - emitted) * size
                yield from self._bucketed(order[:take], sample, caps, layout_rng)
                emitted += take // size
                continue
            for left in range(0, len(order) - size + 1, size):
                ix = order[left:left + size]
                owners = self.owners[ix]
                yield self.data.owners[owners], self.data._batch(owners, sample[ix], self.args.candidates - 1, caps)
                emitted += 1
                if emitted == self.args.steps:
                    return

    def _bucketed(self, order, sample, caps, rng):
        """Reorder a bounded window of the same signed roles by physical cost."""
        workers = min(2, max(1, compile_cache.grant() - 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for owners, use, scans, rivals, slates in self._bucket_jobs(order, sample, rng):
                pending.append((owners, pool.submit(self.data._batch, use, scans, rivals, caps, slates)))
                if len(pending) > workers:
                    qids, batch = pending.popleft()
                    yield qids, batch.result()
            while pending:
                qids, batch = pending.popleft()
                yield qids, batch.result()

    def _bucket_jobs(self, order, sample, rng):
        size = self.args.batch_size
        rivals = self.args.candidates - 1
        window_size = 32 * size
        peak_off = self.data.spectra.store.peak_off
        for left in range(0, len(order), window_size):
            window = order[left:left + window_size]
            owners = self.owners[window]
            scans = sample[window]
            slates = self.data._select_slates(owners, rivals)
            atoms, fragments = self.data._slate_widths(slates)
            wrong = self.data.wrong_scan[scans]
            peak_counts = np.maximum(peak_off[scans + 1] - peak_off[scans], peak_off[wrong + 1] - peak_off[wrong])
            by_width = np.lexsort((atoms, np.frexp(peak_counts - 1)[1], fragments))
            for start in rng.permutation(np.arange(0, len(window), size)):
                use = by_width[start:start + size]
                yield self.data.owners[owners[use]], use, scans[use], rivals, slates

    def batches(self, split: str, epoch: int) -> Iterator[tuple[np.ndarray, JudgeBatch]]:
        from scripts.specworld.train_physics import mark_geometry, prefetch

        if split != "fit":
            raise ValueError("isolated component fit has no calibrated source prior")
        for owners, raw in prefetch(self._physical(epoch)):
            loaded = raw.to("cuda")
            mark_geometry(loaded.real)
            mark_geometry(loaded.wrong, shared_molecules=True, rows_vary=True)
            if loaded.wrong_rows.size(0) > 1:
                torch._dynamo.mark_dynamic(loaded.wrong_rows, 0)
                torch._dynamo.mark_dynamic(loaded.wrong_valid, 0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                state, fragments = self.encode(loaded.real)
                _, spec, physics = self.emit(loaded.real, state, fragments=fragments)
                _, wrong_spec, wrong_physics = self.emit(
                    loaded.wrong, state, fragments=fragments, rows=loaded.wrong_rows,
                )
            valid = state.cand_valid
            correct = torch.zeros_like(valid)
            correct[:, 0] = True
            source = torch.zeros((*valid.shape, 3), device="cuda")
            source[..., 0] = valid
            yield owners, JudgeBatch(
                state, spec, physics, correct, valid, source, wrong_spec, wrong_physics, loaded.wrong_valid,
                wrong_rows=loaded.wrong_rows,
            )


def component_fit(args, scope: usage.Scope, throughput: FitThroughput) -> None:
    from casmi.specworld.judge import ComplexJudge
    from scripts.specworld.judge_graphs import WLGraphFragments
    from scripts.specworld.physics_data import FitData, match_identity

    start = time.monotonic()
    fit_proof = _read(args.physics_checkpoint.with_name("fit.json"))
    data = FitData(max_cuts=fit_proof["max_cuts"])
    store = data.graph.store
    policy = V4_CORPUS.parent / "joint-donors/pairs.json"
    proof = _read(_bind({"path": str(policy), "digest": data.binding["pair_policy"]}))
    seal = V4_CORPUS.parent / "joint/manifest.json"
    packed = _read(_bind({"path": str(seal), "digest": proof["fit_binding"]}))["packed_files"]
    layout = _read(AUDIT)["fit_binding"]["layout"]
    witness = Path(layout["spectra"]) / "off.npy", layout["spectrum_files"]["off.npy"]
    for name in ("bonds.npy", "bond_off.npy", "bond_feat.npy"):
        match_identity(store.path / name, packed[name], witness)
    data.graph = WLGraphFragments(store, max_cuts=fit_proof["max_cuts"])
    device = torch.device("cuda")
    cfg, emit, component_digest = open_component(
        args.physics_checkpoint, device, fit_binding=data.binding, held_report=args.physics_held_report,
    )
    backend = ComponentFitData(data, emit, args)
    judge = ComplexJudge(
        cfg, confidence=args.confidence, isodiff_atom_interaction=args.isodiff_atom_interaction,
    ).to(device)
    result = train(judge, backend, args, throughput)
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.out / "judge.pt"
    bindings = {"physics_checkpoint": component_digest, "v4": data.binding}
    if args.confidence:
        bindings.update(
            confidence=confidence_protocol(args.stage_a_null_weight, args.isodiff_atom_interaction),
            physics_held_report=receipt.file_digest(_unsealed(args.physics_held_report)),
        )
    if args.bucket_fragments:
        bindings["bucket_fragments"] = True
    if not args.profile:
        save_atomic(to_cpu({
            "format": FORMAT, "state": judge.state_dict(), "config": asdict(cfg), "inputs": bindings,
        }), checkpoint)
    measurements = throughput.report(sum(epoch["query_visits"] for epoch in result), len(backend.owners),
                                     profile=args.profile)
    print(json.dumps({"throughput": measurements}), flush=True)
    receipt.write(args.out / "report.json", {
        "scope": "signed V4 catalogue component fit; source offset uncalibrated", "fit": result,
        "throughput": measurements,
        "inputs": bindings, "source": receipt.source_digests(), "config": asdict(cfg),
        "matched_owners": len(backend.owners), "wall_s": time.monotonic() - start,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "usage": scope.report(),
        "checkpoint": None if args.profile else receipt.file_digest(checkpoint),
    })


def fit_source_prior(judge: nn.Module, backend: JudgeData, max_slots: int) -> None:
    """Fit exactly three detached logit offsets on the independently held V4 split."""
    judge.eval()
    blocks = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _, batch in backend.batches("source-calibration", 0):
            out = judge(batch.mol, batch.spec, batch.physics)
            k = out.spec_logits.shape[-1]
            pad = max_slots - k
            if pad < 0:
                raise ValueError("source calibration exceeds the registered joint bag width")
            feature = batch.source_feat.float().masked_fill(~batch.mol.cand_valid.unsqueeze(-1), 0.)
            blocks.append((
                nn.functional.pad(out.spec_logits.float(), (0, pad), value=-torch.inf),
                nn.functional.pad(feature, (0, 0, 0, pad)),
                nn.functional.pad(batch.correct & batch.mol.cand_valid, (0, pad)),
                out.absent_logit.float(),
            ))
    if not blocks:
        raise ValueError("registered source calibration split emitted no batches")
    point, source, correct, absent = (torch.cat(x, 0).clone() for x in zip(*blocks, strict=True))
    del blocks
    coef = torch.zeros(3, device=point.device, requires_grad=True)
    fit = torch.optim.LBFGS([coef], line_search_fn="strong_wolfe", max_iter=20)
    target = torch.cat((correct, ~correct.any(-1, keepdim=True)), dim=-1)

    def objective():
        fit.zero_grad(set_to_none=True)
        rows = torch.cat((point + source @ coef, absent[:, None]), dim=-1)
        loss = (rows.logsumexp(-1) - rows.masked_fill(~target, -torch.inf).logsumexp(-1)).mean()
        loss = loss + .005 * coef.square().sum()
        loss.backward()
        return loss

    fit.step(objective)
    with torch.no_grad():
        judge.source.weight.copy_(coef.unsqueeze(0))


def _scores(score, backend, split, plan, outdir, *, with_stage_a: bool = False, extra_columns: tuple[str, ...] = ()):
    from casmi.specworld.judge import confidence_score

    queries = pl.read_parquet(plan.splits[split].queries, columns=QUERY_COLUMNS).sort("qid")
    rows = pl.read_parquet(plan.splits[split].candidates, columns=(*CANDIDATE_COLUMNS, *extra_columns)).sort("qid", "slot")
    ids, ends = _slot_layout(queries, rows, split)
    targets = None if plan.confidence_roles is None else plan.confidence_roles[split]

    seen = np.zeros(len(ids), dtype=bool)
    columns = ("spec_logits", "total_logits", "stage_a") if with_stage_a else ("spec_logits", "total_logits")
    if targets is not None:
        columns += ("confidence_logits", "pred_exact_match")
    n_score = len(columns)
    result = np.full((n_score, len(rows)), np.nan, dtype=np.float32)
    p_absent = np.zeros(len(ids), dtype=np.float32)
    isodiff = np.zeros((2, len(ids)), dtype=np.float32) if targets is not None and with_stage_a else None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tile, (qids, batch) in enumerate(backend.batches(split, 0), start=1):
            indices = np.searchsorted(ids, qids)
            if (indices == len(ids)).any() or not np.array_equal(ids[indices], qids):
                raise ValueError(f"{split}: backend emitted an unknown query")
            if seen[indices].any() or len(np.unique(indices)) != len(indices):
                raise ValueError(f"{split}: backend emitted duplicate queries")
            seen[indices] = True
            if targets is not None:
                targets.slots(qids, batch)
                static_candidate_bag(batch.mol)
            scored = score(batch.mol, batch.spec, batch.physics, batch.source_feat)
            out, additional = (scored[0], (scored[1],)) if with_stage_a else (scored, ())
            if targets is not None:
                additional += (
                    confidence_score(out, weight=CONFIDENCE_CONFIG["rank_weight"]),
                    out.pred_exact_match.float(),
                )
            stacked = torch.stack((
                out.spec_logits.float(), out.total_logits.float(), *additional,
                batch.mol.cand_valid.float(), batch.correct.float(), batch.from_db.float(),
            ), dim=0).cpu().numpy()
            query_values = [out.p_absent.float()]
            if isodiff is not None:
                present = (batch.correct & batch.mol.cand_valid).gather(1, out.diff_indices)
                edges = out.diff_valid & present.unsqueeze(-1) & ~present.unsqueeze(-2)
                delta = (out.spec_logits - scored[1]).masked_fill(~batch.mol.cand_valid, 0.)
                query_values.extend((edges.any(dim=(-1, -2)).float(), delta.abs().amax(dim=-1)))
            query_data = torch.stack(query_values).cpu().numpy()
            p_absent[indices] = query_data[0]
            if isodiff is not None:
                isodiff[:, indices] = query_data[1:]
            for j, i in enumerate(indices):
                take = slice(ends[i], ends[i + 1])
                n = ends[i + 1] - ends[i]
                if (n > stacked.shape[-1] or not stacked[-3, j, :n].all() or stacked[-3, j, n:].any()
                        or not np.array_equal(stacked[-2, j, :n], rows["is_true"].slice(int(ends[i]), int(n)).to_numpy())
                        or not np.array_equal(stacked[-1, j, :n], rows["from_db"].slice(int(ends[i]), int(n)).to_numpy())):
                    raise ValueError(f"{split} qid {ids[i]}: backend candidate roles differ from registered slots")
                if not np.isfinite(stacked[:n_score, j, :n]).all():
                    raise ValueError(f"{split} qid {ids[i]}: registered candidates reached nonfinite logits")
                result[:, take] = stacked[:n_score, j, :n]
            if tile % 256 == 0:
                print(json.dumps({"panel": split, "scored": int(seen.sum()), "queries": len(ids)}), flush=True)
    if not seen.all():
        raise ValueError(f"{split}: backend did not cover every registered query")
    rows = rows.with_columns(pl.Series(name, values) for name, values in zip(columns, result, strict=True))
    if targets is not None and not rows["pred_exact_match"].is_between(0., 1.).all():
        raise ValueError(f"{split}: exact probability is out of range")
    queries = queries.with_columns(pl.Series("p_absent", p_absent))
    if isodiff is not None:
        queries = queries.with_columns(
            pl.Series("truth_has_isodiff_rival", isodiff[0].astype(bool)),
            pl.Series("max_isodiff_delta", isodiff[1]),
        )
    rows.write_parquet(outdir / f"{split}-scores.parquet")
    queries.write_parquet(outdir / f"{split}-queries.parquet")
    return rows, queries


def _summarize(rows, query, severe, *, extra_arms: tuple[str, ...] = ()):
    layout = Layout.from_rows(rows, query)
    columns = [col for col in ("spec_logits", "total_logits", "baseline", "stage_a", "confidence_logits",
                               "pred_exact_match") if col in rows.columns]
    scores = {col: layout.read(rows[col].to_numpy()) for col in (*columns, *extra_arms)}
    available = layout.read(np.zeros(len(rows), dtype=np.float32))[3]
    family = query["family"].to_numpy()
    report = {}
    for name, mask in (
        ("all", np.ones(len(query), dtype=bool)),
        ("heavy", query["heavy"].to_numpy()),
        ("shared_top5_same_formula", query["qid"].is_in(severe.implode()).to_numpy()),
    ):
        if not mask.any():
            continue
        report[name] = {
            "n": int(mask.sum()), "truth_reached": int(available[mask].sum()),
            "brier_absent": float(np.mean((query["p_absent"].to_numpy()[mask] - ~available[mask]) ** 2)),
            **{
                col: {
                    "mrr25": float(rr[mask].mean()),
                    "strict_top5": int((reached[mask] & (last[mask] <= 5)).sum()),
                    "delta": paired((rr - scores["baseline"][0])[mask], family[mask]),
                }
                for col, (rr, _, last, reached) in scores.items()
            },
        }
        if "stage_a" in scores:
            report[name]["isodiff_delta"] = paired(
                (scores["spec_logits"][0] - scores["stage_a"][0])[mask], family[mask],
            )
        if "truth_has_isodiff_rival" in query.columns:
            report[name]["isodiff_coverage"] = {
                "truth_with_rival": int(query["truth_has_isodiff_rival"].to_numpy()[mask].sum()),
                "median_max_delta": float(np.median(query["max_isodiff_delta"].to_numpy()[mask])),
            }
        if "confidence_logits" in scores:
            report[name]["confidence_delta"] = paired(
                (scores["confidence_logits"][0] - scores["spec_logits"][0])[mask], family[mask],
            )
    return report


def _confidence_calibration(rows: pl.DataFrame, *, wrong_spectra: bool = False) -> dict:
    """Candidate-weighted calibration, separating the proposed and catalogue draws."""
    result = {}
    for name, roles in (("all", rows), ("db", rows.filter("from_db")), ("generated", rows.filter(~pl.col("from_db")))):
        if roles.is_empty():
            continue
        exact = roles["pred_exact_match"].to_numpy().astype(np.float64)
        result[name] = stats = {"n": len(roles), "mean_pred_exact": float(exact.mean())}
        if wrong_spectra:
            stats["exact_brier_null"] = float(np.mean(exact ** 2))
        else:
            correct = roles["is_true"].to_numpy()
            stats.update(exact_brier=float(np.mean(np.square(exact - correct))), exact_rate=float(correct.mean()))
    return result


def evaluate(judge, backend, plan: Plan, outdir: Path):
    judge.eval()
    with_stage_a = plan.confidence_roles is not None
    score_model = torch.compile(judge.with_stage_a if with_stage_a else judge, dynamic=True)
    report = {}
    np_lanes = {}
    for split in PANELS:
        rows, queries = _scores(score_model, backend, split, plan, outdir, with_stage_a=with_stage_a)
        report[split] = _summarize(rows, queries, plan.witnesses[split])
        if plan.confidence_roles is not None:
            report[split]["confidence_calibration"] = _confidence_calibration(rows, wrong_spectra=split == PERM)
        if split in ("np500-table", PERM):
            np_lanes[split] = rows, queries
    right, right_q = np_lanes["np500-table"]
    wrong, _ = np_lanes[PERM]
    score_names = ("spec_logits", "total_logits")
    if plan.confidence_roles is not None:
        score_names += ("confidence_logits", "pred_exact_match")
    rho = _rhos(right, wrong, score_names, right_q)[0]
    rho_cap = CONFIDENCE_CONFIG["rho_cap"] if plan.confidence_roles is not None else RHO_CAP
    report["swapguard"] = {}
    for score, result in rho.items():
        perm_mrr = report[PERM]["all"][score]["mrr25"]
        median_rho = result["median_rho"]
        report["swapguard"][score] = result | {
            "perm_mrr": perm_mrr,
            "perm_cap": PERM_CAP,
            "rho_cap": rho_cap,
            "passed": perm_mrr <= PERM_CAP and median_rho is not None and median_rho <= rho_cap,
        }
    if plan.confidence_roles is not None:
        native = ("qid", "key")
        common_native = (
            right.filter("from_db").select(native).unique()
            .join(wrong.filter("from_db").select(native).unique(), on=list(native), how="inner").height
        )
        report["swapguard_roster"] = {
            "common_native_keys": common_native,
            "generated_roles_on_each_lane": right.filter(~pl.col("from_db")).height,
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("verify", "fit", "evaluate", "component-fit"))
    p.add_argument("--plan", type=Path)
    p.add_argument("--physics-checkpoint", type=Path)
    p.add_argument("--physics-held-report", type=Path)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--atoms", type=int, default=0)
    p.add_argument("--fragments", type=int, default=0)
    p.add_argument("--peaks", type=int, default=0)
    p.add_argument("--bucket-fragments", action="store_true", help="group selected component-fit roles by physical width")
    p.add_argument("--profile", action="store_true", help="time 20 real-path updates after five warm updates")
    p.add_argument("--out", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--pair-weight", type=float, default=1.)
    p.add_argument("--confidence", action="store_true", help="use exact confidence on signed candidate roles")
    p.add_argument("--stage-a-null-weight", type=float, default=0., help="weight right/empty exactness targets on Stage A")
    p.add_argument("--isodiff-atom-interaction", action="store_true", help="use explicit atom-local physics in IsoDiff")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    protocol = confidence_protocol(args.stage_a_null_weight, args.isodiff_atom_interaction)
    if not args.confidence and (args.stage_a_null_weight or args.isodiff_atom_interaction):
        p.error("Stage A null and atom-local IsoDiff require --confidence")
    if args.mode == "component-fit":
        if args.confidence and args.physics_held_report is None:
            p.error("catalogue confidence requires --physics-held-report")
        if args.physics_checkpoint is None or min(args.batch_size, args.candidates, args.steps) < 1:
            p.error("component-fit requires --physics-checkpoint and positive batch, candidate and step counts")
        if args.profile:
            args.steps, args.epochs = 25, 1
    elif args.plan is None or (args.profile and (args.mode != "fit" or not args.confidence)):
        p.error("verify, fit and evaluate require a registered --plan; profiling requires a signed confidence fit")
    if args.bucket_fragments and args.mode != "component-fit":
        p.error("--bucket-fragments requires component-fit")
    if args.mode != "verify" and (args.out is None or not os.environ.get("MLQ_JOB_ID")):
        p.error("fit and evaluate require --out and a priority-2 mlq GPU job wrapped by scripts/host/gpuscope")
    if args.mode == "evaluate" and args.checkpoint is None:
        p.error("evaluate requires a locked --checkpoint")
    if args.epochs < 1 or args.lr <= 0 or args.pair_weight < 0:
        p.error("epochs and lr must be positive and pair-weight nonnegative")

    fit_timing = FitThroughput if args.mode in ("fit", "component-fit") else nullcontext
    with usage.Scope() as scope, fit_timing() as throughput:
        if args.mode != "verify":
            if args.out.exists():
                raise FileExistsError(args.out)
            use_expandable_segments()
            use_blocking_sync()
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("SpecWorld judge training and evaluation require native BF16 CUDA")
            torch.manual_seed(args.seed)
        if args.mode == "component-fit":
            component_fit(args, scope, throughput)
            return
        plan = open_plan(args.plan, confidence=args.confidence)
        if args.confidence:
            plan.bindings["confidence"] = protocol
        if args.mode == "verify":
            print(json.dumps({"verified": plan.bindings, "panels": list(PANELS), "usage": scope.report()}))
            return
        from casmi.specworld.judge import ComplexJudge

        cfg = SpecWorldConfig()
        device = torch.device("cuda")
        backend = importlib.import_module(plan.provider).open_judge_data(plan, cfg, device)
        judge = ComplexJudge(
            cfg, confidence=args.confidence, isodiff_atom_interaction=args.isodiff_atom_interaction,
        ).to(device)
        args.out.mkdir(parents=True, exist_ok=False)
        output = {"config": asdict(cfg), "inputs": plan.bindings}
        if args.mode == "fit":
            fit_targets = None if plan.confidence_roles is None else plan.confidence_roles["fit"]
            fit_roster, fit_owners = pl.scan_parquet(plan.splits["fit"].queries).select(
                pl.len(), pl.col("owner").n_unique(),
            ).collect().row(0)
            output["fit_distinct_owners"] = fit_owners
            output["train"] = train(judge, backend, args, throughput, targets=fit_targets)
            visits = sum(epoch["query_visits"] for epoch in output["train"])
            unit = "owner" if fit_owners == fit_roster else "query"
            if args.profile:
                output["throughput"] = throughput.report(visits, fit_roster, profile=True, unit=unit)
                print(json.dumps({"throughput": output["throughput"]}), flush=True)
                receipt.write(args.out / "profile.json", output | {
                    "usage": scope.report(), "cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                })
                return
            fit_source_prior(judge, backend, cfg.top_k_db + 32)
            save_atomic(to_cpu({
                "format": FORMAT, "state": judge.state_dict(),
                "config": asdict(cfg), "inputs": plan.bindings,
            }), args.out / "judge.pt")
        else:
            ckpt = torch.load(_unsealed(args.checkpoint), weights_only=True, map_location=device)
            if ckpt["format"] != FORMAT or ckpt["inputs"] != plan.bindings or ckpt["config"] != asdict(cfg):
                raise ValueError("judge checkpoint and registered input plan differ")
            judge.load_state_dict(ckpt["state"])
            output["checkpoint"] = receipt.file_digest(args.checkpoint)
        output["source_coef"] = judge.source.weight.detach().cpu().flatten().tolist()
        output["holdout"] = evaluate(judge, backend, plan, args.out)
        if args.mode == "fit":
            v4_epoch = fit_owners == fit_roster == V4_EPOCH_OWNERS and any(
                epoch["query_visits"] == fit_roster for epoch in output["train"]
            )
            output["throughput"] = throughput.report(visits, fit_roster, completed_v4_epoch=v4_epoch, unit=unit)
            print(json.dumps({"throughput": output["throughput"]}), flush=True)
    receipt.write(args.out / "report.json", output | {"usage": scope.report()})


if __name__ == "__main__":
    main()
