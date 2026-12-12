"""Live Forward scoring of Stage-1 slates for both serving and training exports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from casmi.e2s.kpack import PackedSpectra
from casmi.forward.physics_v5 import ForwardPhysicsV5
from casmi.molstore import MolStore
from casmi.retrieval.precursor_hypotheses import PrecursorHypConfig
from casmi.v32.c3 import compute_bag_iso_ppm_scores
from casmi.v32.input import CleanQueryBag
from casmi.v33.inference import BisectOnOOM
from casmi.v33.joint_forward_pairformer import pack_mol_scan_instances, score_bag_candidates_differentiable
from casmi.v33.pass1_io import visit_pass1_chunks
from casmi.v33.precursor_policy import is_alternative

_MISSING_LL = -100.0


@dataclass(frozen=True)
class Pass1Drawings:
    """Original candidate slots, including empty and repeated drawings."""

    bags: list[list[str]]
    n_alternative: int

    @classmethod
    def collect(
        cls, assemblies: Sequence[Mapping[str, Any] | None], *, audit: bool, disable_alt_hyps: bool
    ) -> Pass1Drawings:
        bags = []
        n_alternative = 0
        for asm in assemblies:
            drawings = []
            for cand in asm["cands"] if asm is not None else ():
                if (audit or disable_alt_hyps) and is_alternative(cand):
                    if disable_alt_hyps:
                        raise ValueError("Alternative precursor reached declared-only Pass-1")
                    n_alternative += 1
                drawings.append(str(cand.get("smiles") or "").strip())
            bags.append(drawings)
        return cls(bags, n_alternative)

    def nonempty(self) -> list[str]:
        return [s for bag in self.bags for s in bag if s]

    def rows(self, smi_to_row: Mapping[str, int]) -> list[np.ndarray]:
        return [
            np.fromiter((smi_to_row.get(s, -1) for s in bag), np.int64, count=len(bag)) for bag in self.bags
        ]


@dataclass(frozen=True)
class Pass1Instances:
    """Candidate-major scan order, with a single destination slot per instance."""

    mol_rows: np.ndarray
    scan_ids: np.ndarray
    slots: np.ndarray
    offsets: np.ndarray

    @classmethod
    def build(cls, candidates: Sequence[np.ndarray], scans: Sequence[np.ndarray]) -> Pass1Instances:
        offsets = np.zeros(len(candidates) + 1, np.int64)
        offsets[1:] = np.cumsum([len(rows) for rows in candidates], dtype=np.int64)
        # Start empty so zero bags and entirely empty batches need no special path.
        rows, sids, slots = ([np.empty(0, np.int64)] for _ in range(3))
        for i, (mc, sid) in enumerate(zip(candidates, scans, strict=True)):
            if not mc.size or not sid.size:
                continue
            valid = np.flatnonzero(mc >= 0)
            rows.append(np.repeat(mc[valid], sid.size))
            sids.append(np.tile(sid, valid.size))
            slots.append(np.repeat(offsets[i] + valid, sid.size))
        return cls(
            np.concatenate(rows, dtype=np.int64),
            np.concatenate(sids, dtype=np.int64),
            np.concatenate(slots),
            offsets,
        )


@torch.no_grad()
def score_pass1_forward_v10(
    forward_model: ForwardPhysicsV5,
    ms: MolStore,
    spectra: PackedSpectra,
    cand_mc_rows_per_bag: Sequence[np.ndarray],
    scan_ids_per_bag: Sequence[np.ndarray],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    identical_numerics: bool = True,
    edge_mult: int = 24,
    hits: int = 4,
    max_inst_per_batch: int = 1024,
    max_frag_slots: int = 160_000,
    max_pairs: int = 320_000,
    sparse_reads: bool = False,
    strict_no_failsafe: bool = False,
) -> tuple[list[np.ndarray], dict[str, int]]:
    """Sum the live Forward log likelihoods across each candidate's scans in order."""
    forward_model.eval()
    plan = Pass1Instances.build(cand_mc_rows_per_bag, scan_ids_per_bag)
    scores = np.full(plan.offsets[-1], _MISSING_LL, np.float64)
    scores[plan.slots] = 0.0
    amp_on = amp_dtype is not None and device.type == "cuda"

    def score(lo: int, hi: int) -> None:
        batch, matching, meta = pack_mol_scan_instances(
            ms,
            spectra,
            plan.mol_rows[lo:hi],
            plan.scan_ids[lo:hi],
            device,
            edge_mult=edge_mult,
            pin_memory=device.type == "cuda",
        )
        with torch.amp.autocast(device.type, dtype=(amp_dtype or torch.float32), enabled=amp_on):
            result = score_bag_candidates_differentiable(
                forward_model,
                batch,
                matching,
                edges=meta["edges_cap"],
                hits=hits,
                frag_post_proj=None,
                frag_post_dim=0,
                identical_numerics=identical_numerics,
                return_pred_ions=False,
                return_absent_state=False,
                likelihood_only=True,
            )
        ll = result["ll_fwd"][: hi - lo].detach().float().cpu().numpy()
        if ll.shape != (hi - lo,):
            raise ValueError("Pass-1 likelihood count differs from the packed instances")
        if not np.isfinite(ll).all():
            raise FloatingPointError("Non-finite Pass-1 Forward-v10 scores under low-precision AMP")
        # Unbuffered updates preserve repeated slots, including a candidate split
        # between chunks. Each float32 likelihood adds to a float64 running sum.
        np.add.at(scores, plan.slots[lo:hi], ll)

    def failed(i: int) -> None:
        scores[plan.slots[i]] = _MISSING_LL

    run = BisectOnOOM(score, strict_no_failsafe, failed)
    if len(plan.mol_rows):
        visit_pass1_chunks(
            ms,
            plan.mol_rows,
            run,
            max_slots=max_frag_slots,
            max_pairs=max_pairs,
            max_instances=max_inst_per_batch,
            sparse_reads=sparse_reads,
        )
    out = [scores[start:end].copy() for start, end in zip(plan.offsets[:-1], plan.offsets[1:], strict=True)]
    return out, {"n_instances": len(plan.mol_rows), **run.stats()}


@dataclass(frozen=True)
class Pass1Scores:
    """Scores in the original Stage-1 slots, before any generator appends candidates."""

    forward_ll: np.ndarray | None = None
    seed_scores: np.ndarray | None = None


def pass1_seed_scores(
    bags: Sequence[CleanQueryBag],
    assemblies: Sequence[Mapping[str, Any] | None],
    forward_ll: Sequence[np.ndarray],
    *,
    ppm_offset: float,
    sigma_ppm: float,
    precursor_hyp_cfg: PrecursorHypConfig | None = None,
) -> list[Pass1Scores]:
    """Use the same isotope and precursor corrections for every proposal generator."""
    results = []
    for bag, asm, ll in zip(bags, assemblies, forward_ll, strict=True):
        cands = asm["cands"] if asm is not None else ()
        if ll.shape != (len(cands),):
            raise ValueError("Pass-1 scores differ from Stage-1 candidate slots")
        seeds = None
        if cands and bag.neutral_mass is not None:
            lp_iso, lp_ppm = compute_bag_iso_ppm_scores(
                bag, cands, asm["iso_obs"], ppm_offset=ppm_offset, sigma_ppm=sigma_ppm,
                precursor_hyp_cfg=precursor_hyp_cfg,
            )
            seeds = ll + lp_iso + lp_ppm
        results.append(Pass1Scores(ll, seeds))
    return results
