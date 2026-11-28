"""Unified SpecWorld end-to-end model assembling Modules 1 + 2 + 3 + 4 into ONE forward graph."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Protocol

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.molstore import N_ATOM_FEAT
from casmi.specworld.contracts import (
    EditProposal,
    JudgeOut,
    MolBatch,
    MolState,
    PhysicsOut,
    SpecAnalogBatch,
    SpecAnalogState,
    SpecWorldConfig,
    SpecWorldOut,
)
from casmi.specworld.data import merge_mol_batches
from casmi.specworld.judge import ComplexJudge, complex_judge_loss, truth_deleted_valid
from casmi.specworld.physics import HybridFragPhysics, PhysicsChemistry, physics_loss
from casmi.specworld.retrieve import retrieve, retrieval_loss
from casmi.specworld.trunk import MolTrunk, SpecAnalogTrunk


class EditorProtocol(Protocol):
    """Frozen Module 4 (`SpecWorldEditor`) interface accepting error-map & shift-guided states."""

    def __call__(
        self,
        spec: SpecAnalogState,
        seed_mol: MolState,
        seed_physics: PhysicsOut,
        *,
        seed_smiles: list[list[str]] | None = None,
        k_gen: int = 24,
    ) -> EditProposal: ...


class NoOpEditor(nn.Module):
    """Clean zero-parameter Module 4 stub enabling end-to-end SpecWorld integration before editor lands."""

    def forward(
        self,
        spec: SpecAnalogState,
        seed_mol: MolState,
        seed_physics: PhysicsOut,
        *,
        seed_smiles: list[list[str]] | None = None,
        k_gen: int = 24,
    ) -> EditProposal:
        b = spec.h_query.shape[0]
        dev = spec.h_query.device
        return EditProposal(
            smiles=[[] for _ in range(b)],
            seed_indices=torch.zeros((b, 0), dtype=torch.long, device=dev),
            log_probs=torch.zeros((b, 0), dtype=torch.float32, device=dev),
            valid=torch.zeros((b, 0), dtype=torch.bool, device=dev),
        )


def _gather_candidates_molbatch(batch: MolBatch, idx: torch.Tensor) -> MolBatch:
    """Gather top-K candidates `(B, K_sel)` along candidate axis `K`."""
    b, k_sel = idx.shape
    b_idx = torch.arange(b, device=idx.device)[:, None]
    return MolBatch(
        atom_feat=batch.atom_feat[b_idx, idx],
        atom_mask=batch.atom_mask[b_idx, idx],
        bond_type=batch.bond_type[b_idx, idx],
        wl_hash=batch.wl_hash[b_idx, idx],
        cand_valid=batch.cand_valid[b_idx, idx],
        formula_id=batch.formula_id[b_idx, idx],
        frag_mask=batch.frag_mask[b_idx, idx] if batch.frag_mask is not None else None,
        frag_mass=batch.frag_mass[b_idx, idx] if batch.frag_mass is not None else None,
        frag_valid=batch.frag_valid[b_idx, idx] if batch.frag_valid is not None else None,
        source_feat=batch.source_feat[b_idx, idx] if batch.source_feat is not None else None,
    )


def _gather_candidates_molstate(state: MolState, idx: torch.Tensor) -> MolState:
    b = idx.shape[0]
    b_idx = torch.arange(b, device=idx.device)[:, None]
    return MolState(
        h_atom=state.h_atom[b_idx, idx],
        h_mol=state.h_mol[b_idx, idx],
        psi_slots=state.psi_slots[b_idx, idx],
        atom_mask=state.atom_mask[b_idx, idx],
        cand_valid=state.cand_valid[b_idx, idx],
        formula_id=state.formula_id[b_idx, idx],
        wl_hash=state.wl_hash[b_idx, idx],
        h_frag=state.h_frag[b_idx, idx] if state.h_frag is not None else None,
        frag_valid=state.frag_valid[b_idx, idx] if state.frag_valid is not None else None,
    )


def _merge_mol_states(left: MolState, right: MolState) -> MolState:
    """Concatenate cached `C_DB` and newly encoded `C_Gen` `MolState`s along candidate axis `K`."""
    a = max(left.h_atom.shape[2], right.h_atom.shape[2])

    def _pad_a(x: torch.Tensor, dim: int, val: float | int | bool = 0) -> torch.Tensor:
        diff = a - x.shape[dim]
        if diff == 0:
            return x
        pad = [0] * (2 * x.ndim)
        pad[2 * (x.ndim - 1 - dim) + 1] = diff
        return F.pad(x, pad, value=val)

    h_frag = frag_valid = None
    if left.h_frag is not None and right.h_frag is not None:
        f = max(left.h_frag.shape[2], right.h_frag.shape[2])

        def _pad_f(x: torch.Tensor, dim: int, val: float | int | bool = 0) -> torch.Tensor:
            diff = f - x.shape[dim]
            if diff == 0:
                return x
            pad = [0] * (2 * x.ndim)
            pad[2 * (x.ndim - 1 - dim) + 1] = diff
            return F.pad(x, pad, value=val)

        h_frag = torch.cat((_pad_f(left.h_frag, 2, 0.0), _pad_f(right.h_frag, 2, 0.0)), dim=1)
        if left.frag_valid is not None and right.frag_valid is not None:
            frag_valid = torch.cat((_pad_f(left.frag_valid, 2, False), _pad_f(right.frag_valid, 2, False)), dim=1)

    return MolState(
        h_atom=torch.cat((_pad_a(left.h_atom, 2, 0.0), _pad_a(right.h_atom, 2, 0.0)), dim=1),
        h_mol=torch.cat((left.h_mol, right.h_mol), dim=1),
        psi_slots=torch.cat((left.psi_slots, right.psi_slots), dim=1),
        atom_mask=torch.cat((_pad_a(left.atom_mask, 2, False), _pad_a(right.atom_mask, 2, False)), dim=1),
        cand_valid=torch.cat((left.cand_valid, right.cand_valid), dim=1),
        formula_id=torch.cat((left.formula_id, right.formula_id), dim=1),
        wl_hash=torch.cat((_pad_a(left.wl_hash, 2, 0), _pad_a(right.wl_hash, 2, 0)), dim=1),
        h_frag=h_frag,
        frag_valid=frag_valid,
    )


class SpecWorld(nn.Module):
    """Unified ~20M-param SpecWorld complex uniting Modules 1, 2, 3, and pluggable Module 4."""

    def __init__(
        self,
        cfg: SpecWorldConfig = SpecWorldConfig(),
        *,
        atom_dim: int = N_ATOM_FEAT,
        n_adducts: int = 128,
        physics_width: int = 64,
        editor: nn.Module | None = None,
        use_fidelity_head: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.mol_trunk = MolTrunk(cfg, atom_dim=atom_dim)
        self.spec_trunk = SpecAnalogTrunk(cfg, n_adducts=n_adducts)
        self.physics = HybridFragPhysics(cfg, width=physics_width)
        self.judge = ComplexJudge(cfg)
        self.editor: nn.Module = NoOpEditor() if editor is None else editor
        self.fidelity_head: nn.Module | None = (
            nn.Sequential(nn.Linear(cfg.d_model * 2 + 4, 64), nn.SiLU(), nn.Linear(64, 1))
            if use_fidelity_head
            else None
        )

    def encode_molecules(self, mol_batch: MolBatch) -> MolState:
        """Module 1 molecule encoder (spectrum-independent, cacheable across whole formula slices)."""
        return self.mol_trunk(mol_batch)

    def encode_spectrum(
        self,
        spec_batch: SpecAnalogBatch,
        *,
        analog_mol_batch: MolBatch | None = None,
    ) -> SpecAnalogState:
        """Module 1 multi-scan spectrum + analog-shift encoder (optionally encoding analog graphs)."""
        if analog_mol_batch is not None and spec_batch.analog_h_atom is None:
            an_state = self.mol_trunk(analog_mol_batch)
            spec_batch = replace(spec_batch, analog_h_atom=an_state.h_atom, analog_atom_mask=an_state.atom_mask)
        return self.spec_trunk(spec_batch)

    def retrieve_slice(
        self,
        mol_state: MolState,
        spec_state: SpecAnalogState,
        *,
        top_k: int | None = None,
        chunk_size: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Whole-slice dot-product retrieval `Psi(M) · Phi(Q)` returning `(logits, top_k_indices)`."""
        logits = retrieve(mol_state, spec_state, chunk_size=chunk_size)
        k_use = mol_state.cand_valid.shape[1] if top_k is None else min(int(top_k), mol_state.cand_valid.shape[1])
        _, top_idx = logits.topk(k_use, dim=-1)
        return logits, top_idx

    def _predict_fidelity(
        self,
        mol_state: MolState,
        spec_state: SpecAnalogState,
        phys_out: PhysicsOut,
        judge_out: JudgeOut,
    ) -> torch.Tensor | None:
        if self.fidelity_head is None:
            return None
        cand = mol_state.cand_valid
        q = spec_state.h_query[:, None, :].expand_as(mol_state.h_mol)
        phys_s = torch.stack(
            (phys_out.ll_2cut, phys_out.ll_unexplained, phys_out.missing_mass, judge_out.spec_logits.masked_fill(~cand, 0.0)),
            dim=-1,
        )
        feat = torch.cat((mol_state.h_mol.float(), q.float(), phys_s.float()), dim=-1)
        pred = torch.sigmoid(self.fidelity_head(feat.to(next(self.fidelity_head.parameters()).dtype)).squeeze(-1).float())
        return pred.masked_fill(~cand, 0.0)

    def score_bag(
        self,
        mol_batch: MolBatch,
        spec_state: SpecAnalogState,
        chemistry: PhysicsChemistry | None = None,
        *,
        mol_state: MolState | None = None,
        use_source_prior: bool = True,
    ) -> tuple[MolState, PhysicsOut, JudgeOut]:
        """Run Modules 2 (`HybridFragPhysics`) + 3 (`ComplexJudge`) on any candidate bag (`C_DB` or `{C_DB U C_Gen}`)."""
        if mol_state is None:
            mol_state = self.encode_molecules(mol_batch)
        if mol_batch.frag_mask is None or mol_batch.frag_mass is None or mol_batch.frag_valid is None:
            raise ValueError("SpecWorld.score_bag requires 2-cut fragment tensors (frag_mask, frag_mass, frag_valid)")
        phys_out = self.physics(
            mol_state,
            spec_state,
            mol_batch.frag_mass,
            mol_batch.frag_mask,
            mol_batch.frag_valid,
            chemistry=chemistry,
        )
        src = mol_batch.source_feat if use_source_prior else None
        judge_out = self.judge(mol_state, spec_state, phys_out, source_feat=src)
        pred_tan = self._predict_fidelity(mol_state, spec_state, phys_out, judge_out)
        if pred_tan is not None:
            judge_out = replace(judge_out, pred_tanimoto=pred_tan)
        return mol_state, phys_out, judge_out

    def score_bag_chunked(
        self,
        mol_batch: MolBatch,
        spec_state: SpecAnalogState,
        chemistry: PhysicsChemistry | None = None,
        *,
        max_frag_cells: int = 32_768,
        use_source_prior: bool = True,
    ) -> tuple[MolState, PhysicsOut, JudgeOut, torch.Tensor]:
        """Bit-exact K-chunked inference through MolTrunk + HybridFragPhysics -> single ComplexJudge.

        Bounds peak VRAM to < 2 GiB even on K=256, F=8192 heavy bags (critical for 16 GiB Kaggle T4).
        """
        if mol_batch.frag_mask is None or mol_batch.frag_mass is None or mol_batch.frag_valid is None:
            raise ValueError("SpecWorld.score_bag_chunked requires 2-cut fragment tensors")
        b, k, f = mol_batch.frag_mass.shape
        if max_frag_cells <= 0 or b * k * f <= max_frag_cells:
            mol_state = self.encode_molecules(mol_batch)
            ret_logits = retrieve(mol_state, spec_state)
            mol_state, phys_out, judge_out = self.score_bag(
                mol_batch, spec_state, chemistry, mol_state=mol_state, use_source_prior=use_source_prior
            )
            return mol_state, phys_out, judge_out, ret_logits

        k_step = max(1, max_frag_cells // max(1, b * f))
        states: list[MolState] = []
        phys_parts: list[PhysicsOut] = []
        ret_parts: list[torch.Tensor] = []
        for k0 in range(0, k, k_step):
            k1 = min(k0 + k_step, k)
            mb_c = MolBatch(
                atom_feat=mol_batch.atom_feat[:, k0:k1],
                atom_mask=mol_batch.atom_mask[:, k0:k1],
                bond_type=mol_batch.bond_type[:, k0:k1],
                wl_hash=mol_batch.wl_hash[:, k0:k1],
                cand_valid=mol_batch.cand_valid[:, k0:k1],
                formula_id=mol_batch.formula_id[:, k0:k1],
                frag_mask=mol_batch.frag_mask[:, k0:k1],
                frag_mass=mol_batch.frag_mass[:, k0:k1],
                frag_valid=mol_batch.frag_valid[:, k0:k1],
                source_feat=mol_batch.source_feat[:, k0:k1] if mol_batch.source_feat is not None else None,
            )
            ch_c = replace(chemistry, frag_counts=chemistry.frag_counts[:, k0:k1]) if chemistry is not None else None
            ms_c = self.encode_molecules(mb_c)
            ret_parts.append(retrieve(ms_c, spec_state))
            ph_c = self.physics(ms_c, spec_state, mb_c.frag_mass, mb_c.frag_mask, mb_c.frag_valid, chemistry=ch_c)
            # Drop h_frag/frag_valid after physics: ComplexJudge never touches fragments
            states.append(replace(ms_c, h_frag=None, frag_valid=None))
            phys_parts.append(ph_c)

        mol_state = MolState(
            h_atom=torch.cat([s.h_atom for s in states], dim=1),
            h_mol=torch.cat([s.h_mol for s in states], dim=1),
            psi_slots=torch.cat([s.psi_slots for s in states], dim=1),
            atom_mask=torch.cat([s.atom_mask for s in states], dim=1),
            cand_valid=torch.cat([s.cand_valid for s in states], dim=1),
            formula_id=torch.cat([s.formula_id for s in states], dim=1),
            wl_hash=torch.cat([s.wl_hash for s in states], dim=1),
            h_frag=None,
            frag_valid=None,
        )
        phys_out = PhysicsOut(
            ll_2cut=torch.cat([p.ll_2cut for p in phys_parts], dim=1),
            ll_unexplained=torch.cat([p.ll_unexplained for p in phys_parts], dim=1),
            ll_total=torch.cat([p.ll_total for p in phys_parts], dim=1),
            peak_hit_prob=torch.cat([p.peak_hit_prob for p in phys_parts], dim=1),
            peak_residual=torch.cat([p.peak_residual for p in phys_parts], dim=1),
            atom_error=torch.cat([p.atom_error for p in phys_parts], dim=1),
            missing_mass=torch.cat([p.missing_mass for p in phys_parts], dim=1),
        )
        ret_logits = torch.cat(ret_parts, dim=1)
        src = mol_batch.source_feat if use_source_prior else None
        judge_out = self.judge(mol_state, spec_state, phys_out, source_feat=src)
        pred_tan = self._predict_fidelity(mol_state, spec_state, phys_out, judge_out)
        if pred_tan is not None:
            judge_out = replace(judge_out, pred_tanimoto=pred_tan)
        return mol_state, phys_out, judge_out, ret_logits

    def forward(
        self,
        mol_batch: MolBatch,
        spec_batch: SpecAnalogBatch,
        chemistry: PhysicsChemistry | None = None,
        *,
        analog_mol_batch: MolBatch | None = None,
        db_budget: int | None = None,
        run_editor: bool = False,
        editor_trigger: float = 0.35,
        seed_smiles: list[list[str]] | None = None,
        gen_packer: Callable[[list[list[str]], np.ndarray], tuple[MolBatch, torch.Tensor]] | None = None,
        use_source_prior: bool = True,
    ) -> SpecWorldOut:
        """Full unified SpecWorld pass: MolTrunk + SpecAnalogTrunk -> Retrieve -> Physics -> Judge -> [Editor -> Re-Judge]."""
        spec_state = self.encode_spectrum(spec_batch, analog_mol_batch=analog_mol_batch)
        mol_state = self.encode_molecules(mol_batch)

        cur_mol_batch = mol_batch
        cur_mol_state = mol_state
        cur_chem = chemistry

        if db_budget is not None and mol_batch.cand_valid.shape[1] > db_budget:
            _, top_idx = self.retrieve_slice(mol_state, spec_state, top_k=db_budget)
            cur_mol_batch = _gather_candidates_molbatch(mol_batch, top_idx)
            cur_mol_state = _gather_candidates_molstate(mol_state, top_idx)
            if cur_chem is not None:
                b_idx = torch.arange(top_idx.shape[0], device=top_idx.device)[:, None]
                cur_chem = replace(cur_chem, frag_counts=cur_chem.frag_counts[b_idx, top_idx])

        cur_mol_state, phys_out, judge_out = self.score_bag(
            cur_mol_batch, spec_state, cur_chem, mol_state=cur_mol_state, use_source_prior=use_source_prior
        )

        edits: EditProposal | None = None
        triggered = judge_out.p_absent >= editor_trigger
        if run_editor and not isinstance(self.editor, NoOpEditor) and bool(triggered.any()):
            edits = self.editor(spec_state, cur_mol_state, phys_out, seed_smiles=seed_smiles, k_gen=self.cfg.top_k_gen)
            edits = replace(edits, valid=edits.valid & triggered[:, None].to(edits.valid.device))
            if edits.valid.any() and gen_packer is not None:
                b = cur_mol_batch.cand_valid.shape[0]
                k_gen = edits.valid.shape[1]
                # Inherit primary formula_id from each bag's top-scoring DB candidate (or 0)
                top_db = judge_out.spec_logits.argmax(dim=-1)
                top_fid = cur_mol_batch.formula_id.gather(1, top_db[:, None]).clamp_min(0).cpu().numpy()
                gen_fids = np.broadcast_to(top_fid, (b, k_gen))
                gen_mol_cpu, gen_counts_cpu = gen_packer(edits.smiles, gen_fids)
                dev = cur_mol_batch.atom_feat.device
                gen_mol = replace(
                    gen_mol_cpu,
                    atom_feat=gen_mol_cpu.atom_feat.to(dev),
                    atom_mask=gen_mol_cpu.atom_mask.to(dev),
                    bond_type=gen_mol_cpu.bond_type.to(dev),
                    wl_hash=gen_mol_cpu.wl_hash.to(dev),
                    cand_valid=gen_mol_cpu.cand_valid.to(dev) & edits.valid.to(dev),
                    formula_id=gen_mol_cpu.formula_id.to(dev),
                    frag_mask=gen_mol_cpu.frag_mask.to(dev) if gen_mol_cpu.frag_mask is not None else None,
                    frag_mass=gen_mol_cpu.frag_mass.to(dev) if gen_mol_cpu.frag_mass is not None else None,
                    frag_valid=gen_mol_cpu.frag_valid.to(dev) if gen_mol_cpu.frag_valid is not None else None,
                    source_feat=gen_mol_cpu.source_feat.to(dev) if gen_mol_cpu.source_feat is not None else None,
                )
                gen_state = self.encode_molecules(gen_mol)
                joint_batch, joint_counts = merge_mol_batches(
                    cur_mol_batch,
                    gen_mol,
                    cur_chem.frag_counts if cur_chem is not None else None,
                    gen_counts_cpu.to(dev) if cur_chem is not None else None,
                )
                joint_state = _merge_mol_states(cur_mol_state, gen_state)
                joint_chem = replace(cur_chem, frag_counts=joint_counts) if (cur_chem is not None and joint_counts is not None) else None
                cur_mol_state, phys_out, judge_out = self.score_bag(
                    joint_batch, spec_state, joint_chem, mol_state=joint_state, use_source_prior=use_source_prior
                )

        return SpecWorldOut(
            spec_state=spec_state,
            mol_state=cur_mol_state,
            physics=phys_out,
            judge=judge_out,
            edits=edits,
        )


def specworld_joint_loss(
    model: SpecWorld,
    mol_batch: MolBatch,
    spec_batch: SpecAnalogBatch,
    chemistry: PhysicsChemistry,
    correct: torch.Tensor,
    from_db: torch.Tensor,
    truth_idx: torch.Tensor,
    *,
    wrong_spec: SpecAnalogBatch | None = None,
    wrong_chemistry: PhysicsChemistry | None = None,
    wrong_valid: torch.Tensor | None = None,
    true_tanimoto: torch.Tensor | None = None,
    apply_truth_deletion: bool = True,
    retrieval_weight: float = 0.5,
    physics_weight: float = 1.0,
    judge_weight: float = 1.0,
    fidelity_weight: float = 0.25,
    swap_weight: float = 0.5,
    pair_weight: float = 1.0,
    isodiff_weight: float = 0.0,
    rank_cov_weight: float = 0.0,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Unified multi-task training objective for Modules 1 + 2 + 3 with 30% truth deletion & SwapGuard.

    Strictly trains spectrum-only logits (`use_source_prior=False`): the 3-parameter source prior is
    calibrated separately on a held V4 split against frozen spectrum scores.
    """
    spec_state = model.encode_spectrum(spec_batch)
    mol_state = model.encode_molecules(mol_batch)

    # 1) Module 1 Retrieval + SwapGuard
    ret_scores = retrieve(mol_state, spec_state)
    if wrong_spec is not None and wrong_valid is not None:
        wrong_spec_state = model.encode_spectrum(wrong_spec)
        wrong_ret_scores = retrieve(mol_state, wrong_spec_state)
        l_ret, l_ret_rank, l_ret_anti = retrieval_loss(
            ret_scores, truth_idx, wrong_ret_scores, wrong_valid, perm_weight=swap_weight
        )
    else:
        wrong_spec_state = None
        l_ret_rank = F.cross_entropy(ret_scores.float(), truth_idx)
        l_ret_anti = l_ret_rank.new_zeros(())
        l_ret = l_ret_rank

    # 2) Module 2 HybridFragPhysics + SwapGuard (call physics directly — never double-run ComplexJudge!)
    phys_real = model.physics(
        mol_state, spec_state, mol_batch.frag_mass, mol_batch.frag_mask, mol_batch.frag_valid,
        chemistry=chemistry,
    )
    phys_wrong = None
    if wrong_spec_state is not None and wrong_chemistry is not None:
        phys_wrong = model.physics(
            mol_state, wrong_spec_state, mol_batch.frag_mass, mol_batch.frag_mask, mol_batch.frag_valid,
            chemistry=wrong_chemistry,
        )
    p_losses = physics_loss(
        phys_real, phys_wrong, mol_state.cand_valid, truth_idx, wrong_valid=wrong_valid, swap_weight=swap_weight
    )

    # 3) Module 3 ComplexJudge with 30% DB truth deletion + SwapGuard pair antisymmetry penalty
    judge_valid = (
        truth_deleted_valid(mol_state.cand_valid, correct, from_db, generator=generator)
        if apply_truth_deletion
        else mol_state.cand_valid
    )
    del_mol_state = replace(mol_state, cand_valid=judge_valid)
    judge_real = model.judge(del_mol_state, spec_state, phys_real, source_feat=None)
    pred_tan = model._predict_fidelity(del_mol_state, spec_state, phys_real, judge_real)
    if pred_tan is not None:
        judge_real = replace(judge_real, pred_tanimoto=pred_tan)

    judge_perm = None
    if wrong_spec_state is not None and phys_wrong is not None and wrong_valid is not None:
        w_mol_state = replace(mol_state, cand_valid=wrong_valid)
        judge_perm = model.judge(w_mol_state, wrong_spec_state, phys_wrong, source_feat=None)

    l_judge = complex_judge_loss(
        judge_real,
        correct & judge_valid,
        perm=judge_perm,
        pair_weight=pair_weight,
        swap_weight=swap_weight,
        isodiff_weight=isodiff_weight,
        rank_cov_weight=rank_cov_weight if judge_perm is not None else 0.0,
    )

    # 4) Optional AF3-style supervised structural-fidelity regression (`pred_tanimoto`)
    l_fid = l_judge.new_zeros(())
    if true_tanimoto is not None and judge_real.pred_tanimoto is not None and judge_valid.any():
        l_fid = F.smooth_l1_loss(judge_real.pred_tanimoto[judge_valid], true_tanimoto[judge_valid].float())

    total = retrieval_weight * l_ret + physics_weight * p_losses["loss"] + judge_weight * l_judge + fidelity_weight * l_fid
    return {
        "loss": total,
        "l_ret": l_ret.detach(),
        "l_ret_rank": l_ret_rank.detach(),
        "l_ret_anti": l_ret_anti.detach(),
        "l_phys": p_losses["loss"].detach(),
        "l_phys_gen": p_losses["l_gen"].detach(),
        "l_phys_contrast": p_losses["l_contrast"].detach(),
        "l_phys_swap": p_losses["l_swap"].detach(),
        "l_judge": l_judge.detach(),
        "l_fid": l_fid.detach(),
        "p_absent_mean": judge_real.p_absent.detach().mean(),
    }
