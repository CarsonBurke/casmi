"""One-shot supervised generation over exact-formula molecular graph actions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS, formula_vector, metric_keys, parse_formula
from casmi.specworld.contracts import (
    EditProposal,
    JudgeOut,
    MolBatch,
    MolState,
    PhysicsOut,
    SpecAnalogState,
    SpecWorldConfig,
)

DEFAULT_CONFIG = SpecWorldConfig()

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from casmi.specworld.editor_graph import EditorAction
    from casmi.specworld.judge import ComplexJudge
    from casmi.specworld.physics import HybridFragPhysics, PhysicsChemistry
    from casmi.specworld.trunk import MolTrunk


@dataclass(frozen=True)
class EditorActions:
    """Padded exact-formula action menus in the native seed atom order."""

    rows: tuple[tuple[EditorAction, ...], ...]
    seed_index: torch.Tensor
    atom_index: torch.Tensor
    formula_id: torch.Tensor
    features: torch.Tensor
    valid: torch.Tensor
    seed_formulas: torch.Tensor
    product_formulas: torch.Tensor
    key_index: torch.Tensor

    def to(self, device: torch.device | str) -> EditorActions:
        return EditorActions(self.rows, self.seed_index.to(device), self.atom_index.to(device),
                             self.formula_id.to(device), self.features.to(device), self.valid.to(device),
                             self.seed_formulas.to(device), self.product_formulas.to(device), self.key_index.to(device))


def pack_actions(
    rows: Sequence[Sequence[EditorAction]], seed_formulas: torch.Tensor, *, device: torch.device | str | None = None,
) -> EditorActions:
    """Pack reusable action metadata without recomputing graph edits on model calls."""
    from casmi.specworld.editor_graph import ACTION_DIM, product_formula

    if seed_formulas.ndim != 3 or seed_formulas.shape[0] != len(rows) or seed_formulas.shape[-1] != len(ELEMENTS):
        raise ValueError("seed_formulas must have shape (B, K, len(ELEMENTS))")
    if seed_formulas.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError("seed_formulas must contain integer counts")
    rows = tuple(tuple(row) for row in rows)
    width = max(1, max(map(len, rows), default=0))
    indices = torch.full((len(rows), width, 3), -1, dtype=torch.long)
    features = torch.zeros((len(rows), width, ACTION_DIM))
    products = torch.zeros((len(rows), width, len(ELEMENTS)), dtype=torch.int16)
    key_index = torch.zeros((len(rows), width), dtype=torch.long)
    strings = list(dict.fromkeys(a.smiles for row in rows for a in row))
    keys = dict(zip(strings, metric_keys(strings).astype(str), strict=True)) if strings else {}
    counts = {s: formula_vector(parse_formula(f)).tolist() for s in strings if (f := product_formula(s))}
    for b, row in enumerate(rows):
        if not row:
            continue
        for action in row:
            if (not 0 <= action.seed_index < seed_formulas.shape[1] or action.atom_index < 0
                    or action.formula_id < 0 or action.smiles not in counts or not action.key
                    or action.key != keys[action.smiles]):
                raise ValueError("invalid graph action")
        metadata = [[a.seed_index, a.atom_index, a.formula_id] for a in row]
        indices[b, :len(row)] = torch.tensor(metadata, dtype=torch.long)
        features[b, :len(row)] = torch.tensor([a.features for a in row])
        products[b, :len(row)] = torch.tensor([counts[a.smiles] for a in row], dtype=torch.int16)
        key_ids = {key: i for i, key in enumerate(dict.fromkeys(a.key for a in row))}
        key_index[b, :len(row)] = torch.tensor([key_ids[a.key] for a in row], dtype=torch.long)
    if not torch.isfinite(features).all():
        raise ValueError("action features must be finite")
    seeds, sites, formulas = indices.unbind(-1)
    return EditorActions(rows, seeds, sites, formulas, features, seeds >= 0, seed_formulas, products, key_index).to(
        device or seed_formulas.device,
    )


@dataclass(frozen=True)
class EditorRollout:
    """Raw categorical draws, including repeated keys, in sampler order."""

    indices: torch.Tensor
    log_probs: torch.Tensor
    valid: torch.Tensor
    keys: list[list[str]]
    smiles: list[list[str]]
    seed_indices: torch.Tensor



def supervised_edit_loss(
    logits: torch.Tensor, actions: EditorActions, truth_keys: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Negative log likelihood of the truth, marginalized over all legal edit paths."""
    if logits.shape != actions.valid.shape or len(truth_keys) != len(actions.rows):
        raise ValueError("logits, action rows, and truth keys must have matching axes")
    matching = torch.zeros(logits.shape, dtype=torch.bool)
    for b, (row, truth) in enumerate(zip(actions.rows, truth_keys, strict=True)):
        if not truth:
            raise ValueError("each training row must have a truth key")
        matching[b, :len(row)] = torch.tensor([action.key == truth for action in row], dtype=torch.bool)
    hits = matching.to(logits.device) & actions.valid & logits.isfinite()
    covered = hits.any(dim=-1)
    # Mask unsupported rows before logsumexp to give them exactly zero gradient.
    supported = covered[:, None]
    all_logits = logits.float().masked_fill(~actions.valid, -torch.inf).masked_fill(~supported, 0)
    truth_logits = all_logits.masked_fill(~hits & supported, -torch.inf)
    nll = all_logits.logsumexp(-1) - truth_logits.logsumexp(-1)
    return nll.sum() / covered.sum().clamp_min(1), covered


class _ConditionalGraftBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)

    def forward(self, action: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        value, gate = self.gate(self.norm(action + evidence)).chunk(2, dim=-1)
        return action + self.output(value * F.silu(gate))


class SpecWorldGenerator(nn.Module):
    """Deep conditional distribution over complete valence-checked structures.

    Native graph actions assemble each product before neural decoding. The
    network conditions all legal paths in parallel, then samples distinct
    metric keys in one pass. Coverage is limited to the supplied graph menu.
    """

    def __init__(self, cfg: SpecWorldConfig = DEFAULT_CONFIG, *, layers: int = 4):
        super().__init__()
        from casmi.specworld.editor_graph import ACTION_DIM

        if not 16 <= cfg.top_k_gen <= 24:
            raise ValueError("the editor serving cap must be between 16 and 24")
        if layers < 2:
            raise ValueError("the supervised generator requires at least two conditional blocks")
        self.cfg = cfg
        d = cfg.d_model
        self.site = nn.Linear(d, 1)
        self.site_gains = nn.Parameter(torch.zeros(2))
        self.peak_evidence = nn.Linear(4, d, bias=False)
        self.residual_key = nn.Linear(d, 2, bias=False)
        self.residual_value = nn.Linear(2, d, bias=False)
        self.peak_key = nn.Linear(d, d, bias=False)
        self.residual_query = nn.Linear(d, d, bias=False)
        self.action = nn.Sequential(nn.Linear(ACTION_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.context = nn.Linear(2 * d, d)
        self.graft_blocks = nn.ModuleList(_ConditionalGraftBlock(d) for _ in range(layers))
        self.scale = d**-0.5

    def site_logits(
        self, spec: SpecAnalogState, seed: MolState, physics: PhysicsOut, *,
        seed_analog_index: torch.Tensor | None = None, analog_atom_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bind atom-level shift evidence only through supplied ownership and atom maps."""
        b, k, a, _ = seed.h_atom.shape
        shift = torch.zeros_like(physics.atom_error)
        if analog_atom_index is not None and seed_analog_index is None:
            raise ValueError("an analog atom map needs a seed-to-analog map")
        if seed_analog_index is not None:
            ev = spec.analog_atom_shift
            if seed_analog_index.shape != (b, k) or seed_analog_index.dtype != torch.long:
                raise ValueError("seed_analog_index must have shape (B, K) and dtype int64")
            if analog_atom_index is not None and (analog_atom_index.shape != (b, k, a)
                                                  or analog_atom_index.dtype != torch.long):
                raise ValueError("analog_atom_index must have shape (B, K, A) and dtype int64")
            if ev is not None and ev.shape[1] and ev.shape[2]:
                owner = seed_analog_index[:, :, None]
                atoms = (torch.arange(a, device=shift.device)[None, None, :] if analog_atom_index is None
                         else analog_atom_index)
                rows = torch.arange(b, device=shift.device)[:, None, None]
                in_bounds = (owner >= 0) & (owner < ev.shape[1]) & (atoms >= 0) & (atoms < ev.shape[2])
                mapped = ev[rows, owner.clamp(0, ev.shape[1] - 1), atoms.clamp(0, ev.shape[2] - 1)]
                shift = mapped.masked_fill(~in_bounds, 0.0)
        gains = F.softplus(self.site_gains)
        score = self.site(seed.h_atom.to(self.site.weight.dtype)).squeeze(-1).float()
        score = score + gains[0] * physics.atom_error.float() + gains[1] * shift.float()
        return score.masked_fill(~(seed.atom_mask & seed.cand_valid[:, :, None]), -torch.inf)

    def residual_context(self, spec: SpecAnalogState, seed: MolState, physics: PhysicsOut) -> torch.Tensor:
        """Summarize unexplained query peaks separately for every proposed seed."""
        residual = physics.peak_residual.float().masked_fill(~spec.peak_valid[:, None, :], 0)
        h_peak = spec.h_peak.to(self.peak_key.weight.dtype).masked_fill(~spec.peak_valid[..., None], 0)
        ev = spec.peak_shift_ev.masked_fill(~spec.peak_valid[..., None], 0)
        values = h_peak + self.peak_evidence(ev.to(h_peak.dtype))
        signed = torch.stack((residual.clamp_min(0), (-residual).clamp_min(0)), dim=-1)
        query = self.residual_query((seed.h_mol + spec.h_query[:, None]).to(self.residual_query.weight.dtype))
        affinity = torch.einsum("bkd,bpd->bkp", query, self.peak_key(values))
        local = torch.einsum("bks,bkps->bkp", self.residual_key(query), signed.to(query.dtype))
        score = (affinity + local).float() * self.scale + torch.log1p(residual.clamp_min(0))
        mask = spec.peak_valid[:, None, :]
        score = score.masked_fill(~mask, -torch.inf)
        weights = score.masked_fill(~mask.any(-1, keepdim=True), 0).softmax(-1).masked_fill(~mask, 0)
        peak_read = torch.einsum("bkp,bpd->bkd", weights.to(values.dtype), values)
        residual_read = torch.einsum("bkp,bkps->bks", weights, signed)
        return peak_read + self.residual_value(residual_read.to(peak_read.dtype))

    def action_logits(
        self, spec: SpecAnalogState, seed: MolState, physics: PhysicsOut, target_formulas: torch.Tensor, *,
        actions: EditorActions, seed_analog_index: torch.Tensor | None = None,
        analog_atom_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unnormalized joint log probabilities over eligible site–substituent paths."""
        spec.validate(self.cfg)
        seed.validate(self.cfg)
        b, k, a, _ = seed.h_atom.shape
        p = spec.h_peak.shape[1]
        physics.validate(b, k, p, a)
        if spec.h_peak.shape[0] != b or spec.peak_valid.shape != (b, p):
            raise ValueError("seed and spectrum batches disagree")
        if (target_formulas.ndim != 3 or target_formulas.shape[0] != b
                or target_formulas.shape[2] != len(ELEMENTS)
                or target_formulas.dtype not in (torch.int16, torch.int32, torch.int64)):
            raise ValueError("target_formulas must contain integer counts with shape (B, T, len(ELEMENTS))")
        if actions.seed_formulas.shape != (b, k, len(ELEMENTS)) or len(actions.rows) != b:
            raise ValueError("action menu does not match the seed batch")
        if not (k and a and target_formulas.shape[1]):
            return torch.full_like(actions.valid, -torch.inf, dtype=torch.float32)

        owner = torch.arange(b, device=seed.h_atom.device)[:, None]
        i = actions.seed_index.clamp(0, k - 1)
        j = actions.atom_index.clamp(0, a - 1)
        f = actions.formula_id.clamp(0, target_formulas.shape[1] - 1)
        targets = target_formulas[owner, f]
        source = actions.seed_formulas[owner, i]
        sites = self.site_logits(spec, seed, physics, seed_analog_index=seed_analog_index,
                                 analog_atom_index=analog_atom_index)
        site_score = sites[owner, i, j]
        ok = (actions.valid & (actions.seed_index == i) & (actions.atom_index == j) & (actions.formula_id == f)
              & site_score.isfinite() & (targets >= 0).all(-1) & (targets > 0).any(-1))
        delta = targets.float() - source.float()
        e = len(ELEMENTS)
        ok = ok & (actions.features[..., :e] == delta).all(-1) & (actions.product_formulas == targets).all(-1)
        descriptor = actions.features.float().asinh()
        action = self.action(descriptor.to(self.action[0].weight.dtype))
        residual = self.residual_context(spec, seed, physics)[owner, i]
        context = self.context(torch.cat((seed.h_atom[owner, i, j], residual), dim=-1).to(self.context.weight.dtype))
        for block in self.graft_blocks:
            action = block(action, context)
        graft_score = (context * action).float().sum(-1) * self.scale
        ok = ok & graft_score.isfinite()
        # Normalize substituent logits within each site so adding an enumerable
        # graft cannot increase the site's prior probability by itself.
        segment = i * a + j
        maximum = graft_score.new_full((b, k * a), -torch.inf)
        maximum.scatter_reduce_(1, segment, graft_score.detach().masked_fill(~ok, -torch.inf),
                                reduce="amax", include_self=True)
        centre = maximum.gather(1, segment).masked_fill(~ok, 0)
        weights = (graft_score - centre).masked_fill(~ok, -torch.inf).exp()
        total = maximum.new_zeros(maximum.shape).scatter_add_(1, segment, weights)
        normalizer = total.gather(1, segment).masked_fill(~ok, 1).log()
        return (site_score + graft_score - centre - normalizer).masked_fill(~ok, -torch.inf)

    def sample(
        self, spec: SpecAnalogState, seed: MolState, physics: PhysicsOut, target_formulas: torch.Tensor, *,
        actions: EditorActions, draws: int = 48, seed_analog_index: torch.Tensor | None = None,
        analog_atom_index: torch.Tensor | None = None, generator: torch.Generator | None = None,
    ) -> EditorRollout:
        logits = self.action_logits(spec, seed, physics, target_formulas, actions=actions,
                                    seed_analog_index=seed_analog_index, analog_atom_index=analog_atom_index)
        return self.sample_from_logits(logits, actions, draws, generator=generator)

    def sample_from_logits(
        self, logits: torch.Tensor, actions: EditorActions, draws: int, *, generator: torch.Generator | None = None,
    ) -> EditorRollout:
        """Draw IID from one conditional slate for matched raw-draw evaluation."""
        if draws < 1 or logits.shape != actions.valid.shape:
            raise ValueError("positive draw budget and aligned action logits required")
        supported = logits.isfinite().any(-1, keepdim=True)
        log_probs = logits.masked_fill(~supported, 0).log_softmax(-1)
        sampled = torch.multinomial(log_probs.detach().exp(), draws, replacement=True, generator=generator)
        valid = supported.expand_as(sampled)
        seeds = actions.seed_index.gather(1, sampled).masked_fill(~valid, -1)
        positions = sampled.masked_fill(~valid, -1)
        chosen = [[row[i] if i >= 0 else None for i in idx]
                  for row, idx in zip(actions.rows, positions.detach().cpu().tolist(), strict=True)]
        return EditorRollout(positions, log_probs.gather(1, sampled).masked_fill(~valid, 0), valid,
                             [[a.key if a is not None else "" for a in row] for row in chosen],
                             [[a.smiles if a is not None else "" for a in row] for row in chosen], seeds)

    @torch.no_grad()
    def forward(
        self, spec: SpecAnalogState, seed_mol_state: MolState, seed_physics: PhysicsOut,
        target_formulas: torch.Tensor, *, actions: EditorActions,
        seed_analog_index: torch.Tensor | None = None, analog_atom_index: torch.Tensor | None = None,
        incumbent_keys: Sequence[Collection[str]] | None = None, generator: torch.Generator | None = None,
        query_valid: torch.Tensor | None = None,
    ) -> EditProposal:
        logits = self.action_logits(spec, seed_mol_state, seed_physics, target_formulas, actions=actions,
                                    seed_analog_index=seed_analog_index, analog_atom_index=analog_atom_index)
        if query_valid is not None:
            if query_valid.shape != logits.shape[:1] or query_valid.dtype != torch.bool:
                raise ValueError("query_valid must contain one boolean per query")
            logits = logits.masked_fill(~query_valid[:, None], -torch.inf)
        return self.propose_from_logits(logits, actions, incumbent_keys=incumbent_keys, generator=generator)

    @torch.no_grad()
    def propose_from_logits(
        self, logits: torch.Tensor, actions: EditorActions, *,
        incumbent_keys: Sequence[Collection[str]] | None = None, generator: torch.Generator | None = None,
    ) -> EditProposal:
        """Sample novel keys in one grouped Gumbel race.

        Returned log probabilities describe the representative latent actions
        under the novelty-filtered categorical policy before sampling.
        """
        b, width = logits.shape
        if logits.shape != actions.valid.shape:
            raise ValueError("proposal logits must align with the action menu")
        if incumbent_keys is not None:
            if len(incumbent_keys) != b:
                raise ValueError("incumbent keys must have one collection per query")
            blocked = torch.zeros((b, width), dtype=torch.bool)
            for i, (row, known) in enumerate(zip(actions.rows, incumbent_keys, strict=True)):
                blocked[i, :len(row)] = torch.tensor([a.key in known for a in row], dtype=torch.bool)
            logits = logits.masked_fill(blocked.to(logits.device), -torch.inf)
        logits = logits.float().masked_fill(~actions.valid, -torch.inf)
        noise = -torch.empty_like(logits).exponential_(generator=generator).log()
        races = logits + noise
        # The max of the latent-action races for a key has that key's total
        # mass, and the winning action supplies its drawn representation.
        group = torch.full_like(races, -torch.inf).scatter_reduce_(1, actions.key_index, races, reduce="amax")
        position = torch.arange(width, device=logits.device).expand(b, -1)
        winner = position.masked_fill(races != group.gather(1, actions.key_index), width)
        first = torch.full_like(position, width).scatter_reduce_(1, actions.key_index, winner, reduce="amin")
        cap = self.cfg.top_k_gen
        best, index = group.topk(min(width, cap), dim=-1)
        valid = best.isfinite()
        representative = first.gather(1, index).masked_fill(~valid, 0)
        normalizer = logits.logsumexp(dim=-1, keepdim=True).masked_fill(~valid.any(-1, keepdim=True), 0)
        log_probs = (logits.gather(1, representative) - normalizer).masked_fill(~valid, -torch.inf)
        pad = (0, cap - index.shape[-1])
        seeds = F.pad(actions.seed_index.gather(1, representative).masked_fill(~valid, -1), pad, value=-1)
        chosen = F.pad(representative.masked_fill(~valid, -1), pad, value=-1)
        smiles = [[row[i].smiles if i >= 0 else "" for i in positions]
                  for row, positions in zip(actions.rows, chosen.cpu().tolist(), strict=True)]
        return EditProposal(smiles, seeds, F.pad(log_probs, pad, value=-torch.inf), F.pad(valid, pad))


@dataclass(frozen=True)
class GeneratorInputs:
    """Native seed graphs, formula menu and novelty exclusions for a single proposal pass."""

    seed_batch: MolBatch
    seed_chemistry: PhysicsChemistry
    target_formulas: Sequence[Sequence[str]]
    target_counts: torch.Tensor
    actions: EditorActions
    incumbent_keys: Sequence[Collection[str]]
    db_formulas: Sequence[Sequence[str]]
    seed_analog_index: torch.Tensor | None = None
    analog_atom_index: torch.Tensor | None = None


@dataclass(frozen=True)
class JointEditRead:
    batch: MolBatch
    mol_state: MolState
    physics: PhysicsOut
    judge: JudgeOut


def score_proposals(
    spec: SpecAnalogState, proposal: EditProposal, target_formulas: Sequence[Sequence[str]],
    db: MolBatch, db_state: MolState, chemistry: PhysicsChemistry, *,
    mol_trunk: MolTrunk, physics: HybridFragPhysics, judge: ComplexJudge,
) -> JointEditRead:
    """Read proposed structures and DB rivals as one shared-physics, shared-judge bag.

    DB atom states come from the existing MolTrunk pass. Only the new graphs
    enter the trunk here. Formula IDs on both inputs address the same menu.
    """
    from casmi.specworld.editor_graph import pack_proposal

    db.validate()
    db_state.validate(mol_trunk.cfg)
    if db.frag_mask is None or db.frag_mass is None or db.frag_valid is None:
        raise ValueError("joint physics requires DB fragment masks, masses and validity")
    if db_state.h_frag is None or db_state.frag_valid is None:
        raise ValueError("shared DB states must include their fragment encoding")
    if db_state.atom_mask.shape != db.atom_mask.shape or db_state.frag_valid.shape != db.frag_valid.shape:
        raise ValueError("DB graph and shared state geometry differ")
    if db.source_feat is None:
        raise ValueError("the joint bag requires explicit DB source indicators")
    gen, counts = pack_proposal(proposal, target_formulas, wl_radii=db.wl_hash.shape[-1], fragments=True)
    if counts is None:
        raise ValueError("generated molecules require exact fragment counts")
    device = db.atom_feat.device
    gen = MolBatch(
        gen.atom_feat.to(device), gen.atom_mask.to(device), gen.bond_type.to(device), gen.wl_hash.to(device),
        gen.cand_valid.to(device), gen.formula_id.to(device), gen.frag_mask.to(device), gen.frag_mass.to(device),
        gen.frag_valid.to(device), gen.source_feat.to(device),
    )
    gen_state = mol_trunk(gen)
    a = max(db.atom_mask.shape[-1], gen.atom_mask.shape[-1])

    def join(left: torch.Tensor, right: torch.Tensor, padding_left=(), padding_right=()) -> torch.Tensor:
        return torch.cat((F.pad(left, padding_left) if any(padding_left) else left,
                          F.pad(right, padding_right) if any(padding_right) else right), dim=1)

    da, ga = a - db.atom_mask.shape[-1], a - gen.atom_mask.shape[-1]
    fd, fg = db.frag_valid.shape[-1], gen.frag_valid.shape[-1]
    frag_pad, gen_frag_pad = (0, max(fd, fg) - fd), (0, max(fd, fg) - fg)
    frag_feature_pad, gen_frag_feature_pad = (0, 0, *frag_pad), (0, 0, *gen_frag_pad)
    atom_pad, gen_pad = (0, da), (0, ga)
    atom_feature_pad, gen_feature_pad = (0, 0, *atom_pad), (0, 0, *gen_pad)
    batch = MolBatch(
        join(db.atom_feat, gen.atom_feat, atom_feature_pad, gen_feature_pad),
        join(db.atom_mask, gen.atom_mask, atom_pad, gen_pad),
        join(db.bond_type, gen.bond_type, (*atom_pad, *atom_pad), (*gen_pad, *gen_pad)),
        join(db.wl_hash, gen.wl_hash, atom_feature_pad, gen_feature_pad),
        join(db.cand_valid, gen.cand_valid), join(db.formula_id, gen.formula_id),
        join(db.frag_mask, gen.frag_mask, (*atom_pad, *frag_pad), (*gen_pad, *gen_frag_pad)),
        join(db.frag_mass, gen.frag_mass, frag_pad, gen_frag_pad),
        join(db.frag_valid, gen.frag_valid, frag_pad, gen_frag_pad), join(db.source_feat, gen.source_feat),
    )
    state = MolState(
        join(db_state.h_atom, gen_state.h_atom, atom_feature_pad, gen_feature_pad),
        join(db_state.h_mol, gen_state.h_mol), join(db_state.psi_slots, gen_state.psi_slots),
        batch.atom_mask, batch.cand_valid, batch.formula_id, batch.wl_hash,
        join(db_state.h_frag, gen_state.h_frag, frag_feature_pad, gen_frag_feature_pad), batch.frag_valid,
    )
    chemistry = replace(chemistry, frag_counts=join(chemistry.frag_counts, counts.to(device),
                                                      frag_feature_pad, gen_frag_feature_pad))
    read = physics(state, spec, batch.frag_mass, batch.frag_mask, batch.frag_valid, chemistry=chemistry)
    return JointEditRead(batch, state, read, judge(state, spec, read, batch.source_feat))
