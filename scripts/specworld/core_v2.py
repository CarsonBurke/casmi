"""Competitive V4 lists and deranged spectral input for SpecWorld Core v2."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from casmi.chem import formula_mass, parse_formula
from casmi.forward.data import N_BOND_CODES
from casmi.neuralms.data import collate_graphs
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.retrieve import (
    CenteredSlotReadout,
    CosineSlots,
    null_covariance_penalty,
    peak_weights,
    relative_null_penalty,
    retrieval_loss,
    score_slots,
)
from scripts.neuralms.fitdata import SEED
from scripts.specworld.analog_stage1 import FitAnalogs
from scripts.specworld.train_stage1 import Stage1, Stage1Data, molecule_batch, spectrum_arrays


def derangement(keys, formulas, mass, adduct, disjoint=None):
    """Minimum mass-gap, compatible-acquisition assignment with strict key and formula vetoes."""
    safe = (keys[:, None] != keys[None, :]) & (formulas[:, None] != formulas[None, :])
    if disjoint is not None:
        safe &= disjoint
    cost = abs(mass[:, None] - mass[None, :]) + 25 * (adduct[:, None] != adduct[None, :])
    source, donor = linear_sum_assignment(cost + np.where(safe, 0., 1e9))
    if not safe[source, donor].all():
        raise ValueError("fit batch has no key-and-formula derangement")
    return donor


class CompetitiveData(Stage1Data):
    """Preserve signed same-formula rivals and complete bags from safe measured owners."""

    def __init__(self, max_scans, max_peaks):
        super().__init__(max_scans, max_peaks)
        formula, local = np.unique(self.formulas, return_inverse=True)
        mass = np.asarray([formula_mass(parse_formula(f)) for f in formula])
        self.masses = mass[local]
        self.mass_order = np.argsort(self.masses, kind="stable")
        self.mass_rank = np.argsort(self.mass_order)
        self.analogs = FitAnalogs(self)
        self.binding["analogs"] = self.analogs.binding

    def roles(self, indices, scans, rivals):
        k = rivals + 1
        rows = np.empty((len(indices), k), np.int64)
        wrong_valid = np.empty_like(rows, dtype=bool)
        views = [self._owner_scans(sid) for sid in scans]
        roots = np.full((len(views), self.max_scans), -1, np.int64)
        for i, ids in enumerate(views):
            roots[i, :len(ids)] = self.analogs.roots[ids]
        a = roots[:, None, :, None]
        b = roots[None, :, None, :]
        disjoint = ~((a == b) & (a >= 0)).any(axis=(2, 3))
        donor = derangement(self.keys[indices], self.formulas[indices], self.masses[indices],
                            self.raw.adduct_id[scans], disjoint)
        for i, owner in enumerate(indices):
            key, row, formula = self.keys[owner], self.rows[owner], self.formulas[owner]
            control = indices[donor[i]]
            wrong_key, wrong_formula = self.keys[control], self.formulas[control]
            group = self.groups[owner], formula
            selected = {key: (row, formula)}
            for pool in (self.nearest.get((*group, self.owners[owner]), ()), self.candidates.get(group, ())):
                for candidate, candidate_key in pool:
                    selected.setdefault(candidate_key, (candidate, formula))
                    if len(selected) == k:
                        break
                if len(selected) == k:
                    break
            if len(selected) < k:
                batch_neighbors = indices[np.argsort(abs(self.masses[indices] - self.masses[owner]), kind="stable")]
                for j in batch_neighbors:
                    if self.formulas[j] != wrong_formula and self.keys[j] != wrong_key:
                        selected.setdefault(self.keys[j], (self.rows[j], self.formulas[j]))
                        if len(selected) == k:
                            break
            left, right = self.mass_rank[owner] - 1, self.mass_rank[owner] + 1
            while len(selected) < k and (left >= 0 or right < len(self.mass_order)):
                # Merge the two monotone sides of the signed mass index.
                lo = self.mass_order[left] if left >= 0 else -1
                hi = self.mass_order[right] if right < len(self.mass_order) else -1
                if hi < 0 or (lo >= 0 and self.masses[owner] - self.masses[lo] <= self.masses[hi] - self.masses[owner]):
                    j, left = lo, left - 1
                else:
                    j, right = hi, right + 1
                if self.formulas[j] != wrong_formula and self.keys[j] != wrong_key:
                    selected.setdefault(self.keys[j], (self.rows[j], self.formulas[j]))
            if len(selected) != k:
                raise ValueError("signed roles cannot provide enough distinct rivals")
            rows[i] = [r for r, _ in selected.values()]
            wrong_valid[i] = [kf != wrong_key and f != wrong_formula for kf, (_, f) in selected.items()]
        if (wrong_valid.sum(-1) < 2).any():
            raise ValueError("a deranged bag has fewer than two safe wrong-spectrum cells")
        return rows, donor, wrong_valid, views

    def schedule(self, batch_size, steps):
        """Yield deterministic owner visits and their candidate/wrong-view indices."""
        if batch_size < 2 or len(self.owners) % batch_size == 1:
            raise ValueError("owner batching needs at least two owners in every batch")
        rng = np.random.default_rng(SEED)
        offset = rng.integers(self.scan_counts)
        step = 0
        while step < steps:
            scans = self.scans[self.scan_starts + offset]
            offset = (offset + 1) % self.scan_counts
            order = rng.permutation(len(self.owners))
            widths = self.graphs.atom_off[self.rows + 1] - self.graphs.atom_off[self.rows]
            for start in range(0, len(order), 8 * batch_size):
                window = order[start:start + 8 * batch_size]
                window = window[np.argsort(widths[window], kind="stable")]
                for group in rng.permutation((len(window) + batch_size - 1) // batch_size):
                    owners = window[group * batch_size:(group + 1) * batch_size]
                    yield owners, scans[owners]
                    step += 1
                    if step == steps:
                        return

    def batches(self, batch_size, rivals, steps):
        for owners, scans in self.schedule(batch_size, steps):
            rows, donor, safe, views = self.roles(owners, scans, rivals)
            analog_rows, analog_peaks = self.analogs.fit_batch(owners, scans)
            packed, reverse = np.unique(np.r_[rows.ravel(), analog_rows.ravel()], return_inverse=True)
            atoms, code, mask = collate_graphs([self.graphs.graph(row) for row in packed], align=16)
            code %= N_BOND_CODES
            spectra = spectrum_arrays(
                self.raw, views, self.vocab, max_scans=self.max_scans, max_peaks=self.max_peaks,
            )
            candidate_gather = reverse[:rows.size].reshape(rows.shape)
            analog_gather = reverse[rows.size:].reshape(analog_rows.shape)
            yield (atoms, code, mask, candidate_gather, analog_gather, donor, safe, *spectra, *analog_peaks)


class CompetitiveStage1(Stage1):
    """Encode each query, donor graph and rival once, then cross the retrieval roles."""

    def encode_roles(self, atom, bond, atom_mask, candidate, analog, *inputs):
        mol = self.mol(molecule_batch(atom, bond, atom_mask, self.cfg))
        *spectra, adduct = inputs
        spec = SpecAnalogBatch(*spectra, analog_h_atom=mol.h_atom[0, analog],
                               analog_atom_mask=mol.atom_mask[0, analog], analog_adduct=adduct)
        views = self.spec(spec)
        return views.phi_query, views.peak_valid, peak_weights(views), mol.psi_slots[0, candidate]

    def forward(self, atom, bond, atom_mask, candidate, analog, donor, safe, *inputs):
        phi, _, weights, slots = self.encode_roles(atom, bond, atom_mask, candidate, analog, *inputs)
        right = score_slots(phi, weights, slots)
        wrong = score_slots(phi[donor], weights[donor], slots)
        truth = torch.zeros(len(candidate), dtype=torch.long, device=atom.device)
        loss, rank, flat = retrieval_loss(right, truth, wrong, safe, perm_weight=self.perm_weight)
        prior = null_rank_penalty(right, wrong, safe)
        return loss + self.perm_weight * prior, rank, flat + prior


class CosineCompetitiveStage1(CompetitiveStage1):
    """Score unit directions while keeping the signed competitive and null roles fixed."""

    def __init__(self, cfg, n_adducts, perm_weight, *, covariance_only=False):
        super().__init__(cfg, n_adducts, perm_weight)
        self.cosine = CosineSlots()
        self.null_penalty = null_covariance_penalty if covariance_only else relative_null_penalty

    def forward(self, atom, bond, atom_mask, candidate, analog, donor, safe, *inputs):
        raw_phi, peak_valid, weights, raw_slots = self.encode_roles(atom, bond, atom_mask, candidate, analog, *inputs)
        phi, slots = self.cosine.unit(raw_phi), self.cosine.unit(raw_slots)
        scale = self.cosine.scale()
        right = score_slots(phi, weights, slots, scale=scale)
        wrong = score_slots(phi[donor], weights[donor], slots, scale=scale)
        truth = torch.zeros(len(candidate), dtype=torch.long, device=atom.device)
        rank = F.cross_entropy(right, truth)
        anti, right_var, null_var = self.null_penalty(right, wrong, safe)
        raw_phi_norm = raw_phi.detach().float().norm(dim=-1).masked_fill(~peak_valid, 0)
        diagnostics = torch.stack((
            scale, right_var.mean().sqrt(), null_var.mean().sqrt(),
            raw_phi_norm.sum() / peak_valid.sum().clamp_min(1),
            raw_slots.detach().float().norm(dim=-1).mean(),
        )).detach()
        return rank + self.perm_weight * anti, rank, anti, diagnostics


class CenteredCompetitiveStage1(CompetitiveStage1):
    """Score signed roles against a reference collected from earlier fit queries."""

    def __init__(self, cfg, n_adducts, perm_weight):
        super().__init__(cfg, n_adducts, perm_weight)
        self.cosine = CenteredSlotReadout(cfg.d_slot, cfg.k_slots)
        self.register_buffer("cov_weight", torch.zeros(()), persistent=False)

    def forward(self, atom, bond, atom_mask, candidate, analog, donor, safe, *inputs):
        raw_phi, _, weights, raw_slots = self.encode_roles(atom, bond, atom_mask, candidate, analog, *inputs)
        features = self.cosine.query_features(raw_phi, weights)
        phi = self.cosine.center(features, weights)
        slots = self.cosine.molecules(raw_slots)
        scale = self.cosine.scale()
        right = self.cosine.score(phi, slots, scale)
        wrong = self.cosine.score(phi[donor], slots, scale)
        truth = torch.zeros(len(candidate), dtype=torch.long, device=atom.device)
        rank = F.cross_entropy(right, truth)
        anti, right_var, null_var = null_covariance_penalty(right, wrong, safe)
        with torch.no_grad():
            before = self.cosine.score(features, slots, scale)
            before_null = self.cosine.score(features[donor], slots, scale)
            uncentered, _, _ = null_covariance_penalty(before, before_null, safe)
            valid = weights.any(-1)
            stats = torch.stack((scale, right_var.mean().sqrt(), null_var.mean().sqrt(),
                                 uncentered, self.cov_weight, self.cosine.reference.norm()))
        return rank + self.cov_weight * anti, rank, anti, stats, features.detach().sum(0), valid.sum()


def null_rank_penalty(right, wrong, safe):
    """Penalize truth contrast and right/null agreement despite null scale shrinkage."""
    count = safe.sum(-1, keepdim=True).clamp_min(1)

    def center(x):
        x = x.float()
        mean = x.masked_fill(~safe, 0).sum(-1, keepdim=True) / count
        centered = (x - mean).masked_fill(~safe, 0)
        scale = (centered.detach().square().sum(-1, keepdim=True) / count).sqrt().clamp_min(.12)
        return centered / scale

    r, w = center(right.detach()), center(wrong)
    truth = w[:, 0] * (count[:, 0] / (count[:, 0] - 1).clamp_min(1))
    covariance = (r * w).sum(-1) / count[:, 0]
    return (1.5 * truth.square() + covariance.square()).mean()
