"""Native packed positive-only HybridFragPhysics and its shared molecular states."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from casmi.forward.data import N_BOND_CODES, NO_BOND, SPD_GLOBAL_IN, SPD_GLOBAL_OUT, SPD_MASKED, SPD_SELF
from casmi.forward.model import ConditionEncoder, ForwardConfig, ForwardModel, MoleculeEncoder
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.contracts import MolBatch, MolState


class PackedConditionEncoder(ConditionEncoder):
    """Keep the native acquisition prior and retain all observed CE ordinals."""

    def __init__(self, cfg: ForwardConfig):
        super().__init__(cfg)
        # Preserve the native initialization stream for its existing modules.
        with torch.random.fork_rng(devices=[]):
            self.ce_ordinals = nn.Linear(2 * MAX_CE_VALUES, cfg.d_model, bias=False)
        nn.init.zeros_(self.ce_ordinals.weight)

    def forward(self, adduct_id, lib_id, domain_id, mode, ce, precursor_mz, extra=None):
        known = ce.isfinite()
        ce = ce.masked_fill(~known, 0.).float()
        ordinal = torch.cat((ce / 100, known.float()), -1)
        correction = self.ce_ordinals(ordinal)
        return super().forward(
            adduct_id, lib_id, domain_id, mode, ce.masked_fill(~known, torch.nan), precursor_mz,
            correction if extra is None else correction + extra,
        )


class PackedMolTrunk(MoleculeEncoder):
    """Use the same native graph encoder for compact replay and shared MolState inference."""

    def forward_state(
        self, batch: MolBatch, encode_slots: Callable[..., torch.Tensor],
    ) -> MolState:
        """Encode a SpecWorld slate using its supplied retrieval-slot head."""
        batch.validate()
        b, k, a = batch.atom_mask.shape
        if a < 1 or batch.atom_feat.shape[-1] != len(self.atom_emb):
            raise ValueError("invalid packed atom geometry")
        valid = batch.atom_mask & batch.cand_valid[..., None]
        cand = valid.any(-1) & batch.cand_valid
        flat_valid = valid.flatten(0, 1)
        rows = b * k
        length = a + 1
        dev = flat_valid.device
        # Independently pad each graph; these are gpumatch's native pair codes.
        masked = SPD_MASKED * N_BOND_CODES + NO_BOND
        diagonal = SPD_SELF * N_BOND_CODES + NO_BOND
        code = batch.bond_type.flatten(0, 1).masked_fill(
            ~(flat_valid[:, :, None] & flat_valid[:, None, :]), masked,
        )
        to_atom = torch.where(flat_valid, SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND, masked)
        to_global = torch.where(flat_valid, SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND, masked)
        code = torch.cat((to_global[..., None], code), -1)
        origin = torch.full((rows, 1), diagonal, device=dev, dtype=code.dtype)
        code = torch.cat((torch.cat((origin, to_atom), -1)[:, None], code), -2)
        # Padded query tokens get a self edge as in gpumatch. Real tokens read only real keys.
        padded_diag = F.pad(~flat_valid, (1, 0), value=False).diag_embed()
        code = code.masked_fill(padded_diag, diagonal)
        features = F.pad(batch.atom_feat.flatten(0, 1).masked_fill(~flat_valid[..., None], 0).long(), (0, 0, 1, 0))
        kind = F.pad(flat_valid.long() * 2, (1, 0), value=1)
        glob = torch.arange(rows, device=dev) * length
        atom, global_state = self(features.flatten(0, 1), kind.flatten(), code, glob)
        h_atom = atom.view(b, k, length, -1)[:, :, 1:].masked_fill(~valid[..., None], 0.)
        h_mol = global_state.view(b, k, -1).masked_fill(~cand[..., None], 0.)
        slots = encode_slots(h_atom, h_mol, valid, cand)
        fragment = frag_valid = None
        if batch.frag_mask is not None:
            member = batch.frag_mask & valid[:, :, None]
            frag_valid = member.any(-1)
            if batch.frag_valid is not None:
                frag_valid = frag_valid & batch.frag_valid
            with torch.autocast(dev.type, enabled=False):
                fragment = (member.float() @ h_atom.float()) / member.sum(-1, keepdim=True).clamp_min(1)
            fragment = fragment.to(h_atom.dtype).masked_fill(~frag_valid[..., None], 0.)
        return MolState(h_atom, h_mol, slots, valid, cand, batch.formula_id, batch.wl_hash, fragment, frag_valid)


class PackedHybridFragPhysics(ForwardModel):
    """V5 exact decision branch on the existing compact acquisition/cut tape.

    Fitting uses the native oriented cut encoder, complement/isomer cascade,
    affine item head and calibrated packed likelihood. The signed runner
    supplies the fixed isotope matcher used during both fit and replay.
    """

    molecule_encoder = PackedMolTrunk
    condition_encoder = PackedConditionEncoder

    def __init__(self, cfg: ForwardConfig, *, pair_lse_backend: str = "scatter"):
        if cfg.library or cfg.noise_gate != "peak":
            raise ValueError("packed physics requires candidate-blind peak noise and no library input")
        super().__init__(cfg, pair_lse_backend=pair_lse_backend)
