"""SpecWorld: unified spectral-molecular complex replacing retrieval, forward, readers, fusion, and writers."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EditProposal": ("casmi.specworld.contracts", "EditProposal"),
    "JudgeOut": ("casmi.specworld.contracts", "JudgeOut"),
    "MolBatch": ("casmi.specworld.contracts", "MolBatch"),
    "MolState": ("casmi.specworld.contracts", "MolState"),
    "PhysicsOut": ("casmi.specworld.contracts", "PhysicsOut"),
    "SpecAnalogBatch": ("casmi.specworld.contracts", "SpecAnalogBatch"),
    "SpecAnalogState": ("casmi.specworld.contracts", "SpecAnalogState"),
    "SpecWorldConfig": ("casmi.specworld.contracts", "SpecWorldConfig"),
    "SpecWorldOut": ("casmi.specworld.contracts", "SpecWorldOut"),
    "AnalogIndex": ("casmi.specworld.data", "AnalogIndex"),
    "PadCaps": ("casmi.specworld.data", "PadCaps"),
    "SpecWorldBatch": ("casmi.specworld.data", "SpecWorldBatch"),
    "SpecWorldMolCollator": ("casmi.specworld.data", "SpecWorldMolCollator"),
    "SpecWorldSpecCollator": ("casmi.specworld.data", "SpecWorldSpecCollator"),
    "SpecWorldV4Dataset": ("casmi.specworld.data", "SpecWorldV4Dataset"),
    "check_unsealed": ("casmi.specworld.data", "check_unsealed"),
    "make_physics_chemistry": ("casmi.specworld.data", "make_physics_chemistry"),
    "merge_mol_batches": ("casmi.specworld.data", "merge_mol_batches"),
    "move_dataclass": ("casmi.specworld.data", "move_dataclass"),
    "pack_smiles_to_molbatch": ("casmi.specworld.data", "pack_smiles_to_molbatch"),
    "resolve_donor_reference_store": ("casmi.specworld.data", "resolve_donor_reference_store"),
    "GeneratorInputs": ("casmi.specworld.editor", "GeneratorInputs"),
    "GraftSpecWorldGenerator": ("casmi.specworld.editor", "SpecWorldGenerator"),
    "SpecWorldGenerator": ("casmi.specworld.generator", "SpecWorldGenerator"),
    "EditorProtocol": ("casmi.specworld.model", "EditorProtocol"),
    "NoOpEditor": ("casmi.specworld.model", "NoOpEditor"),
    "SpecWorld": ("casmi.specworld.model", "SpecWorld"),
    "WholeStructureInputs": ("casmi.specworld.model", "WholeStructureInputs"),
    "specworld_joint_loss": ("casmi.specworld.model", "specworld_joint_loss"),
    "JudgeRegistry": ("casmi.specworld.native_arm", "JudgeRegistry"),
    "OpenSupportKeyPosterior": ("casmi.specworld.native_arm", "OpenSupportKeyPosterior"),
    "ProposalTape": ("casmi.specworld.native_arm", "ProposalTape"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
