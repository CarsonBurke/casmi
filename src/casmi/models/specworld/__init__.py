from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EditProposal": ("casmi.models.specworld.contracts", "EditProposal"),
    "JudgeOut": ("casmi.models.specworld.contracts", "JudgeOut"),
    "MolBatch": ("casmi.models.specworld.contracts", "MolBatch"),
    "MolState": ("casmi.models.specworld.contracts", "MolState"),
    "PhysicsOut": ("casmi.models.specworld.contracts", "PhysicsOut"),
    "SpecAnalogBatch": ("casmi.models.specworld.contracts", "SpecAnalogBatch"),
    "SpecAnalogState": ("casmi.models.specworld.contracts", "SpecAnalogState"),
    "SpecWorldConfig": ("casmi.models.specworld.contracts", "SpecWorldConfig"),
    "SpecWorldOut": ("casmi.models.specworld.contracts", "SpecWorldOut"),
    "AnalogIndex": ("casmi.models.specworld.data", "AnalogIndex"),
    "PadCaps": ("casmi.models.specworld.data", "PadCaps"),
    "SpecWorldBatch": ("casmi.models.specworld.data", "SpecWorldBatch"),
    "SpecWorldMolCollator": ("casmi.models.specworld.data", "SpecWorldMolCollator"),
    "SpecWorldSpecCollator": ("casmi.models.specworld.data", "SpecWorldSpecCollator"),
    "SpecWorldV4Dataset": ("casmi.models.specworld.data", "SpecWorldV4Dataset"),
    "check_unsealed": ("casmi.models.specworld.data", "check_unsealed"),
    "make_physics_chemistry": ("casmi.models.specworld.data", "make_physics_chemistry"),
    "merge_mol_batches": ("casmi.models.specworld.data", "merge_mol_batches"),
    "move_dataclass": ("casmi.models.specworld.data", "move_dataclass"),
    "pack_smiles_to_molbatch": ("casmi.models.specworld.data", "pack_smiles_to_molbatch"),
    "resolve_donor_reference_store": ("casmi.models.specworld.data", "resolve_donor_reference_store"),
    "GeneratorInputs": ("casmi.models.specworld.editor", "GeneratorInputs"),
    "GraftSpecWorldGenerator": ("casmi.models.specworld.editor", "SpecWorldGenerator"),
    "SpecWorldGenerator": ("casmi.models.specworld.generator", "SpecWorldGenerator"),
    "EditorProtocol": ("casmi.models.specworld.model", "EditorProtocol"),
    "NoOpEditor": ("casmi.models.specworld.model", "NoOpEditor"),
    "SpecWorld": ("casmi.models.specworld.model", "SpecWorld"),
    "WholeStructureInputs": ("casmi.models.specworld.model", "WholeStructureInputs"),
    "specworld_joint_loss": ("casmi.models.specworld.model", "specworld_joint_loss"),
    "JudgeRegistry": ("casmi.models.specworld.native_arm", "JudgeRegistry"),
    "OpenSupportKeyPosterior": ("casmi.models.specworld.native_arm", "OpenSupportKeyPosterior"),
    "ProposalTape": ("casmi.models.specworld.native_arm", "ProposalTape"),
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
