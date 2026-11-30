"""SpecDuel: comparative set-arbitrator with absent-peak falsification and WL structural difference attention."""

from casmi.specduel.model import (
    ChemAdapter,
    ComparativeArbitrator,
    ForwardEvidenceExtractor,
    SpecDuel,
    SpecDuelConfig,
    specduel_loss,
)
from casmi.specduel.wl import (
    N_WL_FEATURES,
    WL_RADII,
    compute_wl_hashes,
    project_fragment_uniqueness,
    within_set_uniqueness,
)

__all__ = [
    "ChemAdapter",
    "ComparativeArbitrator",
    "ForwardEvidenceExtractor",
    "N_WL_FEATURES",
    "SpecDuel",
    "SpecDuelConfig",
    "WL_RADII",
    "compute_wl_hashes",
    "project_fragment_uniqueness",
    "specduel_loss",
    "within_set_uniqueness",
]
