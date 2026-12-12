"""SpecUni v1: Unified 27.8M-param domain-free MS/MS molecular identification architecture.

Subsumes Forward-v5-Physics-v3 + TreeCross-v8-phys + SpecDuel v5 + IonizeBayes + E2E p_absent
into a single shared-trunk end-to-end model with strict anti-interference detach firewalls.
"""

from casmi.specuni.config import SpecUniConfig
from casmi.specuni.ionize_head import (
    N_BAG_ION_FEATURES,
    IonizeSubHead,
    extract_bag_ion_features,
    score_ionize_bag_torch,
)
from casmi.specuni.model import SpecUni, SpecUniOut

__all__ = [
    "IonizeSubHead",
    "N_BAG_ION_FEATURES",
    "SpecUni",
    "SpecUniConfig",
    "SpecUniOut",
    "extract_bag_ion_features",
    "score_ionize_bag_torch",
]
