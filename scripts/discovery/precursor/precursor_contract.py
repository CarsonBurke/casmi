"""Opt-in retrieval windows for the primary ion used in observed-ion scoring.

These are uncalibrated centers, in neutral monomer Da, like the existing
precursor generator. No scoring, catalogue access or signed policy changes.
"""

from __future__ import annotations

import math
from dataclasses import replace
from statistics import median
from typing import TYPE_CHECKING

from casmi.chem import parse_adduct
from casmi.retrieval.precursor_hypotheses import (
    OBSERVED_ION_POLICY,
    PrecursorHypConfig,
    PrecursorHypothesis,
    generate_precursor_hypotheses,
)

if TYPE_CHECKING:
    from casmi.v32.input import CleanQueryBag

_OBSERVED = PrecursorHypConfig(precursor_physics=OBSERVED_ION_POLICY)


def hypotheses(
    bag: CleanQueryBag,
    *,
    cfg: PrecursorHypConfig = _OBSERVED,
) -> list[PrecursorHypothesis]:
    """Keep the declared search and anchor each alternative to its measured carrier.

    The serving reader orders neutral clusters by support but chooses a primary
    carrier by a separate priority. Its bag m/z can even fall back to the median
    of other carriers. Neither is a primary observation in general. Use only the
    explicit primary scans for the alternatives scored by observed_ion_log_ppm.
    """
    declared = generate_precursor_hypotheses(
        neutral_mass=bag.neutral_mass,
        precursor_mz=bag.precursor_mz,
        adduct=bag.adduct,
        neutral_mass_clusters=bag.neutral_mass_clusters,
        cfg=replace(cfg, enable_alt_hypotheses=False),
    )
    if not cfg.enable_alt_hypotheses or not declared:
        return declared
    if cfg.precursor_physics != OBSERVED_ION_POLICY:
        raise ValueError("Primary-ion alternatives require observed-ion scoring")

    measured = [
        s.precursor_mz
        for s in bag.scans
        if s.adduct == bag.adduct
        and s.adduct_parseable
        and s.precursor_mz is not None
        and math.isfinite(s.precursor_mz)
        and s.precursor_mz > 0
    ]
    if not measured:
        return declared
    carrier = parse_adduct(bag.adduct)
    if carrier is None or carrier.n_mol < 1 or not carrier.charge:
        raise ValueError("Invalid primary carrier")
    mz = float(median(measured))
    primary = carrier.neutral_mass(mz)
    if not math.isfinite(primary) or primary <= 1.0:
        return declared

    # The generator takes the first center as the isotope origin. Supply the
    # declared centers too, so it can suppress already covered alternatives.
    # Only return the original declared windows in their original order.
    channels = generate_precursor_hypotheses(
        neutral_mass=primary,
        precursor_mz=mz,
        adduct=bag.adduct,
        neutral_mass_clusters=(primary, *(h.neutral_mass for h in declared)),
        cfg=cfg,
    )
    # The catalogue filter sees only the neutral formula. A chloride adduct
    # already supplies a halogen to the measured ion, even for a neutral sugar.
    halogen = any(e in {"Cl", "Br"} and n > 0 for e, n in carrier.delta)
    return declared + [
        replace(h, elem_filter=None) if halogen and h.elem_filter == "hal" else h
        for h in channels
        if h.is_alt
    ]
