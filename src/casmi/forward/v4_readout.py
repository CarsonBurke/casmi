"""Shared sparse-grid collation for unchanged-parent and trained-v4 readouts.

This adapter accepts the same arbitrary candidate/spectra items as the ordinary
forward scorer. Training keeps its independently bound atomic-group collator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from casmi.chem import ELEMENT_INDEX
from casmi.forward.data import ITEMS, N_LOSS, BatchOverflow, BatchShape, Collator, item_table
from casmi.forward.v4_data import V4BatchShape, grid_distribution, raw_support


@dataclass(frozen=True)
class ReadoutBatchShape(V4BatchShape):
    """Scoring-only censor denominators, independent of the training layout."""
    def fields(self):
        return super().fields() | {
            "readout_uncapped": (np.bool_, (self.spectra,)),
            "readout_stored_count": (np.int32, (self.spectra,)),
            "readout_raw_count": (np.int32, (self.spectra,)),
        }


def grid_shape(base: BatchShape, *, edges_per_item: int = 8,
               grid_edges: int = 2_000_000, grid_bins: int = 500_000) -> ReadoutBatchShape:
    """A bounded initial capacity; ordinary collate_fitting splits overflows.

    At most512 stored peaks versus128 base peaks gives a fourfold support count;
    support windows may intersect several cells. Actual occupancies still need a
    profile: a single over-capacity candidate must fail explicitly, never truncate.
    """
    if min(edges_per_item, grid_edges, grid_bins) <= 0:
        raise ValueError("grid capacities must be positive")
    values = asdict(base) | {"grid_edges": min(base.item_rows * ITEMS * edges_per_item, grid_edges),
                             "grid_bins": min(base.item_rows * ITEMS + 16 * base.peaks, grid_bins)}
    return ReadoutBatchShape(**values)


class GridReadoutCollator(Collator):
    def __init__(self, spectra, shape: ReadoutBatchShape, reference: dict, **kwargs):
        super().__init__(spectra, shape, **kwargs)
        self.reference = {key: np.asarray(value) for key, value in reference.items()}

    def __call__(self, items):
        batch = super().__call__(items)
        view = self.shape.views(batch["buf"].numpy())
        row = edge = bins = spec_slot = 0
        for source, acquisitions in items:
            formula, mass = source.store.formula_table(source.index)
            for spec in acquisitions:
                adduct = int(self.spectra.adduct_id[spec])
                charge = int(self.spectra.adducts.charge[adduct])
                imz, valid = item_table(mass, formula[:, ELEMENT_INDEX["H"]], formula[:, ELEMENT_INDEX["O"]],
                                          charge, float(self.spectra.adducts.carrier_mass[adduct]),
                                          int(self.carrier_h[adduct]), N_LOSS - 1)
                precursor = float(self.spectra.precursor_mz[spec])
                valid &= imz <= precursor + max(self.tol_ppm * 1e-6 * precursor, self.tol_abs)
                mz, weights, end = raw_support(*self.spectra.peaks(spec), precursor)
                stored_count = self.spectra.peak_off[spec + 1] - self.spectra.peak_off[spec]
                domain, mode = int(self.spectra.domain_id[spec]), int(charge > 0)
                distribution = grid_distribution(
                    imz, valid, mz, weights, end,
                    float(self.reference["offset_ppm"][domain, mode]),
                    float(np.exp(self.reference["log_sigma_ppm"][domain])),
                    float(np.exp(self.reference["log_sigma_abs"])),
                    penalize_absence=stored_count < 512)
                E, B = len(distribution["item"]), len(distribution["width"])
                if edge + E > self.shape.grid_edges or bins + B > self.shape.grid_bins:
                    raise BatchOverflow("sparse readout grid")
                e, b = slice(edge, edge + E), slice(bins, bins + B)
                view["v4_g_item"][e] = distribution["item"] + row * ITEMS
                view["v4_g_bin"][e] = distribution["bin"] + bins
                view["v4_g_prob"][e] = distribution["prob"]
                view["v4_g_valid"][e] = True
                view["v4_bin_spec"][b] = spec_slot
                for name in ("observed", "penalize", "width", "weight"):
                    view[f"v4_bin_{name}"][b] = distribution[name]
                view["v4_bin_valid"][b] = True
                view["v4_missing_uniform"][spec_slot] = distribution["missing_uniform"]
                view["v4_support_valid"][spec_slot] = bool(len(weights))
                view["readout_uncapped"][spec_slot] = stored_count < 512
                view["readout_stored_count"][spec_slot] = stored_count
                view["readout_raw_count"][spec_slot] = len(mz)
                row, edge, bins, spec_slot = row + len(mass), edge + E, bins + B, spec_slot + 1
        batch.update(grid_edges=edge, grid_bins=bins)
        return batch
