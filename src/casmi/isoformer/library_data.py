"""Project certified library evidence into the native IsoFormer batch order."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch

from casmi import receipt
from casmi.e2s.kpack import rows_id
from casmi.isoformer.data import PrecomputedBagCPU
from casmi.isoformer.library import (
    DONOR_FEATURES,
    MAX_LIBRARY_DONORS,
    MAX_PEAK_DONORS,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryEvidence,
)

SPECTRA_INPUTS = tuple(f"{name}.npy" for name in (
    "mz", "w", "off", "kept", "adduct_id", "charge", "carrier_mass", "precursor_mz", "lib_id", "domain_id",
))


def move_library(evidence, device):
    return None if evidence is None else LibraryEvidence(
        *(None if x is None else x.to(device, non_blocking=True) for x in evidence)
    )


def project_library(
    sidecar,
    rs,
    batch,
    query_to_bag,
    slot_spec,
    pre,
    *,
    orig_local_idx: np.ndarray | None = None,
    spectra_off: np.ndarray | None = None,
    slot_mini_idx: np.ndarray | None = None,
):
    """Translate QueryReadSet's compact units and columns to signed sidecar keys."""
    a, e = rs.batch(batch)
    bags = np.full(pre.bag_valid.shape[0], -1, dtype=np.int64)
    bags[:e - a] = query_to_bag[rs.u_query[a:e]]
    _, positions = rs.cells_of(batch)
    candidates = np.full(len(bags) * rs.cands, -1, dtype=np.int64)
    candidates[positions] = rs.row[rs.u_off[a]:rs.u_off[e]]
    return sidecar.assemble(
        bags,
        candidates.reshape(len(bags), rs.cands),
        slot_spec,
        pre,
        orig_local_idx=orig_local_idx,
        spectra_off=spectra_off,
        slot_mini_idx=slot_mini_idx,
    )


def _check_keys(name: str, keys: np.ndarray, columns: int) -> None:
    if (keys.ndim != 2 or keys.shape[1] != columns or keys.dtype != np.int64
            or not keys.flags.c_contiguous):
        raise ValueError(f"{name} must be a contiguous (N, {columns}) int64 table")
    if (keys < 0).any():
        raise ValueError(f"{name} contains a negative key")
    equal = np.ones(max(len(keys) - 1, 0), dtype=bool)
    for left, right in zip(keys[:-1].T, keys[1:].T, strict=True):
        if (equal & (left > right)).any():
            raise ValueError(f"{name} must be sorted lexicographically")
        equal &= left == right
    if equal.any():
        raise ValueError(f"{name} must contain unique keys")


def _lookup(keys: np.ndarray, requests: np.ndarray, *, required: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Search lexicographic tuples without multiplying identifiers into a scalar."""
    dtype = np.dtype([(f"key{i}", np.int64) for i in range(keys.shape[1])])
    search = keys.view(dtype).reshape(-1)
    query = np.ascontiguousarray(requests, dtype=np.int64).view(dtype).reshape(-1)
    index = np.searchsorted(search, query)
    found = index < len(search)
    found[found] = search[index[found]] == query[found]
    if required and not found.all():
        missing = requests[np.flatnonzero(~found)[0]].tolist()
        raise ValueError(f"{required} missing from library sidecar: {missing}")
    return index, found


def _topology_arrays(cls, path: Path, manifest: dict) -> dict:
    arrays = {}
    for column in fields(cls):
        if not column.init:
            continue
        name = f"{column.name}.npy"
        if manifest["outputs"].get(name) != receipt.file_digest(path / name):
            raise ValueError(f"library topology array changed: {path / name}")
        arrays[column.name] = np.load(path / name, mmap_mode="r", allow_pickle=False)
    return arrays


def _validate_exact_topology(base: LibrarySidecar, scores: np.ndarray, exact: np.ndarray) -> None:
    if (not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or ((scores != 0) & ~exact).any() or (exact & ~base.same_key.any(axis=-1)).any()):
        raise ValueError("full-scan scores require guarded exact owners and finite [0, 1] values")


@dataclass(frozen=True)
class LibraryTopologySidecar:
    """Native candidate rows and physical donor slots of one checked parent."""

    loss_is_neutral_shift: np.ndarray
    neutral_delta: np.ndarray
    mcs_core: np.ndarray
    mcs_modified: np.ndarray
    mcs_valid: np.ndarray
    exact_scan_score: np.ndarray
    exact_scan_valid: np.ndarray

    def validate(self, base: LibrarySidecar) -> None:
        count = len(base.candidate_keys)
        pair_shape = (count, base.peak.shape[1])
        for name, shape, dtype in (
            ("loss_is_neutral_shift", base.peak_valid.shape, bool),
            ("neutral_delta", base.peak_valid.shape, np.float32),
            ("mcs_core", (*pair_shape, 2), np.int64),
            ("mcs_modified", (*pair_shape, 2), np.int64),
            ("mcs_valid", pair_shape, bool),
            ("exact_scan_score", (count,), np.float32),
            ("exact_scan_valid", (count,), bool),
        ):
            arr = getattr(self, name)
            if arr.shape != shape or arr.dtype != dtype:
                raise ValueError(f"{name} must have shape {shape} and dtype {np.dtype(dtype)}")
        if (self.loss_is_neutral_shift & (~base.peak_valid | (base.peak[..., 5] <= 0)
                                          | (base.peak[..., 3] > 0))).any():
            raise ValueError("a same-carrier neutral shift requires an unambiguous physical loss match")
        if not np.isfinite(self.neutral_delta).all() or (
            (self.neutral_delta != 0)
            & ~(base.peak_valid & ((base.peak[..., 3] > 0) | self.loss_is_neutral_shift))
        ).any() or (self.loss_is_neutral_shift & (self.neutral_delta == 0)).any():
            raise ValueError("neutral precursor deltas require a qualified physical shift")
        core, modified, valid = self.mcs_core, self.mcs_modified, self.mcs_valid
        if (core & modified).any() or ((core != 0) & ~valid[..., None]).any() or (
            (modified != 0) & ~valid[..., None]
        ).any() or (valid & ~(core != 0).any(axis=-1)).any():
            raise ValueError("library topology contains overlapping or inactive atom words")
        if base.same_metric_key is None or (valid & base.same_metric_key[:, :pair_shape[1]]).any():
            raise ValueError("library topology requires v3 literal non-own-key donors")
        if base.donor_present is not None:
            indices, _ = _lookup(base.bag_ids.reshape(-1, 1), base.candidate_keys[:, :1], required="bag")
            if (valid & ~base.donor_present[indices, :pair_shape[1]]).any():
                raise ValueError("library topology references an unavailable donor slot")
        _validate_exact_topology(base, self.exact_scan_score, self.exact_scan_valid)


@dataclass(frozen=True)
class LibraryWideTopologySidecar:
    """Sparse candidate/donor certificates and physically measured native peak alignments."""

    site_keys: np.ndarray  # native candidate ordinal, physical donor slot
    mcs_core: np.ndarray
    mcs_modified: np.ndarray
    ion_keys: np.ndarray  # bag ID, acquisition row, local peak position, physical donor slot
    ion: np.ndarray
    exact_scan_score: np.ndarray
    exact_scan_valid: np.ndarray
    site_width: int = field(init=False)

    def validate(self, base: LibrarySidecar) -> None:
        _check_keys("library topology site keys", self.site_keys, 2)
        _check_keys("library topology ion keys", self.ion_keys, 4)
        count = len(base.candidate_keys)
        width = base.donor.shape[1]
        for name, shape, dtype in (
            ("mcs_core", (len(self.site_keys), 2), np.int64),
            ("mcs_modified", (len(self.site_keys), 2), np.int64),
            ("ion", (len(self.ion_keys), 3), np.float32),
            ("exact_scan_score", (count,), np.float32),
            ("exact_scan_valid", (count,), bool),
        ):
            arr = getattr(self, name)
            if arr.shape != shape or arr.dtype != dtype:
                raise ValueError(f"{name} must have shape {shape} and dtype {np.dtype(dtype)}")
        candidates, slots = self.site_keys.T
        if (candidates >= count).any() or (slots >= width).any():
            raise ValueError("library topology site keys exceed the signed candidate or donor axes")
        if ((self.mcs_core & self.mcs_modified).any()
                or not (self.mcs_core != 0).any(axis=-1).all()):
            raise ValueError("library topology contains overlapping or empty core atom words")
        bags = base.candidate_keys[candidates, 0]
        bag_indices, _ = _lookup(base.bag_ids.reshape(-1, 1), bags[:, None], required="topology bag")
        if (base.same_metric_key is None or base.donor_present is None
                or base.same_metric_key[candidates, slots].any()
                or not base.donor_present[bag_indices, slots].all()):
            raise ValueError("wide library topology requires measured v3 literal non-own-key donors")

        scan_index, _ = _lookup(base.scan_keys, self.ion_keys[:, :2], required="topology acquisition")
        if (self.ion_keys[:, 2] >= base.scan_sizes[scan_index]).any():
            raise ValueError("library topology ion key is outside its signed physical acquisition")
        selected = np.unique(np.column_stack((bags, slots)), axis=0)
        peak_slots = np.ascontiguousarray(self.ion_keys[:, (0, 3)])
        _lookup(selected, peak_slots, required="topology physical donor")
        _lookup(np.unique(peak_slots, axis=0), selected, required="topology measured ion")
        direct, shifted, delta = self.ion.T
        if (not np.isfinite(self.ion).all() or (self.ion[:, :2] < 0).any() or (self.ion[:, :2] > 1).any()
                or not ((direct > 0) ^ (shifted > 0)).all()
                or not ((shifted > 0) == (delta != 0)).all()):
            raise ValueError("wide library topology ions must bind one usable physical alignment")
        _validate_exact_topology(base, self.exact_scan_score, self.exact_scan_valid)

        _, site_counts = np.unique(candidates, return_counts=True)
        object.__setattr__(self, "site_width", max(1, int(site_counts.max(initial=0))))


def _open_topology(path: Path, base_sha: str, base: LibrarySidecar, *, fit: bool):
    manifest = json.loads((path / "manifest.json").read_text())
    formats = {"iso-rag-topology-v1": LibraryTopologySidecar, "iso-rag-topology-v2": LibraryWideTopologySidecar}
    cls = formats.get(manifest.get("format"))
    if cls is None or manifest.get("base_sha256") != base_sha:
        raise ValueError("library topology manifest must bind the exact parent library sidecar")
    purpose = manifest.get("purpose")
    if purpose not in ("fit", "evaluation", "diagnostic") or (fit and purpose != "fit"):
        raise ValueError("library topology sidecar has an incompatible purpose")
    native = cls(**_topology_arrays(cls, path, manifest))
    native.validate(base)
    return native


@dataclass(frozen=True)
class LibrarySidecar:
    """Read-only arrays bound to one certified slate and its PackedSpectra store.

    A producer binds the arrays to the slate, PackedSpectra and donor receipts.
    Keys are sorted lexicographically and persisted as contiguous int64 arrays.
    Donor columns keep the same physical references across all rows for a bag.
    Include every native candidate and admitted scan, even for bags with no
    donor support. Peak rows may be sparse, keyed by PackedSpectra local index.
    Arrays can be opened with mmap and projection reads only each batch's rows.
    """

    bag_ids: np.ndarray        # [Q]
    donor: np.ndarray          # [Q, R, DONOR_FEATURES]
    candidate_keys: np.ndarray # [C, 2]: bag ID, native packed molecule row
    pair: np.ndarray           # [C, R, PAIR_FEATURES]
    same_key: np.ndarray       # [C, R]
    scan_keys: np.ndarray      # [S, 2]: bag ID, native packed spectrum row
    scan_sizes: np.ndarray     # [S]: number of native peaks, including unmatched ones
    peak_keys: np.ndarray      # [A, 3]: bag ID, native packed spectrum row, local peak index
    peak: np.ndarray           # [A, W, PEAK_FEATURES]
    peak_valid: np.ndarray     # [A, W]
    direct: np.ndarray         # [A, W]
    donor_present: np.ndarray | None = None  # [Q, R], omitted by v1 when W = R
    flash_entropy: np.ndarray | None = None   # [Q, R], optional v3 spectral similarity
    same_metric_key: np.ndarray | None = None  # [C, R], optional v3 literal identity
    topology: LibraryTopologySidecar | LibraryWideTopologySidecar | None = None

    @classmethod
    def open(
        cls, path: Path, bags_dir: Path, spectra_dir: Path, graph_dir: Path, *,
        donor_readout: bool | None = None,
        flash_analog: bool | None = None,
        topology: bool = False, topology_fit: bool = False,
    ) -> LibrarySidecar:
        manifest = json.loads((path / "manifest.json").read_text())
        format_name = manifest["format"]
        if format_name not in ("iso-rag-sidecar-v1", "iso-rag-sidecar-v2", "iso-rag-sidecar-v3"):
            raise ValueError("unknown library sidecar format")
        flash = format_name == "iso-rag-sidecar-v3"
        if flash_analog is True and not flash:
            raise ValueError("library_flash_analog requires a v3 library sidecar")
        if topology and not flash:
            raise ValueError("native library topology requires a v3 library sidecar")
        if flash_analog is False and flash:
            raise ValueError("v3 library sidecar requires a model with library_flash_analog")
        wide = format_name == "iso-rag-sidecar-v2"
        if flash:
            width, peak_width = manifest.get("width"), manifest.get("peak_width")
            if (type(width) is not int or type(peak_width) is not int
                    or not MAX_PEAK_DONORS <= width <= MAX_LIBRARY_DONORS or not 1 <= peak_width <= MAX_PEAK_DONORS):
                raise ValueError("invalid v3 library sidecar donor and peak widths")
            wide = width > peak_width
        if (flash or wide) and donor_readout is False:
            kind = "v3" if flash else "wide"
            raise ValueError(f"{kind} library sidecar requires a model with library_donor_readout")
        optional = {"donor_present": wide, "flash_entropy": flash, "same_metric_key": flash, "topology": False}
        outputs = manifest["outputs"]
        if wide != ("donor_present.npy" in outputs):
            raise ValueError("library sidecar donor presence mask does not match its format")
        if any(flash != (f"{name}.npy" in outputs) for name in ("flash_entropy", "same_metric_key")):
            raise ValueError("library sidecar Flash evidence does not match its format")
        binding = {name: bags_dir / name for name in ("bags.parquet", "lists_s3.parquet")}
        if not rows_id(graph_dir):
            raise ValueError("library sidecar requires a native molecule row-order identifier")
        binding["graph/packed.json"] = graph_dir / "packed.json"
        binding.update({f"spectra/{name}": spectra_dir / name for name in SPECTRA_INPUTS})
        if (spectra_dir / "packed.json").exists():
            binding["spectra/packed.json"] = spectra_dir / "packed.json"
        for role, source in binding.items():
            if manifest["inputs"].get(role) != receipt.file_digest(source):
                raise ValueError(f"library sidecar does not bind native input {source}")
        arrays = {}
        for field in fields(cls):
            if not optional.get(field.name, True):
                continue
            name = f"{field.name}.npy"
            if outputs.get(name) != receipt.file_digest(path / name):
                raise ValueError(f"library sidecar array changed: {path / name}")
            arrays[field.name] = np.load(path / name, mmap_mode="r", allow_pickle=False)
        sidecar = cls(**arrays)
        if wide or flash:
            for name, width in (("width", sidecar.donor.shape[1]), ("peak_width", sidecar.peak.shape[1])):
                declared = manifest.get(name)
                if type(declared) is not int or declared != width:
                    raise ValueError(f"library sidecar {name} differs from its declared width")

        if topology:
            native = _open_topology(path / "topology", receipt.file_digest(path / "manifest.json")["sha256"], sidecar,
                                    fit=topology_fit)
            sidecar = replace(sidecar, topology=native)
        return sidecar

    def __post_init__(self):
        if self.bag_ids.ndim != 1 or self.donor.ndim != 3 or self.peak.ndim != 3:
            raise ValueError("bag IDs require one dimension and donor and peak evidence require three")
        _check_keys("bag IDs", self.bag_ids.reshape(-1, 1), 1)
        _check_keys("candidate keys", self.candidate_keys, 2)
        _check_keys("scan keys", self.scan_keys, 2)
        _check_keys("peak keys", self.peak_keys, 3)
        width, peak_width = self.donor.shape[1], self.peak.shape[1]
        if self.donor_present is None:
            if width != peak_width:
                raise ValueError("donor-only evidence requires a donor presence mask")
        else:
            if not 1 <= peak_width <= MAX_PEAK_DONORS or not peak_width < width <= MAX_LIBRARY_DONORS:
                raise ValueError("invalid wide library sidecar donor and peak widths")
            if self.donor_present.shape != (len(self.bag_ids), width) or self.donor_present.dtype != bool:
                raise ValueError("donor_present must be a bool table matching the bag and donor dimensions")
        for field, shape in (
            ("donor", (len(self.bag_ids), width, DONOR_FEATURES)),
            ("pair", (len(self.candidate_keys), width, PAIR_FEATURES)),
            ("same_key", (len(self.candidate_keys), width)),
            ("scan_sizes", (len(self.scan_keys),)),
            ("peak", (len(self.peak_keys), peak_width, PEAK_FEATURES)),
            ("peak_valid", (len(self.peak_keys), peak_width)),
            ("direct", (len(self.peak_keys), peak_width)),
        ):
            if getattr(self, field).shape != shape:
                raise ValueError(f"{field} must have shape {shape}")
        for field in ("donor", "pair", "peak"):
            if getattr(self, field).dtype not in (np.float16, np.float32):
                raise ValueError(f"{field} must use float16 or float32")
        for field in ("same_key", "peak_valid", "direct"):
            if getattr(self, field).dtype != bool:
                raise ValueError(f"{field} must use bool")
        if self.scan_sizes.dtype.kind not in "iu" or (self.scan_sizes < 0).any():
            raise ValueError("scan_sizes must hold nonnegative integer counts")
        if width > peak_width and self.same_key[:, peak_width:].any():
            raise ValueError("exact-key evidence requires a peak-aligned donor slot")
        if (self.direct & ~self.peak_valid).any():
            raise ValueError("direct evidence requires a valid measured alignment")
        flash, metric = self.flash_entropy, self.same_metric_key
        if (flash is None) != (metric is None):
            raise ValueError("Flash entropy scores and literal metric-key identity must be provided together")
        if flash is not None:
            if not MAX_PEAK_DONORS <= width <= MAX_LIBRARY_DONORS or not 1 <= peak_width <= MAX_PEAK_DONORS:
                raise ValueError("invalid v3 library sidecar donor and peak widths")
            if flash.shape != (len(self.bag_ids), width) or flash.dtype not in (np.float16, np.float32):
                raise ValueError("flash_entropy must be a float16 or float32 table matching the bag and donor axes")
            if not np.isfinite(flash).all() or (flash < 0).any() or (flash > 1).any():
                raise ValueError("flash_entropy must be finite and in [0, 1]")
            if metric.shape != self.same_key.shape or metric.dtype != bool:
                raise ValueError("same_metric_key must be a bool table matching the candidate and donor axes")
            if (self.same_key & ~metric).any():
                raise ValueError("exact-key evidence requires literal metric-key equality")

    def assemble(
        self,
        bag_ids: np.ndarray,
        candidate_rows: np.ndarray,
        slot_spec: np.ndarray,
        pre: PrecomputedBagCPU,
        *,
        orig_local_idx: np.ndarray | None = None,
        spectra_off: np.ndarray | None = None,
        slot_mini_idx: np.ndarray | None = None,
    ) -> LibraryEvidence:
        """Gather features in candidate-grid and post-sampling peak order.

        Inputs use native IDs with -1 for padded bags/candidates. `slot_spec`
        is the unpadded physical-row mapping returned by `omni.data.write_slots`.
        `pre` holds the final selected peak coordinates in that slot layout.
        """
        bag_ids, candidate_rows, slot_spec = map(np.asarray, (bag_ids, candidate_rows, slot_spec))
        if (bag_ids.ndim != 1 or candidate_rows.ndim != 2 or len(bag_ids) != len(candidate_rows)
                or slot_spec.ndim != 1):
            raise ValueError("expected bag IDs [B], candidate rows [B, K], and physical spectrum slots [S]")
        if any(x.dtype.kind not in "iu" or not np.can_cast(x.dtype, np.int64)
               for x in (bag_ids, candidate_rows, slot_spec)):
            raise ValueError("bag, candidate and spectrum identifiers must be signed int64-compatible integers")
        bag_ids, candidate_rows, slot_spec = (x.astype(np.int64, copy=False)
                                             for x in (bag_ids, candidate_rows, slot_spec))
        if (bag_ids < -1).any() or (candidate_rows < -1).any() or (slot_spec < 0).any():
            raise ValueError("only -1 may represent padded bags and candidates")
        if np.any((bag_ids[:, None] < 0) & (candidate_rows >= 0)):
            raise ValueError("a padded bag cannot have a native candidate")

        batch, candidates = candidate_rows.shape
        peak_keep = pre.bag_valid.numpy()
        if peak_keep.shape[0] != batch:
            raise ValueError("peak batch and library bag IDs are not aligned")
        peaks, width, peak_width = peak_keep.shape[1], self.donor.shape[1], self.peak.shape[1]
        flash = {}
        if self.flash_entropy is not None:
            flash = {"flash_entropy": np.zeros((batch, width), dtype=self.flash_entropy.dtype),
                     "same_metric_key": np.zeros((batch, candidates, width), dtype=bool)}
        peak_topology = {"loss_is_neutral_shift", "neutral_delta"}
        topology = {}
        wide_topology = isinstance(self.topology, LibraryWideTopologySidecar)
        if wide_topology:
            shape = (batch, candidates, self.topology.site_width)
            topology = {
                "mcs_core": np.zeros((*shape, 2), dtype=np.int64),
                "mcs_modified": np.zeros((*shape, 2), dtype=np.int64),
                "mcs_valid": np.zeros(shape, dtype=bool),
                "mcs_slot": np.full(shape, -1, dtype=np.int64),
                "topology_ion": np.zeros((batch, peaks, width, 3), dtype=np.float32),
                "exact_scan_score": np.zeros((batch, candidates), dtype=np.float32),
                "exact_scan_valid": np.zeros((batch, candidates), dtype=bool),
            }
        elif self.topology is not None:
            for field in fields(self.topology):
                arr = getattr(self.topology, field.name)
                shape = (batch, peaks if field.name in peak_topology else candidates, *arr.shape[1:])
                topology[field.name] = np.zeros(shape, dtype=arr.dtype)
        output = LibraryEvidence(
            np.zeros((batch, peaks, peak_width, PEAK_FEATURES), dtype=self.peak.dtype),
            np.zeros((batch, peaks, peak_width), dtype=bool),
            np.zeros((batch, peaks, peak_width), dtype=bool),
            np.zeros((batch, width, DONOR_FEATURES), dtype=self.donor.dtype),
            np.zeros((batch, candidates, width, PAIR_FEATURES), dtype=self.pair.dtype),
            np.zeros((batch, candidates, width), dtype=bool),
            np.zeros((batch, width), dtype=bool) if self.donor_present is not None else None,
            **flash, **topology,
        )

        active = bag_ids >= 0
        bag_index, _ = _lookup(self.bag_ids.reshape(-1, 1), bag_ids[active, None], required="bag")
        output.donor[active] = self.donor[bag_index]
        if self.donor_present is not None:
            output.donor_valid[active] = self.donor_present[bag_index]
        if self.flash_entropy is not None:
            output.flash_entropy[active] = self.flash_entropy[bag_index]
        b, k = np.nonzero(candidate_rows >= 0)
        query = np.column_stack((bag_ids[b], candidate_rows[b, k]))
        candidate_index, _ = _lookup(self.candidate_keys, query, required="candidate")
        output.pair[b, k] = self.pair[candidate_index]
        output.same_key[b, k] = self.same_key[candidate_index]
        if self.same_metric_key is not None:
            output.same_metric_key[b, k] = self.same_metric_key[candidate_index]

        if wide_topology:
            site_candidates = self.topology.site_keys[:, 0]
            start = np.searchsorted(site_candidates, candidate_index, side="left")
            end = np.searchsorted(site_candidates, candidate_index, side="right")
            used, in_row = np.nonzero(start[:, None] + np.arange(self.topology.site_width) < end[:, None])
            entries = start[used] + in_row
            keys = (b[used], k[used], in_row)
            output.mcs_core[keys] = self.topology.mcs_core[entries]
            output.mcs_modified[keys] = self.topology.mcs_modified[entries]
            output.mcs_valid[keys] = True
            output.mcs_slot[keys] = self.topology.site_keys[entries, 1]
            output.exact_scan_score[b, k] = self.topology.exact_scan_score[candidate_index]
            output.exact_scan_valid[b, k] = self.topology.exact_scan_valid[candidate_index]
        else:
            for name, array in topology.items():
                if name not in peak_topology:
                    array[b, k] = getattr(self.topology, name)[candidate_index]

        # Authorize every active acquisition, even if peak sampling dropped it.
        all_b, all_s = np.nonzero(pre.all_valid.numpy())
        all_rows = self._physical_rows(bag_ids, slot_spec, all_b, pre.all_slot.numpy()[all_b, all_s])
        _lookup(self.scan_keys, np.column_stack((bag_ids[all_b], all_rows)), required="query scan")

        b, p = np.nonzero(peak_keep)
        taken = pre.bag_scan_idx.numpy()[b, p]
        slots = pre.scan_slot.numpy()
        if np.any((taken < 0) | (taken >= slots.shape[1])) or not pre.scan_valid.numpy()[b, taken].all():
            raise ValueError("a selected peak points to an unavailable query spectrum")
        scans = self._physical_rows(bag_ids, slot_spec, b, slots[b, taken])
        scan_query = np.column_stack((bag_ids[b], scans))
        scan_index, _ = _lookup(self.scan_keys, scan_query, required="query scan")
        local = pre.bag_local_pos.numpy()[b, p]
        if orig_local_idx is not None and spectra_off is not None:
            off_key = slot_mini_idx[slots[b, taken]] if slot_mini_idx is not None else scans
            local = orig_local_idx[spectra_off[off_key] + local]
        if np.any((local < 0) | (local >= self.scan_sizes[scan_index])):
            raise ValueError("a selected local peak position is outside its native physical scan")
        peak_index, on_record = _lookup(self.peak_keys, np.column_stack((scan_query, local)))
        out_b, out_p, indexes = b[on_record], p[on_record], peak_index[on_record]
        output.peak[out_b, out_p] = self.peak[indexes]
        output.peak_valid[out_b, out_p] = self.peak_valid[indexes]
        if wide_topology:
            active_slots = np.zeros((batch, width), dtype=bool)
            has_b, has_k, has_slot = np.nonzero(output.mcs_valid)
            active_slots[has_b, output.mcs_slot[has_b, has_k, has_slot]] = True
            hit, slots = np.nonzero(active_slots[b])
            requests = np.column_stack((scan_query[hit], local[hit], slots))
            index, exists = _lookup(self.topology.ion_keys, requests)
            output.topology_ion[b[hit[exists]], p[hit[exists]], slots[exists]] = self.topology.ion[index[exists]]
        elif self.topology is not None:
            for name in peak_topology:
                topology[name][out_b, out_p] = getattr(self.topology, name)[indexes]
        output.direct[out_b, out_p] = self.direct[indexes]
        return LibraryEvidence(*(None if array is None else torch.from_numpy(array) for array in output))

    @staticmethod
    def _physical_rows(bag_ids: np.ndarray, slot_spec: np.ndarray, bags: np.ndarray, slots: np.ndarray) -> np.ndarray:
        if (bag_ids[bags] < 0).any() or np.any((slots < 0) | (slots >= len(slot_spec))):
            raise ValueError("an active acquisition points to a padded bag or spectrum slot")
        return slot_spec[slots]
