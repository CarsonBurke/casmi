"""Input parsing, scan sanitization, deduplication, and output helpers for v32-full serving."""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import polars as pl

from casmi.bayesian.batch_bp import clean_spectrum_for_modcos
from casmi.cache import CACHE, KeyIndex
from casmi.chem import MetricKeys, metric_key, parse_adduct
from casmi.forward.serve_scorer import (
    ServeScanRecord,
    normalize_adduct_alias,
    try_normalize_adduct_alias,
)
from casmi.structure.drawing import drawing_morgan

logger = logging.getLogger(__name__)

_DEFAULT_MAX_SCAN_DEPTH = 6
_ISOMER_ELEMENTS_16: tuple[str, ...] = (
    "C",
    "H",
    "N",
    "O",
    "P",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "Si",
    "B",
    "Se",
    "Na",
    "K",
    "As",
)

# 32 deterministic valid-SMILES natural-product fallbacks with distinct metric_keys.
CURATED_FALLBACK_SMILES: tuple[str, ...] = (
    "O=C(O)c1ccccc1O",
    "O=C(O)c1cc(O)c(O)c(O)c1",
    "O=C(O)/C=C/c1ccc(O)c(O)c1",
    "COc1cc(/C=C/C(=O)O)ccc1O",
    "O=C(O)/C=C/c1ccc(O)cc1",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
    "Oc1ccc(C2Oc3cc(O)cc(O)c3CC2O)cc1O",
    "O=c1ccc2ccc(O)cc2o1",
    "COc1cc2ccc(=O)oc2cc1O",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(O)cc12",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "O=C(O)c1ccc(O)c(O)c1",
    "COc1cc(C(=O)O)ccc1O",
    "COc1cc(C(=O)O)cc(OC)c1O",
    "O=C(O)c1ccc(O)cc1",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "O=C(O)C(O)CC(=O)O",
    "O=C(O)CCC(=O)O",
    "O=C(O)C1(O)CC(O)C(O)C(O)C1",
    "O=C(O)C1=CC(O)C(O)C(O)C1",
    "NC(Cc1ccccc1)C(=O)O",
    "NC(Cc1ccc(O)cc1)C(=O)O",
    "NC(Cc1c[nH]c2ccccc12)C(=O)O",
    "O=C(O)C1CCCN1",
    "O=C(O)C(N)CCC(=O)O",
    "Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O",
    "O=c1[nH]c(=O)n(C2OC(CO)C(O)C2O)cc1",
)


def _scan_input_markers(
    root: Path,
    wanted: Collection[str],
    max_depth: int = _DEFAULT_MAX_SCAN_DEPTH,
) -> dict[str, list[Path]]:
    """Symlink-following, cycle-safe read-only `/kaggle/input` marker scanner."""
    wanted_set = set(wanted)
    found: dict[str, list[Path]] = {w: [] for w in wanted_set}
    root_path = Path(root)
    if not root_path.is_dir():
        return found
    seen_dirs: set[str] = set()
    seen_files: set[str] = set()

    def _walk(cur: Path, depth: int) -> None:
        try:
            real_dir = os.path.realpath(cur)
        except OSError:
            return
        if real_dir in seen_dirs:
            return
        seen_dirs.add(real_dir)
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: (e.is_symlink(), e.name))
        except OSError:
            return
        for ent in entries:
            name = ent.name
            if name in wanted_set:
                try:
                    if ent.is_file(follow_symlinks=True):
                        rfile = os.path.realpath(ent.path)
                        if rfile not in seen_files:
                            seen_files.add(rfile)
                            found[name].append(Path(ent.path))
                except OSError:
                    pass
            elif depth < max_depth:
                try:
                    if ent.is_dir(follow_symlinks=True):
                        _walk(Path(ent.path), depth + 1)
                except OSError:
                    pass

    _walk(root_path, 0)
    return found


def discover_input_file(input_dir: Path, filename: str) -> Path | None:
    """Locate ``filename`` under ``input_dir`` following symlinks cleanly."""
    direct = input_dir / filename
    if direct.is_file():
        return direct
    hits = _scan_input_markers(input_dir, {filename}).get(filename, [])
    if hits:
        return hits[0]
    for dirpath, _, filenames in os.walk(input_dir, followlinks=True):
        if filename in filenames:
            return Path(dirpath) / filename
    return None


_TRAINING_TAIL_LOCK = Lock()


@lru_cache(maxsize=1)
def _training_key_tail(
    root: Path,
    generation: str,
    covered: int,
    parts: tuple[str, ...],
    limit: int,
) -> dict[str, np.ndarray] | None:
    """Index one committed training suffix in memory, keyed by the immutable part list and generation.

    Use the shared index's 128-bit key format with absolute row numbers. Keep 24 bytes per
    appended key (48 MiB at KEY_TAIL) and materialize only one batch of strings at a time.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from casmi.cache import key_hashes

    last = root / "index" / parts[-1]
    with pq.ParquetFile(last) as file:
        size = int(last.stem) + file.metadata.num_rows - covered
    if not 0 < size <= limit:
        return None
    digest = np.empty((size, 2), np.uint64)
    at = 0
    for name in parts:
        part = root / "index" / name
        if int(part.stem) != covered + at:
            raise ValueError("noncontiguous training key parts")
        with pq.ParquetFile(part) as file:
            for batch in file.iter_batches(batch_size=16384, columns=["smiles", "row"], use_threads=False):
                end = at + len(batch)
                if (
                    end > size
                    or batch.schema.names != ["smiles", "row"]
                    or batch[0].type not in (pa.string(), pa.large_string())
                    or batch[0].null_count
                    or batch[1].null_count
                    or batch[1].type != pa.int64()
                    or not np.array_equal(batch[1].to_numpy(), np.arange(covered + at, covered + end))
                ):
                    raise ValueError("misaligned training key rows")
                digest[at:end] = key_hashes(batch[0].to_pylist())
                at = end
    if at != size:
        raise ValueError("incomplete training key tail")
    order = np.argsort(digest[:, 0], kind="stable")
    arrays = {"hash": digest[order, 0], "check": digest[order, 1], "row": order}
    order += covered
    for values in arrays.values():
        values.flags.writeable = False
    return arrays


class CachedMetricKeys:
    """Exact memoized keys, optionally backed by the shared literal-SMILES index.

    Ordinary serving uses only the immutable indexed prefix. An explicitly shared
    training cache also admits a bounded snapshot of committed appends, once per
    generation and part list. Other spellings take the same RDKit path.
    No writes or lookups by catalogue identifiers.
    """

    # Keep only a few chunks of index hits. Only uncached chemistry needs a
    # run-long memo to avoid re-enumerating the same tautomers across chunks.
    _WINDOW = 65536

    def __init__(self, store: MetricKeys, *, training: bool = False):
        self._memo: dict[str, str | None] = {}
        self._hits: dict[str, str | None] = {}
        self._unindexed: set[str] = set()
        self._index = KeyIndex(store.root)
        self._tail = None
        generation = store.generation()
        n, self._arrays = self._index.open(generation)
        if self._arrays is not None:
            try:
                self._values = np.memmap(store.root / "key.bin", store.DTYPE, "r", shape=(n,))
            except (OSError, ValueError):
                # A partial deployment cannot supply exact keys. Use RDKit for every spelling.
                self._arrays = None
        if training and generation and self._arrays is not None:
            try:
                parts = tuple(part.name for part in store.index_parts() if int(part.stem) >= n)
                if parts:
                    # functools allows concurrent misses to run twice. Bound peak memory
                    # to one build even if a process starts two captures together.
                    with _TRAINING_TAIL_LOCK:
                        tail = _training_key_tail(store.root.resolve(), generation, n, parts, store.KEY_TAIL)
                    if tail is not None:
                        rows = n + len(tail["row"])
                        self._values = np.memmap(store.root / "key.bin", store.DTYPE, "r", shape=(rows,))
                        self._tail = tail
            except (OSError, ValueError) as exc:
                logger.warning("Ignoring unavailable training key tail: %s", exc)
            if store.generation() != generation:
                self._arrays = self._tail = None

    def prefetch(self, smiles: Iterable[str]) -> None:
        """Probe each active index once, preserving callback order on misses."""
        if self._arrays is None:
            return
        if len(self._hits) >= self._WINDOW:
            self._hits.clear()
        unique = dict.fromkeys(s for raw in smiles if (s := (raw or "").strip()))
        want = [s for s in unique if s not in self._hits and s not in self._memo]
        unindexed = set(want)
        for arrays in (self._arrays, self._tail):
            if arrays is None or not unindexed:
                break
            if arrays is self._tail:
                want = [s for s in want if s in unindexed]
            pos, rows = self._index.lookup(arrays, want)
            for i, key in zip(pos.tolist(), self._values[rows].tolist(), strict=True):
                self._hits[want[i]] = key.decode("ascii") or None
                unindexed.remove(want[i])
        self._unindexed = unindexed

    def __call__(self, smi: str) -> str | None:
        s = (smi or "").strip()
        if not s:
            return None
        if s in self._memo:
            return self._memo[s]
        if self._arrays is not None:
            # Curated injections and wrapped callbacks may arrive outside a DB batch.
            if s not in self._hits and s not in self._unindexed:
                self.prefetch((s,))
            if s in self._hits:
                return self._hits[s]
        result = self._memo[s] = metric_key(s)
        return result


def cached_metric_key_fn(*, cache_root: Path | None = None) -> CachedMetricKeys:
    """Open one read-only exact-key resolver per run.

    A training export supplies the same unversioned cache root as mol_cache().
    Other runs retain their own process-local cache, including isolated replays.
    """
    root = cache_root / CACHE.name / MetricKeys.NAME if cache_root is not None else None
    return CachedMetricKeys(MetricKeys(root), training=cache_root is not None)


def elem16_to_hill(counts: np.ndarray) -> str:
    """Convert 16-element count vector into canonical Hill formula string."""
    parts: list[str] = []
    c = int(counts[0])
    h = int(counts[1])
    if c > 0:
        parts.append(f"C{c}" if c > 1 else "C")
        if h > 0:
            parts.append(f"H{h}" if h > 1 else "H")
        rest = [(_ISOMER_ELEMENTS_16[i], int(counts[i])) for i in range(2, len(_ISOMER_ELEMENTS_16)) if int(counts[i]) > 0]
    else:
        rest = [(_ISOMER_ELEMENTS_16[i], int(counts[i])) for i in range(len(_ISOMER_ELEMENTS_16)) if int(counts[i]) > 0]
    for el, n in sorted(rest, key=lambda t: t[0]):
        parts.append(f"{el}{n}" if n > 1 else el)
    return "".join(parts)


@dataclass(frozen=True)
class CleanScan:
    """Sanitized single MS2 scan retaining both raw (pre-ABC), uncut isotope, and cleaned peaks."""

    raw_mzs: np.ndarray
    raw_ints: np.ndarray
    clean_mzs: np.ndarray
    clean_ints: np.ndarray
    precursor_mz: float | None
    adduct: str
    ce_ev: tuple[float, ...]
    instrument: str
    base_peak_intensity: float = 0.0
    adduct_parseable: bool = True
    iso_mzs: np.ndarray | None = None
    iso_ints: np.ndarray | None = None


@dataclass(frozen=True)
class CleanQueryBag:
    """Sanitized multi-scan query bag for one ``molecule_id``."""

    molecule_id: str
    scans: tuple[CleanScan, ...]
    precursor_mz: float | None
    neutral_mass: float | None
    adduct: str
    instrument: str
    neutral_mass_clusters: tuple[float, ...] = ()


def parse_collision_energy(ce_ev: Any, ce_orig: Any) -> tuple[float, ...]:
    """Parse scalar, list, or stepped-string CE (e.g. ``'10;20;40'`` or ``'-60,-40,-20'``) with ``abs()``."""
    vals: list[float] = []
    if isinstance(ce_ev, (list, tuple, np.ndarray)):
        for v in ce_ev:
            try:
                f = float(v)
                if math.isfinite(f):
                    vals.append(abs(f))
            except (TypeError, ValueError):
                pass
    elif isinstance(ce_ev, (int, float, np.floating, np.integer)):
        f = float(ce_ev)
        if math.isfinite(f):
            vals.append(abs(f))
    if not vals and isinstance(ce_orig, str):
        for tok in re.split(r"[;,/\s]+", ce_orig.strip()):
            try:
                f = float(tok)
                if math.isfinite(f):
                    vals.append(abs(f))
            except ValueError:
                pass
    return tuple(vals)


def sanitize_scan(row: Mapping[str, Any], *, max_peaks: int = 512) -> CleanScan:
    """Sanitize one raw MS2 scan, keeping uncut ``[pmz-0.5, pmz+4.5]`` isotope peaks and ``<= pmz+2.0`` MS2 peaks."""
    pmz_raw = row.get("precursor_mz")
    pmz: float | None = None
    if pmz_raw is not None:
        try:
            f = float(pmz_raw)
            if math.isfinite(f) and f > 0.0:
                pmz = f
        except (TypeError, ValueError):
            pmz = None

    mzs_raw = row.get("ms2_mzs") or []
    ints_raw = row.get("ms2_normalized_intensities") or []
    n = min(len(mzs_raw), len(ints_raw))
    iso_mzs: np.ndarray | None = None
    iso_ints: np.ndarray | None = None
    if n > 0:
        all_mzs = np.asarray(mzs_raw[:n], dtype=np.float64)
        all_ints = np.asarray(ints_raw[:n], dtype=np.float64)
        base_valid = np.isfinite(all_mzs) & np.isfinite(all_ints) & (all_mzs > 0.0) & (all_ints > 0.0)
        valid = base_valid.copy()
        if pmz is not None:
            valid &= all_mzs <= (pmz + 2.0)
        raw_mzs = all_mzs[valid]
        raw_ints = all_ints[valid]
        mx_scale = (
            float(raw_ints.max())
            if raw_ints.size > 0
            else (float(all_ints[base_valid].max()) if base_valid.any() else 0.0)
        )
        if pmz is not None:
            iso_mask = base_valid & (all_mzs >= (pmz - 0.5)) & (all_mzs <= (pmz + 4.5))
            if iso_mask.any():
                imz = all_mzs[iso_mask]
                iint = all_ints[iso_mask]
                iord = np.argsort(imz)
                iso_mzs = imz[iord]
                iso_ints = (iint[iord] / mx_scale) if mx_scale > 0.0 else iint[iord]
        if raw_mzs.size > max_peaks:
            top_idx = np.argpartition(raw_ints, -max_peaks)[-max_peaks:]
            top_idx = top_idx[np.argsort(raw_mzs[top_idx])]
            raw_mzs = raw_mzs[top_idx]
            raw_ints = raw_ints[top_idx]
        else:
            order = np.argsort(raw_mzs)
            raw_mzs = raw_mzs[order]
            raw_ints = raw_ints[order]
        if raw_ints.size > 0 and mx_scale > 0.0:
            raw_ints = raw_ints / mx_scale
    else:
        raw_mzs = np.zeros(0, dtype=np.float64)
        raw_ints = np.zeros(0, dtype=np.float64)

    bpi = 0.0
    bpi_raw = row.get("base_peak_intensity")
    if bpi_raw is not None:
        try:
            bf = float(bpi_raw)
            if math.isfinite(bf) and bf > 0.0:
                bpi = bf
        except (TypeError, ValueError):
            bpi = 0.0

    parsed_adduct = try_normalize_adduct_alias(row.get("adduct"))
    if parsed_adduct is not None:
        adduct = parsed_adduct
        adduct_parseable = True
    else:
        adduct = normalize_adduct_alias(row.get("adduct"), ionization_mode=row.get("ionization_mode"))
        adduct_parseable = False
    instrument = str(row.get("instrument_type") or "timstof").strip() or "timstof"
    ce = parse_collision_energy(row.get("collision_energy_ev"), row.get("collision_energy_orig"))

    if raw_mzs.size > 0 and pmz is not None:
        c_mz, c_w = clean_spectrum_for_modcos(raw_mzs, raw_ints, pmz)
        c_int = c_w * c_w
        if c_mz.size > 128:
            top_c = np.argpartition(c_int, -128)[-128:]
            top_c = top_c[np.argsort(c_mz[top_c])]
            c_mz = c_mz[top_c]
            c_int = c_int[top_c]
    elif raw_mzs.size > 0:
        c_mz, c_int = raw_mzs.copy(), raw_ints.copy()
    else:
        c_mz = np.zeros(0, dtype=np.float64)
        c_int = np.zeros(0, dtype=np.float64)

    return CleanScan(
        raw_mzs=raw_mzs,
        raw_ints=raw_ints,
        clean_mzs=c_mz,
        clean_ints=c_int,
        precursor_mz=pmz,
        adduct=adduct,
        ce_ev=ce,
        instrument=instrument,
        base_peak_intensity=bpi,
        adduct_parseable=adduct_parseable,
        iso_mzs=iso_mzs,
        iso_ints=iso_ints,
    )


def neutral_mass_from_precursor(precursor_mz: float | None, adduct: str) -> float | None:
    """Convert ``(precursor_mz, adduct)`` to neutral monoisotopic mass safely."""
    if precursor_mz is None or not math.isfinite(precursor_mz) or precursor_mz <= 0.0:
        return None
    compact_low = re.sub(r"\s+", "", str(adduct or "")).lower()
    if compact_low in {"[m+e]-", "[m]-"}:
        m_rad = float(precursor_mz) - 0.000548579909065
        return m_rad if (math.isfinite(m_rad) and m_rad > 0.0) else None
    norm_adduct = normalize_adduct_alias(adduct)
    try:
        parsed = parse_adduct(norm_adduct)
    except Exception:
        parsed = None
    if parsed is None:
        if norm_adduct.endswith("-"):
            return max(precursor_mz + 1.007276, 1.0)
        return max(precursor_mz - 1.007276, 1.0)
    try:
        m = float(parsed.neutral_mass(precursor_mz))
    except Exception:
        if norm_adduct.endswith("-"):
            return max(precursor_mz + 1.007276, 1.0)
        return max(precursor_mz - 1.007276, 1.0)
    return m if (math.isfinite(m) and m > 0.0) else None


def _adduct_charge_and_parseable(adduct: str) -> tuple[int, bool]:
    compact_low = re.sub(r"\s+", "", str(adduct or "")).lower()
    if compact_low in {"[m+e]-", "[m]-"}:
        return -1, True
    norm_adduct = normalize_adduct_alias(adduct)
    try:
        parsed = parse_adduct(norm_adduct)
    except Exception:
        parsed = None
    if parsed is not None:
        return int(parsed.charge), True
    m_ch = re.search(r"(\d+)([+-])\]?$", norm_adduct)
    if m_ch:
        mag = int(m_ch.group(1))
        return (-mag if m_ch.group(2) == "-" else mag), False
    return (-1 if norm_adduct.endswith("-") else 1), False


def _scan_dedup_key(s: CleanScan) -> tuple[Any, ...]:
    pmz_k = round(float(s.precursor_mz), 5) if s.precursor_mz is not None else None
    ce_k = tuple(round(float(c), 2) for c in s.ce_ev)
    mz_b = np.round(s.raw_mzs, 4).astype(np.float32).tobytes() if s.raw_mzs.size > 0 else b""
    in_b = np.round(s.raw_ints, 4).astype(np.float32).tobytes() if s.raw_ints.size > 0 else b""
    return (s.adduct, pmz_k, ce_k, int(s.raw_mzs.size), mz_b, in_b)


def _cluster_neutral_masses(
    masses: Sequence[float], *, ppm_tol: float = 10.0, min_da: float = 0.004
) -> tuple[float, ...]:
    vals = sorted(float(m) for m in masses if math.isfinite(float(m)) and float(m) > 0.0)
    if not vals:
        return ()
    clusters: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        prev = clusters[-1][-1]
        tol = max(float(min_da), prev * float(ppm_tol) * 1e-6)
        if abs(v - prev) <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    overall_med = float(np.median(vals))
    summaries = [(len(c), -abs(float(np.median(c)) - overall_med), float(np.median(c))) for c in clusters]
    summaries.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return tuple(t[2] for t in summaries)


def group_rows_to_bags(rows: Sequence[Mapping[str, Any]], *, max_peaks: int = 512) -> list[CleanQueryBag]:
    """Group scan rows by ``molecule_id``, deduplicating scans, dropping ``|charge|!=1`` when ``±1`` exist, and clustering neutral masses."""
    by_mid: dict[str, list[CleanScan]] = {}
    order: list[str] = []
    for row in rows:
        mid = str(row.get("molecule_id") or "").strip()
        if not mid:
            continue
        if mid not in by_mid:
            by_mid[mid] = []
            order.append(mid)
        by_mid[mid].append(sanitize_scan(row, max_peaks=max_peaks))

    bags: list[CleanQueryBag] = []
    for mid in order:
        raw_scans = by_mid[mid]
        if any(sc.adduct_parseable for sc in raw_scans):
            raw_scans = [sc for sc in raw_scans if sc.adduct_parseable]

        dedup_scans: list[CleanScan] = []
        seen_scan_keys: set[tuple[Any, ...]] = set()
        for sc in raw_scans:
            sk = _scan_dedup_key(sc)
            if sk in seen_scan_keys:
                continue
            seen_scan_keys.add(sk)
            dedup_scans.append(sc)

        scan_ch = [_adduct_charge_and_parseable(sc.adduct) for sc in dedup_scans]
        if any(abs(ch) == 1 for ch, _ in scan_ch):
            scans = tuple(sc for sc, (ch, _) in zip(dedup_scans, scan_ch, strict=True) if abs(ch) == 1)
            scan_ch = [(ch, ok) for ch, ok in scan_ch if abs(ch) == 1]
        else:
            scans = tuple(dedup_scans)

        ad_counts: dict[str, int] = {}
        ad_int_sum: dict[str, float] = {}
        parsed_nms: list[float] = []
        fallback_nms: list[float] = []
        for s, (_ch, is_parsed) in zip(scans, scan_ch, strict=True):
            ad_counts[s.adduct] = ad_counts.get(s.adduct, 0) + 1
            if s.raw_ints.size > 0:
                ad_int_sum[s.adduct] = ad_int_sum.get(s.adduct, 0.0) + float(s.raw_ints.sum())
            nm_s = neutral_mass_from_precursor(s.precursor_mz, s.adduct)
            if nm_s is not None:
                if is_parsed and s.adduct_parseable:
                    parsed_nms.append(nm_s)
                else:
                    fallback_nms.append(nm_s)
        per_scan_nms = parsed_nms if parsed_nms else fallback_nms

        if not ad_counts:
            adduct = "[M+H]+"
        elif "[M+H]+" in ad_counts:
            adduct = "[M+H]+"
        elif "[M-H]-" in ad_counts:
            adduct = "[M-H]-"
        else:
            adduct = max(ad_counts.keys(), key=lambda a: (ad_counts[a], ad_int_sum.get(a, 0.0), a))

        prim_pmzs = [s.precursor_mz for s in scans if s.adduct == adduct and s.precursor_mz is not None]
        if prim_pmzs:
            pmz: float | None = float(np.median(prim_pmzs))
        else:
            all_pmzs = [s.precursor_mz for s in scans if s.precursor_mz is not None]
            pmz = float(np.median(all_pmzs)) if all_pmzs else None

        nm_clusters = _cluster_neutral_masses(per_scan_nms)
        nm: float | None = float(np.median(per_scan_nms)) if per_scan_nms else neutral_mass_from_precursor(pmz, adduct)
        if not nm_clusters and nm is not None and math.isfinite(nm) and nm > 0.0:
            nm_clusters = (float(nm),)
        instrument = next((s.instrument for s in scans if s.adduct == adduct), scans[0].instrument if scans else "timstof")
        bags.append(
            CleanQueryBag(
                molecule_id=mid,
                scans=scans,
                precursor_mz=pmz,
                neutral_mass=nm,
                adduct=adduct,
                instrument=instrument,
                neutral_mass_clusters=nm_clusters,
            )
        )
    return bags


def load_test_bags(
    test_parquet: Path,
    *,
    max_queries: int | None = None,
    max_peaks: int = 512,
) -> list[CleanQueryBag]:
    """Read a competition ``test.parquet`` into sanitized ``CleanQueryBag`` objects."""
    df = pl.read_parquet(test_parquet)
    bags = group_rows_to_bags(df.to_dicts(), max_peaks=max_peaks)
    if max_queries is not None and max_queries > 0:
        return bags[: int(max_queries)]
    return bags


def strip_stereo_smiles(smi: str) -> str:
    """Return canonical stereo-stripped SMILES (falling back to input on parse error)."""
    s = (smi or "").strip()
    if not s:
        return s
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return s
        Chem.RemoveStereochemistry(mol)
        canonical = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        # Preserve an explicit-bond rescue when re-canonicalizing for CSV.
        if canonical != s and drawing_morgan(canonical) is None:
            return s
        return canonical
    except Exception:
        return s


def bag_iso_scans(bag: CleanQueryBag) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return ``(mzs, ints, pmz)`` tuples for precursor isotope scoring using uncut ``[pmz-0.5, pmz+4.5]`` window."""
    def _xy(s: CleanScan) -> tuple[np.ndarray, np.ndarray]:
        if s.iso_mzs is not None and s.iso_ints is not None and s.iso_mzs.size > 0:
            return s.iso_mzs, s.iso_ints
        return s.raw_mzs, s.raw_ints

    out: list[tuple[np.ndarray, np.ndarray, float]] = []
    for s in bag.scans:
        if s.adduct == bag.adduct and s.precursor_mz is not None:
            mz, it = _xy(s)
            if mz.size > 0:
                out.append((mz, it, float(s.precursor_mz)))
    if not out:
        for s in bag.scans:
            if s.precursor_mz is not None:
                mz, it = _xy(s)
                if mz.size > 0:
                    out.append((mz, it, float(s.precursor_mz)))
    return out


def bag_to_serve_scans(bag: CleanQueryBag) -> list[ServeScanRecord]:
    """Convert ``CleanQueryBag`` scans to ``ServeScanRecord`` objects for Forward-v8 scoring."""
    out: list[ServeScanRecord] = []
    for s in bag.scans:
        if s.precursor_mz is None or s.raw_mzs.size == 0:
            continue
        out.append(
            ServeScanRecord(
                mz=s.raw_mzs,
                intensity=s.raw_ints,
                precursor_mz=float(s.precursor_mz),
                adduct=s.adduct,
                ce=s.ce_ev,
                domain=s.instrument,
                base_peak_intensity=s.base_peak_intensity,
            )
        )
    return out


def guarantee_unique_top_k(
    ranked_smiles: Sequence[str],
    *,
    top_k: int,
    mk_fn: Any,
    strip_stereo: bool = True,
) -> list[str]:
    """Return exactly ``top_k`` valid SMILES with strictly unique ``metric_key``s."""
    out: list[str] = []
    seen_mk: set[str] = set()
    for smi in ranked_smiles:
        s = (smi or "").strip()
        if not s:
            continue
        if strip_stereo:
            s = strip_stereo_smiles(s)
        mk = mk_fn(s)
        if not mk or mk in seen_mk:
            continue
        seen_mk.add(mk)
        out.append(s)
        if len(out) >= top_k:
            return out

    for smi in CURATED_FALLBACK_SMILES:
        s_fb = strip_stereo_smiles(smi) if strip_stereo else smi
        mk = mk_fn(s_fb)
        if not mk or mk in seen_mk:
            continue
        seen_mk.add(mk)
        out.append(s_fb)
        if len(out) >= top_k:
            return out
    return out
