"""Stream exact neutral compositions independently of any formula vocabulary.

Build the index once. Pass the scalar from LiveWriter._evidence to
writer_window. Blocks are disjoint int16 count vectors in ELEMENTS order.
augment keeps the existing menu intact and accepts any blockwise log-score,
for example a FormulaHead with the blind encoder memory shared across blocks.

Running this module measures enumeration cost only on public development
precursors. No part of the regular writer imports this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from numbers import Integral

import numpy as np

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS

BENCHMARK_UPPER = {"C": 120, "H": 191, "N": 16, "O": 40, "P": 2, "S": 4, "F": 4, "Cl": 2, "Br": 2, "I": 1}
_MAX_COUNT = np.iinfo(np.int16).max


def _integer(n: int, name: str, minimum: int = 0) -> int:
    if isinstance(n, bool) or not isinstance(n, Integral) or n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(n)


def _bounds(counts: Mapping[str, int]) -> np.ndarray:
    vector = np.zeros(len(ELEMENTS), np.int16)
    for element, n in counts.items():
        n = _integer(n, element)
        if element not in ELEMENT_INDEX or n > _MAX_COUNT:
            raise ValueError(f"unsupported composition bound {element}={n}")
        vector[ELEMENT_INDEX[element]] = n
    return vector


def _split(widths: dict[int, int], capacity: int) -> tuple[dict[int, int], dict[int, int]]:
    """Maximize the indexed product within capacity to minimize probe count."""
    choices = {1: ()}
    for col, width in widths.items():
        choices.update({n * width: (*cols, col) for n, cols in choices.items() if n * width <= capacity})
    cols = choices[max(choices)]
    return {i: widths[i] for i in cols}, {i: w for i, w in widths.items() if i not in cols}


def _masses(counts: np.ndarray) -> np.ndarray:
    # Fixed-order float64 addition gives identical endpoints regardless of
    # query block shape, BLAS tiling and partition of the dimensions.
    masses = np.zeros(len(counts), np.float64)
    for i, mass in enumerate(ELEMENT_MASSES):
        masses += counts[:, i] * mass
    return masses


def _table(
    widths: dict[int, int], start: int, rows: int, base: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A sorted slice of a Cartesian product, without constructing the product."""
    counts = np.zeros((rows, len(ELEMENTS)), np.int16)
    # Carry the arbitrary-precision starting position one digit at a time.
    offset = np.arange(rows, dtype=np.int64)
    for col, width in widths.items():
        start, digit = divmod(start, width)
        offset += digit
        counts[:, col] = offset % width
        offset //= width
    if base is not None:
        counts += base
    mass = _masses(counts)
    order = np.argsort(mass, kind="stable")
    return counts[order], mass[order]


class FormulaIndex:
    """Exact meet-in-the-middle over a box of inclusive elemental counts.

    Omitted bounds are zero. The row budget limits each partial table.
    A larger probe side is generated in pages. Time can still be prohibitive
    for very wide boxes, so inspect index_rows and probe_rows before use.
    """

    def __init__(
        self, upper: Mapping[str, int], *, lower: Mapping[str, int] | None = None, page_rows: int = 1 << 19
    ):
        self._page = _integer(page_rows, "page_rows", 1)
        lo = _bounds({} if lower is None else lower)
        hi = _bounds(upper)
        if np.any(lo > hi):
            raise ValueError("lower bounds exceed upper bounds")
        self._max_count = int(hi.max())
        widths = {i: int(n) + 1 for i, n in enumerate(hi - lo) if n}
        indexed, self._probe = _split(widths, self._page)
        self.index_rows = math.prod(indexed.values())
        self.probe_rows = math.prod(self._probe.values())
        self._index, self._mass = _table(indexed, 0, self.index_rows, lo)
        self._cached = _table(self._probe, 0, self.probe_rows) if self.probe_rows <= self._page else None
        # Both halves are nonnegative. Widen the search by more than the
        # rounding error of both 16-term sums and the boundary subtraction.
        # The final inclusive comparison uses the original interval.
        self._guard = 64 * np.finfo(np.float64).eps * max(1.0, _masses(hi[None])[0])

    @property
    def max_count(self) -> int:
        """Largest class index the caller must represent without saturation."""
        return self._max_count

    def _pages(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if self._cached is not None:
            yield self._cached
        else:
            for start in range(0, self.probe_rows, self._page):
                yield _table(self._probe, start, min(self._page, self.probe_rows - start))

    def interval(self, low: float, high: float, *, chunk_size: int = 4096) -> Iterator[np.ndarray]:
        """Every nonempty composition in [low, high] exactly once. Order is unranked."""
        block = _integer(chunk_size, "chunk_size", 1)
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError("expected ordered finite mass endpoints")
        for probe, mass in self._pages():
            a = mass.searchsorted(low - self._mass[-1] - self._guard)
            b = mass.searchsorted(high - self._mass[0] + self._guard, side="right")
            if a == b:
                continue
            probe, mass = probe[a:b], mass[a:b]
            left = self._mass.searchsorted(low - mass - self._guard)
            right = self._mass.searchsorted(high - mass + self._guard, side="right")
            rows = np.flatnonzero(left < right)
            if not len(rows):
                continue
            # Expand the ragged gather in bounded blocks, even when all
            # indexed entries match a single probe or the entire box matches.
            sizes = right[rows] - left[rows]
            end = np.cumsum(sizes)
            offset = left[rows] - (end - sizes)
            total = int(end[-1])
            for start in range(0, total, block):
                positions = np.arange(start, min(start + block, total))
                group = end.searchsorted(positions, side="right")
                counts = probe[rows[group]] + self._index[positions + offset[group]]
                exact = _masses(counts)
                keep = (exact > 0) & (exact >= low) & (exact <= high)
                if keep.all():
                    yield counts
                elif keep.any():
                    yield counts[keep]

    def writer_window(self, measured: float, *, chunk_size: int = 4096) -> Iterator[np.ndarray]:
        """Use the live V5 half-width, without a nearest-bank substitution or cap."""
        measured = float(measured)
        if math.isfinite(measured) and measured > 0:
            radius = max(measured * 15e-6, 0.005)
            yield from self.interval(measured - radius, measured + radius, chunk_size=chunk_size)

    def augment(
        self,
        measured: float,
        routes: np.ndarray,
        *,
        score: Callable[[np.ndarray], np.ndarray],
        extra: int,
        chunk_size: int = 4096,
    ) -> np.ndarray:
        """Preserve every native slot, then append up to extra distinct new routes.

        Higher scores win, ties break by elemental counts. Budget applies after
        every additional composition has been exposed to the scorer. The caller
        allocates draws for added routes separately from the native schedule.
        """
        return self._augment(measured, routes, score, extra, chunk_size)

    def augment_bounded(
        self,
        measured: float,
        routes: np.ndarray,
        *,
        prefix_lp: np.ndarray,
        tail_lp: Callable[[np.ndarray], np.ndarray],
        extra: int,
        chunk_size: int = 32768,
        score_batch: int = 128,
    ) -> np.ndarray:
        """Exact augmentation for score(x) = prefix_lp[C,H] + tail_lp(x).

        The caller supplies a fixed joint log P(C,H) table and the remaining
        conditional log probabilities summed over the other fourteen elements.
        Every such tail must be nonpositive. Both arms must use this same
        decomposition for bitwise comparisons with dense scoring. A catalogue
        bonus, temperature change or reranking requires its own valid bound.
        """
        prefix = np.asarray(prefix_lp, dtype=np.float64)
        if (
            prefix.ndim != 2
            or prefix.shape[0] != prefix.shape[1]
            or self.max_count >= len(prefix)
            or not np.isfinite(prefix).all()
            or np.any(prefix > 0)
        ):
            raise ValueError("expected a square finite nonpositive prefix table covering every count class")
        batch = _integer(score_batch, "score_batch", 1)
        return self._augment(measured, routes, tail_lp, extra, chunk_size, prefix, batch)

    def _augment(self, measured, routes, score, extra, chunk_size, prefix=None, batch=None):
        extra = _integer(extra, "extra")
        chunk_size = _integer(chunk_size, "chunk_size", 1)
        native = np.asarray(routes)
        if native.shape == (0,):
            native = np.empty((0, len(ELEMENTS)), np.int16)
        if (
            native.ndim != 2
            or native.shape[1] != len(ELEMENTS)
            or native.dtype.kind not in "iu"
            or np.any(native < 0)
            or np.any(native > _MAX_COUNT)
            or (prefix is not None and np.any(native >= len(prefix)))
        ):
            raise ValueError("expected native integer count vectors")
        native = np.ascontiguousarray(native, dtype=np.int16)
        if not extra:
            return native.copy()
        best = native[:0]
        values = np.empty(0, np.float64)
        floor = -np.inf
        # All coordinates participate in identity, including zero counts.
        key = np.dtype((np.void, native.itemsize * len(ELEMENTS)))
        native_keys = native.view(key).ravel()
        for rows in self.writer_window(measured, chunk_size=chunk_size):
            if len(native_keys):
                routed = np.isin(rows.view(key).ravel(), native_keys)
                if routed.all():
                    continue
                if routed.any():
                    rows = rows[~routed]
            n = len(rows)
            if prefix is not None:
                upper = prefix[rows[:, 0], rows[:, 1]]
                eligible = np.flatnonzero(upper >= floor)
                order = eligible[np.argsort(-upper[eligible], kind="stable")]
                n = len(order)
            for start in range(0, n, batch or chunk_size):
                candidates = rows
                if prefix is not None:
                    # The kth best score only increases. Keep equality so
                    # count-vector ties have the same outcome in every page.
                    ids = order[start : start + batch]
                    ids = ids[upper[ids] >= floor]
                    if not len(ids):
                        break
                    candidates = rows[ids]
                scores = np.asarray(score(candidates), np.float64)
                if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
                    raise ValueError("expected one finite score per additional composition")
                if prefix is not None:
                    if np.any(scores > 0):
                        raise ValueError("tail log probabilities must be nonpositive")
                    scores = scores + upper[ids]
                    if not np.isfinite(scores).all():
                        raise ValueError("nonfinite joint log probability")
                pool = np.concatenate([best, candidates])
                values = np.concatenate([values, scores])
                take = np.lexsort((*pool.T[::-1], -values))[:extra]
                best, values = pool[take], values[take]
                if len(best) == extra:
                    floor = values[-1]
        return np.concatenate([native, best])


def _measured() -> np.ndarray:
    """Project only the three acquisition columns needed for the cost census."""
    from pathlib import Path

    import polars as pl

    from casmi import receipt
    from casmi.aligned.synth import adduct_lines
    from casmi.aligned.wdata import measured_neutral_mass
    from casmi.spectra import AdductVocab

    path = Path("data/tmp/discovery_system_queries_20261211/query/test.parquet")
    if (
        receipt.file_digest(path)["sha256"]
        != "f3e932a65ab7f44930e1b317001c5d6e440bd99569c224eeda6d9a8e67bedd04"
    ):
        raise ValueError("unbound development measurements")
    obs = pl.read_parquet(path, columns=["molecule_id", "adduct", "precursor_mz"])
    groups = obs.group_by("molecule_id", maintain_order=True).agg("adduct", "precursor_mz")
    if (obs.height, groups.height) != (2053, 845) or groups["adduct"].list.len().max() > 9:
        raise ValueError("unexpected V5 acquisition layout")
    vocab = AdductVocab(sorted(set(obs["adduct"])))
    adduct = np.full((groups.height, 9), -1, np.int16)
    pmz = np.zeros(adduct.shape, np.float32)
    for i, (_, names, precursors) in enumerate(groups.iter_rows()):
        adduct[i, : len(names)] = [vocab.index[name] for name in names]
        pmz[i, : len(names)] = precursors
    centers = measured_neutral_mass(adduct, pmz, adduct_lines(vocab))
    if not (np.isfinite(centers) & (centers > 0)).all():
        raise ValueError("invalid precursor centers")
    return centers


def _summary(sizes: np.ndarray) -> dict:
    return {
        "total": int(sizes.sum()),
        "nonempty": int(np.count_nonzero(sizes)),
        "p50": float(np.median(sizes)),
        "p95": float(np.quantile(sizes, 0.95)),
        "max": int(sizes.max()),
        "above_512": int((sizes > 512).sum()),
    }


def main() -> None:
    import json
    from time import perf_counter

    from casmi import usage

    with usage.Scope() as scope:
        centers = _measured()
        start = perf_counter()
        index = FormulaIndex(BENCHMARK_UPPER, lower={"C": 1})
        ready = perf_counter()
        sizes = np.zeros(len(centers), np.int64)
        mixed, older = np.zeros_like(sizes), np.zeros_like(sizes)
        readout_s = 0.0
        for i, mass in enumerate(centers):
            for counts in index.writer_window(mass):
                graded = perf_counter()
                sizes[i] += len(counts)
                # Census only, never a veto. All remaining benchmark elements are zero.
                c, h, n, _, p, s, f, cl, br, iodine = counts[:, :10].T
                multi = np.count_nonzero(counts[:, 6:10], axis=1) > 1
                dbe2 = 2 + 2 * c + n + 3 * p + 4 * s - f - cl - br - iodine - h
                mixed[i] += multi.sum()
                older[i] += np.count_nonzero(~multi & (dbe2 >= 0) & (dbe2 % 2 == 0))
                readout_s += perf_counter() - graded
        elapsed = perf_counter() - ready
    print(
        json.dumps(
            {
                "queries": len(centers),
                "index_rows": index.index_rows,
                "probe_rows": index.probe_rows,
                "all": _summary(sizes),
                "mixed_halogen": _summary(mixed),
                "older_rule": _summary(older),
                "build_s": ready - start,
                "enumerate_s": elapsed - readout_s,
                "readout_s": readout_s,
                "process": usage.process(),
                "scope": scope.report(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
