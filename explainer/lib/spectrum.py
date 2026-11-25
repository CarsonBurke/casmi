"""Stick spectra (m/z vs relative intensity) as manim mobjects, plus real data loaders.

    s = load_msg("MassSpecGymID0026671")                  # caffeine, Orbitrap, 30 eV
    plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 20))
    self.play(Create(plot.axes), plot.grow())
    self.play(plot.label_peak(138.0662))                  # m/z tag over the nearest peak
    self.play(plot.morph_to(other.mzs, other.ints))       # same axes, new peaks
    mirror = SpectrumPlot(ref.mzs, ref.ints, mirror=True, color=TEAL)   # head-to-tail library match
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    AnimationGroup,
    Axes,
    FadeIn,
    GrowFromEdge,
    Line,
    Transform,
    VGroup,
)

from .style import BLUE, GREY, INK, M, T

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Spectrum:
    mzs: np.ndarray
    ints: np.ndarray
    precursor_mz: float = 0.0
    adduct: str = ""
    instrument: str = ""
    collision_energy: str = ""
    smiles: str = ""
    ident: str = ""


@lru_cache(maxsize=None)
def _msg_rows(path: Path) -> dict[str, dict[str, str]]:
    with open(path) as f:
        return {r["identifier"]: r for r in csv.DictReader(f, delimiter="\t")}


def load_msg(ident: str, path: Path = DATA / "caffeine.tsv") -> Spectrum:
    """One MassSpecGym 1.5 spectrum (bundled rows only; see data/README)."""
    r = _msg_rows(path)[ident]
    return Spectrum(
        mzs=np.array([float(x) for x in r["mzs"].split(",")]),
        ints=np.array([float(x) for x in r["intensities"].split(",")]),
        precursor_mz=float(r["precursor_mz"]),
        adduct=r["adduct"],
        instrument=r["instrument_type"],
        collision_energy=r["collision_energy"],
        smiles=r["smiles"],
        ident=ident,
    )


# Caffeine [M+H]+ on one Orbitrap at increasing collision energy (MassSpecGym 1.5).
CAFFEINE_CE_SERIES = {
    15: "MassSpecGymID0026670",
    30: "MassSpecGymID0026671",
    45: "MassSpecGymID0026669",
    60: "MassSpecGymID0026673",
    75: "MassSpecGymID0026668",
    90: "MassSpecGymID0026672",
}


def cosine(a: Spectrum, b: Spectrum, tol: float = 0.01) -> float:
    """Greedy peak-matched cosine on sqrt intensities, the usual library-search score."""
    pairs = sorted(
        ((abs(x - y), i, j) for i, x in enumerate(a.mzs) for j, y in enumerate(b.mzs) if abs(x - y) <= tol)
    )
    used_a, used_b, dot = set(), set(), 0.0
    wa, wb = np.sqrt(a.ints), np.sqrt(b.ints)
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            dot += wa[i] * wb[j]
    return float(dot / (np.linalg.norm(wa) * np.linalg.norm(wb)))


class SpectrumPlot(VGroup):
    def __init__(
        self,
        mzs,
        ints,
        x_range=(0, 220, 20),
        width: float = 9.0,
        height: float = 3.2,
        color=BLUE,
        stroke_width: float = 4.0,
        mirror: bool = False,
        axis_labels: bool = True,
        tick_labels: bool = True,
    ) -> None:
        super().__init__()
        self.mirror = mirror
        self.color = color
        self.stroke = stroke_width
        y_range = (-1.05, 0, 0.5) if mirror else (0, 1.05, 0.5)
        self.axes = Axes(
            x_range=x_range,
            y_range=y_range,
            x_length=width,
            y_length=height,
            tips=False,
            axis_config={"color": GREY, "stroke_width": 2, "include_ticks": True, "tick_size": 0.05},
            x_axis_config={"include_numbers": False},
            y_axis_config={"include_ticks": False, "stroke_opacity": 0.0 if mirror else 1.0},
        )
        if tick_labels and not mirror:
            lo, hi, step = x_range
            nums = VGroup(
                *[
                    M(f"{v:g}", 18, GREY).next_to(self.axes.c2p(v, 0), DOWN, buff=0.12)
                    for v in np.arange(lo, hi + 1e-9, step)
                ]
            )
            self.axes.add(nums)
        if axis_labels and not mirror:
            xl = T("m/z", 22, GREY).next_to(self.axes.x_axis, DOWN, buff=0.45).align_to(self.axes.x_axis, RIGHT)
            yl = T("intensity", 22, GREY).rotate(np.pi / 2).next_to(self.axes.y_axis, LEFT, buff=0.15)
            self.axes.add(xl, yl)
        self.mzs = np.asarray(mzs, float)
        self.ints = np.asarray(ints, float)
        self.peaks = self._sticks(self.mzs, self.ints)
        self.add(self.axes, self.peaks)

    def _stick(self, mz: float, inten: float) -> Line:
        y = -inten if self.mirror else inten
        lo = self.axes.c2p(mz, 0)
        hi = self.axes.c2p(mz, y)
        if np.allclose(lo, hi):
            hi = lo + (DOWN if self.mirror else UP) * 1e-3
        # a zero-intensity stick (a morph placeholder) is invisible, so morphs fade it in or out
        return Line(lo, hi, color=self.color, stroke_width=self.stroke, stroke_opacity=1.0 if inten > 0 else 0.0)

    def _sticks(self, mzs, ints) -> VGroup:
        return VGroup(*[self._stick(m, i) for m, i in zip(mzs, ints)])

    # -- animations ---------------------------------------------------------------------
    def grow(self, lag: float = 0.08, **kw) -> AnimationGroup:
        edge = UP if self.mirror else DOWN
        return AnimationGroup(*[GrowFromEdge(p, edge) for p in self.peaks], lag_ratio=lag, **kw)

    def peak(self, mz: float) -> Line:
        """The stick drawn at this m/z (nearest on screen, tallest on a tie).

        Found by position rather than list index: after morph_to (or a Transform of the whole plot)
        manim pads self.peaks to the longer list, so index i no longer means the i-th m/z."""
        x = self.axes.c2p(mz, 0)[0]
        return min(self.peaks, key=lambda p: (round(abs(p.get_center()[0] - x), 3), -p.get_height()))

    def label_peak(self, mz: float, text: str | None = None, color=INK, size: float = 20):
        """FadeIn animation of an m/z tag above (below, if mirrored) the nearest peak.
        The tag is stored on self.tags so callers can fade it later."""
        stick = self.peak(mz)
        tag = M(text if text is not None else f"{self.mzs[np.argmin(np.abs(self.mzs - mz))]:.4f}", size, color)
        tag.next_to(stick, DOWN if self.mirror else UP, buff=0.08)
        self.tags = getattr(self, "tags", VGroup())
        self.tags.add(tag)
        self.add(tag)
        return FadeIn(tag, shift=0.1 * (DOWN if self.mirror else UP))

    def morph_to(self, mzs, ints, tol: float = 0.01, **kw) -> Transform:
        """Transform peaks to a new spectrum on the same axes.

        Peaks are matched by m/z (within tol): a shared peak rises or falls in place, a vanished one
        shrinks to zero where it stands, and a new one grows from zero at its own m/z. (A plain
        Transform between stick lists would pair them by index and slide sticks across the axis.)"""
        mzs, ints = np.asarray(mzs, float), np.asarray(ints, float)
        drawn = getattr(self, "_stick_mz", None)
        if drawn is None or len(drawn) != len(self.peaks):
            drawn = list(self.mzs) if len(self.mzs) == len(self.peaks) else [
                self.axes.p2c(pk.get_bottom())[0] for pk in self.peaks]
        free = set(range(len(mzs)))
        targets = []
        for i, m in enumerate(drawn):
            j = min(free, key=lambda k: abs(mzs[k] - m), default=None)
            if j is not None and abs(mzs[j] - m) <= tol:
                free.discard(j)
                drawn[i] = mzs[j]
                targets.append(self._stick(mzs[j], ints[j]))
            else:
                targets.append(self._stick(m, 0.0))
        for j in sorted(free):
            self.peaks.add(self._stick(mzs[j], 0.0))
            drawn.append(mzs[j])
            targets.append(self._stick(mzs[j], ints[j]))
        self._stick_mz = drawn
        self.mzs, self.ints = mzs, ints
        return Transform(self.peaks, VGroup(*targets), **kw)


__all__ = ["Spectrum", "SpectrumPlot", "load_msg", "cosine", "CAFFEINE_CE_SERIES"]
