"""Small data graphics that keep the series' look: bar charts and fingerprint bit grids.

    chart = Bars([8.34, 14.16], ["DiffMS", "FRIGID"], [GREY, PURPLE], y_max=20, fmt="{:.1f}%")
    self.play(chart.grow())                                    # bars rise from the baseline
    self.play(chart.set_values([2.30, 9.05]))                  # bars and value labels re-height
    img = bit_image(bits, color=PURPLE, size=2.0)              # a 4096-bit fingerprint as a 64x64 grid
"""

from __future__ import annotations

import numpy as np
from manim import (
    DOWN,
    LEFT,
    UP,
    AnimationGroup,
    Create,
    FadeIn,
    GrowFromEdge,
    ImageMobject,
    Line,
    Rectangle,
    Transform,
    VGroup,
)
from manim.constants import RESAMPLING_ALGORITHMS

from .style import BG, DIM, GREY, INK, M, T


class Bars(VGroup):
    """Vertical bars on a shared baseline, with value labels above and category labels below
    (`labels=None` for none, e.g. when pictures sit under the bars).

    `y_max` maps to `height`; values are drawn to scale, so a near-zero bar stays a sliver
    (pass `min_height` to keep it visible)."""

    def __init__(
        self,
        values,
        labels,
        colors,
        y_max: float,
        height: float = 3.0,
        bar_width: float = 0.8,
        gap: float = 0.5,
        fmt: str = "{:.2f}%",
        value_size: float = 22,
        label_size: float = 20,
        min_height: float = 0.02,
        fill_opacity: float = 0.85,
    ) -> None:
        super().__init__()
        self.y_max, self.h, self.fmt, self.min_h = y_max, height, fmt, min_height
        self.value_size = value_size
        n = len(values)
        span = n * bar_width + (n - 1) * gap
        self.baseline = Line(LEFT * (span / 2 + 0.25), -LEFT * (span / 2 + 0.25), color=GREY, stroke_width=2)
        self.xs = [-span / 2 + bar_width / 2 + k * (bar_width + gap) for k in range(n)]
        self.bar_width = bar_width
        self.bars = VGroup(*[self._bar(v, x, c, fill_opacity) for v, x, c in zip(values, self.xs, colors)])
        self.values = VGroup(*[self._value(v, b) for v, b in zip(values, self.bars)])
        self.labels = VGroup(
            *[T(lab, label_size, INK).next_to(self.baseline, DOWN, buff=0.15).set_x(x)
              for lab, x in zip(labels or [], self.xs)]
        )
        self.add(self.baseline, self.bars, self.values, self.labels)

    def _bar(self, v: float, x: float, color, opacity: float) -> Rectangle:
        h = max(self.min_h, self.h * v / self.y_max)
        r = Rectangle(width=self.bar_width, height=h, stroke_width=0, fill_color=color, fill_opacity=opacity)
        r.move_to([x, h / 2, 0])
        return r

    def _value(self, v: float, bar: Rectangle):
        color = bar.get_fill_color()
        return M(self.fmt.format(v), self.value_size, color).next_to(bar, UP, buff=0.1)

    def bar_top(self, k: int) -> np.ndarray:
        return self.bars[k].get_top()

    # -- animations ---------------------------------------------------------------------
    def grow(self, lag: float = 0.15, **kw) -> AnimationGroup:
        """Baseline and category labels appear, then bars rise from it with their values."""
        return AnimationGroup(
            AnimationGroup(Create(self.baseline), FadeIn(self.labels)),
            *[AnimationGroup(GrowFromEdge(b, DOWN), FadeIn(v, shift=0.1 * UP)) for b, v in zip(self.bars, self.values)],
            lag_ratio=lag,
            **kw,
        )

    def set_values(self, values, colors=None, **kw) -> AnimationGroup:
        """Re-height bars (and optionally recolour them); value labels follow."""
        anims = []
        for k, v in enumerate(values):
            old = self.bars[k]
            c = colors[k] if colors is not None else old.get_fill_color()
            new = self._bar(v, old.get_x(), c, old.get_fill_opacity())
            new.align_to(old, DOWN)
            anims.append(Transform(old, new))
            lab = M(self.fmt.format(v), self.value_size, c).next_to(new, UP, buff=0.1)
            anims.append(Transform(self.values[k], lab))
        return AnimationGroup(*anims, **kw)


def bit_image(bits, color=INK, size: float = 2.0, side: int = 64, probs=None, off=DIM) -> ImageMobject:
    """A fingerprint as a side x side grid of pixels (4096 bits -> 64 x 64).

    `bits` is a 0/1 array; `probs` (0-1), if given, sets each pixel's brightness instead, which draws a
    predicted fingerprint as a soft posterior (raised to 0.7, so middling probabilities stay visible).
    Off bits are kept dark so the few on bits carry the picture. Pixels are nearest-neighbour scaled so
    bits stay crisp."""
    vals = np.asarray(probs if probs is not None else bits, float).reshape(side, side)
    if probs is not None:
        vals = np.clip(vals, 0, 1) ** 0.7
    on = np.array(color.to_rgb()) * 255
    lo = np.array(off.to_rgb()) * 255 * 0.4
    bg = np.array(BG.to_rgb()) * 255
    rgb = lo[None, None] + vals[..., None] * (on - lo)[None, None]
    # a 1-pixel dark gutter between bits reads as a grid at small sizes
    k = 4
    big = np.repeat(np.repeat(rgb, k, 0), k, 1)
    big[k - 1 :: k, :, :] = bg
    big[:, k - 1 :: k, :] = bg
    img = ImageMobject(np.dstack([big, np.full(big.shape[:2], 255)]).astype(np.uint8))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.height = size
    return img


__all__ = ["Bars", "bit_image"]
