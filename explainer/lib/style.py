"""Palette, type and small recurring visual devices.

Colour carries meaning across every episode, so a viewer learns it once:
spectra and peaks are BLUE, molecules and structures GREEN, the true answer GOLD,
wrong answers RED, learned models PURPLE, databases and libraries TEAL.
"""

from __future__ import annotations

from manim import DOWN, LEFT, RIGHT, UL, Arrow, Line, ManimColor, RoundedRectangle, Text, VGroup, config

BG = ManimColor("#0F1117")
config.background_color = BG

# 3Blue1Brown-adjacent hues, assigned by meaning
BLUE = ManimColor("#58C4DD")  # spectra, peaks, measurement
GREEN = ManimColor("#83C167")  # molecules, structures
GOLD = ManimColor("#F0AC5F")  # the truth / the correct answer
RED = ManimColor("#FC6255")  # wrong, rivals, decoys, leakage
PURPLE = ManimColor("#A98BD8")  # learned models
TEAL = ManimColor("#5CD0B3")  # databases, libraries, reference data
YELLOW = ManimColor("#F4D345")  # emphasis, the thing to look at now
GREY = ManimColor("#8A8F98")
DIM = ManimColor("#4A4F58")
INK = ManimColor("#ECEFF4")  # body text

ELEMENT = {
    "C": INK,
    "H": GREY,
    "N": ManimColor("#6FA8FF"),
    "O": ManimColor("#FF6B6B"),
    "S": ManimColor("#F4D345"),
    "P": ManimColor("#F0AC5F"),
    "F": ManimColor("#7FE0A0"),
    "Cl": ManimColor("#7FE0A0"),
    "Br": ManimColor("#C0703C"),
    "Na": ManimColor("#B08CFF"),
}

SANS = "Fira Sans"
MONO = "DejaVu Sans Mono"


def T(text: str, size: float = 32, color=INK, weight: str = "NORMAL", **kw) -> Text:
    """Body text. Sizes: 56 title, 40 heading, 32 body, 24 label, 18 footnote."""
    return Text(text, font=SANS, font_size=size, color=color, weight=weight, **kw)


def M(text: str, size: float = 28, color=INK, **kw) -> Text:
    """Monospace: SMILES, InChIKeys, m/z values, code."""
    return Text(text, font=MONO, font_size=size, color=color, **kw)


def heading(text: str, color=INK) -> Text:
    """Top-left section label that stays on screen while a section runs."""
    return T(text, 30, color, weight="MEDIUM").to_corner(UL, buff=0.45)


def title_card(number: int | str, title: str, subtitle: str = "") -> VGroup:
    num = T(f"Part {number}", 30, GREY)
    head = T(title, 60, INK, weight="MEDIUM")
    group = VGroup(num, head)
    if subtitle:
        group.add(T(subtitle, 30, GREY))
    group.arrange(DOWN, buff=0.35)
    rule = Line(LEFT * 3, RIGHT * 3, color=DIM, stroke_width=2).next_to(head, DOWN, buff=0.2)
    group.add(rule)
    return group


def term_card(term: str, definition: str, color=YELLOW, width: float = 6.2) -> VGroup:
    """A glossary moment: the term in colour over a one-line plain definition."""
    t = T(term, 34, color, weight="MEDIUM")
    d = T(definition, 24, INK, line_spacing=0.9)
    if d.width > width:
        d.scale_to_fit_width(width)
    body = VGroup(t, d).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=body.width + 0.6,
        height=body.height + 0.45,
        stroke_color=color,
        stroke_width=2,
        fill_color=BG,
        fill_opacity=0.92,
    )
    body.move_to(box)
    return VGroup(box, body)


def footnote(text: str) -> Text:
    """Bottom-edge source or caveat line."""
    return T(text, 18, GREY).to_edge(DOWN, buff=0.25)


def flow_arrow(a, b, color=GREY, buff: float = 0.15) -> Arrow:
    return Arrow(a.get_right(), b.get_left(), buff=buff, color=color, stroke_width=3,
                 max_tip_length_to_length_ratio=0.12)


def boxed(mob, color=GREY, pad: float = 0.25, opacity: float = 0.0) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.12,
        width=mob.width + 2 * pad,
        height=mob.height + 2 * pad,
        stroke_color=color,
        stroke_width=2,
        fill_color=color,
        fill_opacity=opacity,
    ).move_to(mob)
    return VGroup(box, mob)


def chip(text: str, color=GREY, size: float = 22) -> VGroup:
    """Small pill label, e.g. a model name on a pipeline diagram."""
    return boxed(T(text, size, color), color=color, pad=0.12, opacity=0.08)


__all__ = [
    "BG", "BLUE", "GREEN", "GOLD", "RED", "PURPLE", "TEAL", "YELLOW", "GREY", "DIM", "INK",
    "ELEMENT", "SANS", "MONO", "T", "M", "heading", "title_card", "term_card", "footnote",
    "flow_arrow", "boxed", "chip",
]
