"""Part 2: how a mass spectrometer weighs a molecule.

Caffeine is the running character: it is ionised, raced, weighed to the fourth decimal, compared
with isomers, broken in a collision cell (its pieces fly to their peaks on a real MassSpecGym
spectrum), hit harder and harder, and finally written out as the lists a model actually reads.

Numbers: atom masses and every m/z are computed here (lib.mol.formula_mass / monoisotopic), the
spectra are bundled MassSpecGym rows (data/README.md; the caffeine ladder is Orbitrap NCE %, not eV),
and the 901/6 rival count and the 20-vs-60 eV cosines are from artifacts/explainer/factsheet.md and
docs/papers/enveda-180.md.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from lib.mol import CAFFEINE, PROTON, Molecule, formula_mass, monoisotopic  # noqa: E402
from lib.spectrum import CAFFEINE_CE_SERIES, SpectrumPlot, cosine, load_msg  # noqa: E402
from lib.style import (  # noqa: E402
    BG, BLUE, DIM, ELEMENT, GOLD, GREEN, GREY, INK, PURPLE, RED, SANS, TEAL, YELLOW,
    M, T, footnote, heading, term_card, title_card,
)
from lib.voice import VoiceScene  # noqa: E402

# --- chemistry used on screen (computed, never typed) -------------------------------------------
CAF_NEUTRAL = formula_mass("C8H10N4O2")  # 194.080376
CAF_MH = CAF_NEUTRAL + PROTON  # 195.087652
CAF_NA = CAF_NEUTRAL + formula_mass("Na") - 0.00054858  # 217.069596
MIC = formula_mass("C2H3NO")  # methyl isocyanate, 57.021464
CO = formula_mass("CO")  # 27.994915
FRAG138 = CAF_MH - MIC
FRAG110 = FRAG138 - CO

# Same nominal mass (194), different exact mass: real, named compounds (checked with RDKit).
RIVALS_194 = [
    ("ferulic acid", "C10H10O4", "COc1cc(/C=C/C(=O)O)ccc1O"),
    ("methyl glucoside", "C7H14O6", "CO[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O"),
    ("caffeine", "C8H10N4O2", CAFFEINE),
    ("butylparaben", "C11H14O3", "CCCCOC(=O)c1ccc(O)cc1"),
    ("hexylresorcinol", "C12H18O2", "CCCCCCc1ccc(O)cc1O"),
]
SULFUR_RIVAL = "C8H18OS2"  # 2.4 ppm from caffeine: inside a 5 ppm window

# Isomers of C8H10N4O2 (distinct InChIKey-14s): caffeine 1,3,7-, isocaffeine 1,3,9-, and 1,3,8-trimethylxanthine.
ISOCAFFEINE = "Cn1c(=O)c2ncn(C)c2n(C)c1=O"
TMX_138 = "Cc1nc2n(C)c(=O)n(C)c(=O)c2[nH]1"

# [M+H]+ isotope envelopes (M, M+1, M+2 as % of M), convolved from IUPAC natural abundances.
ISO_CAF = (100.0, 10.3, 0.9)
ISO_SULF = (100.0, 10.5, 9.7)

# Atom ids in Molecule(CAFFEINE) (SMILES order): methyl isocyanate leaves with N1-CH3 and C2=O,
# then CO leaves from C6=O. The proton sits on N9 (atom 6).
MIC_IDS = [0, 1, 12, 13]
CO_IDS = [2, 3]
CORE_IDS = [4, 5, 6, 7, 8, 9, 10, 11]
PROTON_SITE = 6
NCE_TO_EV = CAF_MH / 500  # Orbitrap normalised collision energy (%) to eV for this precursor


def formula(text: str, size: float = 30, color=INK) -> MarkupText:
    """'C8H10N4O2' with subscript counts."""
    return MarkupText(re.sub(r"(\d+)", r"<sub>\1</sub>", text), font=SANS, font_size=size, color=color)


def proton_dot(radius: float = 0.13) -> VGroup:
    disc = Circle(radius=radius, color=YELLOW, fill_color=YELLOW, fill_opacity=1, stroke_width=0)
    plus = T("+", 22 * radius / 0.13, BG, weight="BOLD").move_to(disc)
    return VGroup(disc, plus)


def stick_plot(peaks, x_range, width, height, color=BLUE, **kw) -> SpectrumPlot:
    mzs, ints = zip(*peaks)
    return SpectrumPlot(list(mzs), list(ints), x_range=x_range, width=width, height=height, color=color, **kw)


def jiggle(dot: Dot, home, rng, amp: float = 0.14) -> Dot:
    """A gas molecule that rattles around a fixed home point (bounded, unlike a free random walk)."""
    dot.home, dot.clock = np.asarray(home, float), 0.0
    dot.freq, dot.phase = rng.uniform(2.5, 5.0, 2), rng.uniform(0, TAU, 2)

    def step(m, dt):
        m.clock += dt
        m.move_to(m.home + amp * np.array([*np.sin(m.freq * m.clock + m.phase), 0.0]))

    dot.add_updater(step)
    return dot


class Spectrometry(VoiceScene):
    def construct(self):
        self.cold_open()
        self.ionise()
        self.race()
        self.exact_mass()
        self.isotopes()
        self.isomers()
        self.tandem()
        self.collision_energy()
        self.instruments()
        self.as_data()

    # ------------------------------------------------------------------------------------------
    def cold_open(self):
        s = load_msg(CAFFEINE_CE_SERIES[60])
        plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 20), width=9, height=3.6).move_to(DOWN * 0.3)
        with self.narrate("This is a real measurement of one molecule: a dozen thin lines.") as vo:
            self.play(Create(plot.axes), run_time=vo.left(0.3))
            self.play(plot.grow(lag=0.12), run_time=vo.left())
        q = T("?", 120, YELLOW).move_to(UP * 2.2 + RIGHT * 3.5)
        with self.narrate(
            "Every line is a weight. By the end you'll be able to read it, and see why reading it is still hard."
        ) as vo:
            self.play(plot.peaks.animate.set_color(YELLOW), rate_func=there_and_back, run_time=vo.left(0.4))
            self.play(FadeIn(q, scale=0.6), run_time=vo.left())
        card = title_card(2, "How a mass spectrometer weighs a molecule")
        if card.width > 12.5:
            card.scale_to_fit_width(12.5)
        self.play(FadeOut(plot), FadeOut(q), run_time=0.6)
        self.play(FadeIn(card), run_time=0.8)
        self.wait(1.1)
        self.play(FadeOut(card), run_time=0.6)

        rainbow = Rectangle(width=5, height=0.9, stroke_width=0).set_fill(
            [ManimColor("#7B3FE4"), BLUE, GREEN, YELLOW, GOLD, RED], opacity=0.9
        ).set_sheen_direction(RIGHT)
        rainbow_lab = T("spectroscopy: light, split by colour", 26, GREY).next_to(rainbow, DOWN, buff=0.25)
        light = VGroup(rainbow, rainbow_lab).move_to(LEFT * 3.4 + UP * 0.3)
        mini = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 40), width=4.6, height=1.6,
                            axis_labels=False, tick_labels=False)
        mini_lab = T("mass spectrometry: ions, sorted by weight", 26, BLUE).next_to(mini, DOWN, buff=0.25)
        mass = VGroup(mini, mini_lab).move_to(RIGHT * 3.4 + UP * 0.3)
        cross = Line(rainbow.get_corner(DL) + DL * 0.15, rainbow.get_corner(UR) + UR * 0.15, color=RED, stroke_width=6)
        with self.narrate(
            "You may hear spectroscopy, but there's no light here. Mass spectrometry weighs molecules, by turning "
            "them into ions and weighing those."
        ) as vo:
            self.play(FadeIn(light), run_time=vo.left(0.15))
            self.play(Create(cross), light.animate.set_opacity(0.35), run_time=vo.left(0.3))
            self.play(FadeIn(mass, shift=LEFT * 0.3), run_time=vo.left())
        self.play(FadeOut(VGroup(light, cross, mass)), run_time=0.6)

    # ------------------------------------------------------------------------------------------
    def ionise(self):
        head = heading("Giving a molecule a charge")
        caf = Molecule(CAFFEINE, bond_length=0.6)
        name = T("caffeine", 30, GREEN)
        form = formula("C8H10N4O2", 32)
        VGroup(name, form).arrange(DOWN, buff=0.15).next_to(caf, DOWN, buff=0.45)
        with self.narrate("Our running character is caffeine: eight carbons, ten hydrogens, four nitrogens, two oxygens.") as vo:
            self.play(FadeIn(head), Create(caf.bonds), FadeIn(caf.labels), run_time=vo.left(0.4))
            self.play(Write(name), FadeIn(form, shift=UP * 0.2), run_time=vo.left())
        self.caf = caf

        plus = VGroup(*[T("+", 34, RED).move_to(LEFT * 4.6 + UP * y) for y in np.linspace(-2, 2, 5)])
        minus = VGroup(*[T("−", 34, BLUE).move_to(RIGHT * 4.6 + UP * y) for y in np.linspace(-2, 2, 5)])
        plate_l = Line(UP * 2.5, DOWN * 2.5, color=RED, stroke_width=6).move_to(LEFT * 5.1)
        plate_r = Line(UP * 2.5, DOWN * 2.5, color=BLUE, stroke_width=6).move_to(RIGHT * 5.1)
        field = VGroup(*[
            Arrow(LEFT * 3.6 + UP * y, RIGHT * 3.6 + UP * y, color=DIM, stroke_width=2, buff=0,
                  max_tip_length_to_length_ratio=0.03)
            for y in (2.3,)
        ])
        plates = VGroup(plate_l, plate_r, plus, minus, field)
        with self.narrate(
            "A spectrometer steers molecules with electric fields, and a neutral molecule doesn't feel them. So first "
            "it needs a charge."
        ) as vo:
            self.play(FadeIn(plates), run_time=vo.left(0.4))
            self.play(Wiggle(VGroup(caf, name, form), scale_value=1.03, rotation_angle=0.02 * TAU), run_time=vo.left())

        # electrospray: caffeine rides a droplet off a charged needle, the droplet evaporates away
        needle = Polygon(LEFT * 6.9 + UP * 0.25, LEFT * 5.0, LEFT * 6.9 + DOWN * 0.25, color=GREY,
                         fill_color=GREY, fill_opacity=0.6, stroke_width=2)
        needle_lab = T("charged needle", 22, GREY).next_to(needle, DOWN, buff=0.3).shift(RIGHT * 0.3)
        rng = np.random.default_rng(2)
        mist = VGroup(*[
            Circle(radius=r, color=BLUE, stroke_width=2, fill_color=BLUE, fill_opacity=0.15).move_to(
                LEFT * 4.6 + RIGHT * x + UP * y)
            for x, y, r in zip(rng.uniform(0.2, 3.2, 14), rng.uniform(-1.6, 1.6, 14), rng.uniform(0.08, 0.2, 14))
        ])
        mist.set_opacity(0)
        drop = Circle(radius=1.0, color=BLUE, stroke_width=3, fill_color=BLUE, fill_opacity=0.15).move_to(LEFT * 3.2)
        p = proton_dot(0.13).scale(0.32)
        with self.narrate(
            "The usual trick is electrospray: a charged needle sprays a mist of droplets, which shrink until single "
            "molecules escape with a spare charge."
        ) as vo:
            self.play(FadeOut(plates), FadeOut(name), FadeOut(form), run_time=0.5)
            self.play(FadeIn(needle), FadeIn(needle_lab), caf.animate.scale(0.32).move_to(LEFT * 3.2),
                      FadeIn(drop), run_time=vo.left(0.2))
            self.play(LaggedStart(*[m.animate.set_opacity(1).set_fill(opacity=0.15).shift(RIGHT * 1.5)
                                    for m in mist], lag_ratio=0.08), run_time=vo.left(0.45))
            site = caf.atom_pos(PROTON_SITE)
            p.move_to(drop.get_top() + DOWN * 0.15)
            self.add(p)
            self.play(drop.animate.scale(0.45), FadeOut(mist, shift=RIGHT * 1.5), run_time=vo.left(0.45))
            self.play(FadeOut(drop, scale=0.4), p.animate.move_to(site + (site - caf.get_center()) * 0.4),
                      run_time=vo.left())
        self.proton = p
        ion = VGroup(caf, p)
        mh = T("[M+H]+", 40, YELLOW)
        with self.narrate("Usually that charge is a proton stuck on: M plus H.") as vo:
            self.play(FadeOut(needle), FadeOut(needle_lab), ion.animate.scale(1 / 0.32).move_to(LEFT * 3 + UP * 0.2),
                      run_time=vo.left(0.45))
            mh.next_to(ion, DOWN, buff=0.5)
            self.play(Indicate(p, color=YELLOW, scale_factor=1.6), Write(mh), run_time=vo.left())

        spec = [
            (T("[M+H]+", 30, YELLOW), T("+ proton", 24, GREY), M(f"{CAF_MH:.4f}", 28, BLUE)),
            (T("[M+Na]+", 30, ELEMENT["Na"]), T("+ sodium", 24, GREY), M(f"{CAF_NA:.4f}", 28, BLUE)),
            (T("[M-H]-", 30, GREY), T("− proton, negative mode", 24, GREY), M("—", 28, GREY)),
        ]
        x0 = -0.6
        rows = VGroup()
        for i, (a, b, c) in enumerate(spec):
            y = 1.0 - 0.75 * i
            a.move_to([x0, y, 0], aligned_edge=LEFT)
            b.move_to([x0 + 1.9, y, 0], aligned_edge=LEFT)
            c.move_to([x0 + 6.9, y, 0], aligned_edge=RIGHT)
            rows.add(VGroup(a, b, c))
        with self.narrate(
            "Sometimes it's sodium instead. In negative mode, molecules with an acidic hydrogen lose a proton: M minus "
            "H. Caffeine has none to give, so we stay positive.",
        ) as vo:
            self.play(TransformFromCopy(mh, rows[0][0]), FadeIn(rows[0][1:]), run_time=vo.left(0.12))
            self.play(FadeIn(rows[1]), run_time=vo.left(0.2))
            self.play(FadeIn(rows[2]), run_time=vo.left(0.5))
            self.play(rows[2].animate.set_opacity(0.35), run_time=vo.left())
        card = term_card("adduct", "how the molecule got its charge: + proton, + sodium, − proton").to_edge(DOWN, buff=0.4)
        mz_card = term_card("m/z", "mass divided by charge; with a single charge, it is just the mass").to_edge(DOWN, buff=0.4)
        with self.narrate(
            "How it got its charge is called the adduct. And what the machine measures is mass over charge, m/z: with "
            "one charge, simply the mass, in daltons."
        ) as vo:
            self.play(FadeIn(card, shift=UP * 0.2), run_time=vo.left(0.3))
            self.play(FadeTransform(card, mz_card), run_time=vo.left(0.4))
            self.play(Indicate(VGroup(rows[0][2], rows[1][2]), color=YELLOW), run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(VGroup(rows, mz_card, mh, head)), run_time=0.6)
        self.ion = ion

    # ------------------------------------------------------------------------------------------
    def race(self):
        head = heading("Weighing by racing")
        ion = self.ion
        tube = RoundedRectangle(corner_radius=0.3, width=11, height=1.6, color=GREY, stroke_width=2).move_to(UP * 1.4)
        det = Line(UP * 0.8, DOWN * 0.8, color=YELLOW, stroke_width=8).move_to(tube.get_right() + LEFT * 0.25)
        det_lab = T("detector", 22, YELLOW).next_to(det, UP, buff=0.12)
        kick = T("same push", 22, GREY).next_to(tube, UP, buff=0.12).align_to(tube, LEFT).shift(RIGHT * 0.3)
        x0, x1 = tube.get_left()[0] + 0.5, det.get_x() - 0.15
        y_tube = tube.get_y()
        masses = [110.0, CAF_MH, 290.0]
        heights = [0.55, 1.0, 0.35]
        lanes = [0.45, 0.0, -0.45]
        others = [
            Dot(radius=0.1, color=GREEN).move_to([x0, y_tube + lanes[0], 0]),
            Dot(radius=0.2, color=GREEN).move_to([x0, y_tube + lanes[2], 0]),
        ]
        with self.narrate("To weigh something this small, give every ion the same push, and time a race.") as vo:
            self.play(FadeIn(head), Create(tube), FadeIn(det), FadeIn(det_lab), run_time=vo.left(0.3))
            self.play(ion.animate.scale(0.22).move_to([x0, y_tube, 0]), FadeIn(others[0]), FadeIn(others[1]),
                      FadeIn(kick), run_time=vo.left())
        racers = [others[0], ion, others[1]]
        t_arr = [np.sqrt(m / masses[-1]) for m in masses]  # time of flight grows as sqrt(m/z)

        taxis = Axes(x_range=(0, 1.1, 0.1), y_range=(0, 1.1, 0.5), x_length=10, y_length=2.0, tips=False,
                     axis_config={"color": GREY, "stroke_width": 2, "include_ticks": False},
                     y_axis_config={"stroke_opacity": 0}).move_to(DOWN * 1.9)
        tlab = T("arrival time", 22, GREY).next_to(taxis.x_axis, DOWN, buff=0.2).align_to(taxis.x_axis, RIGHT)
        clock = ValueTracker(0.0)
        for r, ta, lane in zip(racers, t_arr, lanes):
            r.add_updater(lambda m, ta=ta, lane=lane: m.move_to(
                [x0 + (x1 - x0) * min(clock.get_value() / ta, 1.0), y_tube + lane, 0]))

        def stick(ta, h, col):
            def make():
                grow = np.clip((clock.get_value() - ta) / 0.06, 0, 1) * h
                lo = taxis.c2p(ta, 0)
                return Line(lo, taxis.c2p(ta, max(grow, 1e-3)), color=col, stroke_width=5,
                            stroke_opacity=1 if grow > 0 else 0)
            return always_redraw(make)

        sticks = [stick(ta, h, BLUE) for ta, h in zip(t_arr, heights)]
        with self.narrate("Light ions fly faster and arrive first; heavier ones arrive later.") as vo:
            self.play(Create(taxis), FadeIn(tlab), run_time=vo.left(0.15))
            self.add(*sticks)
            self.play(clock.animate.set_value(1.08), rate_func=linear, run_time=vo.left())
        for r in racers:
            r.clear_updaters()
        fixed = [Line(taxis.c2p(ta, 0), taxis.c2p(ta, h), color=BLUE, stroke_width=5) for ta, h in zip(t_arr, heights)]
        self.remove(*sticks)
        self.add(*fixed)

        maxis = SpectrumPlot([150], [0], x_range=(0, 300, 50), width=10, height=2.0).axes
        maxis.shift(taxis.c2p(0, 0) - maxis.c2p(0, 0))
        new_sticks = [Line(maxis.c2p(m, 0), maxis.c2p(m, h), color=BLUE, stroke_width=5) for m, h in zip(masses, heights)]
        tags = VGroup(*[M(f"{m:.0f}" if i != 1 else f"{m:.4f}", 20, INK if i != 1 else GREEN).next_to(s, UP, buff=0.08)
                        for i, (m, s) in enumerate(zip(masses, new_sticks))])
        with self.narrate(
            "Flight time grows with the square root of m/z, so the clock is really a scale. Each arrival becomes a "
            "line, as tall as the number of ions that arrived: a mass spectrum."
        ) as vo:
            self.play(Indicate(tlab), run_time=vo.left(0.2))
            self.play(FadeOut(VGroup(taxis, tlab)), FadeIn(maxis),
                      *[Transform(f, n) for f, n in zip(fixed, new_sticks)], run_time=vo.left(0.35))
            self.play(FadeIn(tags), run_time=vo.left(0.4))
            self.play(*[f.animate.set_color(YELLOW) for f in fixed], rate_func=there_and_back, run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(VGroup(tube, det, det_lab, kick, others[0], others[1], maxis, tags, *fixed, head)),
                  ion.animate.scale(1 / 0.22).move_to(LEFT * 4.6 + UP * 0.9), run_time=1)

    # ------------------------------------------------------------------------------------------
    def exact_mass(self):
        head = heading("Weighing to the fourth decimal")
        ion, p = self.ion, self.proton
        form = formula("C8H10N4O2", 30).next_to(ion, DOWN, buff=0.35)
        elems = [("C", 8, 12.0), ("H", 10, formula_mass("H")), ("N", 4, formula_mass("N")), ("O", 2, formula_mass("O"))]
        rows = VGroup()
        for sym, n, m in elems:
            rows.add(VGroup(
                T(sym, 34, ELEMENT[sym] if sym != "H" else INK, weight="MEDIUM"),
                M(f"{m:.6f}", 30),
                M(f"× {n}", 30, GREY),
                M(f"= {n * m:.6f}", 30, GREY),
            ))
        for i, r in enumerate(rows):
            y = -0.62 * i
            r[0].move_to([0, y, 0], aligned_edge=LEFT)
            r[1].move_to([0.8, y, 0], aligned_edge=LEFT)
            r[2].move_to([3.5, y, 0], aligned_edge=LEFT)
            r[3].move_to([7.4, y, 0], aligned_edge=RIGHT)
        table = rows
        table.move_to(RIGHT * 2.2 + UP * 1.0)
        rule = Line(LEFT, RIGHT, color=GREY, stroke_width=2).set_width(3.6).next_to(table, DOWN, buff=0.2).align_to(table, RIGHT)
        total = M(f"{CAF_NEUTRAL:.6f}", 34, GREEN).next_to(rule, DOWN, buff=0.2).align_to(table, RIGHT)
        with self.narrate(
            "First surprise: atoms don't weigh whole numbers. Carbon-12 is exactly twelve, by definition; hydrogen is "
            "a little heavy, and oxygen a little light.",
            spoken="First surprise: atoms don't weigh whole numbers. Carbon twelve is exactly twelve, by definition; "
            "hydrogen is a little heavy, and oxygen a little light.",
        ) as vo:
            self.play(FadeIn(head), Write(form), run_time=vo.left(0.15))
            self.play(LaggedStart(*[FadeIn(r[:2], shift=RIGHT * 0.2) for r in table], lag_ratio=0.2), run_time=vo.left(0.3))
            self.play(Indicate(table[0][1], color=YELLOW), run_time=vo.left(0.4))
            self.play(Indicate(table[1][1], color=YELLOW), run_time=vo.left(0.5))
            self.play(Indicate(table[3][1], color=YELLOW), run_time=vo.left())
        plus_p = M(f"+ {PROTON:.6f}", 30, YELLOW).next_to(total, DOWN, buff=0.25).align_to(total, RIGHT)
        ion_mz = M(f"{CAF_MH:.4f}", 34, BLUE).next_to(plus_p, DOWN, buff=0.25).align_to(total, RIGHT)
        ion_lab = T("[M+H]+", 26, YELLOW).next_to(ion_mz, LEFT, buff=0.4)
        with self.narrate(
            f"Add up caffeine's atoms, the most common isotope of each: {CAF_NEUTRAL:.4f} daltons. Add the proton: "
            f"{CAF_MH:.4f}, right where the intact ion sat in that first plot.",
            spoken="Add up caffeine's atoms, the most common isotope of each: one ninety-four point oh eight oh four "
            "daltons. Add the proton: one ninety-five point oh eight seven seven, right where the intact ion sat in "
            "that first plot.",
        ) as vo:
            self.play(LaggedStart(*[FadeIn(r[2:]) for r in table], lag_ratio=0.2), run_time=vo.left(0.25))
            self.play(Create(rule), Write(total), run_time=vo.left(0.35))
            self.play(Indicate(p, color=YELLOW, scale_factor=1.8), FadeIn(plus_p), run_time=vo.left(0.4))
            self.play(Write(ion_mz), FadeIn(ion_lab), run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(VGroup(table, rule, total, plus_p, ion_lab)), ion_mz.animate.next_to(form, DOWN, buff=0.25),
                  run_time=0.8)

        # five molecules that all weigh 194
        cards = VGroup()
        for name, f, _ in RIVALS_194:
            col = GOLD if name == "caffeine" else INK
            cards.add(VGroup(T(name, 22, col), formula(f, 24, col), M("194", 30, col)).arrange(DOWN, buff=0.15))
        cards.arrange(RIGHT, buff=0.5).move_to(UP * 1.0)
        exact = [monoisotopic(smi) for _, _, smi in RIVALS_194]
        with self.narrate(
            "Rounded off, caffeine weighs 194. So do ferulic acid, methyl glucoside, butylparaben and hexylresorcinol.",
            spoken="Rounded off, caffeine weighs a hundred and ninety-four. So do ferulic acid, methyl glucoside, "
            "butylparaben and hexylresorcinol.",
        ) as vo:
            self.play(FadeOut(VGroup(ion, form)), ReplacementTransform(ion_mz, cards[2]), run_time=vo.left(0.3))
            self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for i, c in enumerate(cards) if i != 2],
                                  lag_ratio=0.25), run_time=vo.left())
        decs = [M(f"{m:.4f}", 26, GOLD if i == 2 else INK).move_to(c[2]) for i, (m, c) in enumerate(zip(exact, cards))]
        lo, hi = 194.04, 194.14
        line = NumberLine(x_range=(lo, hi, 0.02), length=11.6, color=GREY, include_numbers=False,
                          tick_size=0.06, stroke_width=2).move_to(DOWN * 1.2)
        nums = VGroup(*[M(f"{v:.2f}", 18, GREY).next_to(line.n2p(v), DOWN, buff=0.15)
                        for v in np.arange(lo, hi + 1e-9, 0.02)])
        dots = VGroup(*[Dot(line.n2p(m), radius=0.07, color=GOLD if i == 2 else INK) for i, m in enumerate(exact)])
        drops = VGroup(*[DashedLine(c[2].get_bottom() + DOWN * 0.08, d.get_center(), color=DIM, stroke_width=1.5,
                                    dash_length=0.06) for c, d in zip(cards, dots)])
        with self.narrate("But at the fourth decimal, they come apart.") as vo:
            self.play(*[Transform(c[2], d) for c, d in zip(cards, decs)], run_time=vo.left(0.4))
            self.play(Create(line), FadeIn(nums), run_time=vo.left(0.3))
            self.play(LaggedStart(*[AnimationGroup(Create(dl), FadeIn(d, scale=2)) for dl, d in zip(drops, dots)],
                                  lag_ratio=0.15), run_time=vo.left())
        self.wait(0.3)

        # zoom on the crowded pair: caffeine and methyl glucoside
        coarse = VGroup(line, nums, dots)
        lift = UP * 2.1
        zlo, zhi = 194.0770, 194.0830
        zone = Rectangle(width=line.n2p(zhi)[0] - line.n2p(zlo)[0], height=0.35, color=YELLOW, stroke_width=2) \
            .move_to(line.n2p((zlo + zhi) / 2) + lift)
        zline = NumberLine(x_range=(zlo, zhi, 0.001), length=11.6, color=GREY, include_numbers=False,
                           tick_size=0.06, stroke_width=2).move_to(DOWN * 1.5)
        znums = VGroup(*[M(f"{v:.3f}", 18, GREY).next_to(zline.n2p(v), DOWN, buff=0.15)
                         for v in np.arange(zlo, zhi + 1e-9, 0.001)])
        legs = VGroup(DashedLine(zone.get_corner(DL), zline.get_left(), color=YELLOW, stroke_width=1.5),
                      DashedLine(zone.get_corner(DR), zline.get_right(), color=YELLOW, stroke_width=1.5))
        tol = 5e-6 * CAF_NEUTRAL
        window = Rectangle(width=zline.n2p(CAF_NEUTRAL + tol)[0] - zline.n2p(CAF_NEUTRAL - tol)[0], height=0.7,
                           stroke_width=0, fill_color=YELLOW, fill_opacity=0.18).move_to(zline.n2p(CAF_NEUTRAL))
        win_lab = T("± 5 ppm", 22, YELLOW).next_to(window, UP, buff=0.08)
        zcaf = Dot(zline.n2p(CAF_NEUTRAL), radius=0.08, color=GOLD)
        zglu = Dot(zline.n2p(exact[1]), radius=0.08, color=INK)
        zglu_lab = T("methyl glucoside", 20, INK).next_to(zglu, UP, buff=0.12)
        ppm_glu = (CAF_NEUTRAL - exact[1]) / CAF_NEUTRAL * 1e6
        with self.narrate(
            f"Modern instruments measure within a few parts per million: five ppm of 195 is a thousandth of a dalton. "
            f"Even the closest rival, methyl glucoside, sits {ppm_glu:.0f} ppm away, outside the window.",
            spoken="Modern instruments measure within a few parts per million: five ppm of a hundred and ninety-five "
            "is a thousandth of a dalton. Even the closest rival, methyl glucoside, sits seven ppm away, outside the "
            "window.",
        ) as vo:
            self.play(FadeOut(VGroup(cards, drops)), coarse.animate.shift(lift), run_time=vo.left(0.12))
            self.play(Create(zone), run_time=vo.left(0.08))
            self.play(Create(legs), Create(zline), FadeIn(znums), TransformFromCopy(dots[2], zcaf),
                      TransformFromCopy(dots[1], zglu), FadeIn(zglu_lab), run_time=vo.left(0.3))
            self.play(GrowFromCenter(window), FadeIn(win_lab), run_time=vo.left(0.5))
            self.play(zglu.animate.set_color(RED), zglu_lab.animate.set_color(RED), run_time=vo.left())
        sul_m = formula_mass(SULFUR_RIVAL)
        zsul = Dot(zline.n2p(sul_m), radius=0.08, color=RED)
        zsul_lab = formula(SULFUR_RIVAL, 22, RED).next_to(window, UP, buff=0.75).shift(LEFT * 1.1)
        zsul_ptr = Line(zsul_lab.get_bottom(), zsul.get_center(), color=RED, stroke_width=1.5, buff=0.08)
        with self.narrate(
            "For a molecule this small, mass almost pins down the formula. Almost: allow sulfur, and one stranger fits "
            "inside, just two ppm off.",
        ) as vo:
            self.play(Indicate(zcaf, color=GOLD, scale_factor=1.8), run_time=vo.left(0.4))
            self.play(FadeIn(zsul, scale=2), Create(zsul_ptr), FadeIn(zsul_lab), run_time=vo.left())
        self.wait(0.4)
        self.play(FadeOut(VGroup(coarse, zone, legs, zline, znums, window, win_lab, zcaf, zglu, zglu_lab,
                                 zsul, zsul_ptr, head)),
                  zsul_lab.animate.move_to(RIGHT * 3.3 + UP * 2.4), run_time=0.8)
        self.sul_lab = zsul_lab

    # ------------------------------------------------------------------------------------------
    def isotopes(self):
        head = heading("Isotopes: the small peaks next door")
        caf_lab = formula("C8H10N4O2", 22, GOLD).move_to(LEFT * 3.3 + UP * 2.4)
        sul_lab = self.sul_lab
        kw = dict(x_range=(194, 199, 1), width=4.6, height=2.6)
        cplot = stick_plot([(CAF_MH + k * 1.00335, v / 100) for k, v in enumerate(ISO_CAF)], **kw)
        splot = stick_plot([(CAF_MH + k * 1.00335, v / 100) for k, v in enumerate(ISO_SULF)], color=RED, **kw)
        cplot.move_to(LEFT * 3.3 + DOWN * 0.4)
        splot.move_to(RIGHT * 3.3 + DOWN * 0.4)
        tag1 = T("+1: about 10%", 20, INK).next_to(cplot.peaks[1], UP, buff=0.1).shift(RIGHT * 0.55)
        with self.narrate(
            "To break the tie, look next door. About one carbon in ninety is carbon-13, so each carbon adds about one "
            "percent to the peak one dalton up. Caffeine's is about ten percent, a little from nitrogen: eight or nine "
            "carbons.",
            spoken="To break the tie, look next door. About one carbon in ninety is carbon thirteen, so each carbon adds "
            "about one percent to the peak one dalton up. Caffeine's is about ten percent, a little from nitrogen: "
            "eight or nine carbons.",
        ) as vo:
            self.play(FadeIn(head), FadeIn(caf_lab), run_time=vo.left(0.1))
            self.play(Create(cplot.axes), GrowFromEdge(cplot.peaks[0], DOWN), run_time=vo.left(0.2))
            self.play(GrowFromEdge(cplot.peaks[1], DOWN), GrowFromEdge(cplot.peaks[2], DOWN), run_time=vo.left(0.45))
            self.play(Indicate(cplot.peaks[1], color=YELLOW, scale_factor=1.3), FadeIn(tag1), run_time=vo.left())
        tag2 = T("+2: about 10%", 20, RED).next_to(splot.peaks[2], UP, buff=0.1).shift(RIGHT * 0.55)
        tag0 = T("+2: under 1%", 20, GOLD).next_to(tag1, UP, buff=0.12).align_to(tag1, LEFT).shift(RIGHT * 0.55)
        foot = footnote("isotope envelopes of the [M+H]+ ions, computed from natural abundances")
        with self.narrate(
            "Sulfur has a heavy isotope two daltons up, so the sulfur rival's plus-two peak is ten times caffeine's."
        ) as vo:
            self.play(Create(splot.axes), splot.grow(lag=0.25), FadeIn(foot), run_time=vo.left(0.45))
            self.play(Indicate(splot.peaks[2], color=YELLOW, scale_factor=1.3), FadeIn(tag2), run_time=vo.left(0.6))
            self.play(Indicate(cplot.peaks[2], color=YELLOW, scale_factor=1.3), FadeIn(tag0), run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(VGroup(head, splot, tag0, tag1, tag2, sul_lab, foot, cplot)), run_time=0.7)
        self.caf_lab = caf_lab

    # ------------------------------------------------------------------------------------------
    def isomers(self):
        head = heading("A formula is not a structure")
        caf, p = self.caf, self.proton
        caf_lab = self.caf_lab
        iso = Molecule(ISOCAFFEINE, bond_length=0.51).move_to(UP * 0.3)
        tmx = Molecule(TMX_138, bond_length=0.51).move_to(RIGHT * 4.3 + UP * 0.3)
        names = VGroup(
            T("caffeine", 24, GOLD).move_to(LEFT * 4.3 + DOWN * 1.6),
            T("isocaffeine", 24, RED).move_to(DOWN * 1.6),
            T("1,3,8-trimethylxanthine", 24, RED).move_to(RIGHT * 4.3 + DOWN * 1.6),
        )
        mzs = VGroup(*[M(f"[M+H]+ {CAF_MH:.4f}", 22, BLUE).next_to(n, DOWN, buff=0.15) for n in names])
        with self.narrate(
            "So mass and isotopes give caffeine's formula. But a formula isn't a molecule: here are two cousins with "
            "the same atoms, methyls moved, and identical mass.",
        ) as vo:
            self.play(FadeIn(head), self.ion.animate.scale(0.85).move_to(LEFT * 4.3 + UP * 0.3),
                      caf_lab.animate.scale(1.4).move_to(UP * 2.5), run_time=vo.left(0.25))
            self.play(FadeOut(p), run_time=vo.left(0.15))
            self.play(TransformFromCopy(caf, iso), TransformFromCopy(caf, tmx), FadeIn(names), run_time=vo.left(0.4))
            self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.1) for m in mzs], lag_ratio=0.3), run_time=vo.left())
        rings = VGroup()
        for mol, ids in ((caf, [0, 9, 11]), (iso, [0, 8, 11]), (tmx, [0, 5, 9])):
            for i in ids:
                rings.add(Circle(radius=0.17, color=YELLOW, stroke_width=3).move_to(mol.atom_pos(i)))
        with self.narrate("Only these three carbons differ.") as vo:
            self.play(LaggedStart(*[Create(r) for r in rings], lag_ratio=0.1), run_time=vo.left())
        self.wait(0.3)
        mols = VGroup(caf, iso, tmx, names, mzs, rings, caf_lab)

        # 901 rivals, 6 with spectra
        n, side = 901, 31
        grid = VGroup(*[Dot(radius=0.045, color=RED, fill_opacity=0.55) for _ in range(n)])
        grid.arrange_in_grid(rows=side, cols=side, buff=0.06).move_to(RIGHT * 2.2 + DOWN * 0.2)
        with_spec = [37, 190, 333, 512, 640, 811]
        for k in with_spec:
            grid[k].set_color(TEAL).set_opacity(1).scale(2.2)
        big = M("901", 64, RED).move_to(LEFT * 4.2 + UP * 0.9)
        big_lab = T("database structures\nwith the same formula", 24, INK).next_to(big, DOWN, buff=0.2)
        six = M("6", 64, TEAL).next_to(big_lab, DOWN, buff=0.5)
        six_lab = T("with reference spectra", 24, INK).next_to(six, DOWN, buff=0.15)
        foot = footnote("median over Enveda's natural-product examples (repo docs/toys.md)")
        with self.narrate(
            "And caffeine is a mild case. For a typical natural product in Enveda's examples, a median of 901 database "
            "structures share the formula. Only about six have a reference spectrum in the open libraries.",
            spoken="And caffeine is a mild case. For a typical natural product in Enveda's examples, a median of nine "
            "hundred and one database structures share the formula. Only about six have a reference spectrum in the "
            "open libraries.",
        ) as vo:
            self.play(FadeOut(mols), run_time=0.6)
            self.play(FadeIn(grid, lag_ratio=0.002), FadeIn(big), FadeIn(big_lab), FadeIn(foot), run_time=vo.left(0.6))
            self.play(*[Indicate(grid[k], color=TEAL, scale_factor=2) for k in with_spec], FadeIn(six), FadeIn(six_lab),
                      run_time=vo.left())
        self.wait(0.3)

        # caffeine comes back, charged, ready to be broken
        caf.scale(1 / 0.85)
        site = caf.atom_pos(PROTON_SITE)
        p.move_to(site + (site - caf.get_center()) * 0.4)
        ion = VGroup(caf, p).move_to(LEFT * 4.2 + UP * 0.2)
        with self.narrate(
            "Weighing the whole molecule can't tell isomers apart. We have to look inside it, by breaking it."
        ) as vo:
            self.play(FadeOut(VGroup(grid, big, big_lab, six, six_lab, foot, head)), run_time=vo.left(0.25))
            self.play(FadeIn(ion, scale=0.9), run_time=vo.left(0.35))
            self.play(Wiggle(ion, scale_value=1.04, rotation_angle=0.02 * TAU), run_time=vo.left())
        self.ion = ion

    # ------------------------------------------------------------------------------------------
    def tandem(self):
        head = heading("Breaking it: tandem mass spectrometry")
        caf, p, ion = self.caf, self.proton, self.ion

        ms1_peaks = [(136.0618, 0.35), (152.0706, 0.55), (181.0720, 0.4), (195.0877, 1.0), (196.0910, 0.10),
                     (197.0920, 0.01), (217.0696, 0.22), (240.1, 0.3), (268.1, 0.18)]
        ms1 = stick_plot(ms1_peaks, (120, 280, 40), width=6.0, height=2.8).move_to(RIGHT * 2.9 + DOWN * 0.1)
        ms1_lab = T("MS1: every ion in the sample", 24, BLUE).next_to(ms1, UP, buff=0.3)
        foot = footnote("MS1 sketch is illustrative")
        win = Rectangle(width=ms1.axes.c2p(197.6, 0)[0] - ms1.axes.c2p(193.6, 0)[0], height=3.1, stroke_color=YELLOW,
                        stroke_width=2.5, fill_color=YELLOW, fill_opacity=0.08)
        win.move_to(ms1.axes.c2p(195.6, 0), aligned_edge=DOWN)
        others = VGroup(*[pk for (m, _), pk in zip(ms1_peaks, ms1.peaks) if not 194 < m < 198])
        cell = RoundedRectangle(corner_radius=0.3, width=4.6, height=4.2, color=GREY, stroke_width=2) \
            .move_to(LEFT * 4.2 + UP * 0.05)
        cell_lab = T("collision cell", 22, GREY).next_to(cell, UP, buff=0.12)
        rng = np.random.default_rng(7)
        homes = [cell.get_center() + RIGHT * x + UP * y
                 for x, y in zip(rng.uniform(-1.95, 1.95, 26), rng.uniform(-1.75, 1.75, 26))]
        gas = VGroup(*[Dot(h, radius=0.05, color=GREY) for h in homes])
        precursor = term_card("precursor", "the intact ion picked out for breaking", width=5).next_to(ms1, DOWN, buff=0.15)
        with self.narrate(
            "So many spectrometers work in tandem. MS1 weighs every whole ion coming in; a filter passes only the one "
            "we care about, the precursor, into a cell of gas."
        ) as vo:
            self.play(FadeIn(head), Create(ms1.axes), ms1.grow(), FadeIn(ms1_lab), FadeIn(foot), run_time=vo.left(0.35))
            self.play(FadeIn(win), others.animate.set_opacity(0.15), run_time=vo.left(0.3))
            self.play(FadeIn(precursor, shift=UP * 0.2), run_time=vo.left(0.4))
            self.play(Create(cell), FadeIn(cell_lab), FadeIn(gas), run_time=vo.left())
        self.wait(0.4)

        s60 = load_msg(CAFFEINE_CE_SERIES[60])
        plot = SpectrumPlot(s60.mzs, s60.ints, x_range=(40, 210, 20), width=6.2, height=3.2).move_to(RIGHT * 2.9 + DOWN * 0.2)
        ms2_lab = T("MS/MS: the pieces", 24, BLUE).next_to(plot, UP, buff=0.3)
        for g, h in zip(gas, homes):
            jiggle(g, h, rng)
        p195 = plot.peak(195.0877)
        with self.narrate(
            "There the ion slams into gas molecules again and again, until bonds break: collision-induced dissociation."
        ) as vo:
            self.play(FadeOut(VGroup(win, ms1, ms1_lab, precursor, foot)), run_time=0.5)
            self.play(Create(plot.axes), FadeIn(ms2_lab), run_time=vo.left(0.2))
            self.play(Wiggle(ion, scale_value=1.04, rotation_angle=0.025 * TAU, n_wiggles=8), run_time=vo.left(0.6))
            self.play(TransformFromCopy(ion, p195), run_time=vo.left())
        t195 = M(f"{CAF_MH:.4f}", 18, INK).next_to(p195, UP, buff=0.08)
        self.play(FadeIn(t195), run_time=0.4)

        mic = caf.fragment(MIC_IDS)
        cuts = caf.cut_bonds(MIC_IDS)
        mic_lab = VGroup(MarkupText("CH<sub>3</sub>–N=C=O", font=SANS, font_size=22, color=RED),
                         M(f"{MIC:.4f}", 20, RED), T("neutral: never detected", 18, GREY)).arrange(DOWN, buff=0.08)
        mic_dest = np.array([cell.get_right()[0] - 0.95, cell.get_bottom()[1] + 0.95, 0])
        with self.narrate(
            "Among the first to go: a methyl, a nitrogen, a carbon and an oxygen leave together, as methyl isocyanate, "
            "57 daltons.",
            spoken="Among the first to go: a methyl, a nitrogen, a carbon and an oxygen leave together, as methyl "
            "isocyanate, fifty-seven daltons.",
        ) as vo:
            self.play(cuts.animate.set_color(YELLOW).set_stroke(width=7), mic.animate.set_color(RED), run_time=vo.left(0.35))
            self.play(FadeOut(cuts), mic.animate.move_to(mic_dest), run_time=vo.left(0.4))
            mic_lab.next_to(cell, DOWN, buff=0.15).set_x(mic.get_x())
            self.play(FadeIn(mic_lab), run_time=vo.left())
        rest = VGroup(caf.fragment(CORE_IDS + CO_IDS), p)
        p138 = plot.peak(FRAG138)
        t138 = M(f"{FRAG138:.4f}", 18, INK).next_to(p138, UP, buff=0.08)
        with self.narrate(
            f"It's neutral, so the machine never sees it. It sees the charged remainder, at {FRAG138:.4f}.",
            spoken="It's neutral, so the machine never sees it. It sees the charged remainder, at one thirty-eight "
            "point oh six six two.",
        ) as vo:
            self.play(mic.animate.set_opacity(0.25), mic_lab[:2].animate.set_opacity(0.4), run_time=vo.left(0.3))
            self.play(Indicate(rest, color=YELLOW, scale_factor=1.05), run_time=vo.left(0.25))
            self.play(TransformFromCopy(rest, p138), run_time=vo.left(0.8))
            self.play(FadeIn(t138), run_time=vo.left())
        frag_card = term_card("fragment", "a charged piece the detector sees", color=BLUE, width=4.4)
        loss_card = term_card("neutral loss", "the uncharged piece that left, read from the gap", color=RED, width=4.4)
        VGroup(frag_card, loss_card).arrange(RIGHT, buff=0.4).to_edge(DOWN, buff=0.25)
        gap_y = 0.62
        gap = DoubleArrow(plot.axes.c2p(FRAG138, gap_y), plot.axes.c2p(CAF_MH, gap_y), buff=0, color=RED,
                          stroke_width=3, tip_length=0.15)
        gap_lab = M(f"−{MIC:.4f}", 20, RED).next_to(gap, UP, buff=0.08)
        with self.narrate(
            "The gap from the precursor is exactly methyl isocyanate's mass. So: a fragment is a charged piece we see; "
            "a neutral loss is the piece we don't, read from the gap."
        ) as vo:
            self.play(GrowFromCenter(gap), run_time=vo.left(0.15))
            self.play(TransformFromCopy(mic_lab[1], gap_lab), run_time=vo.left(0.3))
            self.play(FadeOut(mic_lab), FadeOut(mic), FadeIn(frag_card, shift=UP * 0.2), run_time=vo.left(0.5))
            self.play(FadeIn(loss_card, shift=UP * 0.2), run_time=vo.left())
        self.wait(0.4)
        self.play(FadeOut(VGroup(frag_card, loss_card)), run_time=0.5)

        co = caf.fragment(CO_IDS)
        co_cut = caf.bond(2, 4)
        core = VGroup(caf.fragment(CORE_IDS), p)
        p110 = plot.peak(FRAG110)
        t110 = M(f"{FRAG110:.4f}", 18, INK).next_to(p110, UP, buff=0.08)
        gap2 = DoubleArrow(plot.axes.c2p(FRAG110, 0.42), plot.axes.c2p(FRAG138, 0.42), buff=0, color=RED,
                           stroke_width=3, tip_length=0.12)
        gap2_lab = T("−CO", 20, RED).next_to(gap2, UP, buff=0.08)
        with self.narrate(
            "The 138 ion breaks again, losing carbon monoxide, 28 daltons, to land at 110.",
            spoken="The one thirty-eight ion breaks again, losing carbon monoxide, twenty-eight daltons, to land at "
            "one ten.",
        ) as vo:
            self.play(co_cut.animate.set_color(YELLOW).set_stroke(width=7), co.animate.set_color(RED), run_time=vo.left(0.2))
            self.play(FadeOut(co_cut), co.animate.shift(DOWN * 0.9 + LEFT * 0.3).set_opacity(0.3), run_time=vo.left(0.3))
            self.play(TransformFromCopy(core, p110), GrowFromCenter(gap2), FadeIn(gap2_lab), run_time=vo.left(0.8))
            self.play(FadeIn(t110), run_time=vo.left())
        with self.narrate(
            "Real fragmentation also shuffles hydrogens, so drawings like this simplify. But the mass bookkeeping is exact."
        ) as vo:
            self.play(Indicate(VGroup(t195, t138, t110), color=YELLOW, scale_factor=1.0), run_time=vo.left(0.6))
        shown = {id(p195), id(p138), id(p110)}
        rest_peaks = [pk for pk in plot.peaks if id(pk) not in shown]
        ms_card = term_card("MS/MS", "pick one ion, break it, weigh the pieces", width=5).to_edge(DOWN, buff=0.15).set_x(2.9)
        with self.narrate(
            "Every other way of breaking adds its own line, giving the fragment spectrum we opened with. That's tandem "
            "mass spectrometry: MS/MS."
        ) as vo:
            self.play(LaggedStart(*[GrowFromEdge(pk, DOWN) for pk in rest_peaks], lag_ratio=0.1), run_time=vo.left(0.55))
            self.play(FadeIn(ms_card, shift=UP * 0.2), run_time=vo.left())
        self.wait(0.4)
        for g in gas:
            g.clear_updaters()
        self.remove(p195, p138, p110, *rest_peaks)
        self.add(plot)
        self.play(FadeOut(VGroup(ms_card, gap, gap_lab, gap2, gap2_lab, t195, t138, t110, co, core,
                                 cell, cell_lab, gas, ms2_lab, head)), run_time=0.7)
        self.plot = plot

    # ------------------------------------------------------------------------------------------
    def collision_energy(self):
        head = heading("How hard you hit it")
        plot = self.plot
        series = {ce: load_msg(i) for ce, i in CAFFEINE_CE_SERIES.items()}
        big = SpectrumPlot(series[60].mzs, series[60].ints, x_range=(40, 210, 20), width=9, height=3.6).move_to(DOWN * 0.4)
        ce_lab = VGroup(T("NCE", 30, YELLOW), M("60", 44, YELLOW)).arrange(RIGHT, buff=0.12, aligned_edge=DOWN)
        ce_lab.move_to(big.axes.c2p(110, 1.28))
        inst = T("caffeine [M+H]+, one Orbitrap", 22, GREY).next_to(ce_lab, RIGHT, buff=0.4)

        def to_ce(ce, rt):
            new = VGroup(T("NCE", 30, YELLOW), M(str(ce), 44, YELLOW)).arrange(RIGHT, buff=0.12, aligned_edge=DOWN)
            new.move_to(ce_lab, aligned_edge=LEFT)
            self.play(plot.morph_to(series[ce].mzs, series[ce].ints), Transform(ce_lab, new), run_time=rt)

        with self.narrate(
            "How hard it hits is the collision energy; Orbitraps quote it as a normalised percentage. Here's caffeine "
            "on one Orbitrap, from 15 to 90.",
            spoken="How hard it hits is the collision energy; Orbitraps quote it as a normalised percentage. Here's "
            "caffeine on one Orbitrap, from fifteen to ninety.",
        ) as vo:
            self.play(FadeIn(head), Transform(plot, big), run_time=vo.left(0.3))
            self.play(FadeIn(ce_lab), FadeIn(inst), run_time=vo.left(0.3))
            to_ce(15, vo.left())
        with self.narrate("At fifteen, it barely breaks.") as vo:
            self.play(Indicate(plot.peak(195.0877), color=YELLOW, scale_factor=1.1), run_time=vo.left())
        with self.narrate("Harder, and 138 takes over.", spoken="Harder, and one thirty-eight takes over.") as vo:
            to_ce(30, vo.left(0.35))
            to_ce(45, vo.left(0.5))
            to_ce(60, vo.left())
        with self.narrate("At ninety it shatters, and almost no intact ion is left.") as vo:
            to_ce(75, vo.left(0.45))
            to_ce(90, vo.left())
        self.wait(0.4)
        c = cosine(series[15], series[90])
        cos_lab = VGroup(T("cosine(NCE 15, NCE 90)", 26, INK),
                         VGroup(T("=", 26, INK), M(f"{c:.2f}", 30, RED)).arrange(RIGHT, buff=0.15)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        cos_lab.move_to(plot.axes.c2p(146, 0.85), aligned_edge=LEFT)
        with self.narrate(
            f"Same molecule, same machine: the 15 and 90 spectra have a cosine of just {c:.2f}. In examples from "
            "Enveda's library, a molecule's 20 and 60 eV spectra score as low as 0.01.",
            spoken="Same molecule, same machine: the fifteen and ninety spectra have a cosine of just point one four. "
            "In examples from Enveda's library, a molecule's twenty and sixty eV spectra score as low as point oh one.",
        ) as vo:
            self.play(FadeIn(cos_lab), run_time=vo.left(0.3))
        self.wait(0.3)

        # same label "30", different instruments: Orbitrap NCE 30 vs QTOF 30 eV, head to tail
        qt = load_msg("MassSpecGymID0026638")
        small = SpectrumPlot(series[30].mzs, series[30].ints, x_range=(40, 210, 20), width=9, height=2.2,
                             axis_labels=False)
        small.move_to(UP * 1.1)
        mirror = SpectrumPlot(qt.mzs, qt.ints, x_range=(40, 210, 20), width=9, height=2.2, mirror=True)
        mirror.shift(small.axes.c2p(40, 0) - mirror.axes.c2p(40, 0) + DOWN * 0.45)
        o_lab = T(f"Orbitrap, NCE 30 (about {30 * NCE_TO_EV:.0f} eV)", 24, BLUE).next_to(small.axes.c2p(48, 0.9), RIGHT, buff=0)
        q_lab = T("QTOF, 30 eV", 24, BLUE).next_to(mirror.axes.c2p(48, -0.9), RIGHT, buff=0)
        with self.narrate(
            "Even the units differ. The Orbitrap's thirty is a percentage, about twelve electron volts here; a QTOF's "
            "thirty is thirty electron volts, and its 138 already dominates.",
            spoken="Even the units differ. The Orbitrap's thirty is a percentage, about twelve electron volts here; a "
            "QTOF's thirty is thirty electron volts, and its one thirty-eight already dominates.",
        ) as vo:
            self.play(FadeOut(cos_lab), FadeOut(inst), run_time=0.4)
            to_ce(30, vo.left(0.2))
            self.play(FadeOut(ce_lab), FadeTransform(plot, small), FadeIn(o_lab), run_time=vo.left(0.2))
            self.play(FadeIn(mirror.axes), mirror.grow(), FadeIn(q_lab), run_time=vo.left(0.45))
            self.play(Indicate(mirror.peak(138.0663), color=YELLOW, scale_factor=1.1),
                      Indicate(small.peak(138.0663), color=YELLOW, scale_factor=1.1), run_time=vo.left())
        self.wait(0.4)

        # stepped CE: sum of single energies (illustrated with caffeine 30 + 45 + 60)
        parts = [series[k] for k in (30, 45, 60)]
        mz_all = np.round(np.concatenate([s.mzs for s in parts]), 2)
        int_all = np.concatenate([s.ints for s in parts])
        keys = np.unique(mz_all)
        summed = np.array([int_all[mz_all == k].sum() for k in keys])
        summed = summed / summed.max()
        minis = VGroup(*[SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 40), width=3.2, height=1.4, axis_labels=False,
                                      tick_labels=False) for s in parts])
        pluses = VGroup(T("+", 40, GREY), T("+", 40, GREY))
        VGroup(minis[0], pluses[0], minis[1], pluses[1], minis[2]).arrange(RIGHT, buff=0.35).move_to(UP * 1.3)
        mini_labs = VGroup(*[T(f"NCE {k}", 22, GREY).next_to(m, DOWN, buff=0.1) for k, m in zip((30, 45, 60), minis)])
        stepped = SpectrumPlot(keys, summed, x_range=(40, 210, 20), width=7, height=2.0).move_to(DOWN * 1.8)
        st_lab = T("stepped ≈ sum", 26, YELLOW).next_to(stepped, LEFT, buff=0.3).shift(UP * 0.5)
        foot = footnote("shown: caffeine Orbitrap NCE 30+45+60 summed; in Enveda's data, stepped vs sum cosine .94-.99")
        copies = [m.peaks.copy() for m in minis]
        with self.narrate(
            "Some acquisitions are stepped: several energies folded into one spectrum, very close to the sum of the "
            "single-energy ones."
        ) as vo:
            self.play(FadeOut(VGroup(small, mirror, o_lab, q_lab)), run_time=0.5)
            self.play(LaggedStart(*[AnimationGroup(Create(m.axes), m.grow()) for m in minis], lag_ratio=0.3),
                      FadeIn(pluses), FadeIn(mini_labs), run_time=vo.left(0.35))
            self.add(*copies)
            self.play(Create(stepped.axes), FadeIn(st_lab), FadeIn(foot),
                      *[c.animate.move_to(stepped.axes.c2p(125, 0.5)).set_opacity(0) for c in copies],
                      run_time=vo.left(0.35))
            self.remove(*copies)
            self.play(stepped.grow(lag=0.04), run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(VGroup(minis, pluses, mini_labs, stepped, st_lab, foot, head)), run_time=0.6)

    # ------------------------------------------------------------------------------------------
    def instruments(self):
        head = heading("Two ways to weigh")
        # left: time of flight
        tube = RoundedRectangle(corner_radius=0.2, width=5.2, height=0.9, color=GREY, stroke_width=2)
        det = Line(UP * 0.45, DOWN * 0.45, color=YELLOW, stroke_width=6).move_to(tube.get_right() + LEFT * 0.15)
        quad = VGroup(*[Line(LEFT * 0.5, RIGHT * 0.5, color=PURPLE, stroke_width=4).shift(UP * y) for y in (0.25, -0.25)]) \
            .next_to(tube, LEFT, buff=0.25)
        quad_lab = T("Q: filter", 20, GREY).next_to(quad, DOWN, buff=0.15)
        tof_lab = T("TOF: time the flight", 24, INK).next_to(tube, DOWN, buff=0.25)
        tof = VGroup(tube, det, quad, quad_lab, tof_lab).move_to(LEFT * 3.4 + UP * 1.6)
        d1 = Dot(radius=0.08, color=GREEN).move_to(tube.get_left() + RIGHT * 0.3 + UP * 0.15)
        d2 = Dot(radius=0.14, color=GREEN).move_to(tube.get_left() + RIGHT * 0.3 + DOWN * 0.15)
        with self.narrate(
            "Two instrument families fill these datasets. A QTOF is our race: a quadrupole picks the precursor, a cell "
            "breaks it, and a flight tube times the pieces.",
        ) as vo:
            self.play(FadeIn(head), FadeIn(tof), FadeIn(d1), FadeIn(d2), run_time=vo.left(0.35))
            self.play(d1.animate.move_to(det.get_left() + UP * 0.15 + LEFT * 0.1), rate_func=linear, run_time=vo.left(0.4))
            self.play(d2.animate.move_to(det.get_left() + DOWN * 0.15 + LEFT * 0.12), rate_func=linear, run_time=vo.left())

        # right: Orbitrap, ions oscillate along a spindle; frequency gives m/z
        spindle = Ellipse(width=3.6, height=0.36, color=GREY, fill_color=GREY, fill_opacity=0.5).move_to(RIGHT * 3.4 + UP * 1.6)
        barrel = Ellipse(width=4.2, height=1.6, color=GREY, stroke_width=2).move_to(spindle)
        orb_lab = T("Orbitrap: listen to the orbit", 24, INK).next_to(barrel, DOWN, buff=0.25)
        clock = ValueTracker(0.0)
        w_light, w_heavy = 2.0 * TAU, 1.25 * TAU  # oscillation frequency ∝ 1/sqrt(m/z)

        def orbiter(w, col, r, phase):
            return always_redraw(lambda: Dot(
                spindle.get_center() + RIGHT * 1.6 * np.cos(w * clock.get_value())
                + UP * 0.55 * np.sin(6 * w * clock.get_value() + phase), radius=r, color=col))

        o1, o2 = orbiter(w_light, GREEN, 0.07, 0.0), orbiter(w_heavy, TEAL, 0.11, 1.3)
        sig_ax = Axes(x_range=(0, 2.4, 0.5), y_range=(-2.2, 2.2, 1), x_length=5.2, y_length=1.6, tips=False,
                      axis_config={"color": GREY, "stroke_width": 1.5, "include_ticks": False}).move_to(RIGHT * 3.4 + DOWN * 1.2)
        sig_lab = T("signal", 20, GREY).next_to(sig_ax, LEFT, buff=0.15)
        trace = always_redraw(lambda: sig_ax.plot(
            lambda t: np.cos(w_light * t) + np.cos(w_heavy * t), x_range=(0, max(clock.get_value(), 0.01), 0.01),
            color=BLUE, stroke_width=2.5))
        ft_ax = SpectrumPlot([1.5], [0], x_range=(0, 3, 1), width=5.2, height=1.6, axis_labels=False, tick_labels=False)
        ft_ax.move_to(LEFT * 3.4 + DOWN * 1.2)
        ft_peaks = VGroup(Line(ft_ax.axes.c2p(1.25, 0), ft_ax.axes.c2p(1.25, 1), color=BLUE, stroke_width=5),
                          Line(ft_ax.axes.c2p(2.0, 0), ft_ax.axes.c2p(2.0, 1), color=BLUE, stroke_width=5))
        ft_lab = T("frequency → m/z", 20, GREY).next_to(ft_ax, DOWN, buff=0.1)
        ft_arrow = Arrow(sig_ax.get_left() + LEFT * 0.3, ft_ax.get_right() + RIGHT * 0.1, color=GREY, buff=0.1,
                         stroke_width=3)
        ft_text = T("Fourier transform", 20, GREY).next_to(ft_arrow, UP, buff=0.05)
        with self.narrate(
            "An Orbitrap traps ions swinging along a spindle, light ones fast, heavy ones slow; a Fourier transform "
            "pulls the resulting chord apart into masses.",
        ) as vo:
            self.play(FadeIn(barrel), FadeIn(spindle), FadeIn(orb_lab), run_time=vo.left(0.1))
            self.add(o1, o2)
            self.play(clock.animate.set_value(0.8), rate_func=linear, run_time=vo.left(0.35))
            self.play(FadeIn(sig_ax), FadeIn(sig_lab), run_time=vo.left(0.1))
            self.add(trace)
            self.play(clock.animate.set_value(2.4), rate_func=linear, run_time=vo.left(0.6))
            self.play(GrowArrow(ft_arrow), FadeIn(ft_text), FadeIn(ft_ax.axes), FadeIn(ft_lab),
                      GrowFromEdge(ft_peaks[0], DOWN), GrowFromEdge(ft_peaks[1], DOWN), run_time=vo.left())
        self.remove(o1, o2, trace)
        frozen = VGroup(o1.copy(), o2.copy(), trace.copy())
        self.add(frozen)
        self.play(FadeOut(VGroup(tof, d1, d2, barrel, spindle, orb_lab, frozen, sig_ax, sig_lab, ft_arrow, ft_text,
                                 ft_ax.axes, ft_lab, ft_peaks)), run_time=0.6)

        # centroiding: a smooth profile collapses to a stick
        ax = SpectrumPlot([FRAG138], [0], x_range=(137.95, 138.2, 0.05), width=6, height=2.6).move_to(DOWN * 0.1)
        sigma = 0.012
        bump = ax.axes.plot(lambda x: np.exp(-0.5 * ((x - FRAG138) / sigma) ** 2), x_range=(137.98, 138.15, 0.002),
                            color=BLUE, stroke_width=4)
        stick = Line(ax.axes.c2p(FRAG138, 0), ax.axes.c2p(FRAG138, 1), color=BLUE, stroke_width=5)
        tag = M(f"{FRAG138:.4f}", 22).next_to(stick, UP, buff=0.08)
        cen_card = term_card("centroiding", "each raw bump becomes one stick: its centre m/z and its height",
                             width=5.6).to_edge(DOWN, buff=0.3)
        with self.narrate("Either way, raw peaks are smooth bumps; centroiding turns each into one stick.") as vo:
            self.play(FadeIn(ax.axes), Create(bump), run_time=vo.left(0.4))
            self.play(ReplacementTransform(bump, stick), FadeIn(tag), FadeIn(cen_card), run_time=vo.left())
        self.wait(0.4)
        tims = VGroup(T("timsTOF", 40, BLUE, weight="MEDIUM"),
                      T("a QTOF with an extra ion-mobility stage", 26, INK),
                      T("Enveda's spectra in the visible competition data; hidden set not confirmed", 22, GREY)) \
            .arrange(DOWN, buff=0.2).move_to(UP * 0.3)
        with self.narrate(
            "Enveda's competition spectra come from a timsTOF: a QTOF with an extra ion-mobility stage, at least in "
            "the visible data."
        ) as vo:
            self.play(FadeOut(VGroup(ax.axes, stick, tag, cen_card)), run_time=0.5)
            self.play(FadeIn(tims[0], shift=UP * 0.2), FadeIn(tims[1]), run_time=vo.left(0.5))
            self.play(FadeIn(tims[2]), run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(VGroup(tims, head)), run_time=0.5)

    # ------------------------------------------------------------------------------------------
    def as_data(self):
        head = heading("What a spectrum is, to a computer")
        s = load_msg(CAFFEINE_CE_SERIES[60])
        plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 20), width=7, height=2.0).move_to(UP * 1.55 + LEFT * 0.6)

        def short(vals, fmt):
            items = [fmt.format(v) for v in vals]
            return "[" + ", ".join(items[:2] + ["…"] + items[-2:]) + "]"

        fields = [
            ("precursor_mz", f"{s.precursor_mz:.4f}", BLUE),
            ("adduct", s.adduct, YELLOW),
            ("ionization_mode", "positive", INK),
            ("instrument_type", s.instrument, INK),
            ("collision_energy_ev", f"[{60 * NCE_TO_EV:.1f}]", INK),
            ("ms2_mzs", short(s.mzs, "{:.2f}"), BLUE),
            ("ms2_normalized_intensities", short(s.ints, "{:.2f}"), BLUE),
        ]
        keys = VGroup(*[M(k, 18, GREY) for k, _, _ in fields]).arrange(DOWN, aligned_edge=LEFT, buff=0.17)
        vals = VGroup(*[M(v, 18, c) for _, v, c in fields])
        for k, v in zip(keys, vals):
            v.next_to(keys, RIGHT, buff=0.5).match_y(k)
        record = VGroup(keys, vals).move_to(DOWN * 2.0)
        box = SurroundingRectangle(record, color=DIM, buff=0.22, corner_radius=0.1)
        foot = T("caffeine's MassSpecGym row,\nNCE 60 given in eV,\nin the competition's\ncolumn names", 18, GREY) \
            .next_to(plot, RIGHT, buff=0.4)
        with self.narrate(
            "To a computer, a spectrum is just lists: each peak's m/z and its intensity, scaled so the tallest is one. "
            "Plus the precursor m/z, adduct, polarity, instrument and collision energy."
        ) as vo:
            self.play(FadeIn(head), Create(plot.axes), plot.grow(), run_time=vo.left(0.15))
            self.play(Create(box), FadeIn(keys), FadeIn(foot), run_time=vo.left(0.1))
            self.play(TransformFromCopy(plot.peaks, vals[5]), run_time=vo.left(0.25))
            self.play(TransformFromCopy(plot.peaks, vals[6]), run_time=vo.left(0.3))
            self.play(LaggedStart(*[FadeIn(v, shift=LEFT * 0.2) for v in vals[:5]], lag_ratio=0.2), run_time=vo.left())
        stack = VGroup(*[box.copy().set_stroke(opacity=0.5 - 0.15 * i).shift((RIGHT * 0.14 + UP * 0.06) * (i + 1))
                         for i in range(3)])
        with self.narrate("One competition query is a small stack of these, all from one unknown molecule.") as vo:
            self.play(LaggedStart(*[FadeIn(b) for b in stack], lag_ratio=0.3), run_time=vo.left())
        self.wait(0.4)

        # close: weighing pieces is easy, working backwards is the problem
        mols = VGroup(Molecule(CAFFEINE, bond_length=0.42), Molecule(ISOCAFFEINE, bond_length=0.42),
                      Molecule(TMX_138, bond_length=0.42)).arrange(RIGHT, buff=1.0).move_to(DOWN * 1.75)
        qs = VGroup(*[T("?", 36, YELLOW).next_to(m, DOWN, buff=0.2) for m in mols])
        arrow = Arrow(plot.get_bottom() + DOWN * 0.05, mols.get_top() + UP * 0.05, color=GREY, buff=0.08,
                      stroke_width=3, max_tip_length_to_length_ratio=0.3)
        with self.narrate(
            "We can weigh the pieces to a thousandth of a dalton. The hard part is going backwards, from pieces to "
            "the one structure that made them."
        ) as vo:
            self.play(FadeOut(VGroup(record, box, stack, foot)), run_time=0.6)
            self.play(GrowArrow(arrow), LaggedStart(*[FadeIn(m) for m in mols], lag_ratio=0.3), run_time=vo.left(0.5))
            self.play(LaggedStart(*[FadeIn(q, shift=UP * 0.1) for q in qs], lag_ratio=0.2), run_time=vo.left())
        with self.narrate(
            "For that we need ways to write molecules down, and to measure how alike two of them are. That's next."
        ) as vo:
            self.play(Indicate(qs, color=YELLOW), run_time=vo.left(0.5))
        self.wait(0.4)
        self.play(FadeOut(VGroup(plot, arrow, mols, qs, head)), run_time=0.8)
        self.wait(0.4)
