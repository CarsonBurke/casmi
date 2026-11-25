"""Part 5. DreaMS: learning from 700 million unlabeled spectra.

Sources: docs/papers/dreams.md (and docs/papers/full/dreams.md for the Fourier and attention equations),
artifacts/explainer/factsheet.md (data rules; MassSpecGym in the Wild numbers), explainer/data/README.md.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from lib.spectrum import CAFFEINE_CE_SERIES, SpectrumPlot, load_msg  # noqa: E402
from lib.style import *  # noqa: E402,F403
from lib.voice import VoiceScene  # noqa: E402

TAU_ = 2 * np.pi
M0 = 138.0662  # caffeine fragment C6H8N3O+, the 60 eV base peak
M1 = 138.0550  # C7H8NO2+, same integer mass, different atoms
PERIODS = [(1000, "1000 Da"), (10, "10 Da"), (1, "1 Da"), (0.01, "0.01 Da"), (0.0001, "0.0001 Da")]
ROW_Y = -1.0  # the token row


def mk(text: str, size: float = 24, color=INK) -> MarkupText:
    """Pango markup in the series' sans face, for sub- and superscripts."""
    return MarkupText(text, font=SANS, font_size=size, color=color)


def token_fill(intensity: float) -> float:
    return 0.12 + 0.75 * float(np.sqrt(min(intensity, 1.0)))


def token(intensity: float, color=BLUE, side: float = 0.5) -> RoundedRectangle:
    """A peak as a token: fill strength shows intensity (sqrt, so weak peaks stay visible)."""
    return RoundedRectangle(
        corner_radius=0.08, width=side, height=side, stroke_color=color, stroke_width=2.5,
        fill_color=color, fill_opacity=token_fill(intensity),
    )


def vector_column(n: int = 12, color=PURPLE, cell: float = 0.22, seed: int = 5) -> VGroup:
    rng = np.random.default_rng(seed)
    return VGroup(*[
        Square(cell, stroke_color=color, stroke_width=1.5, fill_color=color, fill_opacity=float(o))
        for o in rng.uniform(0.1, 0.95, n)
    ]).arrange(DOWN, buff=0.03)


def arc_over(a, b, color=PURPLE, width: float = 2.0, opacity: float = 1.0) -> ArcBetweenPoints:
    """Attention arc above two tokens, always bulging upward."""
    p, q = a.get_top() + UP * 0.05, b.get_top() + UP * 0.05
    if p[0] > q[0]:
        p, q = q, p
    return ArcBetweenPoints(p, q, angle=-PI * 0.75, color=color, stroke_width=width, stroke_opacity=opacity)


def wrap(u: float) -> float:
    """Position within one period, centred: the wave repeats, so only the phase matters."""
    return (u + 0.5) % 1.0 - 0.5


class Dreams(VoiceScene):
    def construct(self):
        self.hook()
        self.gems()
        tk = self.tokens()
        self.waves()
        self.attention(tk)
        self.pretraining(tk)
        self.what_emerged()
        self.caveats()

    def swap_heading(self, old, text: str):
        new = heading(text)
        self.play(FadeOut(old, shift=UP * 0.2), FadeIn(new, shift=UP * 0.2), run_time=0.6)
        return new

    # ------------------------------------------------------------------ 1. the asymmetry
    def hook(self):
        card = title_card(5, "DreaMS", "learning from 700 million unlabeled spectra")
        speck = Square(0.1, stroke_width=0, fill_color=TEAL, fill_opacity=1).move_to([-4.6, -0.2, 0])
        speck_lbl = VGroup(
            T("231,104", 30, TEAL, weight="MEDIUM"),
            T("spectra with known structures", 20, INK),
            T("(MassSpecGym)", 18, GREY),
        ).arrange(DOWN, buff=0.1).next_to(speck, DOWN, buff=0.35)
        self.add(card)
        self.wait(0.6)
        with self.narrate(
            "Here is a strange imbalance. Public spectra with known molecules number in the hundreds of thousands: "
            "MassSpecGym, the big benchmark, has about two hundred and thirty thousand."
        ) as vo:
            self.play(FadeOut(card), run_time=0.6)
            self.play(GrowFromCenter(speck), FadeIn(speck_lbl, shift=UP * 0.1), run_time=vo.left(0.3))

        big = Square(5.6, stroke_width=0, fill_color=BLUE, fill_opacity=0.85).move_to([2.6, -0.2, 0])
        big_lbl = VGroup(
            T("714,000,000", 30, BLUE, weight="MEDIUM"),
            T("valid spectra in MassIVE / GNPS, no structures", 20, INK),
        ).arrange(DOWN, buff=0.1).next_to(big, UP, buff=0.2)
        with self.narrate(
            "Meanwhile, public repositories like MassIVE hold hundreds of millions of spectra that nobody ever labelled."
        ) as vo:
            self.play(GrowFromPoint(big, big.get_corner(DL)), FadeIn(big_lbl), run_time=vo.left(0.7))
        ring = Circle(0.35, color=YELLOW, stroke_width=3).move_to(speck)
        with self.narrate("Drawn to scale by area, the labelled set is this speck.") as vo:
            self.play(Create(ring), run_time=vo.left(0.6))
            self.play(ring.animate.scale(0.6), run_time=vo.left())
        self.wait(0.3)

        # BERT's trick, then the same question for spectra
        words = VGroup(*[T(w, 40) for w in ["the", "cat", "sat", "on", "the"]]).arrange(RIGHT, buff=0.28)
        blank = Rectangle(width=1.3, height=0.62, stroke_color=YELLOW, stroke_width=3).next_to(words, RIGHT, buff=0.3)
        sentence = VGroup(words, blank).move_to(UP * 1.2)
        mat = T("mat", 40, GOLD).move_to(blank)
        with self.narrate(
            "Language models faced this too. BERT learned from raw text, by hiding words and guessing them back."
        ) as vo:
            self.play(FadeOut(VGroup(big, big_lbl, speck, speck_lbl, ring)), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(w, shift=UP * 0.1) for w in words], lag_ratio=0.2), Create(blank),
                      run_time=vo.left(0.5))
            self.play(Write(mat), run_time=vo.left(0.6))

        s = load_msg(CAFFEINE_CE_SERIES[60])
        plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 20), width=7.5, height=2.4).move_to(DOWN * 1.6)
        hidden = plot.peak(M0)
        q = T("?", 40, YELLOW).move_to(plot.axes.c2p(M0, 0.55))
        with self.narrate(
            "So: can a model learn chemistry from spectra alone, with no structures at all?"
        ) as vo:
            self.play(Create(plot.axes), plot.grow(), run_time=vo.left(0.45))
            self.play(hidden.animate.set_stroke(opacity=0.0), FadeIn(q, scale=1.5), run_time=vo.left(0.5))
        chip_ = chip("DreaMS  ·  Pluskal lab, Prague  ·  Nature Biotechnology 2025", PURPLE, 24).move_to(UP * 1.2)
        with self.narrate("One answer is DreaMS, from the Pluskal lab in Prague.") as vo:
            self.play(FadeOut(VGroup(sentence, mat)), FadeIn(chip_), run_time=vo.left(0.5))
        self.play(FadeOut(VGroup(plot, q, chip_)), run_time=0.6)

    # ------------------------------------------------------------------ 2. GeMS
    def gems(self):
        head = heading("Step one: the data (GeMS)")
        count = M("814M", 72, BLUE).move_to([-3.4, 1.2, 0])
        what = T("spectra in MassIVE's GNPS datasets, Nov 2022", 22, GREY).next_to(count, DOWN, buff=0.25)

        def recount(text, caption):
            new = M(text, 72, BLUE).move_to(count)
            return new, T(caption, 22, GREY).next_to(new, DOWN, buff=0.25)

        c2, w2 = recount("714M", "valid spectra")
        with self.narrate(
            "Step one: data. The authors mined every GNPS dataset in MassIVE as of November 2022: "
            "814 million spectra, 714 million valid."
        ) as vo:
            self.play(FadeIn(head), FadeIn(count, scale=0.8), FadeIn(what), run_time=vo.left(0.4))
            self.play(Transform(count, c2), Transform(what, w2), run_time=vo.left(0.6))

        filters = VGroup(*[chip(t, BLUE, 22) for t in [
            "positive mode only", "charge 1", "centroided peaks", "masses up to 1,000 Da", "at least 3 strong peaks",
        ]]).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.0, 0.6, 0])
        c3, w3 = recount("43M", "GeMS-A: passed every filter")
        with self.narrate(
            "Then quality filters: positive mode, charge one, centroided, up to a thousand daltons, "
            "at least three strong peaks."
        ) as vo:
            self.play(LaggedStart(*[FadeIn(f, shift=LEFT * 0.2) for f in filters], lag_ratio=0.5), run_time=vo.left(0.8))
            self.play(Transform(count, c3), Transform(what, w3), run_time=vo.left())

        # near-duplicates collapse into clusters, then each cluster is capped
        rng = np.random.default_rng(3)
        centres = np.array([[x, y, 0] for x, y in [(1.4, 0.9), (3.2, 1.3), (5.0, 0.7), (2.0, -0.9), (3.9, -0.6),
                                                    (5.4, -1.3), (2.7, -2.2), (4.6, -2.5)]])
        sizes = [16, 3, 7, 12, 2, 5, 9, 4]
        start, end, owner = [], [], []
        for k, (c, n) in enumerate(zip(centres, sizes)):
            for _ in range(n):
                start.append([rng.uniform(0.6, 6.2), rng.uniform(-2.9, 1.9), 0])
                end.append(c + np.r_[rng.normal(0, 0.16, 2), 0])
                owner.append(k)
        dots = VGroup(*[Dot(p, radius=0.06, color=BLUE) for p in start])
        with self.narrate(
            "Many are near copies of each other, so locality-sensitive hashing groups near-identical spectra into clusters."
        ) as vo:
            self.play(FadeOut(filters), FadeIn(dots, lag_ratio=0.02), run_time=vo.left(0.3))
            self.play(*[d.animate.move_to(e) for d, e in zip(dots, end)], run_time=vo.left(0.85))
        rings = VGroup(*[Circle(0.45, color=GREY, stroke_width=2).move_to(c) for c in centres])
        cap, seen, drop = 3, {}, VGroup()  # 3 drawn stands in for the real cap of 10
        for d, k in zip(dots, owner):
            seen[k] = seen.get(k, 0) + 1
            if seen[k] > cap:
                drop.add(d)
        c4, w4 = recount("24M", "GeMS-A10: at most 10 per cluster")
        with self.narrate("Keep at most ten per cluster, and you get GeMS-A10: 24 million spectra. That is the training set.") as vo:
            self.play(Create(rings), run_time=vo.left(0.3))
            self.play(FadeOut(drop), run_time=vo.left(0.4))
            self.play(Transform(count, c4), Transform(what, w4), run_time=vo.left())

        better = VGroup(chip("24M, tightly deduplicated", BLUE, 26), T(">", 48, YELLOW),
                        chip("up to 100M, looser or noisier", GREY, 26)).arrange(RIGHT, buff=0.35).move_to(DOWN * 2.0)
        note = footnote("on their pretraining benchmark: a zero-shot proxy scored on NIST20 pairs (more on that later)")
        with self.narrate(
            "And worth remembering: these 24 million beat looser, noisier subsets of up to 100 million. "
            "Quality mattered more than quantity."
        ) as vo:
            self.play(FadeOut(VGroup(dots, rings)), VGroup(count, what).animate.move_to([0, 0.9, 0]),
                      run_time=vo.left(0.25))
            self.play(FadeIn(better, shift=UP * 0.2), FadeIn(note), run_time=vo.left(0.5))
        self.wait(0.2)
        self.play(FadeOut(VGroup(head, count, what, better, note)), run_time=0.6)

    # ------------------------------------------------------------------ 3. peaks become tokens
    def tokens(self):
        head = heading("Step two: the model")
        s = load_msg(CAFFEINE_CE_SERIES[60])
        plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 20), width=9, height=3).move_to(DOWN * 0.2)
        with self.narrate("Now the model. Take caffeine's spectrum from part 2.") as vo:
            self.play(FadeIn(head), Create(plot.axes), plot.grow(), run_time=vo.left(0.8))

        xs = np.linspace(-3.6, 6.0, len(s.mzs))
        toks = VGroup(*[token(i).move_to([x, ROW_Y, 0]) for x, i in zip(xs, s.ints)])
        labels = VGroup(*[M(f"{m:.2f}", 14, GREY).next_to(t, DOWN, buff=0.12) for m, t in zip(s.mzs, toks)])
        with self.narrate(
            "Each peak is two numbers, its m/z and its intensity, and each becomes a token, like a word in a language model."
        ) as vo:
            self.wait(vo.left(0.3))
            self.play(*[ReplacementTransform(p, t) for p, t in zip(plot.peaks, toks)], FadeOut(plot.axes),
                      run_time=vo.left(0.7))
            self.play(FadeIn(labels, lag_ratio=0.1), run_time=vo.left())

        pre = token(1.0, BLUE).set_stroke(YELLOW, 3.5).move_to([-4.9, ROW_Y, 0])
        pre_lbl = M(f"{s.precursor_mz:.2f}", 14, YELLOW).next_to(pre, DOWN, buff=0.12)
        pre_tag = VGroup(T("precursor", 20, YELLOW), T("intensity 1.1", 18, GREY)).arrange(DOWN, buff=0.06)
        pre_tag.next_to(pre, UP, buff=0.3)
        with self.narrate(
            "In front goes an extra token for the precursor, the whole ion's mass, with a made-up intensity of 1.1.",
            spoken="In front goes an extra token for the precursor, the whole ion's mass, with a made-up intensity of one point one.",
        ) as vo:
            self.play(FadeIn(pre, shift=RIGHT * 0.3), FadeIn(pre_lbl), FadeIn(pre_tag), run_time=vo.left(0.5))

        cells = [VGroup(t, l) for t, l in zip(toks, labels)]
        perm = [7, 0, 11, 4, 1, 10, 3, 5, 6, 8, 9, 2]  # new slot of peak k: 195 and 138 end up far apart
        with self.narrate(
            "A spectrum is a set, so there is no positional encoding: shuffle the tokens, and nothing changes."
        ) as vo:
            self.wait(vo.left(0.4))
            self.play(*[c.animate.move_to([xs[perm[k]], c.get_y(), 0]) for k, c in enumerate(cells)],
                      path_arc=PI / 3, run_time=vo.left(0.8))
        big = VGroup(M("138", 64, INK), M(".0662", 64, YELLOW)).arrange(RIGHT, buff=0.05).move_to(UP * 1.6)
        row = VGroup(*cells, pre, pre_lbl, pre_tag)
        with self.narrate(
            "But how should a network read a number like 138.0662, where both the integer and the fourth decimal matter?",
            spoken="But how should a network read a number like one thirty-eight point oh six six two, where both the "
                   "integer and the fourth decimal matter?",
        ) as vo:
            self.play(TransformFromCopy(cells[10][1], big), run_time=vo.left(0.4))
            self.play(Indicate(big[1], color=YELLOW), run_time=vo.left(0.6))
        self.play(FadeOut(row), FadeOut(head), big.animate.scale(0.55).move_to([0, 3.2, 0]), run_time=0.7)
        self.big = big
        return {"cells": cells, "pre": pre, "pre_lbl": pre_lbl, "pre_tag": pre_tag, "row": row,
                "mzs": s.mzs, "ints": s.ints}

    # ------------------------------------------------------------------ 4. mass-tolerant Fourier features
    def waves(self):
        big = self.big
        mass = ValueTracker(M0)
        ys = [2.25, 1.25, 0.25, -0.75, -1.75]
        rows = []
        for (P, name), y in zip(PERIODS, ys):
            ax = Axes(x_range=[-1.5, 1.5, 0.5], y_range=[-1.2, 1.2, 1], x_length=4.6, y_length=0.75, tips=False,
                      axis_config={"stroke_opacity": 0.0, "include_ticks": False}).move_to([-1.1, y, 0])
            phase0 = M0 / P
            wave = ax.plot(lambda u, ph=phase0: np.sin(TAU_ * (ph + u)), x_range=[-1.5, 1.5, 0.01],
                           color=PURPLE if P >= 1 else TEAL, stroke_width=2.5)
            axis = Line(ax.c2p(-1.5, 0), ax.c2p(1.5, 0), color=DIM, stroke_width=1.5)
            scale_bar = VGroup(Line(ax.c2p(-1.5, -1.35), ax.c2p(-0.5, -1.35), color=GREY, stroke_width=2),
                               M(f"one period = {name}", 13, GREY))
            scale_bar[1].next_to(scale_bar[0], RIGHT, buff=0.1)
            name_t = T(f"period {name}", 20, GREY).next_to(ax, LEFT, buff=0.35)
            rows.append(dict(P=P, ax=ax, wave=wave, axis=axis, bar=scale_bar, name=name_t, phase0=phase0))

        def dot_for(r):
            def build():
                u = wrap((mass.get_value() - M0) / r["P"])
                return Dot(r["ax"].c2p(u, np.sin(TAU_ * (r["phase0"] + u))), radius=0.08, color=BLUE)
            return always_redraw(build)

        code_x = 3.0

        def bar_for(r, m, colour, dx=0.0):
            v = float(np.sin(TAU_ * m / r["P"]))
            base = np.array([code_x + dx, r["ax"].get_center()[1], 0])
            return Line(base, base + RIGHT * 0.001 + UP * 0.36 * v, color=colour, stroke_width=10)

        def show_row(r, vo, frac):
            d = dot_for(r)
            self.play(FadeIn(r["name"]), Create(r["axis"]), Create(r["wave"]), FadeIn(r["bar"]), FadeIn(d),
                      run_time=vo.left(frac))
            b = bar_for(r, M0, BLUE)
            self.play(TransformFromCopy(d, b), run_time=0.5)
            return d, b

        code_axis = Line([code_x, 2.65, 0], [code_x, -2.15, 0], color=DIM, stroke_width=1.5)
        code_lbl = T("readings", 18, GREY).next_to(code_axis, DOWN, buff=0.12)
        marker = DashedLine(rows[0]["ax"].c2p(0, -1.2), rows[0]["ax"].c2p(0, 1.2), color=GREY, stroke_width=1.5)
        dots, bars0 = [], []
        with self.narrate(
            "DreaMS reads it with waves. On a wave with a thousand-dalton period, the mass lands at one height: "
            "one reading."
        ) as vo:
            d, b = show_row(rows[0], vo, 0.35)
            self.add(marker)
            self.play(FadeIn(code_axis), FadeIn(code_lbl), run_time=0.4)
            dots.append(d)
            bars0.append(b)
        with self.narrate(
            "A thousand slow waves, with periods from a thousand daltons down to one, sense the integer mass."
        ) as vo:
            for r in rows[1:3]:
                d, b = show_row(r, vo, 0.4)
                dots.append(d)
                bars0.append(b)
        with self.narrate(
            "Five thousand fast ones, with periods down to a ten-thousandth of a dalton, sense the decimals."
        ) as vo:
            for r in rows[3:]:
                d, b = show_row(r, vo, 0.4)
                dots.append(d)
                bars0.append(b)

        f0 = mk("C<sub>6</sub>H<sub>8</sub>N<sub>3</sub>O<sup>+</sup>  138.0662", 24, BLUE).move_to([-4.6, 3.2, 0])
        f1 = mk("C<sub>7</sub>H<sub>8</sub>NO<sub>2</sub><sup>+</sup>  138.0550", 24, RED).move_to([4.4, 3.2, 0])
        readout = always_redraw(lambda: M(f"{mass.get_value():.4f}", 35, INK).move_to([0, 3.2, 0]))
        with self.narrate(
            "Slide to another possible ion, same integer mass, different atoms. The slow waves barely notice. "
            "The fast ones spin."
        ) as vo:
            self.play(FadeIn(f0), run_time=vo.left(0.12))
            self.remove(big)
            self.add(readout)
            self.play(mass.animate.set_value(M1), run_time=vo.left(0.8), rate_func=smooth)
            self.play(FadeIn(f1), run_time=vo.left())
        bars1 = [bar_for(r, M1, RED, dx=0.3) for r in rows]
        box = SurroundingRectangle(VGroup(*bars0[3:], *bars1[3:]), color=YELLOW, buff=0.15)
        with self.narrate(
            "The difference lives in the fast waves: the decimals that tell elements apart."
        ) as vo:
            self.play(LaggedStart(*[TransformFromCopy(d, b) for d, b in zip(dots, bars1)], lag_ratio=0.2),
                      run_time=vo.left(0.55))
            self.play(Create(box), run_time=vo.left())
        ffn = boxed(T("feed-forward\nnetwork", 22, PURPLE), PURPLE, pad=0.2, opacity=0.1).move_to([4.6, 0.25, 0])
        vec = vector_column(12).next_to(ffn, RIGHT, buff=0.4)
        vec_lbl = T("1,024", 20, PURPLE).next_to(vec, DOWN, buff=0.15)
        intensity_in = T("+ raw m/z, intensity", 18, GREY).next_to(ffn, UP, buff=0.2)
        arrow = Arrow([code_x + 0.25, 0.25, 0], ffn.get_left(), buff=0.1, color=GREY, stroke_width=3)
        card = term_card("mass-tolerant Fourier features",
                         "6,000 fixed frequencies, sine and cosine each: integer part and decimals",
                         width=6.6).move_to([-0.6, -3.15, 0])
        with self.narrate(
            "Sines and cosines at six thousand frequencies go through a feed-forward network, joined by the raw "
            "m/z and intensity: 1,024 numbers per peak.",
            spoken="Sines and cosines at six thousand frequencies go through a feed-forward network, joined by the raw "
                   "m z and intensity: ten twenty-four numbers per peak.",
        ) as vo:
            self.play(FadeOut(VGroup(*bars1, box, f1)), mass.animate.set_value(M0), run_time=0.6)
            self.play(FadeIn(ffn), FadeIn(intensity_in), GrowArrow(arrow), run_time=vo.left(0.3))
            self.play(GrowFromEdge(vec, LEFT), FadeIn(vec_lbl), run_time=vo.left(0.4))
            self.play(FadeIn(card, shift=UP * 0.2), run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.7)

    # ------------------------------------------------------------------ 5. attention and the embedding
    def attention(self, tk):
        head = heading("Step two: the model")
        cells, pre, pre_lbl = tk["cells"], tk["pre"], tk["pre_lbl"]
        mzs = tk["mzs"]
        k195, k138, k110 = (int(np.argmin(np.abs(mzs - m))) for m in (195.0877, M0, 110.0713))
        row = VGroup(*cells, pre, pre_lbl)

        rng = np.random.default_rng(11)
        allc = [pre] + [c[0] for c in cells]
        arcs = VGroup(*[arc_over(allc[a], allc[b], opacity=float(rng.uniform(0.05, 0.4)))
                        for a in range(len(allc)) for b in range(a + 1, len(allc))])
        layers = T("7 layers  ·  8 heads  ·  116M parameters", 24, PURPLE).move_to(UP * 2.9)
        with self.narrate(
            "Then a transformer: seven layers in which every token attends to every other, 116 million parameters."
        ) as vo:
            self.play(FadeIn(head), FadeIn(row), run_time=vo.left(0.2))
            self.play(LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.01), run_time=vo.left(0.7))
            self.play(FadeIn(layers), run_time=vo.left())

        gap1 = arc_over(cells[k195][0], cells[k138][0], YELLOW, 5)
        gap1_lbl = VGroup(M("195.0877 − 138.0662 = 57.0215", 20, YELLOW),
                          mk("CH<sub>3</sub>NCO left: the loss from part 2", 20, INK)).arrange(DOWN, buff=0.08)
        gap1_lbl.next_to(gap1, UP, buff=0.12)
        with self.narrate(
            "Remember caffeine losing CH3NCO? The peaks at 195 and 138 sit exactly 57.0215 daltons apart.",
            spoken="Remember caffeine losing C H 3 N C O? The peaks at 195 and 138 sit exactly fifty-seven point "
                   "oh two one five daltons apart.",
        ) as vo:
            self.play(arcs.animate.set_stroke(opacity=0.06), FadeOut(layers), run_time=vo.left(0.2))
            self.play(Create(gap1), cells[k195][1].animate.set_color(YELLOW), cells[k138][1].animate.set_color(YELLOW),
                      run_time=vo.left(0.4))
            self.play(FadeIn(gap1_lbl), run_time=vo.left())
        formula = mk("score(i, j)  =  q<sub>i</sub> · k<sub>j</sub>  +  bias( Φ(m<sub>i</sub>) − Φ(m<sub>j</sub>) )", 30, INK)
        formula.move_to(UP * 2.75)
        gap2 = arc_over(cells[k138][0], cells[k110][0], YELLOW, 5)
        gap2_lbl = M("27.9949 = CO", 18, YELLOW).next_to(gap2, UP, buff=0.08)
        with self.narrate(
            "So DreaMS, borrowing from Graphormer, adds an attention bias from the difference of two peaks' Fourier codes: "
            "neutral losses become directly visible."
        ) as vo:
            self.play(Write(formula), run_time=vo.left(0.45))
            self.play(Create(gap2), FadeIn(gap2_lbl), cells[k110][1].animate.set_color(YELLOW), run_time=vo.left(0.6))
        self.wait(0.3)

        out_vec = vector_column(12, seed=2).move_to([-4.9, 1.6, 0])
        out_lbl = VGroup(T("the embedding", 24, PURPLE), T("1,024 numbers", 18, GREY)).arrange(DOWN, aligned_edge=LEFT,
                                                                                             buff=0.06)
        out_lbl.next_to(out_vec, RIGHT, buff=0.3)
        spokes = VGroup(*[arc_over(c[0], pre, PURPLE, 4) for c in cells])
        with self.narrate(
            "After seven layers, the precursor token's final state, 1,024 numbers, is the spectrum's embedding.",
            spoken="After seven layers, the precursor token's final state, ten twenty-four numbers, is the spectrum's embedding.",
        ) as vo:
            self.play(FadeOut(VGroup(formula, gap1, gap1_lbl, gap2, gap2_lbl, arcs)), run_time=0.5)
            self.play(LaggedStart(*[ShowPassingFlash(s, time_width=0.5) for s in spokes], lag_ratio=0.08),
                      pre.animate.set_fill(PURPLE, 0.9).set_stroke(PURPLE), run_time=vo.left(0.45))
            self.play(TransformFromCopy(pre, out_vec), FadeIn(out_lbl), run_time=vo.left(0.7))
        self.wait(0.3)
        self.play(FadeOut(VGroup(out_vec, out_lbl, pre, pre_lbl)), *[c[1].animate.set_color(GREY) for c in cells],
                  run_time=0.6)
        self.head = head

    # ------------------------------------------------------------------ 6. pretraining
    def pretraining(self, tk):
        cells = tk["cells"]
        head = self.swap_heading(self.head, "Step three: training with no labels")
        s = load_msg(CAFFEINE_CE_SERIES[60])
        plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 20), width=9, height=2.6).move_to(DOWN * 1.6)
        with self.narrate("Training without labels works the way BERT did: hide part of the input, and ask for it back.") as vo:
            self.play(*[ReplacementTransform(c[0], p) for c, p in zip(cells, plot.peaks)],
                      *[FadeOut(c[1]) for c in cells], FadeIn(plot.axes), run_time=vo.left(0.8))

        masked_mz = [M0, 110.0713, 69.0447, 83.0603]
        tray_x = [-1.2, 0.2, 1.6, 3.0]
        lifted, qs = VGroup(), VGroup()
        for m, x in zip(masked_mz, tray_x):
            h = max(plot.peak(m).get_length() * 0.6, 0.15)
            target = Line([x, 0.5, 0], [x, 0.5 + h, 0], color=YELLOW, stroke_width=4)
            lifted.add(target)
            qs.add(T("m/z = ?", 18, YELLOW).next_to(target, DOWN, buff=0.12))
        sticks = VGroup(*[plot.peak(m) for m in masked_mz])
        with self.narrate(
            "Pick 30 percent of the peaks, favouring intense ones, and erase their m/z but keep their intensity: "
            "the model knows how tall, not where."
        ) as vo:
            self.play(*[s_.animate.set_color(YELLOW) for s_ in sticks], run_time=vo.left(0.3))
            self.play(*[ReplacementTransform(a, b) for a, b in zip(sticks.copy(), lifted)],
                      *[s_.animate.set_stroke(opacity=0.0) for s_ in sticks], run_time=vo.left(0.5))
            self.play(FadeIn(qs), run_time=vo.left())

        self.play(FadeOut(plot), FadeOut(qs[1:]), FadeOut(lifted[1:]),
                  VGroup(lifted[0], qs[0]).animate.move_to([-5.2, 1.6, 0]), run_time=0.7)
        hist_ax = Axes(x_range=[0, 1000, 100], y_range=[0, 1, 0.5], x_length=10, y_length=2.4, tips=False,
                       axis_config={"color": GREY, "stroke_width": 2, "include_ticks": True, "tick_size": 0.04},
                       y_axis_config={"stroke_opacity": 0.0, "include_ticks": False}).move_to([0.6, -1.6, 0])
        nums = VGroup(*[M(f"{v}", 16, GREY).next_to(hist_ax.c2p(v, 0), DOWN, buff=0.1) for v in range(0, 1001, 200)])
        n_drawn = 400  # 20,000 real bins, drawn as 400 so the strokes stay visible
        centres = (np.arange(n_drawn) + 0.5) * 1000 / n_drawn
        p = 0.02 + 0.06 * np.exp(-((centres - 300) / 180) ** 2) + np.exp(-((centres - 138) / 6) ** 2) \
            + 0.3 * np.exp(-((centres - 110) / 5) ** 2)
        p = p / p.max()
        bars = VGroup(*[Line(hist_ax.c2p(c, 0), hist_ax.c2p(c, max(v, 0.004)), color=PURPLE, stroke_width=2)
                        for c, v in zip(centres, p)])
        hist_lbl = T("20,000 bins of 0.05 Da, from 0 to 1,000", 22, GREY).move_to([0.6, 0.35, 0])
        model_chip = chip("DreaMS", PURPLE, 24).move_to([-2.8, 1.6, 0])
        arrow = Arrow(lifted[0].get_right() + RIGHT * 0.2, model_chip.get_left(), color=GREY, buff=0.1, stroke_width=3)
        with self.narrate(
            "The model guesses each position as probabilities over twenty thousand bins, 0.05 daltons wide.",
            spoken="The model guesses each position as probabilities over twenty thousand bins, five hundredths of a dalton wide.",
        ) as vo:
            self.play(FadeIn(model_chip), GrowArrow(arrow), run_time=vo.left(0.2))
            self.play(Create(hist_ax), FadeIn(nums), FadeIn(hist_lbl), run_time=vo.left(0.3))
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.004), run_time=vo.left(0.8))

        zoom_ax = Axes(x_range=[137.5, 138.65, 0.25], y_range=[0, 1, 0.5], x_length=10, y_length=2.4, tips=False,
                       axis_config={"color": GREY, "stroke_width": 2, "include_ticks": False},
                       y_axis_config={"stroke_opacity": 0.0}).move_to(hist_ax)
        edges = np.round(np.arange(137.5, 138.64, 0.05), 2)
        zp = 0.8 * np.exp(-((edges + 0.025 - 138.075) / 0.06) ** 2) + 0.02
        bw = zoom_ax.x_length * 0.05 / 1.15
        zbars = VGroup(*[
            Rectangle(width=bw * 0.85, height=max(v, 0.01) * 2.4, stroke_width=0,
                      fill_color=GOLD if abs(e - 138.05) < 1e-6 else PURPLE, fill_opacity=0.9)
            .move_to(zoom_ax.c2p(e + 0.025, 0), aligned_edge=DOWN)
            for e, v in zip(edges, zp)
        ])
        znums = VGroup(*[M(f"{v:.2f}", 16, GREY).next_to(zoom_ax.c2p(v, 0), DOWN, buff=0.1)
                         for v in [137.5, 137.75, 138.0, 138.25, 138.5]])
        zlbl = T("zoomed in: each bar is one 0.05 Da bin", 22, GREY).move_to(hist_lbl)
        gold_bar = zbars[int(np.argmin(np.abs(edges - 138.05)))]
        gold_tag = M("138.05 to 138.10: holds 138.0662", 18, GOLD).next_to(gold_bar, UP, buff=0.12)
        with self.narrate("Zoom in, and the right bin holds most of the probability.") as vo:
            self.play(FadeOut(bars), FadeOut(nums), FadeOut(hist_lbl), FadeIn(zlbl), Transform(hist_ax, zoom_ax),
                      run_time=vo.left(0.3))
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in zbars], lag_ratio=0.03), FadeIn(znums),
                      run_time=vo.left(0.6))
            self.play(FadeIn(gold_tag), run_time=vo.left())
        self.wait(0.4)

        # why a distribution: two plausible places
        self.play(FadeOut(VGroup(zbars, znums, gold_tag, zlbl)), run_time=0.5)
        bi_x = np.linspace(137.5, 138.65, 300)
        bi = 0.75 * np.exp(-((bi_x - 137.8) / 0.04) ** 2) + 0.68 * np.exp(-((bi_x - 138.35) / 0.04) ** 2)
        curve = VMobject(color=PURPLE, stroke_width=4).set_points_smoothly([zoom_ax.c2p(x, y) for x, y in zip(bi_x, bi)])
        fill = curve.copy().set_stroke(width=0).set_fill(PURPLE, 0.25)
        fill.add_points_as_corners([zoom_ax.c2p(138.65, 0), zoom_ax.c2p(137.5, 0), zoom_ax.c2p(137.5, bi[0])])
        mean_x = float((bi_x * bi).sum() / bi.sum())
        reg = DashedLine(zoom_ax.c2p(mean_x, 0), zoom_ax.c2p(mean_x, 1.0), color=RED, stroke_width=4)
        reg_lbl = T("regression: the average, which fits neither", 20, RED).next_to(reg, UP, buff=0.1)
        both = T("a distribution keeps both bets", 20, PURPLE).next_to(zoom_ax.x_axis, DOWN, buff=0.2)
        with self.narrate(
            "Why bins? When two positions fit, a distribution keeps both, while regression averages them "
            "into a mass that fits neither. The authors found this critical."
        ) as vo:
            self.play(Create(curve), FadeIn(fill), FadeIn(both), run_time=vo.left(0.35))
            self.play(Create(reg), FadeIn(reg_lbl), run_time=vo.left(0.35))
        self.wait(0.3)
        self.play(FadeOut(VGroup(curve, fill, reg, reg_lbl, both, hist_ax, model_chip, arrow, lifted[0], qs[0])),
                  run_time=0.6)

        # retention order
        t_ax = Axes(x_range=[0, 10, 1], y_range=[0, 1, 1], x_length=9, y_length=1.6, tips=False,
                    axis_config={"color": GREY, "include_ticks": False},
                    y_axis_config={"stroke_opacity": 0.0}).move_to(DOWN * 0.3)
        tx = np.linspace(0, 10, 400)
        chrom_y = sum(a * np.exp(-((tx - c) / w) ** 2) for a, c, w in [(0.5, 2.1, 0.15), (0.9, 3.4, 0.2),
                                                                         (0.35, 5.0, 0.12), (0.8, 6.6, 0.18),
                                                                         (0.45, 8.3, 0.15)])
        chrom = VMobject(color=BLUE, stroke_width=3).set_points_smoothly([t_ax.c2p(a, b) for a, b in zip(tx, chrom_y)])
        t_lbl = T("retention time: when each compound leaves the column", 20, GREY).next_to(t_ax, DOWN, buff=0.2)
        sa = chip("spectrum A", BLUE, 22).next_to(t_ax.c2p(6.6, 0.8), UP, buff=0.25)
        sb = chip("spectrum B", BLUE, 22).next_to(t_ax.c2p(3.4, 0.9), UP, buff=0.25)
        ask = T("which came out first?", 26, PURPLE).move_to(UP * 2.4)
        weights = T("loss  =  0.8 × masked m/z  +  0.2 × retention order", 26, INK).move_to(DOWN * 2.7)
        with self.narrate(
            "A second, smaller task: which of two spectra from one run left the chromatography column first?"
        ) as vo:
            self.play(Create(t_ax), Create(chrom), FadeIn(t_lbl), run_time=vo.left(0.25))
            self.play(FadeIn(sa, shift=DOWN * 0.2), FadeIn(sb, shift=DOWN * 0.2), FadeIn(ask), run_time=vo.left(0.4))
            self.play(Write(weights), run_time=vo.left())
        self.play(FadeOut(VGroup(t_ax, chrom, t_lbl, sa, sb, ask, weights)), run_time=0.5)

        # m/z shift augmentation
        plot2 = SpectrumPlot(s.mzs, s.ints, x_range=(40, 260, 20), width=10, height=2.8).move_to(DOWN * 0.6)
        a_, b_ = plot2.peak(M0).get_top(), plot2.peak(195.0877).get_top()
        y = max(a_[1], b_[1]) + 0.35
        ln = DoubleArrow([a_[0], y, 0], [b_[0], y, 0], color=YELLOW, buff=0, stroke_width=3,
                         max_tip_length_to_length_ratio=0.08)
        gb = VGroup(ln, M("57.0215", 20, YELLOW).next_to(ln, UP, buff=0.08))
        shift_lbl = T("1 time in 5: shift every m/z by a random 0 to 50 Da", 24, INK).move_to(UP * 2.6)
        dx = plot2.axes.c2p(40 + 23.4, 0)[0] - plot2.axes.c2p(40, 0)[0]
        compute = chip("pretraining: 48 hours on 8 A100 GPUs", GREY, 22).move_to(DOWN * 3.0)
        with self.narrate(
            "And one time in five, every m/z shifts by up to 50 daltons: positions break, gaps survive."
        ) as vo:
            self.play(Create(plot2.axes), plot2.grow(), FadeIn(gb), FadeIn(shift_lbl), run_time=vo.left(0.35))
            self.play(plot2.peaks.animate.shift(RIGHT * dx), gb.animate.shift(RIGHT * dx), run_time=vo.left(0.4))
            self.play(Indicate(gb[1], color=YELLOW, scale_factor=1.3), FadeIn(compute), run_time=vo.left())
        self.play(FadeOut(VGroup(plot2, gb, shift_lbl, compute)), run_time=0.6)
        self.head = head

    # ------------------------------------------------------------------ 7. what emerged
    def what_emerged(self):
        head = self.swap_heading(self.head, "Did it learn chemistry?")
        emb = vector_column(12, seed=2).move_to([-4.8, 0.3, 0])
        emb_lbl = T("frozen embedding", 20, PURPLE).next_to(emb, DOWN, buff=0.2)
        lin = boxed(T("one linear\nlayer", 20, PURPLE), PURPLE, pad=0.15, opacity=0.1).move_to([-2.6, 0.3, 0])
        bit_names = ["aromatic ring", "N in a ring", "C=O", "OH", "CH3 group", "S", "halogen", "N–C=O"]
        bits = VGroup(*[
            VGroup(Square(0.34, stroke_color=GREEN, stroke_width=2, fill_color=GREEN, fill_opacity=0.0),
                   T(nm, 20, INK)).arrange(RIGHT, buff=0.2) for nm in bit_names
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0.6, 0.3, 0])
        bits_lbl = T("MACCS substructure bits", 20, GREEN).next_to(bits, UP, buff=0.25)
        a1 = Arrow(emb.get_right(), lin.get_left(), color=GREY, buff=0.12, stroke_width=3)
        a2 = Arrow(lin.get_right(), bits.get_left(), color=GREY, buff=0.12, stroke_width=3)
        with self.narrate(
            "Did it learn chemistry? Train one linear layer on the frozen embedding to predict substructure bits."
        ) as vo:
            self.play(FadeIn(emb), FadeIn(emb_lbl), run_time=vo.left(0.2))
            self.play(GrowArrow(a1), FadeIn(lin), GrowArrow(a2), run_time=vo.left(0.35))
            self.play(FadeIn(bits, lag_ratio=0.1), FadeIn(bits_lbl), run_time=vo.left())

        prog_ax = Line([3.6, -1.8, 0], [6.4, -1.8, 0], color=DIM, stroke_width=6)
        step = ValueTracker(0)
        prog = always_redraw(lambda: Line([3.6, -1.8, 0], [3.6 + 2.8 * max(step.get_value(), 0.001), -1.8, 0],
                                          color=PURPLE, stroke_width=6))
        prog_lbl = T("pretraining progress", 18, GREY).next_to(prog_ax, DOWN, buff=0.15)
        prec = always_redraw(lambda: VGroup(T("probe precision", 22, GREY),
                                            M(f"{0.81 + 0.03 * step.get_value():.2f}", 44, GREEN))
                             .arrange(DOWN, buff=0.15).move_to([5.0, 0.4, 0]))
        lit = [0, 1, 2, 3, 4, 7, 6, 5]
        with self.narrate(
            "As pretraining went on, probe precision rose from 0.81 to 0.84 while recall climbed. "
            "Substructures emerged from spectra alone.",
            spoken="As pretraining went on, probe precision rose from point eight one to point eight four while recall "
                   "climbed. Substructures emerged from spectra alone.",
        ) as vo:
            self.play(FadeIn(prog_ax), FadeIn(prog), FadeIn(prog_lbl), FadeIn(prec), run_time=vo.left(0.15))
            self.play(step.animate.set_value(1),
                      LaggedStart(*[bits[k][0].animate.set_fill(opacity=0.8) for k in lit], lag_ratio=0.3),
                      run_time=vo.left(0.8), rate_func=linear)
        self.play(FadeOut(VGroup(lin, a1, a2, bits, bits_lbl, prog_ax, prog, prog_lbl, prec, emb_lbl)), run_time=0.5)

        # embedding space, schematic
        rng = np.random.default_rng(8)
        cl_centres = [(-1.5, 1.2), (1.7, 1.6), (0.3, -1.1), (3.4, -0.6), (-2.6, -1.6)]
        shapes = [Dot, Square, Triangle]
        pts = VGroup()
        for cx, cy in cl_centres:
            for k in range(9):
                kind = shapes[k % 3]
                mob = Dot(radius=0.07, color=BLUE) if kind is Dot else kind(color=BLUE, fill_opacity=1,
                                                                             stroke_width=0).scale(0.07)
                pts.add(mob.move_to([cx + rng.normal(0, 0.28), cy + rng.normal(0, 0.28), 0]))
        circles = VGroup(*[Circle(0.75, color=GREEN, stroke_width=2).move_to([cx, cy, 0]) for cx, cy in cl_centres])
        legend = VGroup(
            T("each mark: one spectrum", 18, BLUE),
            T("shape: adduct / collision energy", 18, GREY),
            T("circle: one molecule", 18, GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).to_corner(DR, buff=0.5)
        foot = footnote("schematic of the paper's Fig. 3e")
        with self.narrate(
            "And in the authors' examples, spectra of one molecule land close together, across adducts and collision energies."
        ) as vo:
            self.play(emb.animate.scale(0.6).to_corner(UR, buff=0.5),
                      LaggedStart(*[FadeIn(p, scale=0.5) for p in pts], lag_ratio=0.02), FadeIn(legend), FadeIn(foot),
                      run_time=vo.left(0.5))
            self.play(Create(circles), run_time=vo.left())
        self.wait(0.3)

        # fine-tuning heads
        self.play(FadeOut(VGroup(pts, circles, legend, foot)), emb.animate.scale(1 / 0.6).move_to([-4.8, 0, 0]),
                  run_time=0.6)
        heads = VGroup(*[chip(t, PURPLE, 24) for t in ["spectral similarity", "fingerprint", "molecular properties",
                                                        "fluorine: yes or no?"]]).arrange(DOWN, aligned_edge=LEFT,
                                                                                        buff=0.35).move_to([-0.6, 0, 0])
        h_arrows = VGroup(*[Arrow(emb.get_right(), h.get_left(), color=GREY, buff=0.15, stroke_width=3) for h in heads])
        with self.narrate(
            "Fine-tuning adds small heads, trained with the whole network on labelled data: similarity, fingerprints, "
            "properties, fluorine."
        ) as vo:
            self.play(LaggedStart(*[AnimationGroup(GrowArrow(a), FadeIn(h, shift=RIGHT * 0.2))
                                    for a, h in zip(h_arrows, heads)], lag_ratio=0.35), run_time=vo.left(0.85))

        # NPLIB1 table
        rows_ = [("DreaMS", 32.7, 67.7, 75.4, PURPLE), ("MIST", 29.4, 63.5, 72.2, GREY),
                 ("MIST contrastive + fp", 30.7, 68.9, 75.7, GREY)]
        cells_t = [[T(h, 22, GREY) for h in ["", "top 1", "top 10", "top 20"]]]
        for name, a, b, c, col in rows_:
            cells_t.append([T(name, 22, col), M(f"{a}", 24), M(f"{b}", 24), M(f"{c}", 24)])
        grid = VGroup()
        for r, row in enumerate(cells_t):
            for cidx, mob in enumerate(row):
                if cidx == 0:
                    mob.move_to([1.4, 1.2 - 0.6 * r, 0], aligned_edge=RIGHT)
                else:
                    mob.move_to([1.3 + 1.3 * cidx, 1.2 - 0.6 * r, 0])
                grid.add(mob)
        table_title = T("NPLIB1 fingerprint retrieval: % with the right molecule in the top k", 22, INK).move_to([1.6, 2.0, 0])
        best = VGroup(SurroundingRectangle(cells_t[1][1], color=YELLOW, buff=0.08),
                      SurroundingRectangle(cells_t[3][2], color=YELLOW, buff=0.08),
                      SurroundingRectangle(cells_t[3][3], color=YELLOW, buff=0.08))
        with self.narrate(
            "On the small NPLIB1 fingerprint benchmark, DreaMS put the right molecule first 32.7 percent of the time; "
            "MIST's best managed 30.7, but led from the top ten on.",
            spoken="On the small N P lib one fingerprint benchmark, DreaMS put the right molecule first thirty-two point "
                   "seven percent of the time; mist's best managed thirty point seven, but led from the top ten on.",
        ) as vo:
            self.play(FadeOut(VGroup(h_arrows, heads[0], heads[2], heads[3])),
                      heads[1].animate.move_to([-3.7, 0, 0]), emb.animate.move_to([-5.8, 0, 0]), run_time=0.6)
            self.play(FadeIn(table_title), FadeIn(VGroup(*cells_t[0], *[r[0] for r in cells_t[1:]],
                                                         *[r[1] for r in cells_t[1:]])), run_time=vo.left(0.25))
            self.play(Create(best[0]), run_time=vo.left(0.35))
            self.play(FadeIn(VGroup(*[r[2] for r in cells_t[1:]], *[r[3] for r in cells_t[1:]])), run_time=vo.left(0.4))
            self.play(Create(best[1]), Create(best[2]), run_time=vo.left())
        self.wait(0.3)

        # fluorine
        self.play(FadeOut(VGroup(grid, table_title, best, heads[1])), run_time=0.5)
        w = 7.2
        b1 = Rectangle(width=w * 0.91, height=0.6, stroke_width=0, fill_color=PURPLE, fill_opacity=0.85)
        b2 = Rectangle(width=w * 0.51, height=0.6, stroke_width=0, fill_color=GREY, fill_opacity=0.7)
        b1.move_to([-2.6, 0.5, 0], aligned_edge=LEFT)
        b2.move_to([-2.6, -0.6, 0], aligned_edge=LEFT)
        l1 = VGroup(T("DreaMS", 22, PURPLE).next_to(b1, LEFT, buff=0.2), M(".91", 24, INK).next_to(b1, RIGHT, buff=0.2))
        l2 = VGroup(T("SIRIUS", 22, GREY).next_to(b2, LEFT, buff=0.2), M("≤ .51", 24, INK).next_to(b2, RIGHT, buff=0.2))
        f_title = T("Does this molecule contain fluorine?  Precision", 24, INK).move_to([0.9, 1.7, 0])
        f_note = T("DreaMS at recall .57; SIRIUS at any threshold", 18, GREY).move_to([0.9, -1.6, 0])
        with self.narrate(
            "For spotting fluorine, it reached 91 percent precision at 57 percent recall. SIRIUS never got above 51 percent."
        ) as vo:
            self.play(FadeIn(f_title), GrowFromEdge(b1, LEFT), FadeIn(l1), run_time=vo.left(0.5))
            self.play(GrowFromEdge(b2, LEFT), FadeIn(l2), FadeIn(f_note), run_time=vo.left())
        self.play(FadeOut(VGroup(b1, b2, l1, l2, f_title, f_note, emb)), run_time=0.5)

        # the Atlas
        rng = np.random.default_rng(21)
        pts_xy = np.c_[rng.uniform(-6.0, 6.0, 140), rng.uniform(-2.7, 2.5, 140)]
        nodes = VGroup(*[Dot([x, y, 0], radius=0.05, color=BLUE) for x, y in pts_xy])
        edges = VGroup()
        for p in pts_xy:
            for j in np.argsort(np.linalg.norm(pts_xy - p, axis=1))[1:4]:
                edges.add(Line([*p, 0], [*pts_xy[j], 0], color=TEAL, stroke_width=1.2, stroke_opacity=0.6))
        atlas_lbl = T("DreaMS Atlas: 201M spectra  →  34M nodes, each linked to its 3 nearest", 24, INK)
        atlas_lbl.to_edge(DOWN, buff=0.35).add_background_rectangle(color=BG, opacity=0.85, buff=0.1)
        with self.narrate(
            "And 201 million spectra became the DreaMS Atlas: a graph of 34 million nodes, each linked to its three "
            "nearest neighbours."
        ) as vo:
            self.play(FadeIn(nodes, lag_ratio=0.01), run_time=vo.left(0.3))
            self.play(Create(edges, lag_ratio=0.003), FadeIn(atlas_lbl), run_time=vo.left(0.8))
        self.wait(0.3)
        self.play(FadeOut(VGroup(nodes, edges, atlas_lbl)), run_time=0.6)
        self.head = head

    # ------------------------------------------------------------------ 8. caveats
    def caveats(self):
        head = self.swap_heading(self.head, "How much should we believe?")
        items = [
            "scaling shown on a zero-shot proxy",
            "no from-scratch baseline",
            "positive mode, charge 1, ≤ 1,000 Da",
            "design choices scored on NIST20",
            "MassSpecGym: 82% shrank to 6.7%",
            "gain unknown when labels abound",
        ]
        lst = VGroup(*[
            VGroup(M(f"{k + 1}", 24, YELLOW), T(t, 24, INK)).arrange(RIGHT, buff=0.3) for k, t in enumerate(items)
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.42).to_edge(LEFT, buff=0.6).shift(DOWN * 0.3)
        right = np.array([3.6, 0.0, 0])

        pr = VGroup(chip("embedding cosine", PURPLE, 22), T("≈ ?", 30, YELLOW), chip("Tanimoto", GREEN, 22)) \
            .arrange(RIGHT, buff=0.25).move_to(right)
        with self.narrate(
            "Now the caveats. First, the scaling evidence is a proxy: raw embedding similarity against molecular "
            "similarity, not downstream results."
        ) as vo:
            self.play(FadeIn(lst[0], shift=RIGHT * 0.2), run_time=vo.left(0.3))
            self.play(FadeIn(pr), run_time=vo.left(0.5))
        cmp_ = VGroup(chip("pretrained → fine-tuned", PURPLE, 22), T("vs", 24, GREY),
                      chip("random init → fine-tuned", GREY, 22)).arrange(DOWN, buff=0.2).move_to(right)
        miss = T("not reported", 22, RED).next_to(cmp_, DOWN, buff=0.25)
        with self.narrate(
            "Second, there is no from-scratch fine-tuning baseline, so what pretraining itself adds is unmeasured."
        ) as vo:
            self.play(FadeIn(lst[1], shift=RIGHT * 0.2), FadeOut(pr), run_time=vo.left(0.3))
            self.play(FadeIn(cmp_), FadeIn(miss), run_time=vo.left(0.6))
        with self.narrate(
            "Third, the scope: positive mode, charge one, up to a thousand daltons. This competition also has negative-mode spectra."
        ) as vo:
            self.play(FadeIn(lst[2], shift=RIGHT * 0.2), FadeOut(VGroup(cmp_, miss)), run_time=vo.left(0.4))
        prov = VGroup(
            VGroup(T("training data", 22, GREY), T("GeMS only, no NIST", 22, GREEN)).arrange(RIGHT, buff=0.3),
            VGroup(T("host's allowed list", 22, GREY), T("names DreaMS", 22, GREEN)).arrange(RIGHT, buff=0.3),
            VGroup(T("design choices", 22, GREY), T("scored on NIST20", 22, YELLOW)).arrange(RIGHT, buff=0.3),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(right)
        with self.narrate(
            "Fourth, the competition bans NIST data. DreaMS never trained on it, and the host's allowed list names it, "
            "but its design choices were scored on NIST20, so this repo handled it with care."
        ) as vo:
            self.play(FadeIn(lst[3], shift=RIGHT * 0.2), run_time=vo.left(0.15))
            for line_ in prov:
                self.play(FadeIn(line_, shift=LEFT * 0.2), run_time=vo.left(0.3))

        wild = M("82.41%", 72, RED).move_to(right + UP * 0.6)
        wild_lbl = T("hit@1, DreaMS + ChemBERTa, formula known", 20, GREY).next_to(wild, UP, buff=0.25)
        with self.narrate(
            "Fifth, on MassSpecGym retrieval, DreaMS with a ChemBERTa molecule encoder seemed to rank the answer "
            "first 82 percent of the time."
        ) as vo:
            self.play(FadeOut(prov), FadeIn(lst[4], shift=RIGHT * 0.2), run_time=vo.left(0.3))
            self.play(FadeIn(wild, scale=1.3), FadeIn(wild_lbl), run_time=vo.left(0.6))
        fixed = M("6.70%", 72, INK).move_to(wild)
        strike = Line(wild.get_left(), wild.get_right(), color=RED, stroke_width=5)
        others = VGroup(T("JESTR 11.82%", 22, GREY), T("MIST 9.57%", 22, GREY)).arrange(RIGHT, buff=0.6)
        others.next_to(fixed, DOWN, buff=0.45)
        weak = T("molecule side frozen: a weak test,\nbut a sobering one", 22, YELLOW).next_to(others, DOWN, buff=0.35)
        with self.narrate(
            "That was the SMILES-formatting shortcut from part 3. Canonicalised, it fell to 6.7 percent, below JESTR "
            "and MIST: a weak test, but a sobering one.",
            spoken="That was the smiles formatting shortcut from part 3. Canonicalised, it fell to six point seven "
                   "percent, below jester and mist: a weak test, but a sobering one.",
        ) as vo:
            self.play(Create(strike), run_time=vo.left(0.15))
            self.play(FadeOut(VGroup(wild, strike), shift=UP * 0.3), FadeIn(fixed, shift=UP * 0.3), run_time=vo.left(0.2))
            self.play(FadeIn(others), run_time=vo.left(0.3))
            self.play(FadeIn(weak), run_time=vo.left(0.5))

        small = Rectangle(width=0.25, height=0.3, stroke_width=0, fill_color=TEAL, fill_opacity=1)
        large = Rectangle(width=4.0, height=0.3, stroke_width=0, fill_color=TEAL, fill_opacity=1)
        lb = VGroup(
            VGroup(T("~25k labelled spectra (similarity fine-tune)", 20, GREY), small)
            .arrange(DOWN, aligned_edge=LEFT, buff=0.12),
            VGroup(T("millions of labelled spectra", 20, GREY), large).arrange(DOWN, aligned_edge=LEFT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to(right)
        with self.narrate(
            "Finally, pretraining usually helps most when labels are scarce, like the 25 thousand spectra behind the "
            "similarity head. With millions, the gain is unknown."
        ) as vo:
            self.play(FadeOut(VGroup(fixed, wild_lbl, others, weak)), FadeIn(lst[5], shift=RIGHT * 0.2),
                      run_time=vo.left(0.25))
            self.play(FadeIn(lb[0]), run_time=vo.left(0.35))
            self.play(FadeIn(lb[1]), run_time=vo.left())
        keep = VGroup(*[chip(t, PURPLE, 24) for t in [
            "curated data over raw volume", "mass codes for integer and decimals", "attention to gaps",
            "masses as distributions, not numbers",
        ]]).arrange(DOWN, buff=0.3).move_to(DOWN * 0.2)
        keep_title = T("What carries over regardless", 30, INK).next_to(keep, UP, buff=0.5)
        with self.narrate(
            "What carries over: curated data, mass codes for integer and decimals, attention to gaps, "
            "and masses as distributions."
        ) as vo:
            self.play(FadeOut(VGroup(lst, lb, head)), run_time=0.6)
            self.play(FadeIn(keep_title), LaggedStart(*[FadeIn(k, shift=UP * 0.15) for k in keep], lag_ratio=0.5),
                      run_time=vo.left(0.85))
        nxt = T("Next: writing molecules no database has", 26, GREY).to_edge(DOWN, buff=0.6)
        with self.narrate("Next: models that skip the database, and write the molecule down from scratch.") as vo:
            self.play(FadeIn(nxt), run_time=vo.left(0.4))
        self.wait(0.6)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
