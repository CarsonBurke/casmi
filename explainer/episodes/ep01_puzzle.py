"""Part 1. The puzzle: one molecule, twenty-five guesses.

Cold open on a real spectrum (caffeine, revealed at the end of the beat), the task and its inputs,
MRR@25, what counts as "the same molecule", the three populations, CASMI history, the leaderboard
as a noisy measuring instrument, and the series roadmap.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from lib.mol import CAFFEINE, Molecule  # noqa: E402
from lib.spectrum import CAFFEINE_CE_SERIES, SpectrumPlot, load_msg  # noqa: E402
from lib.style import *  # noqa: E402,F403
from lib.voice import VoiceScene  # noqa: E402

# 24 real isomers of caffeine (all C8H10N4O2, 194.080 Da): methyl/ethyl/propyl xanthines. Every one has a
# distinct tautomer-canonical InChIKey-14 (checked with RDKit), so the list really holds 25 different answers.
ISOMERS = [
    "Cn1c(=O)c2ncn(C)c2n(C)c1=O",
    "Cc1nc2c([nH]1)c(=O)n(C)c(=O)n2C",
    "CCn1c(=O)c2[nH]cnc2n(C)c1=O",
    "CCCn1c(=O)[nH]c(=O)c2[nH]cnc21",
    "Cc1nc2[nH]c(=O)n(C)c(=O)c2n1C",
    "CCn1cnc2c1c(=O)[nH]c(=O)n2C",
    "CCn1c(=O)n(C)c(=O)c2[nH]cnc21",
    "Cc1nc2c(c(=O)[nH]c(=O)n2C)n1C",
    "CCCn1c(=O)[nH]c2nc[nH]c2c1=O",
    "CCn1c(=O)[nH]c(=O)c2c1ncn2C",
    "CCc1nc2c([nH]1)c(=O)[nH]c(=O)n2C",
    "CCn1cnc2[nH]c(=O)n(C)c(=O)c21",
    "CCCn1cnc2[nH]c(=O)[nH]c(=O)c21",
    "CCn1c(=O)[nH]c2ncn(C)c2c1=O",
    "CCc1nc2[nH]c(=O)n(C)c(=O)c2[nH]1",
    "CCn1c(C)nc2[nH]c(=O)[nH]c(=O)c21",
    "Cc1nc2c(=O)[nH]c(=O)n(C)c2n1C",
    "CCn1c(=O)[nH]c(=O)c2[nH]c(C)nc21",
    "CCCc1nc2[nH]c(=O)[nH]c(=O)c2[nH]1",
    "CCn1c(=O)[nH]c2c(ncn2C)c1=O",
    "CCc1nc2[nH]c(=O)[nH]c(=O)c2n1C",
    "CCn1c(=O)[nH]c2nc(C)[nH]c2c1=O",
    "Cc1nc2c(=O)n(C)c(=O)[nH]c2n1C",
    "CCn1cnc2c(=O)n(C)c(=O)[nH]c21",
]
CAFFEINE_ALT = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"  # the same molecule, spelled from a different atom

ROW_H = 0.23  # vertical pitch of the 25-row guess list


def formula(text: str, size: float = 24, color=INK) -> MarkupText:
    """Chemical formula with subscripts: formula('C8H10N4O2')."""
    import re

    markup = re.sub(r"(\d+)", r"<sub>\1</sub>", text)
    return MarkupText(markup, font=SANS, font_size=size, color=color)


class Puzzle(VoiceScene):
    def construct(self):
        self.cold_open()
        self.task()
        self.metric()
        self.same_molecule()
        self.populations()
        self.history()
        self.leaderboard()
        self.roadmap()

    # ------------------------------------------------------------------------------------------------
    def cold_open(self):
        s60 = load_msg(CAFFEINE_CE_SERIES[60])
        plot = SpectrumPlot(s60.mzs, s60.ints, x_range=(40, 210, 20), width=8.2, height=3.6)
        plot.move_to(RIGHT * 1.7 + DOWN * 0.2)
        self.plot = plot

        with self.narrate(
            "Here is a real measurement. Each line is a fragment of a molecule: its position is the "
            "fragment's mass, and its height is how much of it was detected."
        ) as vo:
            self.play(Create(plot.axes), run_time=vo.left(0.25))
            self.play(plot.grow(lag=0.12), run_time=vo.left(0.45))
            mz_arrow = Arrow(plot.axes.c2p(60, -0.42), plot.axes.c2p(200, -0.42), buff=0, color=YELLOW,
                             stroke_width=3, max_tip_length_to_length_ratio=0.04)
            mass = T("heavier", 22, YELLOW).next_to(mz_arrow, DOWN, buff=0.08)
            self.play(GrowArrow(mz_arrow), FadeIn(mass), run_time=vo.left(0.5))
            tall = plot.peak(138.0662)
            self.play(Indicate(tall, color=YELLOW, scale_factor=1.05), run_time=vo.left())
        self.play(FadeOut(mz_arrow), FadeOut(mass), run_time=0.4)

        qbox = DashedVMobject(
            RoundedRectangle(corner_radius=0.2, width=3.4, height=3.4, color=GREY, stroke_width=2), num_dashes=40
        ).move_to(LEFT * 4.85 + DOWN * 0.1)
        qmark = T("?", 120, YELLOW, weight="BOLD").move_to(qbox)
        with self.narrate(
            "Somewhere, a molecule was broken apart, and these are the pieces it left behind. So: what "
            "molecule made this?"
        ) as vo:
            self.play(Create(qbox), run_time=vo.left(0.4))
            self.play(Write(qmark), run_time=vo.left(0.5))
        self.wait(0.5)

        with self.narrate(
            "That is the question behind a Kaggle competition, Enveda CASMI 2026, and behind this series."
        ) as vo:
            name = T("Enveda CASMI 2026", 34, INK, weight="MEDIUM").to_edge(UP, buff=0.5)
            sub = T("Kaggle · molecule identification from mass spectra", 22, GREY).next_to(name, DOWN, buff=0.15)
            self.play(FadeIn(name, shift=DOWN * 0.2), FadeIn(sub), run_time=vo.left(0.5))

        caf = Molecule(CAFFEINE, bond_length=0.48).move_to(qbox)
        caf_name = T("caffeine", 30, GOLD).next_to(qbox, DOWN, buff=0.25)
        with self.narrate(
            "This one is easy: it's caffeine, measured many times and sitting in public spectral libraries. "
            "You could just look it up."
        ) as vo:
            self.play(FadeOut(qmark, scale=0.5), run_time=vo.left(0.15))
            self.play(Create(caf.bonds), FadeIn(caf.labels), run_time=vo.left(0.4))
            self.play(Write(caf_name), qbox.animate.set_color(GOLD), run_time=vo.left(0.4))
        self.wait(0.5)

        with self.narrate(
            'Most molecules in this competition are not so kind.'
        ) as vo:
            self.play(FadeOut(VGroup(name, sub, caf, caf_name, qbox, plot)), run_time=vo.left(0.4))
            card = title_card(1, "The puzzle", "one molecule, twenty-five guesses")
            self.play(FadeIn(card, shift=UP * 0.2), run_time=vo.left(0.5))
        self.wait(0.3)
        self.play(FadeOut(card), run_time=0.5)

    # ------------------------------------------------------------------------------------------------
    def task(self):
        head = heading("One query")
        unknown = boxed(T("?", 48, YELLOW, weight="BOLD"), color=GREY, pad=0.18).move_to(LEFT * 5.95 + UP * 2.5)
        unknown_lbl = T("one unknown molecule", 22, GREY).next_to(unknown, RIGHT, buff=0.25)

        plots, tags = VGroup(), VGroup()
        for i, ce in enumerate((30, 45, 60)):
            s = load_msg(CAFFEINE_CE_SERIES[ce])
            p = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 40), width=3.9, height=1.15, stroke_width=3,
                             axis_labels=False, tick_labels=(i == 2))
            p.shift(np.array([-5.85, 1.0 - 1.5 * i, 0]) - p.axes.x_axis.get_left())
            plots.add(p)
            tags.add(M(f"NCE {ce}", 18, BLUE).next_to(p.axes, LEFT, buff=0.15).align_to(p.axes, UP))
        with self.narrate(
            "Each puzzle is one unknown molecule, given as a small set of spectra: the same molecule, "
            "measured a few different ways."
        ) as vo:
            self.play(FadeIn(head), FadeIn(unknown), FadeIn(unknown_lbl), run_time=vo.left(0.25))
            self.play(LaggedStart(*[AnimationGroup(Create(p.axes), p.grow(lag=0.05)) for p in plots],
                                  lag_ratio=0.35), run_time=vo.left(0.6))
            self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in tags], lag_ratio=0.3),
                      run_time=vo.left())

        rows = [
            ("precursor m/z", M("195.0877", 22, BLUE)),
            ("adduct", M("[M+H]+", 22, INK)),
            ("polarity", T("positive", 22, INK)),
            ("instrument", T("Orbitrap", 22, INK)),
            ("collision energy", M("NCE 30, 45, 60", 22, INK)),
        ]
        meta = VGroup()
        for k, v in rows:
            key = T(k, 20, GREY)
            meta.add(VGroup(key, v))
        for i, r in enumerate(meta):
            r[0].move_to(ORIGIN, aligned_edge=LEFT).shift(UP * (1.45 - 0.72 * i) + LEFT * 1.55)
            r[1].next_to(r[0], DOWN, buff=0.08, aligned_edge=LEFT)
        meta_box = SurroundingRectangle(meta, color=DIM, buff=0.25, corner_radius=0.12, stroke_width=2)

        with self.narrate(
            "Each comes with facts. The precursor m/z: the intact molecule's mass, plus or minus whatever "
            "gave it its charge."
        ) as vo:
            self.play(Create(meta_box), FadeIn(meta[0], shift=LEFT * 0.1), run_time=vo.left(0.5))
            self.play(Indicate(meta[0][1], color=YELLOW), run_time=vo.left())
        with self.narrate(
            "The adduct names that charge: here, one extra proton. Then the polarity, the instrument, and "
            "the collision energy: how hard the molecule was hit."
        ) as vo:
            for r in meta[1:]:
                self.play(FadeIn(r, shift=LEFT * 0.1), run_time=vo.left(0.22))
        with self.narrate('Part 2 unpacks all of these.') as vo:
            self.play(Indicate(VGroup(meta_box), color=BLUE, scale_factor=1.02), run_time=vo.left())

        # the output: 25 ranked guesses
        guesses = [CAFFEINE] + ISOMERS  # index 0 is the truth
        rank_x = 1.15
        self.slot_x = rank_x + 0.2
        top_y = 2.45
        self.slot_y = [top_y - ROW_H * i for i in range(25)]
        ranks = VGroup(*[M(f"{i + 1}", 14, GREY).move_to([rank_x, y, 0], aligned_edge=RIGHT)
                         for i, y in enumerate(self.slot_y)])
        texts = [M(s, 14, INK) for s in guesses]
        truth_hl = SurroundingRectangle(texts[0], color=GOLD, buff=0.04, stroke_width=1.5,
                                        fill_color=GOLD, fill_opacity=0.12, corner_radius=0.03)
        self.truth = VGroup(truth_hl, texts[0])
        self.others = VGroup(*texts[1:])
        self.ranks = ranks
        # start with the truth at rank 4 so the first scoring beat has somewhere to move it from
        self._place(order=self._order(4), animate=False)
        list_head = VGroup(T("25 guesses, all", 20, GREY), formula("C8H10N4O2", 22, INK),
                           M("194.080 Da", 18, GREY)).arrange(RIGHT, buff=0.15)
        list_head.next_to(ranks[0], UP, buff=0.3).align_to(ranks[0], LEFT).shift(LEFT * 0.05)
        with self.narrate(
            "Your answer: up to twenty-five guesses, ranked, each written as a SMILES string, a molecule's "
            "structure spelled as text."
        ) as vo:
            self.play(LaggedStart(*[FadeIn(VGroup(r, t)) for r, t in
                                    zip(ranks, [texts[i] for i in self._order(4)])], lag_ratio=0.06),
                      run_time=vo.left(0.6))
            self.play(Indicate(self.others[0], color=GREEN, scale_factor=1.15), run_time=vo.left())
        self.add(self.truth)  # truth_hl was not faded in with its text
        self.truth[0].set_opacity(0)
        with self.narrate(
            "Notice that every guess here has the same atoms, so the same mass. The weight narrows the "
            "field; it doesn't settle it."
        ) as vo:
            self.play(FadeIn(list_head, shift=DOWN * 0.1), run_time=vo.left(0.3))
            self.play(list_head[1].animate.set_color(YELLOW), list_head[2].animate.set_color(YELLOW),
                      run_time=vo.left(0.4))
        self.list_head = list_head

        # clear the inputs; the list moves left and becomes the subject
        self.play(FadeOut(VGroup(plots, tags, meta, meta_box, unknown, unknown_lbl, head)),
                  list_head[1].animate.set_color(INK), list_head[2].animate.set_color(GREY), run_time=0.8)
        dx = -5.95 - rank_x
        self.slot_x += dx
        self.play(VGroup(ranks, self.truth, self.others, list_head).animate.shift(RIGHT * dx), run_time=1.0)

    def _order(self, k):
        """Guess indices by slot with the truth (index 0) at rank k; k=None leaves it off the list."""
        rest = list(range(1, 25))
        if k is None:
            return rest + [0]
        return rest[: k - 1] + [0] + rest[k - 1:]

    def _place(self, order, animate=True, off_y=None, style=None):
        """Move each guess to its slot (the truth to off_y if it is past rank 25). `style(target)` restyles
        the truth's target, so a move and a recolour are one animation. Returns the animations if animate."""
        mobs = [self.truth] + list(self.others)
        anims = []
        for slot, idx in enumerate(order):
            y = off_y if (idx == 0 and off_y is not None) else self.slot_y[slot]
            m = mobs[idx]
            m.generate_target()
            m.target.move_to([self.slot_x - (0.04 if idx == 0 else 0), y, 0], aligned_edge=LEFT)
            if idx == 0 and style is not None:
                style(m.target)
            if animate:
                anims.append(MoveToTarget(m))
            else:
                m.become(m.target)
        return anims

    # ------------------------------------------------------------------------------------------------
    def metric(self):
        head = heading("Scoring: MRR@25")
        self.play(FadeIn(head), run_time=0.5)

        # reward bars 1/k on the right
        base_y, top_h, x0, pitch = -2.55, 3.4, 0.55, 0.235
        bars = VGroup(*[
            Rectangle(width=0.17, height=top_h / k, stroke_width=0, fill_color=DIM, fill_opacity=1)
            .move_to([x0 + pitch * (k - 1), base_y, 0], aligned_edge=DOWN)
            for k in range(1, 26)
        ])
        base = Line([x0 - 0.2, base_y, 0], [x0 + pitch * 24 + 0.2, base_y, 0], color=GREY, stroke_width=2)
        bar_nums = VGroup(*[M(str(k), 16, GREY).next_to(bars[k - 1], DOWN, buff=0.12).set_y(base_y - 0.22)
                            for k in (1, 5, 10, 15, 20, 25)])
        rank_lbl = T("rank of the first correct guess", 20, GREY).next_to(bar_nums, DOWN, buff=0.15)
        rank_lbl.set_x(base.get_center()[0])

        def readout(k):
            if k is None:
                g = VGroup(T("not in the top 25", 28, RED), T("score", 28, GREY), M("0", 36, RED))
            else:
                frac = "1" if k == 1 else f"1/{k}"
                g = VGroup(T(f"rank {k}", 28, GOLD), T("score", 28, GREY), M(frac, 36, GOLD))
                if k > 1:
                    g.add(M(f"= {1 / k:.3f}", 26, GREY))
            g.arrange(RIGHT, buff=0.25)
            return g.move_to([3.4, 2.3, 0])

        def gold(t):
            t[0].set_stroke(GOLD, opacity=1).set_fill(GOLD, 0.12)
            t[1].set_color(GOLD).set_opacity(1)

        def red(t):
            t[0].set_stroke(RED, opacity=1).set_fill(RED, 0.08)
            t[1].set_color(RED).set_opacity(0.6)

        score = readout(1)

        def swap(k):
            """Cross-fade the readout (a morph between differently shaped strings scrambles the glyphs)."""
            nonlocal score
            old, score = score, readout(k)
            return [FadeOut(old, shift=UP * 0.2), FadeIn(score, shift=UP * 0.2)]
        with self.narrate(
            'How is a list scored? Find the first correct guess. At rank one, that molecule scores one point.'
        ) as vo:
            self.play(*self._place(self._order(4), style=gold), run_time=vo.left(0.35))
            self.play(*self._place(self._order(1), style=gold), run_time=vo.left(0.3))
            self.play(FadeIn(score), run_time=vo.left())
        with self.narrate("At rank two, it scores a half. At rank three, a third.") as vo:
            self.play(*self._place(self._order(2)), *swap(2), run_time=vo.left(0.4))
            self.play(*self._place(self._order(3)), *swap(3), run_time=vo.left(0.8))
        with self.narrate(
            "Rank ten, a tenth. Rank twenty-five, one twenty-fifth. And if the truth isn't on the list at all, "
            "zero."
        ) as vo:
            self.play(*self._place(self._order(10)), *swap(10), run_time=vo.left(0.25))
            self.play(*self._place(self._order(25)), *swap(25), run_time=vo.left(0.35))
            off_y = self.slot_y[24] - 0.4
            self.play(*self._place(self._order(None), off_y=off_y, style=red), *swap(None),
                      run_time=vo.left())

        with self.narrate('Plot those rewards, and the strategy is plain.') as vo:
            self.play(Create(base), FadeIn(bar_nums), FadeIn(rank_lbl), run_time=vo.left(0.25))
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.08),
                      run_time=vo.left())
        self.play(*self._place(self._order(1), style=gold), *swap(1),
                  bars[0].animate.set_fill(GOLD), run_time=0.9)

        br_tail = Brace(bars[10:], UP, buff=0.12, color=GREY)
        tail_sum = sum(1 / k for k in range(11, 26))
        tail_lbl = T(f"ranks 11 to 25, all together: {tail_sum:.2f}", 22, INK).next_to(br_tail, UP, buff=0.12)
        one_lbl = M("1", 24, GOLD).next_to(bars[0], UP, buff=0.12)
        with self.narrate(
            "The rewards for ranks eleven through twenty-five, all added up, come to less than the reward "
            "for rank one.",
        ) as vo:
            self.play(FadeIn(one_lbl), run_time=vo.left(0.2))
            self.play(bars[10:].animate.set_fill(BLUE), GrowFromCenter(br_tail), FadeIn(tail_lbl),
                      run_time=vo.left(0.5))
        self.wait(0.6)

        # average over molecules: the list collapses into the first of five mini-lists
        self.play(FadeOut(VGroup(br_tail, tail_lbl, one_lbl, bars, base, bar_nums, rank_lbl, score)),
                  run_time=0.6)
        minis, labels = VGroup(), VGroup()
        truth_at = [1, 3, None, 1, 2]
        for j, k in enumerate(truth_at):
            col = VGroup(*[Square(0.13, stroke_width=0, fill_color=DIM, fill_opacity=1) for _ in range(25)])
            col.arrange(DOWN, buff=0.05)
            if k is not None:
                col[k - 1].set_fill(GOLD)
            col.move_to([-5.6 + 1.3 * j, -0.3, 0])
            minis.add(col)
            txt = "0" if k is None else ("1" if k == 1 else f"1/{k}")
            labels.add(M(txt, 26, RED if k is None else GOLD).next_to(col, DOWN, buff=0.2))
        mean = VGroup(T("average", 28, GREY), M("(1 + 1/3 + 0 + 1 + 1/2) / 5", 26, INK),
                      M("≈ 0.57", 34, GOLD)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        mean.move_to([3.3, -0.9, 0])
        mol_lbls = VGroup(*[T(f"molecule {j + 1}", 16, GREY).next_to(minis[j], UP, buff=0.18)
                            for j in range(5)])
        card = term_card("MRR@25", "1 / rank of the first correct guess, averaged over molecules",
                         color=GOLD, width=5.2).move_to([3.3, 1.5, 0])
        with self.narrate(
            "Average that over every molecule in the test set, and you have the mean reciprocal rank at "
            "twenty-five: MRR@25.",
            spoken="Average that over every molecule in the test set, and you have the mean reciprocal rank "
                   "at twenty-five: M R R at twenty-five.",
        ) as vo:
            listing = VGroup(self.ranks, self.truth, self.others, self.list_head)
            self.play(ReplacementTransform(listing, minis[0]), FadeIn(labels[0]), FadeIn(mol_lbls[0]),
                      run_time=vo.left(0.25))
            self.play(LaggedStart(*[FadeIn(VGroup(minis[j], labels[j], mol_lbls[j]), shift=LEFT * 0.2)
                                    for j in range(1, 5)], lag_ratio=0.3), run_time=vo.left(0.35))
            self.play(FadeIn(mean[0]), FadeIn(mean[1]), run_time=vo.left(0.3))
            self.play(Write(mean[2]), run_time=vo.left(0.4))
            self.play(FadeIn(card, shift=DOWN * 0.1), run_time=vo.left())
        self.wait(1.0)

        # the evidence from the leaderboard: rank 1 is most of the score
        self.play(FadeOut(VGroup(minis, labels, mean, mol_lbls, card)), run_time=0.6)
        scale = 16.0  # units per 1.0 of MRR
        left = -4.2
        y = 0.2
        full = Rectangle(width=scale * 0.484, height=0.7, stroke_width=0, fill_color=GOLD, fill_opacity=0.35)
        full.move_to([left, y, 0], aligned_edge=LEFT)
        top1 = Rectangle(width=scale * 0.417, height=0.7, stroke_width=0, fill_color=GOLD, fill_opacity=1)
        top1.move_to([left, y, 0], aligned_edge=LEFT)
        frame = Rectangle(width=scale * 0.6, height=0.7, stroke_color=DIM, stroke_width=1.5)
        frame.move_to([left, y, 0], aligned_edge=LEFT)
        w1 = T("W1, all 25 guesses", 24, INK).next_to(full, UP, buff=0.25).align_to(full, RIGHT)
        w1v = M(".484", 28, INK).next_to(w1, RIGHT, buff=0.2)
        t1 = T("its rank-1 guess alone", 24, GOLD).next_to(top1, DOWN, buff=0.25).align_to(top1, LEFT)
        t1v = M(".417", 28, GOLD).next_to(t1, RIGHT, buff=0.2)
        rest = Brace(Line(top1.get_right(), full.get_right()), DOWN, buff=0.1, color=GREY)
        rest_lbl = T("the other 24: .067", 22, GREY).next_to(rest, DOWN, buff=0.1).shift(RIGHT * 0.8)
        src = footnote("Public leaderboard probes by this repo (docs/lead.md); W1 is the pipeline dissected "
                       "in part 7")
        with self.narrate(
            "Real submissions agree. The pipeline this series follows, W1, scored .484 on the public "
            "leaderboard.",
            spoken="Real submissions agree. The pipeline this series follows, W one, scored point four eight"
                   " four on the public leaderboard.",
        ) as vo:
            self.play(Create(frame), GrowFromEdge(full, LEFT), run_time=vo.left(0.4))
            self.play(FadeIn(w1), FadeIn(w1v), FadeIn(src), run_time=vo.left())
        with self.narrate(
            'Its top guess alone scored .417.',
            spoken='Its top guess alone scored point four one seven.',
        ) as vo:
            self.play(GrowFromEdge(top1, LEFT), run_time=vo.left(0.5))
            self.play(FadeIn(t1), FadeIn(t1v), run_time=vo.left())
        with self.narrate("Twenty-four extra guesses bought less than a seventh of the score.") as vo:
            self.play(GrowFromCenter(rest), FadeIn(rest_lbl), run_time=vo.left(0.5))
        self.wait(0.5)
        self.play(FadeOut(VGroup(frame, full, top1, w1, w1v, t1, t1v, rest, rest_lbl, src, head)), run_time=0.6)

    # ------------------------------------------------------------------------------------------------
    def same_molecule(self):
        head = heading("What counts as correct?")
        a = M(CAFFEINE, 26, GREEN).move_to(UP * 1.4 + LEFT * 2.6)
        b = M(CAFFEINE_ALT, 26, GREEN).move_to(DOWN * 0.2 + LEFT * 2.6)
        caf = Molecule(CAFFEINE, bond_length=0.42).move_to(RIGHT * 3.6 + UP * 0.6)
        arrows = VGroup(Arrow(a.get_right(), caf.get_left(), buff=0.3, color=GREY, stroke_width=3),
                        Arrow(b.get_right(), caf.get_left(), buff=0.3, color=GREY, stroke_width=3))
        with self.narrate(
            'What counts as correct? Not matching text: these two strings spell the same molecule.'
        ) as vo:
            self.play(FadeIn(head), FadeIn(a, shift=RIGHT * 0.2), run_time=vo.left(0.3))
            self.play(FadeIn(b, shift=RIGHT * 0.2), run_time=vo.left(0.3))
            self.play(GrowArrow(arrows[0]), GrowArrow(arrows[1]), Create(caf.bonds), FadeIn(caf.labels),
                      run_time=vo.left())
        self.wait(0.8)
        self.play(FadeOut(VGroup(a, b, arrows, caf)), run_time=0.5)

        # mirror images: alanine and its reflection, same connectivity
        ala = Molecule("CC(N)C(=O)O", bond_length=0.6)
        mirror = Molecule("CC(N)C(=O)O", bond_length=0.6, coords=ala._xy0 * [-1, 1, 1])
        ala.move_to(LEFT * 3.4 + UP * 0.7)
        mirror.move_to(RIGHT * 3.4 + UP * 0.7)

        def wedge(mol):
            p, q = mol.atom_pos(1), mol.atom_pos(0)
            n = np.array([-(q - p)[1], (q - p)[0], 0])
            n = n / np.linalg.norm(n) * 0.1
            return Polygon(p, q + n, q - n, stroke_width=0, fill_color=INK, fill_opacity=1)

        for mol in (ala, mirror):
            w = wedge(mol)
            mol.bond(0, 1).become(w)
        plane = DashedLine(UP * 2.0, DOWN * 0.5, color=GREY, dash_length=0.12)
        mir_lbl = T("mirror", 20, GREY).next_to(plane, UP, buff=0.1)
        keys = VGroup()
        for mol, tail in ((ala, "REOHCLBHSA-N"), (mirror, "UWTATZPHSA-N")):
            k = VGroup(M("QNAYBMKLOCPYGJ", 24, GOLD), M("-" + tail, 24, DIM)).arrange(RIGHT, buff=0.02)
            k.next_to(mol, DOWN, buff=0.7)
            keys.add(k)
        with self.narrate(
            "The metric ignores 3D arrangement: it looks only at which atoms bond to which, so mirror "
            "images, like these two forms of the amino acid alanine, count as one answer."
        ) as vo:
            self.play(Create(ala.bonds), FadeIn(ala.labels), run_time=vo.left(0.3))
            self.play(Create(plane), FadeIn(mir_lbl), TransformFromCopy(ala, mirror), run_time=vo.left(0.4))
            self.play(FadeIn(keys), run_time=vo.left())
        key_lbl = T("first block of the InChIKey: the skeleton, no stereo", 24, GOLD).move_to(DOWN * 2.5)
        hl = VGroup(*[SurroundingRectangle(k[0], color=GOLD, buff=0.06, stroke_width=2) for k in keys])
        with self.narrate(
            "Concretely, each guess becomes an InChIKey, and only its first fourteen letters, which encode the "
            "skeleton without any 3D information, must match. Part 3 explains how."
        ) as vo:
            self.play(Create(hl), run_time=vo.left(0.3))
            self.play(FadeIn(key_lbl, shift=UP * 0.1), run_time=vo.left(0.3))
        self.play(FadeOut(VGroup(ala, mirror, plane, mir_lbl, keys, hl, key_lbl)), run_time=0.5)

        # tautomers: one hydrogen hops, a double bond shifts
        pyr = Molecule("O=c1cccc[nH]1", bond_length=0.7).move_to(LEFT * 2.6 + UP * 0.8)
        hyd = Molecule("Oc1ccccn1", bond_length=0.7, coords=pyr._xy0).move_to(RIGHT * 2.6 + UP * 0.8)
        eq = T("⇌", 48, GREY).move_to(UP * 0.8)
        hkey = VGroup(M("UBQKCCHYAOITMY", 26, GOLD), M("-UHFFFAOYSA-N", 26, DIM)).arrange(RIGHT, buff=0.02)
        hkey.move_to(DOWN * 1.9)
        to_key = VGroup(*[Arrow(m.get_bottom(), hkey.get_top(), buff=0.25, color=GOLD, stroke_width=3,
                                max_tip_length_to_length_ratio=0.12) for m in (pyr, hyd)])
        same = T("both forms, one key", 22, GOLD).next_to(hkey, DOWN, buff=0.2)
        with self.narrate(
            "The metric also standardises tautomers before comparing: forms where one hydrogen has hopped and "
            "a double bond has shifted to match."
        ) as vo:
            self.play(Create(pyr.bonds), FadeIn(pyr.labels), run_time=vo.left(0.25))
            self.play(TransformFromCopy(pyr, hyd), FadeIn(eq), run_time=vo.left(0.45))
            self.play(LaggedStart(GrowArrow(to_key[0]), GrowArrow(to_key[1]), lag_ratio=0.2), FadeIn(hkey),
                      FadeIn(same), run_time=vo.left())
        self.wait(0.6)
        self.play(FadeOut(VGroup(pyr, hyd, eq, to_key, hkey, same, head)), run_time=0.5)

    # ------------------------------------------------------------------------------------------------
    def populations(self):
        head = heading("Three kinds of hidden molecule")
        centre = LEFT * 3.4 + DOWN * 0.35
        world = Circle(radius=3.0, stroke_color=GREEN, stroke_width=2, fill_color=GREEN, fill_opacity=0.06)
        world.move_to(centre)
        db = Circle(radius=1.75, stroke_color=TEAL, stroke_width=2.5, fill_color=TEAL, fill_opacity=0.12)
        db.move_to(centre + DOWN * 0.9 + RIGHT * 0.45)
        lib = Circle(radius=0.75, stroke_color=BLUE, stroke_width=2.5, fill_color=BLUE, fill_opacity=0.22)
        lib.move_to(db.get_center() + DOWN * 0.6 + RIGHT * 0.3)
        world_lbl = T("every molecule that could exist", 20, GREEN).move_to(centre + UP * 2.2)
        db_lbl = T("in a database", 20, TEAL).move_to(db.get_center() + UP * 1.05 + LEFT * 0.2)
        lib_lbl = T("measured", 18, BLUE).move_to(lib.get_center() + UP * 0.3)
        caf_dot = Dot(lib.get_center() + DOWN * 0.35 + LEFT * 0.05, radius=0.07, color=GOLD)
        caf_lbl = T("caffeine", 16, GOLD).next_to(caf_dot, RIGHT, buff=0.08)

        with self.narrate(
            "Where do the hidden molecules come from? Picture every molecule that could exist."
        ) as vo:
            self.play(FadeIn(head), run_time=vo.left(0.2))
            self.play(DrawBorderThenFill(world), FadeIn(world_lbl), run_time=vo.left())
        with self.narrate(
            'A small part of it is written down in databases like PubChem, COCONUT and LOTUS.'
        ) as vo:
            self.play(DrawBorderThenFill(db), FadeIn(db_lbl), run_time=vo.left(0.6))
        with self.narrate(
            'A smaller part has actually been measured, with spectra in public libraries. Caffeine lives here.'
        ) as vo:
            self.play(DrawBorderThenFill(lib), FadeIn(lib_lbl), run_time=vo.left(0.5))
            self.play(FadeIn(caf_dot, scale=2), FadeIn(caf_lbl), run_time=vo.left())

        x_txt = 0.9

        def entry(tag, color, line1, line2, y):
            t = T(tag, 34, color, weight="BOLD").move_to([x_txt, y, 0], aligned_edge=LEFT)
            d1 = T(line1, 22, INK).move_to([x_txt + 0.85, 0, 0], aligned_edge=LEFT).align_to(t, UP)
            d2 = T(line2, 20, GREY).next_to(d1, DOWN, buff=0.1, aligned_edge=LEFT)
            return VGroup(t, d1, d2)

        c1 = entry("C1", BLUE, "reference spectra exist", "match it against a library", 2.2)
        c2 = entry("C2", TEAL, "in a database, never measured", "list it, then judge it from the spectrum", 0.6)
        c3 = entry("C3", GREEN, "in no database at all", "nothing to look up: it has to be written", -1.0)
        hidden = [Dot(lib.get_center() + LEFT * 0.42 + DOWN * 0.12, radius=0.06, color=YELLOW),
                  Dot(db.get_center() + LEFT * 0.95 + UP * 0.2, radius=0.06, color=YELLOW),
                  Dot(world.get_center() + LEFT * 1.6 + UP * 1.1, radius=0.06, color=YELLOW)]
        with self.narrate(
            'A hidden molecule with reference spectra is class C1: you can match it against a library.',
            spoken="A hidden molecule with reference spectra is class C one: you can match it against a "
                   "library.",
        ) as vo:
            self.play(FadeIn(hidden[0], scale=3), run_time=vo.left(0.2))
            self.play(TransformFromCopy(hidden[0], c1[0]), FadeIn(c1[1:]), run_time=vo.left(0.5))
        with self.narrate(
            "Class C2 is in a database, but has no reference spectrum you may use. You can list it, but you must "
            "tell it from its rivals by reading the peaks.",
            spoken="Class C two is in a database, but has no reference spectrum you may use. You can list it, but"
                   " you must tell it from its rivals by reading the peaks.",
        ) as vo:
            self.play(FadeIn(hidden[1], scale=3), run_time=vo.left(0.15))
            self.play(TransformFromCopy(hidden[1], c2[0]), FadeIn(c2[1:]), run_time=vo.left(0.5))
        rivals = VGroup(T("a typical natural-product formula:", 20, YELLOW),
                        T("~900 database structures, ~6 with spectra", 20, YELLOW))
        rivals.arrange(DOWN, buff=0.08, aligned_edge=LEFT).next_to(c2[2], DOWN, buff=0.25, aligned_edge=LEFT)
        c3.shift(DOWN * 0.6)
        with self.narrate(
            "And there are many rivals: at a typical natural-product formula, a median of about nine hundred"
            " database structures, only about six with spectra."
        ) as vo:
            self.play(FadeIn(rivals, shift=UP * 0.1), run_time=vo.left(0.4))
        with self.narrate(
            'Class C3 is in no database at all. No lookup can return it; a model has to write it.',
            spoken='Class C three is in no database at all. No lookup can return it; a model has to write it.',
        ) as vo:
            self.play(FadeIn(hidden[2], scale=3), run_time=vo.left(0.15))
            self.play(TransformFromCopy(hidden[2], c3[0]), FadeIn(c3[1:]), run_time=vo.left(0.4))
            self.play(Indicate(c3[2], color=YELLOW, scale_factor=1.05), run_time=vo.left())
        self.wait(0.4)

        # the mix: a stacked bar whose C2/C3 boundary nobody outside the host knows
        venn = VGroup(world, db, lib, world_lbl, db_lbl, lib_lbl, caf_dot, caf_lbl, *hidden)
        classes = VGroup(c1, c2, c3)
        classes.generate_target()
        classes.target.arrange(RIGHT, buff=0.5, aligned_edge=UP).scale_to_fit_width(12.6).move_to([0, -1.6, 0])
        self.play(FadeOut(venn), FadeOut(rivals), MoveToTarget(classes), run_time=1.0)
        W, y, left = 11.0, 0.9, -5.5

        def seg(a, b, color, op=0.85):
            return Rectangle(width=max(W * (b - a), 1e-3), height=0.9, stroke_width=0, fill_color=color,
                             fill_opacity=op).move_to([left + W * a, y, 0], aligned_edge=LEFT)

        b1 = seg(0, 0.16, BLUE)
        b2 = seg(0.16, 0.61, TEAL)
        b3 = seg(0.61, 1.0, GREEN)
        outline = Rectangle(width=W, height=0.9, stroke_color=GREY, stroke_width=1.5).move_to([0, y, 0])
        l1 = T("C1", 26, BG, weight="BOLD").move_to(b1)
        l2 = T("C2", 26, BG, weight="BOLD").move_to(b2)
        l3 = T("C3", 26, BG, weight="BOLD").move_to(b3)
        q = T("the hidden mix: unknown", 26, INK).next_to(outline, UP, buff=0.3).align_to(outline, LEFT)
        with self.narrate(
            'How big is each class? Only the host knows. A library-only probe suggests about one in six is C1.',
            spoken="How big is each class? Only the host knows. A library-only probe suggests about one in "
                   "six is C one.",
        ) as vo:
            self.play(Create(outline), FadeIn(q), run_time=vo.left(0.3))
            self.play(GrowFromEdge(b1, LEFT), FadeIn(l1), run_time=vo.left(0.5))
            p16 = M(".16", 22, BLUE).next_to(b1, DOWN, buff=0.15)
            self.play(FadeIn(p16), run_time=vo.left())
        assume = T("working assumption .16 / .45 / .39", 22, GREY).next_to(outline, DOWN, buff=0.15).align_to(
            outline, LEFT)
        with self.narrate(
            'The working assumption has been forty-five percent C2 and thirty-nine percent C3.',
            spoken='The working assumption has been forty-five percent C two and thirty-nine percent C three.',
        ) as vo:
            self.play(FadeOut(p16), GrowFromEdge(b2, LEFT), FadeIn(l2), run_time=vo.left(0.4))
            self.play(GrowFromEdge(b3, LEFT), FadeIn(l3), FadeIn(assume), run_time=vo.left())

        def boundary(c3_share):
            cut = 1 - c3_share
            return [seg(0.16, cut, TEAL), seg(cut, 1.0, GREEN)]

        with self.narrate(
            "But estimates of the share that no database lists have ranged from about a tenth to about a "
            "third, moving as evidence came in."
        ) as vo:
            for share in (0.10, 0.34, 0.19):
                n2, n3 = boundary(share)
                self.play(Transform(b2, n2), Transform(b3, n3), l2.animate.move_to(n2), l3.animate.move_to(n3),
                          run_time=vo.left(0.3))
            zone = DashedVMobject(Rectangle(width=W * 0.25, height=1.25, stroke_color=YELLOW, stroke_width=2),
                                  num_dashes=36).move_to([left + W * 0.775, y, 0])
            zl = T("never-listed share: about .1 to .35", 22, YELLOW).next_to(zone, UP, buff=0.1).align_to(
                zone, RIGHT)
            self.play(Create(zone), FadeIn(zl), run_time=vo.left())
        with self.narrate(
            "Either way, it isn't small. Lookup alone has a ceiling, and part 6 is about models that write."
        ) as vo:
            self.play(Indicate(c3, color=YELLOW, scale_factor=1.05), run_time=vo.left(0.5))
        self.wait(0.3)
        self.play(FadeOut(VGroup(head, outline, b1, b2, b3, l1, l2, l3, q, assume, zone, zl, c1, c2, c3)),
                  run_time=0.6)

    # ------------------------------------------------------------------------------------------------
    def history(self):
        head = heading("An old puzzle")
        years = [2012, 2013, 2014, 2016, 2017, 2022, 2026]
        x_of = lambda yr: -5.6 + (yr - 2012) * 11.2 / 14  # noqa: E731
        ty = 2.0
        line = Line([x_of(2011.5), ty, 0], [x_of(2026.5), ty, 0], color=GREY, stroke_width=2)
        ticks = VGroup(*[Dot([x_of(yr), ty, 0], radius=0.07, color=INK if yr != 2026 else YELLOW)
                         for yr in years])
        ylabels = VGroup(*[M(str(yr), 20, INK if yr != 2026 else YELLOW).next_to(ticks[i], UP, buff=0.15)
                           for i, yr in enumerate(years)])
        with self.narrate(
            "The puzzle is older than Kaggle. CASMI, the Critical Assessment of Small Molecule "
            "Identification, has run since 2012."
        ) as vo:
            self.play(FadeIn(head), Create(line), run_time=vo.left(0.3))
            self.play(LaggedStart(*[AnimationGroup(FadeIn(t, scale=2), FadeIn(lb)) for t, lb in
                                    zip(ticks, ylabels)], lag_ratio=0.25), run_time=vo.left())

        sel = SurroundingRectangle(VGroup(ticks[3], ylabels[3]), color=YELLOW, buff=0.12, corner_radius=0.08)
        facts = T("208 challenges · ~1,100 same-mass candidates each · answer always in the list", 22, INK)
        facts.move_to([0, 0.95, 0])
        with self.narrate(
            "In 2016, each of 208 challenges came with about eleven hundred candidates of the right mass, "
            "the answer always among them."
        ) as vo:
            self.play(Create(sel), run_time=vo.left(0.3))
            self.play(FadeIn(facts, shift=DOWN * 0.1), run_time=vo.left())

        unit = 9.0 / 208
        bx = -4.3
        frame1 = Rectangle(width=208 * unit, height=0.55, stroke_color=DIM, stroke_width=1.5)
        frame1.move_to([bx, -0.2, 0], aligned_edge=LEFT)
        frame2 = frame1.copy().shift(DOWN * 1.2)
        bar1 = Rectangle(width=70 * unit, height=0.55, stroke_width=0, fill_color=PURPLE, fill_opacity=0.9)
        bar1.move_to(frame1, aligned_edge=LEFT)
        bar2 = Rectangle(width=143 * unit, height=0.55, stroke_width=0, fill_color=TEAL, fill_opacity=0.9)
        bar2.move_to(frame2, aligned_edge=LEFT)
        lab1 = T("best method using only the spectrum", 20, PURPLE).next_to(frame1, UP, buff=0.08).align_to(
            frame1, LEFT)
        lab2 = T("ChemSpider reference count, spectrum ignored", 20, TEAL).next_to(frame2, UP, buff=0.08).align_to(
            frame2, LEFT)
        v1 = M("70 / 208", 22, PURPLE).next_to(bar1, RIGHT, buff=0.15)
        v2 = M("143 / 208", 22, TEAL).next_to(bar2, RIGHT, buff=0.15)
        top1 = T("ranked the truth first", 20, GREY).next_to(frame2, DOWN, buff=0.15).align_to(frame2, LEFT)
        src = footnote("Schymanski et al., CASMI 2016, J Cheminform 9:22 (2017)")
        with self.narrate(
            'The best method using only the spectrum ranked the truth first seventy times.'
        ) as vo:
            self.play(Create(frame1), FadeIn(lab1), FadeIn(src), run_time=vo.left(0.3))
            self.play(GrowFromEdge(bar1, LEFT), FadeIn(v1), run_time=vo.left())
        with self.narrate(
            "Sorting candidates by how often ChemSpider references them, ignoring the spectrum entirely, got"
            " 143."
        ) as vo:
            self.play(Create(frame2), FadeIn(lab2), FadeIn(top1), run_time=vo.left(0.3))
            self.play(GrowFromEdge(bar2, LEFT), run_time=vo.left(0.6))
            self.play(FadeIn(v2), run_time=vo.left())
        self.wait(0.5)
        with self.narrate(
            'Famous molecules are the ones that get measured. That prior is strong, and part 4 returns to it.'
        ) as vo:
            self.play(Indicate(bar2, color=YELLOW, scale_factor=1.03), run_time=vo.left(0.5))

        sel2 = SurroundingRectangle(VGroup(ticks[5], ylabels[5]), color=YELLOW, buff=0.12, corner_radius=0.08)
        f22 = VGroup(
            T("500 targets, none in public spectral libraries · no candidate lists · one answer each", 22, INK),
            VGroup(T("best teams, correct formula", 24, GREY), M("~93%", 28, GREY)).arrange(RIGHT, buff=0.25),
            VGroup(T("best teams, correct structure", 24, INK), M("~25-29%", 28, GOLD)).arrange(RIGHT, buff=0.25),
        ).arrange(DOWN, buff=0.4).move_to([0, -0.4, 0])
        with self.narrate(
            "By 2022 the candidate lists were gone. The best teams usually got the formula right, but the "
            "structure only about a quarter of the time."
        ) as vo:
            self.play(FadeOut(VGroup(frame1, frame2, bar1, bar2, lab1, lab2, v1, v2, top1, facts, src)),
                      ReplacementTransform(sel, sel2), run_time=vo.left(0.2))
            self.play(FadeIn(f22[0], shift=DOWN * 0.1), run_time=vo.left(0.3))
            self.play(FadeIn(f22[1], shift=DOWN * 0.1), run_time=vo.left(0.4))
            self.play(FadeIn(f22[2], shift=DOWN * 0.1), run_time=vo.left())
        self.wait(0.3)
        self.timeline = VGroup(line, ticks, ylabels)
        sel3 = SurroundingRectangle(VGroup(ticks[6], ylabels[6]), color=YELLOW, buff=0.12, corner_radius=0.08)
        self.play(FadeOut(f22), ReplacementTransform(sel2, sel3), run_time=0.6)
        self.history_bits = VGroup(head, self.timeline, sel3)

    # ------------------------------------------------------------------------------------------------
    def leaderboard(self):
        kaggle = VGroup(
            T("2026: on Kaggle, hosted by Enveda", 26, INK),
            T("your notebook runs offline on the hidden molecules: a T4 GPU, 9 hours", 20, GREY),
        ).arrange(DOWN, buff=0.18).move_to([0, 0.6, 0])
        split = VGroup(T("~400 hidden molecules", 22, INK), T("public board ~133", 22, YELLOW),
                       T("private ~270", 22, GREY)).arrange(RIGHT, buff=0.6).move_to([0, -0.7, 0])
        flag = footnote("public/private split inferred from public notebooks, not an official figure")
        with self.narrate(
            "In 2026 CASMI moved to Kaggle. A public leaderboard scores a slice of the hidden molecules: about "
            "133, by competitors' estimates."
        ) as vo:
            self.play(FadeIn(kaggle, shift=UP * 0.1), run_time=vo.left(0.4))
            self.play(FadeIn(split), FadeIn(flag), run_time=vo.left())
        self.play(FadeOut(VGroup(kaggle, split, flag, self.history_bits)), run_time=0.6)

        head = heading("The leaderboard as an instrument")
        scale, x0, ly = 18.0, -5.9, -0.3
        nl = NumberLine(x_range=[0, 0.6, 0.1], length=scale * 0.6, color=GREY, include_numbers=False,
                        stroke_width=2).move_to([x0 + scale * 0.3, ly, 0])
        nums = VGroup(*[M(f"{v:.1f}", 18, GREY).next_to(nl.n2p(v), DOWN, buff=0.15)
                        for v in np.arange(0, 0.61, 0.1)])
        nl_lbl = T("public MRR@25", 20, GREY).next_to(nl, RIGHT, buff=0.2).shift(DOWN * 0.1)
        if nl_lbl.get_right()[0] > 6.9:
            nl_lbl.next_to(nums[-1], DOWN, buff=0.12)

        def marker(v, text, color, tier):
            """Dot on the line, leader to a label `tier` rows above (tier>0) or below (tier<0)."""
            p = nl.n2p(v)
            d = Dot(p, radius=0.08, color=color)
            ty = ly + 0.62 * tier + (0.25 if tier > 0 else -0.55)
            lead = Line(p, [p[0], ty - (0.2 if tier > 0 else -0.2), 0], color=color, stroke_width=1.5,
                        stroke_opacity=0.7)
            lab = VGroup(T(text, 18, color), M(f"{v:.3f}".lstrip("0") if v < 0.535 else "~.54", 20, color))
            lab.arrange(DOWN, buff=0.05).move_to([p[0], ty + (0.15 if tier > 0 else -0.15), 0])
            return VGroup(d, lead, lab)

        m_tail = marker(0.012, "ranks 26-50 only", RED, -1)
        m_pop = marker(0.119, "popularity only", TEAL, 1)
        m_lib = marker(0.151, "library match only", TEAL, -1)
        m_top1 = marker(0.417, "W1, rank 1 only", GOLD, 1)
        m_w1 = marker(0.484, "W1", GOLD, -1)
        m_best = marker(0.510, "this repo's best", GOLD, 3)
        m_board = marker(0.54, "top of the board", INK, -3)
        src = footnote("Probe submissions to the public leaderboard (docs/lead.md, docs/validation.md)")
        with self.narrate(
            "Since you can submit anything, the leaderboard doubles as a measuring instrument."
        ) as vo:
            self.play(FadeIn(head), Create(nl), FadeIn(nums), FadeIn(nl_lbl), FadeIn(src), run_time=vo.left())
        with self.narrate(
            'Popularity alone scores .119. Library matching alone, .151: roughly the C1 share showing through.',
            spoken="Popularity alone scores point one one nine. Library matching alone, point one five one: "
                   "roughly the C one share showing through.",
        ) as vo:
            self.play(FadeIn(m_pop, shift=DOWN * 0.1), run_time=vo.left(0.4))
            self.play(FadeIn(m_lib, shift=UP * 0.1), run_time=vo.left(0.5))
        with self.narrate(
            "W1 scores .484; its first guesses alone, .417. Its guesses twenty-six to fifty score .012, so "
            "only a few percent of the truths sit just past the cutoff.",
            spoken="W one scores point four eight four; its first guesses alone, point four one seven. Its "
                   "guesses twenty-six to fifty score point oh one two, so only a few percent of the "
                   "truths sit just past the cutoff.",
        ) as vo:
            self.play(FadeIn(m_w1, shift=UP * 0.1), run_time=vo.left(0.2))
            self.play(FadeIn(m_top1, shift=DOWN * 0.1), run_time=vo.left(0.3))
            self.play(FadeIn(m_tail, shift=UP * 0.1), run_time=vo.left(0.5))
        with self.narrate(
            "This repo's best is .510, and the top of the board sits around .54.",
            spoken="This repo's best is point five one oh, and the top of the board sits around point five "
                   "four.",
        ) as vo:
            self.play(FadeIn(m_best, shift=DOWN * 0.1), run_time=vo.left(0.4))
            self.play(FadeIn(m_board, shift=UP * 0.1), run_time=vo.left())
        self.wait(0.3)

        # noise: sd ~.04 per public score
        others = VGroup(m_tail, m_pop, m_lib, m_top1, m_w1)
        sd = 0.04

        def bell(mu, color):
            amp = 1.7
            pts = [nl.n2p(x) + UP * amp * np.exp(-0.5 * ((x - mu) / sd) ** 2)
                   for x in np.linspace(mu - 0.12, mu + 0.12, 80)]
            curve = VMobject(stroke_color=color, stroke_width=3).set_points_smoothly(pts)
            area = VMobject(stroke_width=0, fill_color=color, fill_opacity=0.18)
            area.set_points_as_corners([nl.n2p(mu - 0.12)] + pts + [nl.n2p(mu + 0.12)])
            return VGroup(area, curve)

        g_best = bell(0.510, GOLD)
        g_board = bell(0.54, INK)
        sd_lbl = T("one public score: sd ≈ .04", 24, YELLOW).move_to([-1.2, 1.9, 0])
        within = T("the top of the board is within noise", 24, YELLOW).next_to(sd_lbl, DOWN, buff=0.2)
        with self.narrate(
            "But it's a noisy instrument: with about 133 molecules, a public score has a standard deviation "
            "of about .04.",
            spoken="But it's a noisy instrument: with about 133 molecules, a public score has a standard "
                   "deviation of about point oh four.",
        ) as vo:
            lead_end = m_best[1].get_end() + UP * 0.9
            self.play(others.animate.set_opacity(0.25), m_best[2].animate.shift(UP * 0.9),
                      m_best[1].animate.put_start_and_end_on(m_best[1].get_start(), lead_end),
                      run_time=vo.left(0.25))
            self.play(Create(g_best), FadeIn(sd_lbl), run_time=vo.left())
        with self.narrate(
            "Draw that noise around the top score too, and the two overlap heavily. The top of the "
            "board is within noise.",
        ) as vo:
            self.play(Create(g_board), run_time=vo.left(0.5))
            self.play(FadeIn(within), run_time=vo.left())
        self.wait(0.4)
        self.play(FadeOut(VGroup(nl, nums, nl_lbl, others, m_best, m_board, g_best, g_board, sd_lbl, within, src,
                                 head)), run_time=0.6)

        # rules and deadline
        head2 = heading("The rules")
        allowed = VGroup(*[chip(n, TEAL, 24) for n in
                           ("PubChem", "COCONUT", "LOTUS", "MassSpecGym", "MassBank", "MoNA", "HMDB")])
        allowed.arrange_in_grid(rows=2, buff=(0.3, 0.3)).move_to([-2.4, 0.6, 0])
        a_lbl = T("open data: allowed", 26, TEAL).next_to(allowed, UP, buff=0.35)
        nist = chip("NIST library", RED, 26).move_to([4.2, 0.6, 0])
        cross = Line(nist.get_left() + LEFT * 0.1, nist.get_right() + RIGHT * 0.1, color=RED, stroke_width=4)
        n_lbl = T("banned", 26, RED).next_to(nist, UP, buff=0.35).set_y(a_lbl.get_y())
        deadline = VGroup(T("final deadline", 26, GREY), M("2026-12-14", 32, YELLOW)).arrange(RIGHT, buff=0.3)
        deadline.move_to([0, -2.0, 0])
        with self.narrate(
            "Open data like PubChem, COCONUT and MassSpecGym is allowed; the commercial NIST library is "
            "banned. The final deadline is December 14th."
        ) as vo:
            self.play(FadeIn(head2), FadeIn(a_lbl), LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in allowed],
                                                                  lag_ratio=0.15), run_time=vo.left(0.45))
            self.play(FadeIn(n_lbl), FadeIn(nist), run_time=vo.left(0.3))
            self.play(Create(cross), run_time=vo.left(0.3))
            self.play(FadeIn(deadline, shift=UP * 0.1), run_time=vo.left())
        self.wait(0.3)
        self.play(FadeOut(VGroup(head2, allowed, a_lbl, nist, cross, n_lbl, deadline)), run_time=0.6)

    # ------------------------------------------------------------------------------------------------
    def roadmap(self):
        parts = [
            (1, "The puzzle", GOLD),
            (2, "How a mass spectrometer weighs a molecule", BLUE),
            (3, "Writing molecules down", GREEN),
            (4, "Two directions: inverse and forward models", PURPLE),
            (5, "DreaMS: learning from unlabeled spectra", PURPLE),
            (6, "Writing molecules no database has: FRIGID and MS-GPT", GREEN),
            (7, "Putting it together, and how to fool yourself", INK),
        ]
        rows = VGroup()
        for n, title, color in parts:
            num = VGroup(Circle(radius=0.26, stroke_color=color, stroke_width=2.5), T(str(n), 24, color))
            num[1].move_to(num[0])
            rows.add(VGroup(num, T(title, 28, INK)).arrange(RIGHT, buff=0.35))
        rows.arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([0, -0.2, 0])
        head = T("The series", 40, INK, weight="MEDIUM").to_edge(UP, buff=0.45)
        with self.narrate("Here's where we're going.") as vo:
            self.play(FadeIn(head), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.12),
                      run_time=vo.left())
        rows[0].generate_target()
        rows[0].target[0][0].set_stroke(opacity=0.35)
        rows[0].target[0][1].set_opacity(0.35)
        rows[0].target[1].set_opacity(0.35)
        self.play(MoveToTarget(rows[0]), run_time=0.4)
        lines = [
            ("Part 2: how a mass spectrometer weighs a molecule.", 1),
            ("Part 3: how molecules are written down and compared.", 2),
            ("Part 4: models that go from spectrum to structure, and from structure to spectrum.", 3),
            ("Part 5: DreaMS, which learned from tens of millions of unlabeled spectra.", 4),
            ("Part 6: writing new molecules, with FRIGID and MS-GPT.", 5),
            ("Part 7: putting it together, and the many ways to fool yourself.", 6),
        ]
        for text, idx in lines:
            with self.narrate(text) as vo:
                r = rows[idx]
                r.generate_target()
                r.target.shift(RIGHT * 0.25)[1].set_color(YELLOW)
                self.play(MoveToTarget(r), run_time=vo.left(0.25))
            r.generate_target()
            r.target.shift(LEFT * 0.25)[1].set_color(INK)
            self.play(MoveToTarget(r), run_time=0.3)
        with self.narrate('First, the instrument.') as vo:
            self.play(rows[1][1].animate.set_color(YELLOW), Circumscribe(rows[1], color=BLUE, buff=0.12),
                      run_time=vo.left())
        self.wait(1.0)
        self.play(FadeOut(VGroup(head, rows)), run_time=0.8)
