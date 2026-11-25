"""Part 7: Putting it together, and how to fool yourself.

One query through the served pipeline, where the score is lost, the one-model target, and the
epistemics finale. Numbers: artifacts/explainer/factsheet.md, docs/golden-path.md §1
(data/tmp/budget_20261121/BUDGET.md), docs/one.md (K1), docs/macro-2026-11-20.md (H1), docs/validation.md,
ABLATIONS.md ("pc_sids leaked"), docs/papers/{massspecgym,frigid,ms-gpt}.md, docs/DESIGN.md (open questions).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from lib.mol import CAFFEINE, Molecule  # noqa: E402
from lib.spectrum import SpectrumPlot, load_msg  # noqa: E402
from lib.style import *  # noqa: E402,F403
from lib.voice import VoiceScene  # noqa: E402

THEOBROMINE = "Cn1cnc2c1c(=O)[nH]c(=O)n2C"

# A query's candidate list, as the viewer follows it: (label, colour). The gold row is the truth,
# which the pipeline cannot see; the order changes stage by stage.
ROWS = [
    ("PubChem", TEAL), ("COCONUT", TEAL), ("PubChem", TEAL), ("edit", GREEN), ("LOTUS", TEAL),
    ("PubChem", TEAL), ("edit", GREEN), ("truth", GOLD), ("PubChem", TEAL), ("edit", GREEN),
]
SLOT_Y0, SLOT_DY, ROSTER_X = 2.35, 0.47, 4.75


def mk(text, size=24, color=INK):
    """MarkupText in the series face, for sub/superscripts and italics."""
    return MarkupText(text, font=SANS, font_size=size, color=color)


def pill(text, color, w=2.7, h=0.36):
    box = RoundedRectangle(corner_radius=0.08, width=w, height=h, stroke_color=color, stroke_width=2,
                           fill_color=color, fill_opacity=0.12)
    lab = T(text, 18, color).move_to(box).align_to(box, LEFT).shift(RIGHT * 0.15)
    return VGroup(box, lab)


class Together(VoiceScene):
    def construct(self):
        self.opening()
        self.pipeline()
        self.budget()
        self.one_model()
        self.fool_yourself()
        self.ending()

    # ------------------------------------------------------------------ opening
    def opening(self):
        card = title_card(7, "Putting it together", "and how to fool yourself")
        self.play(FadeIn(card, shift=UP * 0.2), run_time=1.2)
        self.wait(0.8)
        self.play(FadeOut(card), run_time=0.6)

        a = T(".811", 120, INK, weight="MEDIUM")
        b = T(".370", 120, GOLD, weight="MEDIUM")
        VGroup(a, b).arrange(RIGHT, buff=2.4).shift(UP * 0.3)
        la = T("our own held-out test", 26, GREY).next_to(a, DOWN, buff=0.35)
        lb = T("real CASMI 2022 targets", 26, GREY).next_to(b, DOWN, buff=0.35)
        same = T("one pipeline, unchanged", 26, YELLOW).to_edge(UP, buff=1.2)
        with self.narrate("Here are two scores for one and the same system.") as vo:
            self.play(FadeIn(a, shift=UP * 0.2), FadeIn(b, shift=UP * 0.2), run_time=vo.left(0.5))
            self.play(FadeIn(same), run_time=vo.left())
        with self.narrate(
            "On our own held-out test, it scores .811. On real targets from an earlier CASMI challenge, .370.",
            spoken="On our own held-out test, it scores point eight one one. On real targets from an "
                   "earlier CASMI challenge, point three seven oh.",
        ) as vo:
            self.play(FadeIn(la), a.animate.set_color(INK), run_time=vo.left(0.45))
            self.play(FadeIn(lb), run_time=vo.left(0.5))
        self.wait(0.5)
        strip = self.strip()
        with self.narrate("You'll see why by the end. First, let's follow one query through the machine.") as vo:
            self.play(FadeOut(VGroup(a, b, la, lb, same)), run_time=vo.left(0.35))
            self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in [*self.chips, *strip[1]]], lag_ratio=0.08),
                      run_time=vo.left())

    # ------------------------------------------------------------------ pipeline
    def strip(self):
        names = ["m/z + adduct", "mass", "candidates", "features", "stage 1", "stage 2", "c2", "25 SMILES"]
        chips = VGroup(*[chip(n, GREY, 18) for n in names]).arrange(RIGHT, buff=0.42)
        arrows = VGroup(*[
            Arrow(chips[i].get_right(), chips[i + 1].get_left(), buff=0.06, color=DIM, stroke_width=2,
                  max_tip_length_to_length_ratio=0.35)
            for i in range(len(chips) - 1)
        ])
        g = VGroup(chips, arrows)
        g.scale_to_fit_width(min(g.width, 13.0)).to_edge(UP, buff=0.3)
        self.chips, self.strip_g = chips, g
        return g

    def light(self, i):
        anims = []
        for j, c in enumerate(self.chips):
            col = YELLOW if j == i else (INK if j < i else GREY)
            anims += [c[0].animate.set_stroke(col).set_fill(col, 0.12 if j == i else 0.05), c[1].animate.set_color(col)]
        return AnimationGroup(*anims)

    def slot(self, k):
        return np.array([ROSTER_X, SLOT_Y0 - k * SLOT_DY, 0])

    def reorder(self, order):
        """Animations moving each row to its slot in the new order."""
        self.order = order
        return [r.animate.move_to(self.slot(k)) for k, r in enumerate(order)]

    def pipeline(self):
        q = load_msg("MassSpecGymID0026669")  # caffeine [M+H]+, Orbitrap, 45 eV
        plot = SpectrumPlot(q.mzs, q.ints, x_range=(40, 210, 40), width=6.2, height=2.6).move_to(LEFT * 2.6 + DOWN * 0.2)
        prec = plot.peak(195.0878)
        with self.narrate("A query arrives: spectra of one unknown molecule, its precursor m/z, and the adduct.") as vo:
            self.play(self.light(0), Create(plot.axes), plot.grow(), run_time=vo.left(0.6))
            ptag = M("precursor 195.0877", 20, YELLOW).next_to(prec, UP, buff=0.1).shift(LEFT * 0.6)
            add = M("[M+H]+", 30, INK).move_to(RIGHT * 3.6 + UP * 1.5)
            self.play(prec.animate.set_color(YELLOW), FadeIn(ptag), FadeIn(add, shift=LEFT * 0.2), run_time=vo.left())

        eq = VGroup(M("195.0877", 30), M("− 1.0073", 30, RED), M("= 194.0804", 30, GREEN)).arrange(DOWN, aligned_edge=RIGHT, buff=0.18)
        eq.move_to(RIGHT * 3.9 + DOWN * 0.6)
        hplus = M("H+", 26, RED).move_to(add.get_center() + RIGHT * 0.45)
        with self.narrate("The adduct says a proton made it an ion. Take it back off: the neutral mass.") as vo:
            self.play(self.light(1), TransformFromCopy(ptag, eq[0]), run_time=vo.left(0.35))
            self.play(TransformFromCopy(add, hplus), run_time=vo.left(0.3))
            self.play(ReplacementTransform(hplus, eq[1]), Write(eq[2]), run_time=vo.left())

        # mass line in ppm around the neutral mass; dots are database structures, stacked by formula
        line = NumberLine(x_range=[-60, 60, 10], length=12.4, color=GREY, include_ticks=True, tick_size=0.05,
                          stroke_width=2).move_to(DOWN * 2.2)
        cols = {  # ppm offset of a real CHNO(S,P,F) formula : structures shown
            -59.0: 2, -57.9: 5, -52.0: 2, -49.4: 3, -42.5: 1, -40.5: 3, -37.2: 4, -31.3: 3, -25.4: 2, -19.8: 4,
            -13.9: 2, -6.9: 9, 0.0: 11, 5.9: 2, 8.5: 1, 17.4: 3, 20.7: 5, 26.6: 3, 29.2: 2, 32.5: 2, 38.1: 4,
            44.0: 2, 51.0: 4,
        }
        dots, inside = VGroup(), VGroup()
        for ppm, n in cols.items():
            for k in range(n):
                d = Dot(line.n2p(ppm) + UP * (0.18 + 0.17 * k), radius=0.055, color=TEAL)
                (inside if abs(ppm) <= 10 else dots).add(d)
        win = Rectangle(width=line.n2p(10)[0] - line.n2p(-10)[0], height=2.25, stroke_color=YELLOW, stroke_width=2,
                        fill_color=YELLOW, fill_opacity=0.06).move_to(line.n2p(0) + UP * 1.05)
        wl = VGroup(M("−10 ppm", 18, YELLOW).next_to(line.n2p(-10), DOWN, buff=0.15),
                    M("+10 ppm", 18, YELLOW).next_to(line.n2p(10), DOWN, buff=0.15))
        f1 = mk("C<sub>8</sub>H<sub>10</sub>N<sub>4</sub>O<sub>2</sub>", 18, INK).next_to(win, UP, buff=0.12).shift(RIGHT * 0.45)
        f2 = mk("C<sub>7</sub>H<sub>14</sub>O<sub>6</sub>", 18, GREY).next_to(win, UP, buff=0.12).shift(LEFT * 0.55)
        dbs = VGroup(*[chip(n, TEAL, 20) for n in ["PubChem", "COCONUT", "LOTUS"]]).arrange(RIGHT, buff=0.3)
        dbs.move_to(UP * 1.6 + LEFT * 3.4)
        with self.narrate("Which known structures weigh this much, to within ten parts per million?") as vo:
            self.play(FadeOut(VGroup(plot, ptag, add)), eq.animate.scale(0.8).move_to(UP * 1.6 + RIGHT * 3.8),
                      self.light(2), run_time=vo.left(0.35))
            self.play(Create(line), FadeIn(dbs), LaggedStart(*[FadeIn(d, scale=0.5) for d in [*dots, *inside]], lag_ratio=0.01),
                      run_time=vo.left(0.6))
            self.play(FadeIn(win), FadeIn(wl), dots.animate.set_opacity(0.3), run_time=vo.left())
        with self.narrate("Isomers share a mass, so they stack: hundreds or thousands of candidates.") as vo:
            self.play(FadeIn(f1), FadeIn(f2), run_time=vo.left(0.4))
            self.play(Indicate(inside, color=YELLOW, scale_factor=1.15), run_time=vo.left())

        # seeds and edits: theobromine + CH3 reaches caffeine
        theo = Molecule(THEOBROMINE, bond_length=0.38)
        caf = Molecule(CAFFEINE, bond_length=0.38)
        pair = VGroup(theo, caf).arrange(RIGHT, buff=1.5).move_to(UP * 1.0 + LEFT * 3.4)
        edit = Arrow(theo.get_right(), caf.get_left(), buff=0.15, color=GREEN, stroke_width=3)
        el = T("attach CH3", 20, GREEN).next_to(edit, UP, buff=0.08)
        seed_l = T("seed: theobromine", 20, TEAL).next_to(theo, DOWN, buff=0.15)
        with self.narrate("The answer may be in no database, so we also make structures: fixed chemical edits of "
                          "known natural products, called seeds.") as vo:
            self.play(FadeOut(dbs), FadeOut(eq), run_time=vo.left(0.15))
            self.play(Create(theo.bonds), FadeIn(theo.labels), FadeIn(seed_l), run_time=vo.left(0.4))
            self.play(GrowArrow(edit), FadeIn(el), Create(caf.bonds), FadeIn(caf.labels), run_time=vo.left())
        gen = VGroup(*[Dot(line.n2p(p) + UP * (0.18 + 0.17 * k), radius=0.055, color=GREEN)
                       for p, k in [(0.0, 11), (0.0, 12), (-6.9, 9), (5.9, 2)]])
        seed_card = term_card("seed", "a known structure that fixed RDKit edits start from", TEAL, 5.2).to_corner(UR, buff=0.4).shift(DOWN * 0.7)
        with self.narrate("If caffeine were in no database, one methyl on theobromine would still reach it.") as vo:
            self.play(FadeIn(seed_card), run_time=vo.left(0.3))
            self.play(TransformFromCopy(caf, gen), run_time=vo.left(0.5))
            self.play(FadeOut(VGroup(theo, caf, edit, el, seed_l)), run_time=vo.left())

        # the roster: window dots become rows
        rows = VGroup(*[pill(t, c) for t, c in ROWS])
        for k, r in enumerate(rows):
            r.move_to(self.slot(k))
        ranks = VGroup(*[M(str(k + 1), 18, GREY).next_to(self.slot(k), LEFT, buff=1.55) for k in range(10)])
        more = T("… and hundreds more", 18, GREY).next_to(rows, DOWN, buff=0.2)
        self.rows = rows
        self.order = list(rows)
        roster_card = term_card("roster", "a query's list of candidates", INK, 4).move_to(LEFT * 3 + DOWN * 0.3)
        with self.narrate("Together they make the candidate list. Somewhere in it, we hope, is the truth.") as vo:
            src = VGroup(*inside, *gen)
            self.play(FadeOut(seed_card), FadeOut(VGroup(f1, f2, wl, win)), run_time=0.4)
            self.play(ReplacementTransform(src, rows), FadeIn(ranks), FadeOut(VGroup(line, dots)),
                      run_time=vo.left(0.45))
            self.play(FadeIn(more), FadeIn(roster_card), run_time=vo.left(0.4))
            self.play(Indicate(rows[7], color=GOLD), run_time=vo.left())
        self.ranks, self.more = ranks, more

        # features
        panel_h = lambda s, c: T(s, 28, c, weight="MEDIUM").move_to(LEFT * 3.0 + UP * 2.3)  # noqa: E731
        boxes = [VGroup(*[Square(0.2, stroke_width=1.5, stroke_color=col, fill_color=col, fill_opacity=0)
                          .move_to(r.get_right() + LEFT * (0.85 - 0.26 * i)) for r in rows])
                 for i, col in enumerate([PURPLE, TEAL, PURPLE])]
        rng = np.random.default_rng(7)
        scores = rng.uniform(0.1, 0.8, (3, 10))
        scores[:, 7] = [0.8, 0.45, 0.85]  # truth's evidence

        def fill(i):
            return LaggedStart(*[b.animate.set_fill(opacity=float(s)) for b, s in zip(boxes[i], scores[i])], lag_ratio=0.05)

        h1 = panel_h("inverse model", PURPLE)
        mini = SpectrumPlot(q.mzs, q.ints, x_range=(40, 210, 40), width=2.6, height=1.1, axis_labels=False,
                            tick_labels=False).move_to(LEFT * 5.0 + UP * 1.0)
        mol = Molecule(CAFFEINE, bond_length=0.34).move_to(LEFT * 5.0 + DOWN * 1.4)
        st = boxed(T("spectrum tower", 18, PURPLE), PURPLE, 0.15, 0.1).move_to(LEFT * 2.3 + UP * 1.0)
        gt = boxed(T("graph tower", 18, PURPLE), PURPLE, 0.15, 0.1).move_to(LEFT * 2.3 + DOWN * 1.4)
        a1, a2 = flow_arrow(mini, st), flow_arrow(mol, gt)
        dot = T("agree?", 22, INK).move_to(LEFT * 0.4 + DOWN * 0.2)
        d1 = Arrow(st.get_right(), dot.get_top(), buff=0.12, color=PURPLE, stroke_width=2.5)
        d2 = Arrow(gt.get_right(), dot.get_bottom(), buff=0.12, color=PURPLE, stroke_width=2.5)
        with self.narrate("Now the evidence. First, an inverse model, from Part 4: one tower reads the spectrum, one "
                          "the candidate's graph, and they should agree.") as vo:
            self.play(FadeOut(roster_card), self.light(3), FadeIn(h1), FadeIn(boxes[0]), run_time=vo.left(0.2))
            self.play(FadeIn(mini), Create(mol.bonds), FadeIn(mol.labels), run_time=vo.left(0.3))
            self.play(GrowArrow(a1), GrowArrow(a2), FadeIn(st), FadeIn(gt), run_time=vo.left(0.4))
            self.play(GrowArrow(d1), GrowArrow(d2), FadeIn(dot), run_time=vo.left())
        frag = mol.fragment([0, 1, 12, 13])
        p138 = mini.peak(138.0662)
        link = DashedLine(p138.get_bottom(), mol.get_top() + RIGHT * 0.1, color=YELLOW, stroke_width=2)
        xh = T("cross head", 22, PURPLE).next_to(link, RIGHT, buff=0.2)
        with self.narrate("A cross head checks which peaks this structure's fragments explain: losing this corner "
                          "explains 138.",
                          spoken="A cross head checks which peaks this structure's fragments explain: losing this "
                                 "corner explains one thirty-eight.") as vo:
            self.play(Create(link), FadeIn(xh), p138.animate.set_color(YELLOW), run_time=vo.left(0.4))
            self.play(frag.animate.set_color(RED), run_time=vo.left(0.4))
            self.play(fill(0), run_time=vo.left())
        inv_g = VGroup(h1, mini, mol, st, gt, a1, a2, dot, d1, d2, link, xh)

        h2 = panel_h("library + analogs", TEAL)
        ref = load_msg("MassSpecGymID0026638")  # caffeine, QTOF, 30 eV: a library spectrum
        top = SpectrumPlot(q.mzs, q.ints, x_range=(40, 210, 40), width=5.6, height=1.5, axis_labels=False)
        bot = SpectrumPlot(ref.mzs, ref.ints, x_range=(40, 210, 40), width=5.6, height=1.5, mirror=True, color=TEAL)
        bot.shift(top.axes.c2p(40, 0) - bot.axes.c2p(40, 0))
        lib = VGroup(top, bot).move_to(LEFT * 3.0 + DOWN * 0.3)
        lab_q = T("query", 18, BLUE).next_to(top.axes, LEFT, buff=0.1).shift(UP * 0.4)
        lab_r = T("library", 18, TEAL).next_to(bot.axes, LEFT, buff=0.1).shift(DOWN * 0.4)
        with self.narrate("Second, the library: a matching reference spectrum is strong evidence, and similar spectra "
                          "vote for look-alike structures, called analogs.") as vo:
            self.play(FadeOut(inv_g), FadeIn(h2), FadeIn(boxes[1]), run_time=vo.left(0.2))
            self.play(Create(top.axes), top.grow(), FadeIn(lab_q), run_time=vo.left(0.3))
            self.play(Create(bot.axes), bot.grow(), FadeIn(lab_r), run_time=vo.left(0.4))
            self.play(fill(1), run_time=vo.left())
        lib_g = VGroup(h2, lib, lab_q, lab_r)

        # stage 1: cheap evidence for every candidate
        lgb = boxed(T("LightGBM · LambdaRank", 24, PURPLE), PURPLE, 0.25, 0.1).move_to(LEFT * 3.0 + UP * 0.6)
        icons = VGroup(chip("inverse", PURPLE, 18), chip("library", TEAL, 18), chip("database priors", TEAL, 18)).arrange(RIGHT, buff=0.3)
        icons.move_to(LEFT * 3.0 + DOWN * 0.9)
        ups = VGroup(*[Arrow(i.get_top(), lgb.get_bottom(), buff=0.08, color=GREY, stroke_width=2) for i in icons])
        boxes[2].set_stroke(opacity=0)
        for r, *bs in zip(rows, *boxes):
            r.add(*bs)  # feature squares travel with their row
        o = self.order
        s1 = [o[0], o[2], o[7], o[1], o[4], o[3], o[5], o[8], o[6], o[9]]
        with self.narrate("A learned ranker, LightGBM with LambdaRank, combines these with database priors into one "
                          "order. That's stage one.") as vo:
            self.play(FadeOut(lib_g), self.light(4), FadeIn(icons), run_time=vo.left(0.25))
            self.play(LaggedStart(*[GrowArrow(u) for u in ups], lag_ratio=0.2), FadeIn(lgb), run_time=vo.left(0.35))
            self.play(*self.reorder(s1), run_time=vo.left())

        # stage 2: the forward model on the shortlist
        br = Line(self.slot(0) + LEFT * 1.85 + UP * 0.2, self.slot(9) + LEFT * 1.85 + DOWN * 0.2, color=YELLOW, stroke_width=3)
        brl = T("top 500", 20, YELLOW).rotate(PI / 2).next_to(br, LEFT, buff=0.1)
        h3 = panel_h("forward model", PURPLE)
        obs = SpectrumPlot(q.mzs, q.ints, x_range=(40, 210, 40), width=5.6, height=2.2, axis_labels=False).move_to(LEFT * 2.7 + DOWN * 0.6)
        fmol = Molecule(CAFFEINE, bond_length=0.3).move_to(LEFT * 5.7 + UP * 1.45)
        frags = [195.0877, 138.0662, 110.0713, 83.0604, 69.0447, 56.0495, 123.0553, 163.0614]
        pred = VGroup(*[Line(obs.axes.c2p(m, 0), obs.axes.c2p(m, 0.55), color=PURPLE, stroke_width=9, stroke_opacity=0.35)
                        for m in frags])
        with self.narrate("Stage two adds costly evidence to the top five hundred: a forward model. Which fragments "
                          "could each candidate form, and do they cover our peaks?") as vo:
            self.play(FadeOut(VGroup(lgb, icons, ups)), self.light(5), FadeIn(br), FadeIn(brl),
                      *[b.animate.set_stroke(opacity=1) for b in boxes[2]], run_time=vo.left(0.2))
            self.play(FadeIn(h3), FadeIn(fmol), Create(obs.axes), obs.grow(), run_time=vo.left(0.3))
            self.play(LaggedStart(*[TransformFromCopy(fmol, p) for p in pred], lag_ratio=0.1), run_time=vo.left(0.6))
            self.play(fill(2), run_time=vo.left())
        o = self.order
        s2 = [o[0], o[2], o[1], o[3], o[5], o[4], o[7], o[6], o[8], o[9]]
        with self.narrate("A second ranker reorders the shortlist with it.") as vo:
            self.play(*self.reorder(s2), run_time=vo.left(0.8))
        fwd_g = VGroup(h3, obs, fmol, pred)

        # c2: writer, rescoring, inserts
        c2 = boxed(T("c2 · SMILES writer", 26, PURPLE), PURPLE, 0.25, 0.1).move_to(LEFT * 3.0 + UP * 1.2)
        smi = M("Cn1cnc2c1n(C)c(=O)n(C)c2=O", 26, GREEN).next_to(c2, DOWN, buff=0.6)
        c2_card = term_card("c2 (lower case)", "a writer checkpoint; not the C2 population", PURPLE, 4.8).move_to(LEFT * 3.0 + DOWN * 1.8)
        with self.narrate("Last comes c2: a writer that reads the spectrum and writes SMILES, token by token.") as vo:
            self.play(FadeOut(fwd_g), self.light(6), FadeIn(c2), run_time=vo.left(0.25))
            self.play(AddTextLetterByLetter(smi), run_time=vo.left(0.5))
            self.play(FadeIn(c2_card), run_time=vo.left())
        o = self.order
        s3 = [o[1], o[0], o[2], o[3], o[4], o[5], o[6], o[7], o[8], o[9]]
        ins_a, ins_b = pill("written", PURPLE), pill("written", PURPLE)
        res_l = VGroup(T("rescore", 22, PURPLE), T("+.014", 26, YELLOW)).arrange(RIGHT, buff=0.2).move_to(LEFT * 4.4 + DOWN * 0.5)
        ins_l = VGroup(T("insert", 22, PURPLE), T("+.012", 26, YELLOW)).arrange(RIGHT, buff=0.2).move_to(LEFT * 1.6 + DOWN * 0.5)
        pub = T("public board", 18, GREY).next_to(VGroup(res_l, ins_l), DOWN, buff=0.15)
        with self.narrate(
            "It rescores the list, worth +.014 on the public board, and inserts structures it wrote "
            "itself, worth .012 more.",
            spoken="It rescores the list, worth point oh one four on the public board, and inserts structures "
                   "it wrote itself, worth point oh one two more.",
        ) as vo:
            fnc = footnote("each gain is one public submission step; one step's noise is about .013")
            self.play(FadeOut(c2_card), *self.reorder(s3), FadeIn(res_l), FadeIn(fnc), run_time=vo.left(0.45))
            ins_a.move_to(smi)
            ins_b.move_to(smi)
            o = self.order
            s4 = [o[0], o[1], o[2], ins_a, o[3], o[4], ins_b, o[5], o[6], o[7]]
            self.play(ReplacementTransform(smi, ins_a), FadeIn(ins_b), FadeIn(ins_l), FadeIn(pub),
                      *[r.animate.move_to(self.slot(k)) for k, r in enumerate(s4)], o[8].animate.move_to(self.slot(10)).set_opacity(0),
                      o[9].animate.move_to(self.slot(10)).set_opacity(0), run_time=vo.left())
        self.order = s4
        ins_card = term_card("insert", "a structure the writer wrote, placed in the 25", PURPLE, 4.8).move_to(LEFT * 3.0 + DOWN * 2.2)
        self.play(FadeIn(ins_card), run_time=0.6)
        self.wait(0.4)

        score = T(".510", 96, GOLD, weight="MEDIUM").move_to(LEFT * 3.0 + UP * 0.2)
        steps = VGroup(T("W1  .484", 24, INK), T("+ c2 rescoring  .498", 24, INK), T("+ inserts  .510", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        steps.next_to(score, DOWN, buff=0.4)
        w1_card = term_card("W1", "the served ranking stack (all stages before c2)", INK, 4.8).move_to(LEFT * 3.0 + DOWN * 2.6)
        with self.narrate(
            "Keep the top twenty-five. That stack, called W1, plus c2, scores .510 on the public board.",
            spoken="Keep the top twenty-five. That stack, called double-you one, plus c2, scores point five one "
                   "oh on the public board.",
        ) as vo:
            self.play(FadeOut(VGroup(c2, res_l, ins_l, pub, ins_card, br, brl, fnc)), self.light(7), run_time=vo.left(0.25))
            self.play(FadeIn(score, scale=0.8), run_time=vo.left(0.35))
            self.play(FadeIn(steps), FadeIn(w1_card), run_time=vo.left())
        self.wait(0.6)
        self.play(FadeOut(VGroup(score, steps, w1_card, self.ranks, self.more, *self.order)), run_time=0.8)

    # ------------------------------------------------------------------ loss budget
    def budget(self):
        parts = [  # (tag, share, RR now, colour, label above?)
            ("C1", .22, .76, TEAL, 0), ("C2 · in the 25", .35, .83, GREEN, 0), ("C2 · past 25", .20, 0, GREEN, 0),
            ("absent\nreached", .11, .43, PURPLE, 0), ("absent\nmissed", .06, 0, PURPLE, 1), ("formula", .04, .10, RED, 2),
        ]
        total_w, x0, y = 12.4, -6.2, 0.35
        unit = total_w / sum(p[1] for p in parts)
        segs, earned, tags = VGroup(), VGroup(), VGroup()
        x = x0
        for tag, share, rr, col, where in parts:
            w = share * unit
            seg = Rectangle(width=w, height=1.0, stroke_color=BG, stroke_width=2, fill_color=col, fill_opacity=0.18)
            seg.move_to([x + w / 2, y, 0])
            e = Rectangle(width=max(w * rr, 1e-3), height=1.0, stroke_width=0, fill_color=col, fill_opacity=0.9)
            e.align_to(seg, LEFT).align_to(seg, DOWN)
            name = T(tag, 20, col if col != GREEN or rr else GREEN, line_spacing=0.8)
            sh = T(f"{share:.2f}".lstrip("0"), 20, GREY)
            lab = VGroup(name, sh).arrange(DOWN, buff=0.08)
            if where == 1:
                lab.next_to(seg, DOWN, buff=0.75)
            elif where == 2:
                lab.next_to(seg, UP, buff=0.18).shift(RIGHT * 0.15)
            else:
                lab.next_to(seg, UP, buff=0.18)
            rrl = T(f"RR {rr:.2f}".replace("0.", ".") if rr else "0", 20, INK if rr else GREY)
            rrl.next_to(seg, DOWN, buff=0.15)
            if where == 2:
                rrl.set_opacity(0)
            segs.add(seg)
            earned.add(e)
            tags.add(VGroup(lab, rrl))
            x += w
        h = heading("Where the score goes")
        frame = SurroundingRectangle(segs, buff=0, color=GREY, stroke_width=1.5)
        cap = T("every hidden query", 22, GREY).next_to(frame, DOWN, buff=1.55)
        with self.narrate("So where does the other half go? Here's our best estimate, with wide error bars.") as vo:
            self.play(FadeOut(self.strip_g), FadeIn(h), run_time=vo.left(0.3))
            self.play(Create(frame), FadeIn(cap), run_time=vo.left())
        with self.narrate("About a fifth have a reference spectrum: C1. Those we rank at about .76.",
                          spoken="About a fifth have a reference spectrum: C1. Those we rank at about point seven "
                                 "six.") as vo:
            self.play(FadeIn(segs[0]), FadeIn(tags[0][0]), run_time=vo.left(0.4))
            self.play(GrowFromEdge(earned[0], LEFT), FadeIn(tags[0][1]), run_time=vo.left())
        with self.narrate("A third are in a database without spectra, and make our top twenty-five: about .83.",
                          spoken="A third are in a database without spectra, and make our top twenty-five: about "
                                 "point eight three.") as vo:
            self.play(FadeIn(segs[1]), FadeIn(tags[1][0]), run_time=vo.left(0.4))
            self.play(GrowFromEdge(earned[1], LEFT), FadeIn(tags[1][1]), run_time=vo.left())
        with self.narrate("Another fifth are in a database too, but we rank them past twenty-five. Zero.") as vo:
            self.play(FadeIn(segs[2]), FadeIn(tags[2]), run_time=vo.left(0.6))
        with self.narrate("About a sixth are in no database. Edits or the writer reach two thirds of those, at .43. "
                          "And a few percent fail at the formula.",
                          spoken="About a sixth are in no database. Edits or the writer reach two thirds of those, "
                                 "at point four three. And a few percent fail at the formula.") as vo:
            self.play(FadeIn(segs[3]), FadeIn(tags[3][0]), GrowFromEdge(earned[3], LEFT), FadeIn(tags[3][1]), run_time=vo.left(0.4))
            self.play(FadeIn(segs[4]), FadeIn(tags[4]), run_time=vo.left(0.4))
            self.play(FadeIn(segs[5]), FadeIn(tags[5]), GrowFromEdge(earned[5], LEFT), run_time=vo.left())

        # earned pieces slide together into the score
        got = earned.copy()
        tgt_x = x0
        anims = []
        for g in got:
            anims.append(g.animate.move_to([tgt_x + g.width / 2, -2.35, 0]))
            tgt_x += g.width
        tot = T("≈ .51", 30, GOLD, weight="MEDIUM").move_to([tgt_x + 0.8, -2.35, 0])
        with self.narrate("By construction, the lit parts add up to the board's .51. The biggest loss: C2 truths in "
                          "our databases that never made the top twenty-five.",
                          spoken="By construction, the lit parts add up to the board's point five one. The biggest "
                                 "loss: C2 truths in our databases that never made the top twenty-five.") as vo:
            self.play(FadeOut(cap), LaggedStart(*anims, lag_ratio=0.15), run_time=vo.left(0.4))
            self.play(FadeIn(tot), run_time=vo.left(0.2))
            self.play(Circumscribe(segs[2], color=YELLOW), run_time=vo.left())
        fn = footnote("Estimate from the 2026-11-21 loss budget. 10-90% bands: C1 .12-.31, C2 past 25 .05-.31, "
                      "all absent .09-.34.")
        with self.narrate("That share alone could be anywhere from five to thirty percent.") as vo:
            self.play(FadeIn(fn), run_time=vo.left(0.5))
        self.wait(0.4)
        self.play(FadeOut(VGroup(h, frame, segs, earned, tags, got, tot, fn)), run_time=0.8)

    # ------------------------------------------------------------------ the one model
    def one_model(self):
        strip = self.strip()
        with self.narrate("That pipeline is many parts with separate objectives, glued by a ranker.") as vo:
            self.play(FadeIn(strip), run_time=vo.left(0.4))
            self.play(LaggedStart(*[Indicate(c, color=YELLOW, scale_factor=1.1) for c in self.chips], lag_ratio=0.12),
                      run_time=vo.left())
        net = RoundedRectangle(corner_radius=0.3, width=4.2, height=2.4, stroke_color=PURPLE, stroke_width=3,
                               fill_color=PURPLE, fill_opacity=0.12).move_to(UP * 0.9)
        netl = T("one network", 32, PURPLE, weight="MEDIUM").move_to(net)
        spec = SpectrumPlot([69, 83, 110, 138, 195], [.3, .3, .6, 1, .2], x_range=(40, 210, 40), width=1.8, height=0.9,
                            axis_labels=False, tick_labels=False).next_to(net, LEFT, buff=1.0)
        lat = VGroup()
        for name in ["structure database", "spectral library"]:
            bars = VGroup(*[Line(LEFT * 0.7, RIGHT * 0.7, color=TEAL, stroke_width=3) for _ in range(5)]).arrange(DOWN, buff=0.07)
            lat.add(VGroup(bars, T(name, 18, TEAL).next_to(bars, UP, buff=0.1)))
        lat.arrange(RIGHT, buff=1.2).next_to(net, UP, buff=0.35)
        latl = T("cached latents", 18, GREY).next_to(lat, LEFT, buff=0.4)
        lat_open = T("library channel:\nstill an open\ndesign item", 16, GREY, line_spacing=0.8).next_to(lat[1], RIGHT, buff=0.3)
        outs = VGroup(T("judges candidates", 24, INK), T("writes new structures", 24, GREEN)).arrange(DOWN, aligned_edge=LEFT, buff=0.5)
        outs.next_to(net, RIGHT, buff=1.0)
        arrs = VGroup(flow_arrow(spec, net, BLUE),
                      *[Arrow(net.get_right(), o.get_left(), buff=0.15, color=GREY, stroke_width=3) for o in outs],
                      *[Arrow(l[0].get_bottom(), net.get_top() + (l.get_x() - net.get_x()) * RIGHT * 0.6, buff=0.08, color=TEAL, stroke_width=2) for l in lat])
        with self.narrate("The target is one network instead.") as vo:
            self.play(ReplacementTransform(strip, net), FadeIn(netl), run_time=vo.left())
        with self.narrate("It reads the spectrum with the structure database and spectral library on hand as cached "
                          "latents. It judges candidates, and writes the ones the database lacks.") as vo:
            self.play(FadeIn(spec), GrowArrow(arrs[0]), run_time=vo.left(0.25))
            self.play(FadeIn(lat), FadeIn(latl), FadeIn(lat_open), *[GrowArrow(a) for a in arrs[3:]], run_time=vo.left(0.35))
            self.play(*[GrowArrow(a) for a in arrs[1:3]], FadeIn(outs), run_time=vo.left())

        terms = VGroup(
            mk("log F(S | G)", 30, PURPLE),
            mk("+ α · log q(G | f)", 30, GREY),
            mk("+ β · [ log q(G | S) − log q(G | f) ]", 30, BLUE),
            mk("+ t(G)", 30, TEAL),
        ).arrange(RIGHT, buff=0.25)
        terms.scale_to_fit_width(min(terms.width, 12.6)).move_to(DOWN * 2.2)
        sc = T("score(G) =", 26, GREY).next_to(terms, UP, buff=0.25).align_to(terms, LEFT)
        hl = SurroundingRectangle(terms[0], color=YELLOW, buff=0.1)
        with self.narrate("Its score has four terms. Log F: how likely this spectrum is, if G were the answer.") as vo:
            self.play(FadeIn(sc), LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in terms], lag_ratio=0.3), run_time=vo.left(0.45))
            self.play(Create(hl), run_time=vo.left(0.4))
        with self.narrate("Alpha times log q of G given f: how plausible G is from the formula alone. A prior.") as vo:
            self.play(Transform(hl, SurroundingRectangle(terms[1], color=YELLOW, buff=0.1)), run_time=vo.left(0.3))
        with self.narrate("Beta times a difference: the writer's probability of G with the spectrum, minus without "
                          "it. And t, a tilt for catalogue facts.") as vo:
            self.play(Transform(hl, SurroundingRectangle(terms[2], color=YELLOW, buff=0.1)), run_time=vo.left(0.6))
            self.play(Transform(hl, SurroundingRectangle(terms[3], color=YELLOW, buff=0.1)), run_time=vo.left())

        # PMI intuition: two candidates, prior vs posterior bars
        diagram = VGroup(net, netl, spec, lat, latl, lat_open, outs, arrs)
        formula = VGroup(sc, terms)
        self.play(FadeOut(diagram), FadeOut(hl), formula.animate.scale(0.75).to_edge(UP, buff=0.35), run_time=0.9)
        pmi_hl = SurroundingRectangle(terms[2], color=YELLOW, buff=0.08)
        base = -2.3
        axes_line = Line(LEFT * 5.2 + UP * base, RIGHT * 5.2 + UP * base, color=GREY, stroke_width=2)

        def bar(x, hgt, col, op):
            return Rectangle(width=0.9, height=hgt, stroke_width=0, fill_color=col, fill_opacity=op).move_to([x, base + hgt / 2, 0])

        rv_p, rv_s = bar(-3.6, 2.8, GREY, 0.5), bar(-2.4, 3.3, RED, 0.85)
        tr_p, tr_s = bar(2.4, 0.9, GREY, 0.5), bar(3.6, 3.1, GOLD, 0.85)
        lbl = VGroup(
            T("popular rival", 24, RED).next_to(VGroup(rv_p, rv_s), DOWN, buff=0.15).shift(DOWN * 0.05),
            T("obscure true answer", 24, GOLD).next_to(VGroup(tr_p, tr_s), DOWN, buff=0.15).shift(DOWN * 0.05),
        )
        keys = VGroup(T("formula only", 18, GREY), T("with spectrum", 18, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to(DOWN * 0.3)
        sw = VGroup(Square(0.18, fill_color=GREY, fill_opacity=0.5, stroke_width=0).next_to(keys[0], LEFT, buff=0.12),
                    Square(0.18, fill_color=INK, fill_opacity=0.85, stroke_width=0).next_to(keys[1], LEFT, buff=0.12))
        yl = T("log probability", 18, GREY).rotate(PI / 2).move_to(LEFT * 5.6 + DOWN * 0.8)
        with self.narrate("That difference is pointwise mutual information, PMI. In words: how much did the spectrum "
                          "raise this structure above your guess from the formula alone?",
                          spoken="That difference is pointwise mutual information, P M I. In words: how much did "
                                 "the spectrum raise this structure above your guess from the formula alone?") as vo:
            self.play(Create(pmi_hl), Create(axes_line), FadeIn(yl), FadeIn(keys), FadeIn(sw), run_time=vo.left(0.3))
            self.play(GrowFromEdge(rv_p, DOWN), GrowFromEdge(tr_p, DOWN), FadeIn(lbl), run_time=vo.left(0.4))
            self.play(GrowFromEdge(rv_s, DOWN), GrowFromEdge(tr_s, DOWN), run_time=vo.left())
        g1 = DoubleArrow(rv_p.get_top() + RIGHT * 0.6, [rv_p.get_x() + 0.6, rv_s.get_top()[1], 0], buff=0, color=YELLOW,
                         stroke_width=3, tip_length=0.15)
        g2 = DoubleArrow(tr_p.get_top() + RIGHT * 0.6, [tr_p.get_x() + 0.6, tr_s.get_top()[1], 0], buff=0, color=YELLOW,
                         stroke_width=3, tip_length=0.15)
        g1l = T("small gain", 20, YELLOW).next_to(rv_s, UP, buff=0.12)
        g2l = T("big gain", 20, YELLOW).next_to(tr_s, UP, buff=0.12)
        with self.narrate("A popular structure is likely either way, so its gain is small. An obscure true answer "
                          "starts low and gets lifted a lot. Popularity largely cancels.") as vo:
            self.play(Indicate(rv_s, color=RED, scale_factor=1.05), run_time=vo.left(0.2))
            self.play(GrowFromCenter(g1), FadeIn(g1l), run_time=vo.left(0.3))
            self.play(GrowFromCenter(g2), FadeIn(g2l), run_time=vo.left())
        self.wait(0.4)
        pmi_g = VGroup(axes_line, yl, keys, sw, rv_p, rv_s, tr_p, tr_s, lbl, g1, g2, g1l, g2l)

        # K1
        k1 = [("writer, formula only", .075, GREY), ("writer, raw", .521, PURPLE), ("writer PMI", .668, PURPLE),
              ("forward F", .680, PURPLE), ("F + .1 · PMI", .767, YELLOW)]
        bars, labs, vals = VGroup(), VGroup(), VGroup()
        L = 7.5
        for i, (n, v, col) in enumerate(k1):
            yy = 1.3 - i * 0.72
            b = Rectangle(width=v * L, height=0.42, stroke_width=0, fill_color=col, fill_opacity=0.85)
            b.move_to([-2.2 + v * L / 2, yy, 0])
            bars.add(b)
            labs.add(T(n, 22, INK).next_to([-2.2, yy, 0], LEFT, buff=0.2))
            vals.add(T(f"{v:.3f}".lstrip("0"), 22, INK).next_to(b, RIGHT, buff=0.15))
        k1h = T("held-out chemistry, RR@25", 24, GREY).move_to(UP * 2.15 + LEFT * 0.5)
        k1fn = footnote("K1: 685 series-held-out queries, offline; rivals unseen by both models (docs/one.md)")
        with self.narrate(
            "On chemistry held out by whole series, F alone scores .680. The writer's PMI, .668. Its raw "
            "score, popularity included, only .521.",
            spoken="On chemistry held out by whole series, F alone scores point six eight oh. The writer's P M "
                   "I, point six six eight. Its raw score, popularity included, only point five two one.",
        ) as vo:
            self.play(FadeOut(pmi_g), FadeOut(pmi_hl), FadeIn(k1h), FadeIn(k1fn), run_time=vo.left(0.15))
            self.play(FadeIn(labs[3]), GrowFromEdge(bars[3], LEFT), FadeIn(vals[3]), run_time=vo.left(0.25))
            self.play(FadeIn(labs[2]), GrowFromEdge(bars[2], LEFT), FadeIn(vals[2]), run_time=vo.left(0.3))
            self.play(FadeIn(labs[:2]), *[GrowFromEdge(bars[i], LEFT) for i in range(2)], FadeIn(vals[:2]), run_time=vo.left())
        a0 = T("fitted prior weight α = 0", 26, YELLOW).move_to(DOWN * 2.6)
        with self.narrate(
            "Add a tenth of the PMI to F: .767. They see different things. And the fitted prior weight? "
            "Zero.",
            spoken="Add a tenth of the P M I to F: point seven six seven. They see different things. And the "
                   "fitted prior weight? Zero.",
        ) as vo:
            self.play(FadeIn(labs[4]), GrowFromEdge(bars[4], LEFT), FadeIn(vals[4]), run_time=vo.left(0.5))
            self.play(FadeOut(k1fn), FadeIn(a0), run_time=vo.left())
        self.wait(0.6)
        self.play(FadeOut(VGroup(formula, bars, labs, vals, k1h, a0)), run_time=0.8)

    # ------------------------------------------------------------------ how to fool yourself
    def fool_yourself(self):
        h = heading("How to fool yourself")

        def pair(x, a, b, la, lb, cap):
            s = 4.2
            ra = Rectangle(width=0.9, height=a * s, stroke_color=RED, stroke_width=2, fill_color=RED, fill_opacity=0.25)
            rb = Rectangle(width=0.9, height=b * s, stroke_width=0, fill_color=GOLD, fill_opacity=0.85)
            ra.move_to([x - 0.6, -2.4 + a * s / 2, 0])
            rb.move_to([x + 0.6, -2.4 + b * s / 2, 0])
            va = T(f"{a:.3f}".lstrip("0"), 26, INK).next_to(ra, UP, buff=0.1)
            vb = T(f"{b:.3f}".lstrip("0"), 26, GOLD).next_to(rb, UP, buff=0.1)
            ta = T(la, 18, GREY).next_to(ra, DOWN, buff=0.12)
            tb = T(lb, 18, GREY).next_to(rb, DOWN, buff=0.12)
            c = T(cap, 24, INK).move_to([x, 2.2, 0])
            return VGroup(ra, va, ta), VGroup(rb, vb, tb), c

        p1a, p1b, c1 = pair(-3.2, .545, .325, "offline", "public board", "first pipeline")
        p2a, p2b, c2 = pair(2.8, .811, .370, "internal", "CASMI 2022", "the .510 pipeline")
        reprise = VGroup(T(".811", 96, INK, weight="MEDIUM"), T(".370", 96, GOLD, weight="MEDIUM")).arrange(RIGHT, buff=2.4).shift(UP * 0.3)
        with self.narrate("Now, those two numbers from the start.") as vo:
            self.play(FadeIn(h), FadeIn(reprise, shift=UP * 0.2), run_time=vo.left(0.5))
        with self.narrate("Our first pipeline: .545 offline, .325 on the public board.",
                          spoken="Our first pipeline: point five four five offline, point three two five on the "
                                 "public board.") as vo:
            self.play(reprise[0].animate.match_height(p2a[1]).move_to(p2a[1]),
                      reprise[1].animate.match_height(p2b[1]).move_to(p2b[1]), run_time=vo.left(0.25))
            self.play(FadeIn(c1), GrowFromEdge(p1a[0], DOWN), FadeIn(p1a[1:]), run_time=vo.left(0.45))
            self.play(GrowFromEdge(p1b[0], DOWN), FadeIn(p1b[1:]), run_time=vo.left())
        with self.narrate(
            "The .510 pipeline: .811 internally, .370 on real CASMI 2022 targets that sit in our "
            "databases.",
            spoken="The point five one oh pipeline: point eight one one internally, point three seven oh on "
                   "real CASMI 2022 targets that sit in our databases.",
        ) as vo:
            self.play(FadeIn(c2), GrowFromEdge(p2a[0], DOWN), FadeIn(p2a[2]), run_time=vo.left(0.45))
            self.play(GrowFromEdge(p2b[0], DOWN), FadeIn(p2b[2]), run_time=vo.left())
        self.remove(reprise)
        self.add(p2a[1], p2b[1])
        self.wait(0.4)
        pairs = VGroup(p1a, p1b, c1, p2a, p2b, c2)

        # deposited series
        rng = np.random.default_rng(3)
        centre_a, centre_b = LEFT * 3.2 + DOWN * 0.3, RIGHT * 3.2 + DOWN * 0.3
        held = Dot(centre_a, radius=0.13, color=GOLD)
        sibs = VGroup(*[Dot(centre_a + 0.75 * np.array([np.cos(t), np.sin(t), 0]) * rng.uniform(0.7, 1.3),
                            radius=0.09, color=GREEN) for t in np.linspace(0, 2 * PI, 11)[:-1]])
        ties = VGroup(*[Line(held.get_center(), s.get_center(), color=GREEN, stroke_width=1.5, stroke_opacity=0.5) for s in sibs])
        sl = T("held out from a deposited series", 22, INK).next_to(centre_a, DOWN, buff=1.4)
        lone = Dot(centre_b, radius=0.13, color=GOLD)
        far = VGroup(*[Dot(centre_b + 2.0 * np.array([np.cos(t), np.sin(t), 0]), radius=0.07, color=GREEN, fill_opacity=0.4)
                       for t in np.linspace(0.3, 2 * PI, 6)[:-1]])
        ll = T("a real challenge molecule", 22, INK).next_to(centre_b, DOWN, buff=1.4)
        with self.narrate("One big reason: public spectra come in deposited series of relatives. "
                          "Hold one out, and its siblings stay behind, in the library and in training.") as vo:
            self.play(FadeOut(pairs), run_time=vo.left(0.15))
            self.play(FadeIn(held, scale=0.5), run_time=vo.left(0.2))
            self.play(LaggedStart(*[FadeIn(s, scale=0.5) for s in sibs], lag_ratio=0.08), Create(ties), FadeIn(sl), run_time=vo.left())
        with self.narrate("So the test is easy. A real challenge molecule has no siblings waiting.") as vo:
            self.play(FadeIn(lone, scale=0.5), FadeIn(far), FadeIn(ll), run_time=vo.left(0.5))
        self.wait(0.4)
        series = VGroup(held, sibs, ties, sl, lone, far, ll)

        # the deposit-count leak
        hdr = VGroup(T("row", 20, GREY), T("PubChem deposits (median)", 20, GREY)).arrange(RIGHT, buff=5.0)
        r1 = VGroup(T("generated structure", 22, GREEN), M("0", 28, INK))
        r2 = VGroup(T("held-out truth, re-entering as generated", 22, GOLD), M("238", 28, RED))
        tbl = VGroup(hdr, r1, r2)
        for r in (r1, r2):
            r[0].move_to([-2.4, 0, 0]).align_to(hdr[0], LEFT)
            r[1].move_to([hdr[1].get_x(), 0, 0])
        r1.next_to(hdr, DOWN, buff=0.35)
        r2.next_to(r1, DOWN, buff=0.3)
        for r in (r1, r2):
            r[0].align_to(hdr[0], LEFT)
            r[1].set_x(hdr[1].get_x())
        tbl.move_to(UP * 1.3)
        with self.narrate("Leaks are worse. One feature counted PubChem deposits; generated rows have none.") as vo:
            self.play(FadeOut(series), FadeIn(hdr), run_time=vo.left(0.3))
            self.play(FadeIn(r1), run_time=vo.left())
        with self.narrate("But held-out truths re-entered as generated rows, still carrying their real counts. The "
                          "ranker learned: generated, with deposits, means truth.") as vo:
            self.play(FadeIn(r2), run_time=vo.left(0.4))
            self.play(Circumscribe(r2[1], color=RED), run_time=vo.left())
        axis = Line(LEFT * 3 + DOWN * 1.9, RIGHT * 4.5 + DOWN * 1.9, color=GREY, stroke_width=2)
        bl = T("C3 MRR, offline (np pool)", 20, GREY).next_to(axis, LEFT, buff=0.25)
        lk = Rectangle(width=0.296 * 7.5, height=0.5, stroke_width=0, fill_color=GREEN, fill_opacity=0.8)
        lk.move_to(axis.get_left() + RIGHT * lk.width / 2 + UP * 0.25)
        lv = T(".296", 24, INK).next_to(lk, RIGHT, buff=0.15)
        lk2 = Rectangle(width=0.806 * 7.5, height=0.5, stroke_width=0, fill_color=RED, fill_opacity=0.8).move_to(
            axis.get_left() + RIGHT * 0.806 * 7.5 / 2 + UP * 0.25)
        lv2 = T(".806", 24, RED).next_to(lk2, RIGHT, buff=0.15)
        caught = T("caught, and fixed", 24, YELLOW).next_to(lk2, UP, buff=0.25)
        with self.narrate("C3 MRR jumped from .296 to .806, on paper, until someone asked why.",
                          spoken="C3 M R R jumped from point two nine six to point eight oh six, on paper, until "
                                 "someone asked why.") as vo:
            self.play(Create(axis), FadeIn(bl), GrowFromEdge(lk, LEFT), FadeIn(lv), run_time=vo.left(0.3))
            self.play(ReplacementTransform(lk.copy(), lk2), ReplacementTransform(lv.copy(), lv2), run_time=vo.left(0.4))
            self.play(FadeIn(caught), lk2.animate.set_fill(opacity=0.0).set_stroke(RED, width=2.5, opacity=1), run_time=vo.left())
        self.wait(0.3)
        leak = VGroup(tbl, axis, bl, lk, lv, lk2, lv2, caught)

        # withdrawn estimates
        w1 = T('"reference spectra support about .9"', 30, INK)
        w2 = T('"about .30 of hidden answers are in no database"', 30, INK)
        ws = VGroup(w1, w2).arrange(DOWN, buff=0.7).move_to(UP * 0.3)
        strikes = VGroup(*[Line(w.get_left() + LEFT * 0.1, w.get_right() + RIGHT * 0.1, color=RED, stroke_width=4) for w in ws])
        wd = T("both withdrawn after scrutiny; the ceiling is unmeasured", 24, YELLOW).next_to(ws, DOWN, buff=0.7)
        with self.narrate("Our own estimates fooled us too: that references support a score near .9, and that thirty "
                          "percent of hidden answers are in no database.",
                          spoken="Our own estimates fooled us too: that references support a score near point nine, "
                                 "and that thirty percent of hidden answers are in no database.") as vo:
            self.play(FadeOut(leak), run_time=vo.left(0.15))
            self.play(FadeIn(w1), run_time=vo.left(0.45))
            self.play(FadeIn(w2), run_time=vo.left())
        with self.narrate("Both were withdrawn once checked. The honest ceiling: unmeasured.") as vo:
            self.play(LaggedStart(*[Create(s) for s in strikes], lag_ratio=0.4), ws.animate.set_opacity(0.45), run_time=vo.left(0.5))
            self.play(FadeIn(wd), run_time=vo.left())
        self.wait(0.3)

        # published leaks
        pubs = [("MassSpecGym, spectrum-blind classifier", 99.66, 8.20, "SMILES formatting gave answers away"),
                ("FRIGID top-1 on MassSpecGym, v2 → v3", 18.29, 9.05, "encoder trained on test look-alikes"),
                ("MS-GPT top-1, encoder swapped", 24.81, 10.22, "same encoder")]
        rowsg = VGroup()
        anims_in, anims_shrink = [], []
        S = 6.0
        for i, (name, before, after, why) in enumerate(pubs):
            yy = 1.2 - i * 1.6
            nm = T(name, 22, INK).move_to([-0.5, yy + 0.38, 0]).align_to([-5.8, 0, 0], LEFT)
            why_t = T(why, 18, GREY).next_to(nm, RIGHT, buff=0.3)
            b = Rectangle(width=before / 100 * S, height=0.36, stroke_width=0, fill_color=RED, fill_opacity=0.85)
            b.move_to([-5.8 + b.width / 2, yy - 0.1, 0])
            v = T(f"{before:.2f}%", 22, RED).next_to(b, RIGHT, buff=0.15)
            b2 = Rectangle(width=after / 100 * S, height=0.36, stroke_width=0, fill_color=GOLD, fill_opacity=0.85)
            b2.move_to([-5.8 + b2.width / 2, yy - 0.1, 0])
            v2 = T(f"{after:.2f}%", 22, GOLD).next_to(b2, RIGHT, buff=0.15)
            rowsg.add(VGroup(nm, why_t, b, v))
            anims_in.append((nm, why_t, b, v))
            anims_shrink.append((b, b2, v, v2))
        with self.narrate("Published work hits the same traps. On MassSpecGym, a spectrum-blind model scored 99.7 "
                          "percent by reading SMILES formatting. Corrected: 8.2.",
                          spoken="Published work hits the same traps. On mass spec gym, a spectrum-blind model "
                                 "scored ninety-nine point seven percent by reading smiles formatting. Corrected: "
                                 "eight point two.") as vo:
            self.play(FadeOut(VGroup(ws, strikes, wd)), run_time=vo.left(0.1))
            nm, wt, b, v = anims_in[0]
            self.play(FadeIn(nm), FadeIn(wt), GrowFromEdge(b, LEFT), FadeIn(v), run_time=vo.left(0.5))
            b, b2, v, v2 = anims_shrink[0]
            self.play(Transform(b, b2), Transform(v, v2), run_time=vo.left())
        with self.narrate(
            "FRIGID's version-two encoder learned from test look-alikes; version three halved its score. "
            "MS-GPT, swapping only that encoder: 24.8 to 10.2 percent.",
            spoken="FRIGID's version-two encoder learned from test look-alikes; version three halved its score. "
                   "M S G P T, swapping only that encoder: twenty-four point eight to ten point two percent.",
        ) as vo:
            for i in (1, 2):
                nm, wt, b, v = anims_in[i]
                self.play(FadeIn(nm), FadeIn(wt), GrowFromEdge(b, LEFT), FadeIn(v), run_time=vo.left(0.25 if i == 1 else 0.4))
                b, b2, v, v2 = anims_shrink[i]
                self.play(Transform(b, b2), Transform(v, v2), run_time=vo.left(0.3 if i == 1 else 1.0))
        self.wait(0.3)

        # leaderboard noise
        ax = Axes(x_range=[0.36, 0.66, 0.05], y_range=[0, 1.1, 0.5], x_length=10, y_length=3, tips=False,
                  axis_config={"color": GREY, "stroke_width": 2},
                  y_axis_config={"stroke_opacity": 0, "include_ticks": False}).move_to(DOWN * 0.6)
        ticks = VGroup(*[M(f"{v:.2f}".lstrip("0"), 18, GREY).next_to(ax.c2p(v, 0), DOWN, buff=0.12) for v in np.arange(0.40, 0.661, 0.05)])
        mu, sd = 0.510, 0.04
        curve = ax.plot(lambda x: np.exp(-0.5 * ((x - mu) / sd) ** 2), x_range=[0.37, 0.65], color=BLUE, stroke_width=3)
        band = ax.get_area(curve, x_range=[mu - sd, mu + sd], color=BLUE, opacity=0.25)
        ours = Line(ax.c2p(mu, 0), ax.c2p(mu, 1.0), color=GOLD, stroke_width=3)
        ol = T("ours .510", 22, GOLD).next_to(ours, UP, buff=0.1)
        topb = DashedLine(ax.c2p(0.54, 0), ax.c2p(0.54, 0.85), color=INK, stroke_width=2)
        tl = T("top ≈ .54", 22, INK).next_to(topb, UP, buff=0.1).shift(RIGHT * 0.5)
        sdl = T("±1 sd ≈ .04", 20, BLUE).move_to(ax.c2p(mu, 0.3))
        nl = T("public board: about 133 molecules", 22, GREY).move_to(UP * 2.3)
        with self.narrate(
            "And the board is noisy: with about a hundred and thirty molecules, a score wobbles by .04. "
            "The top, near .54, is within noise of ours.",
            spoken="And the board is noisy: with about a hundred and thirty molecules, a score wobbles by point "
                   "oh four. The top, near point five four, is within noise of ours.",
        ) as vo:
            self.play(FadeOut(rowsg), *[FadeOut(a[1]) for a in anims_shrink], FadeIn(nl), run_time=vo.left(0.15))
            self.play(Create(ax), FadeIn(ticks), Create(curve), run_time=vo.left(0.3))
            self.play(FadeIn(band), FadeIn(sdl), Create(ours), FadeIn(ol), run_time=vo.left(0.35))
            self.play(Create(topb), FadeIn(tl), run_time=vo.left())
        self.wait(0.5)
        noise = VGroup(ax, ticks, curve, band, ours, ol, topb, tl, sdl, nl)

        # principles
        rules = VGroup(
            T("A recorded loss is a fact about one implementation,", 28, INK),
            T("not a verdict on the idea.", 28, INK),
            T("In one audit, three of four recorded losses were comparison errors.", 24, GREY),
            T("Explain why winners win.", 28, YELLOW),
        ).arrange(DOWN, buff=0.3)
        rules[1].align_to(rules[0], LEFT)
        rules[2].shift(DOWN * 0.15)
        rules[3].shift(DOWN * 0.45)
        rules.move_to(UP * 0.1)
        with self.narrate("A recorded loss is a fact about one implementation, not a verdict on the idea.") as vo:
            self.play(FadeOut(noise), run_time=vo.left(0.2))
            self.play(FadeIn(rules[0]), run_time=vo.left(0.4))
            self.play(FadeIn(rules[1]), run_time=vo.left())
        with self.narrate("In one audit here, three of four recorded losses were comparison errors.") as vo:
            self.play(FadeIn(rules[2]), run_time=vo.left(0.5))
        with self.narrate("And explain why winners win. A result you can't explain is a hole in your picture of the "
                          "problem.") as vo:
            self.play(FadeIn(rules[3], scale=1.1), run_time=vo.left(0.4))
        self.wait(0.6)
        self.play(FadeOut(VGroup(rules, h)), run_time=0.8)

    # ------------------------------------------------------------------ open questions, outro
    def ending(self):
        h = heading("Still open")
        qs = VGroup(
            T("What evidence is thrown away by collapsing to one formula,", 28),
            T("or by reading each peak on its own?", 28),
            T("How much is real chemical ambiguity,", 28),
            T("and how much is the instrument shifting under us?", 28),
            T("Can spectral constraints build new skeletons", 28),
            T("without optimising the scorer's own mistakes?", 28),
        )
        groups = VGroup(*[VGroup(qs[i], qs[i + 1]).arrange(DOWN, aligned_edge=LEFT, buff=0.12) for i in (0, 2, 4)])
        groups.arrange(DOWN, aligned_edge=LEFT, buff=0.55).move_to(DOWN * 0.1)
        nums = VGroup(*[T(str(i + 1), 30, YELLOW).next_to(g, LEFT, buff=0.35).align_to(g, UP) for i, g in enumerate(groups)])
        with self.narrate("What's still open? What evidence do we throw away by collapsing to one formula, or "
                          "reading each peak on its own?") as vo:
            self.play(FadeIn(h), run_time=vo.left(0.15))
            self.play(FadeIn(nums[0]), FadeIn(groups[0]), run_time=vo.left(0.4))
        with self.narrate("How much of what's left is genuine chemical ambiguity, and how much the instrument "
                          "shifting under us?") as vo:
            self.play(groups[0].animate.set_opacity(0.5), FadeIn(nums[1]), FadeIn(groups[1]), run_time=vo.left(0.4))
        with self.narrate("And can spectral constraints build skeletons no database holds, without optimising the "
                          "scorer's own mistakes?") as vo:
            self.play(groups[1].animate.set_opacity(0.5), FadeIn(nums[2]), FadeIn(groups[2]), run_time=vo.left(0.4))
        self.wait(0.5)
        dl = T("final deadline  ·  14 December 2026", 30, GOLD).move_to(DOWN * 3.0)
        with self.narrate("Final submissions are due December fourteenth, 2026.") as vo:
            self.play(groups.animate.set_opacity(0.5), FadeIn(dl), run_time=vo.left(0.5))
        self.wait(0.4)

        q = load_msg("MassSpecGymID0026671")
        plot = SpectrumPlot(q.mzs, q.ints, x_range=(40, 210, 40), width=4.6, height=2.2, axis_labels=False).move_to(LEFT * 3.2 + DOWN * 0.1)
        caf = Molecule(CAFFEINE, bond_length=0.5).move_to(RIGHT * 3.2 + DOWN * 0.1)
        arr = Arrow(plot.get_right(), caf.get_left(), buff=0.4, color=GREY, stroke_width=3)
        with self.narrate("Seven parts ago, this was a list of peaks. Now you know how molecules are weighed and "
                          "written, which way the models run, and how easily a number lies.") as vo:
            self.play(FadeOut(VGroup(h, groups, nums, dl)), run_time=vo.left(0.15))
            self.play(Create(plot.axes), plot.grow(), run_time=vo.left(0.3))
            self.play(GrowArrow(arr), run_time=vo.left(0.2))
            self.play(Create(caf.bonds), FadeIn(caf.labels), run_time=vo.left())
        end = VGroup(T("CASMI, explained", 52, INK, weight="MEDIUM"), T("thanks for watching", 28, GREY)).arrange(DOWN, buff=0.3)
        end.move_to(DOWN * 2.6)
        with self.narrate("Thanks for following along. May your numbers fool you less than ours did.") as vo:
            self.play(VGroup(plot, arr, caf).animate.shift(UP * 0.8), FadeIn(end, shift=UP * 0.2), run_time=vo.left(0.5))
        self.wait(1.5)
