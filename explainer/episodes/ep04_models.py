"""Part 4. Two directions: inverse and forward models.

Bayes frames the episode: p(M | S) ∝ p(S | M) · p(M). We retrieve candidates by mass, try library
search, then read the spectrum (inverse: CSI:FingerID, MIST, JESTR) and simulate it (forward: CFM-ID,
ICEBERG, GLACIER, MassFormer, FIORA), and close on MassSpecGym's cleaned-up numbers.

Real data: the observed spectrum is caffeine [M+H]+ on a QTOF at 30 eV (MassSpecGymID0026638); the
library spectra are the Orbitrap NCE 45 and 15 rows (normalized %, not eV); cosines are computed live with lib.spectrum.cosine.
Caffeine's fragments are exact: 195.0877 → 138.0662 (−C2H3NO) → 110.0713 (−CO) → 83.0604 (−HCN) or
69.0447 (−C2H3N, methyl isocyanide), each with the atoms named below. The predicted fingerprint and the forward model's
predicted spectra and scores are illustrative and labelled so on screen.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

from lib.mol import CAFFEINE, Molecule  # noqa: E402
from lib.spectrum import CAFFEINE_CE_SERIES, SpectrumPlot, cosine, load_msg  # noqa: E402
from lib.style import *  # noqa: E402,F403
from lib.voice import VoiceScene  # noqa: E402

OBS_ID = "MassSpecGymID0026638"  # caffeine [M+H]+, QTOF, 30 eV: base peak 138

# Five structures sharing caffeine's formula C8H10N4O2, in "retrieved" order (caffeine third).
CANDIDATES = [
    "Cn1c(=O)c2ncn(C)c2n(C)c1=O",  # 1,3,9-trimethylxanthine (isocaffeine)
    "Cc1nc2c([nH]1)c(=O)n(C)c(=O)n2C",  # 1,3,8-trimethylxanthine
    CAFFEINE,
    "CCn1cnc2c1c(=O)[nH]c(=O)n2C",  # 7-ethyl-3-methylxanthine
    "Cc1nc2n(C)c(=O)[nH]c(=O)c2n1C",  # 3,7,8-trimethylxanthine
]
TRUE = 2
ROW_Y = [2.1, 1.0, -0.1, -1.2, -2.3]

# Caffeine atom ids (SMILES order): 0 CH3, 1 N1, 2 C(=O3), 4/5 ring fusion, 6 N, 7 CH, 8 N(CH3 9),
# 10 N(CH3 11), 12 C(=O13).
LOSS_MeNCO = [0, 1, 12, 13]  # methyl isocyanate, C2H3NO, 57.0215 Da
FRAG_138 = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]  # C6H8N3O+  138.0662
FRAG_110 = [4, 5, 6, 7, 8, 9, 10, 11]  # C5H8N3+   110.0713
FRAG_83 = [4, 5, 8, 9, 10, 11]  # C4H7N2+   83.0604 (lost HCN = atoms 6, 7)
FRAG_69 = [4, 6, 7, 8, 9]  # C3H5N2+   69.0447 (lost C2H3N = atoms 5, 10, 11)

_FPG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=64)


def fp_bits(smiles: str) -> set[int]:
    return set(_FPG.GetFingerprint(Chem.MolFromSmiles(smiles)).GetOnBits())


def tanimoto(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b)


def sp(text: str, color) -> str:
    return f'<span foreground="{ManimColor(color).to_hex()}">{text}</span>'


def MT(markup: str, size: float = 32, color=INK, **kw) -> MarkupText:
    return MarkupText(markup, font=SANS, font_size=size, color=color, **kw)


def chem(formula: str) -> str:
    """C8H10N4O2 -> C<sub>8</sub>H<sub>10</sub>N<sub>4</sub>O<sub>2</sub> (charges stay as typed)."""
    return re.sub(r"(\d+)", r"<sub>\1</sub>", formula)


def glyphs(mob, plain: str, word: str, nth: int = 0):
    """Submobjects of a Text/MarkupText spelling `word` (the nth occurrence); spaces have no glyph."""
    idx = -1
    for _ in range(nth + 1):
        idx = plain.index(word, idx + 1)
    start = len(plain[:idx].replace(" ", ""))
    return mob[start:start + len(word.replace(" ", ""))]


def bit_grid(on: set[int], n: int = 64, cols: int = 16, cell: float = 0.13, color=PURPLE) -> VGroup:
    cells = VGroup(*[
        Square(cell * 0.84, stroke_width=1, stroke_color=DIM,
               fill_color=color, fill_opacity=1.0 if i in on else 0.0)
        for i in range(n)
    ])
    return cells.arrange_in_grid(rows=n // cols, cols=cols, buff=cell * 0.16)


def hbar(value: float, scale: float, color, height: float = 0.34) -> Rectangle:
    return Rectangle(width=max(value * scale, 0.02), height=height, stroke_width=0,
                     fill_color=color, fill_opacity=0.9)


def matched_pairs(a, b, tol: float = 0.01) -> list[tuple[int, int]]:
    """The greedy peak matching lib.spectrum.cosine uses, returned as index pairs."""
    pairs = sorted((abs(x - y), i, j) for i, x in enumerate(a.mzs) for j, y in enumerate(b.mzs) if abs(x - y) <= tol)
    ua, ub, out = set(), set(), []
    for _, i, j in pairs:
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            out.append((i, j))
    return out


def align_axes(plot: SpectrumPlot, point, mz: float = 40) -> SpectrumPlot:
    """Shift a plot so its axis point (mz, 0) lands on `point` (for head-to-tail pairs)."""
    return plot.shift(np.asarray(point) - plot.axes.c2p(mz, 0))


class Models(VoiceScene):
    def construct(self):
        self.obs = load_msg(OBS_ID)
        self.opening()
        self.bayes()
        self.candidates()
        self.library()
        self.inverse()
        self.forward()
        self.forward_ranking()
        self.benchmark()
        self.close()

    # ------------------------------------------------------------------------------------------
    def clear_all(self, run_time: float = 0.6, keep=()):
        rest = [m for m in self.mobjects if m not in keep]
        if rest:
            self.play(*[FadeOut(m) for m in rest], run_time=run_time)

    def set_heading(self, text: str):
        new = heading(text)
        old = getattr(self, "head", None)
        self.head = new
        return ReplacementTransform(old, new) if old is not None and old in self.mobjects else FadeIn(new)

    # ------------------------------------------------------------------------------------------
    def opening(self):
        card = title_card(4, "Two directions", "inverse and forward models")
        self.play(FadeIn(card, shift=0.2 * UP), run_time=1.0)
        self.wait(1.4)
        self.play(FadeOut(card), run_time=0.6)

        spec = SpectrumPlot(self.obs.mzs, self.obs.ints, x_range=(40, 200, 40), width=4.4, height=2.2)
        spec.move_to(LEFT * 3.7 + DOWN * 0.1)
        caf = Molecule(CAFFEINE, bond_length=0.45).move_to(RIGHT * 3.8 + DOWN * 0.1)
        with self.narrate('Here is a spectrum, and the molecule that made it. Two roads run between them.') as vo:
            self.play(Create(spec.axes), spec.grow(), run_time=vo.left(0.45))
            self.play(Create(caf.bonds), FadeIn(caf.labels), run_time=vo.left(0.6))

        inv = CurvedArrow(LEFT * 1.25 + UP * 1.45, RIGHT * 2.0 + UP * 1.45, angle=-PI / 3, color=YELLOW, stroke_width=4)
        fwd = CurvedArrow(RIGHT * 2.0 + DOWN * 1.65, LEFT * 1.25 + DOWN * 1.65, angle=-PI / 3, color=YELLOW, stroke_width=4)
        inv_lab = MT(f"inverse:  {sp('spectrum', BLUE)}  →  {sp('structure', GREEN)}", 26).next_to(inv, UP, buff=0.12)
        fwd_lab = MT(f"forward:  {sp('structure', GREEN)}  →  {sp('spectrum', BLUE)}", 26).next_to(fwd, DOWN, buff=0.12)
        with self.narrate('Spectrum to structure is the inverse problem: the one we are asked to solve.') as vo:
            self.play(Create(inv), run_time=vo.left(0.4))
            self.play(FadeIn(inv_lab, shift=0.1 * DOWN), run_time=vo.left(0.4))
        with self.narrate('Structure to spectrum is the forward problem: predicting how a molecule shatters.') as vo:
            self.play(inv.animate.set_color(GREY), Create(fwd), run_time=vo.left(0.35))
            self.play(FadeIn(fwd_lab, shift=0.1 * UP), run_time=vo.left(0.3))
        self.spec0, self.caf0 = spec, caf
        self.arrows0 = VGroup(inv, fwd, inv_lab, fwd_lab)

    # ------------------------------------------------------------------------------------------
    def bayes_eq(self, size: float = 30):
        plain = "p(molecule | spectrum)  ∝  p(spectrum | molecule)  ×  p(molecule)"
        markup = plain.replace("molecule", sp("molecule", GREEN)).replace("spectrum", sp("spectrum", BLUE))
        eq = MT(markup, size)
        parts = {
            "post": glyphs(eq, plain, "p(molecule | spectrum)"),
            "like": glyphs(eq, plain, "p(spectrum | molecule)"),
            "prior": glyphs(eq, plain, "p(molecule)"),
            "mol": glyphs(eq, plain, "molecule"),
            "spec": glyphs(eq, plain, "spectrum"),
        }
        return eq, parts

    def bayes(self):
        eq, parts = self.bayes_eq()
        eq.move_to(UP * 0.6)
        rest = VGroup(*[g for g in eq if g not in parts["mol"] and g not in parts["spec"]])
        with self.narrate("Bayes' rule says why we want both.") as vo:
            self.play(FadeOut(self.arrows0), run_time=vo.left(0.25))
            self.play(ReplacementTransform(self.spec0, parts["spec"]), ReplacementTransform(self.caf0, parts["mol"]),
                      FadeIn(rest, lag_ratio=0.05), run_time=vo.left(0.9))
        self.remove(parts["spec"], parts["mol"], rest)
        self.add(eq)

        def brace(part, text, color):
            b = Brace(part, DOWN, buff=0.12, color=color)
            return VGroup(b, T(text, 24, color).next_to(b, DOWN, buff=0.1))

        b_post = brace(parts["post"], "what we want", YELLOW)
        b_like = brace(parts["like"], "forward model", PURPLE)
        b_prior = brace(parts["prior"], "prior", TEAL)
        with self.narrate('On the left, what we want: how believable each molecule is, given the spectrum.') as vo:
            self.play(GrowFromCenter(b_post[0]), FadeIn(b_post[1]), run_time=vo.left(0.4))
        with self.narrate('First on the right, a forward model: how likely this spectrum is, if this molecule made it.') as vo:
            self.play(GrowFromCenter(b_like[0]), FadeIn(b_like[1]), run_time=vo.left(0.4))
        with self.narrate('Then the prior: how plausible the molecule is before any data. Often, simply how well known it is.') as vo:
            self.play(GrowFromCenter(b_prior[0]), FadeIn(b_prior[1]), run_time=vo.left(0.35))
        top = VGroup(eq, b_post, b_like, b_prior)
        self.bayes_group = top

        # The prior is strong: CASMI 2016, 208 challenges.
        scale = 5.6 / 208
        x0 = -0.6
        rows = []
        for y, label, val, color in [(-0.55, "ChemSpider reference count only", 143, TEAL),
                                     (-1.4, "best entry using spectra alone", 70, PURPLE)]:
            track = Rectangle(width=208 * scale, height=0.34, stroke_color=DIM, stroke_width=1.5).move_to(
                [x0 + 208 * scale / 2, y, 0])
            bar = hbar(val, scale, color).align_to(track, LEFT).set_y(y)
            lab = T(label, 24, INK).next_to(track, LEFT, buff=0.25)
            num = M(f"{val} / 208", 22, color).next_to(bar, RIGHT, buff=0.15)
            rows.append(VGroup(track, bar, lab, num))
        note = footnote("CASMI 2016: 208 challenges, top-1 among ChemSpider candidates of the right mass")
        with self.narrate('In CASMI 2016, ranking by ChemSpider reference counts alone got 143 of 208 right at rank one.') as vo:
            self.play(top.animate.scale(0.85).to_edge(UP, buff=0.5), run_time=vo.left(0.2))
            r = rows[0]
            self.play(FadeIn(r[0]), FadeIn(r[2]), FadeIn(note), run_time=vo.left(0.25))
            self.play(GrowFromEdge(r[1], LEFT), run_time=vo.left(0.6))
            self.play(FadeIn(r[3]), run_time=vo.left(0.8))
        with self.narrate("The best entry using the spectra alone got 70.") as vo:
            r = rows[1]
            self.play(FadeIn(r[0]), FadeIn(r[2]), run_time=vo.left(0.25))
            self.play(GrowFromEdge(r[1], LEFT), FadeIn(r[3]), run_time=vo.left(0.6))
        self.wait(0.5)

    # ------------------------------------------------------------------------------------------
    def candidates(self):
        self.clear_all()
        h = self.set_heading("Candidate retrieval")
        nums = VGroup(M("195.0877", 32, BLUE), M("−  1.0073", 32, INK), M("194.0804", 32, GREEN))
        labs = VGroup(T("precursor m/z", 24, GREY), T("one proton, added by the adduct [M+H]+", 24, GREY),
                      T("neutral mass, in daltons", 24, GREY))
        for k, (n, lab) in enumerate(zip(nums, labs)):
            n.move_to([-2.4, 2.35 - 0.62 * k - (0.15 if k == 2 else 0), 0], aligned_edge=RIGHT)
            lab.next_to(n, RIGHT, buff=0.45)
        rule = Line(LEFT * 1.6, RIGHT * 0.0, color=GREY, stroke_width=2).next_to(nums[1], DOWN, buff=0.14).align_to(nums[1], RIGHT)
        with self.narrate('First we need suspects. The precursor weighs m/z 195.0877.', spoken='First we need suspects. The precursor weighs m/z one ninety-five point oh eight seven seven.') as vo:
            self.play(h, run_time=0.6)
            self.play(FadeIn(nums[0], shift=0.1 * RIGHT), FadeIn(labs[0]), run_time=vo.left(0.4))
        with self.narrate("Minus the adduct's proton, the neutral molecule weighs 194.0804 daltons.", spoken="Minus the adduct's proton, the neutral molecule weighs one ninety-four point oh eight oh four daltons.") as vo:
            self.play(FadeIn(nums[1]), FadeIn(labs[1]), run_time=vo.left(0.35))
            self.play(Create(rule), TransformFromCopy(nums[0], nums[2]), FadeIn(labs[2]), run_time=vo.left(0.6))

        # A mass axis, ±0.2 Da around the neutral mass, crowded with database structures.
        centre, half = 194.0804, 0.2
        y_ax = -1.0

        def x_of(m):
            return (m - centre) / half * 6.0

        axis = Line(LEFT * 6.2, RIGHT * 6.2, color=GREY, stroke_width=2).set_y(y_ax)
        ticks = VGroup(*[
            VGroup(Line(UP * 0.07, DOWN * 0.07, color=GREY, stroke_width=2).move_to([x_of(v), y_ax, 0]),
                   M(f"{v:.1f}", 18, GREY).move_to([x_of(v), y_ax - 0.3, 0]))
            for v in (193.9, 194.0, 194.1, 194.2)
        ])
        rng = np.random.default_rng(4)
        xs = rng.uniform(-6.0, 6.0, 150)
        xs = xs[np.abs(xs) > 0.25]
        ys = y_ax + 0.12 + rng.uniform(0, 0.5, len(xs))
        db = VGroup(*[Dot([x, y, 0], radius=0.035, color=TEAL) for x, y in zip(xs, ys)])
        # the four formulas within ±10 ppm (C, H, N, O, S, P; integer double-bond equivalents)
        inside = [("C8H10N4O2", 0.0), ("C8H18OS2", -2.4), ("C7H14O6", -6.9), ("C6H15N2O3P", 8.5)]
        near = VGroup(*[Dot([x_of(centre + ppm * centre * 1e-6), y_ax + 0.2 + 0.1 * k, 0], radius=0.035, color=TEAL)
                        for k, (_, ppm) in enumerate(inside)])
        win = Rectangle(width=12.2, height=0.9, stroke_color=YELLOW, stroke_width=2.5).move_to([0, y_ax + 0.35, 0])
        db_lab = T("database structures, by mass", 22, TEAL).next_to(axis, DOWN, buff=0.65).to_edge(LEFT, buff=0.6)
        with self.narrate('Now take every database structure within about ten parts per million.') as vo:
            self.play(Create(axis), FadeIn(ticks), run_time=vo.left(0.2))
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in [*db, *near]], lag_ratio=0.01),
                      FadeIn(db_lab), run_time=vo.left(0.4))
            self.play(Create(win), run_time=vo.left(0.2))
            w10 = 2 * 10e-6 * centre / half * 6.0
            self.play(win.animate.stretch_to_fit_width(w10), db.animate.set_opacity(0.25), run_time=vo.left(0.9))

        # Zoom: the window becomes the whole axis, ±10 ppm.
        def x_ppm(ppm):
            return ppm / 10 * 5.6

        zaxis = Line(LEFT * 6.0, RIGHT * 6.0, color=GREY, stroke_width=2).set_y(y_ax)
        zticks = VGroup(*[
            VGroup(Line(UP * 0.07, DOWN * 0.07, color=GREY, stroke_width=2).move_to([x_ppm(v), y_ax, 0]),
                   M(f"{v:+d} ppm" if v else "0", 18, GREY).move_to([x_ppm(v), y_ax - 0.3, 0]))
            for v in (-10, -5, 0, 5, 10)
        ])
        zdots = VGroup(*[Dot([x_ppm(ppm), y_ax + 0.25, 0], radius=0.07, color=TEAL) for _, ppm in inside])
        zlabs = VGroup(*[
            MT(chem(f), 24, GREEN if f == "C8H10N4O2" else INK).next_to(d, UP if k % 2 == 0 else UP, buff=0.18 + 0.42 * (k % 2))
            for k, ((f, _), d) in enumerate(zip(inside, zdots))
        ])
        stat = T("this repo, over its queries: a ±7 ppm window holds a median of 24 formulas", 22, GREY).move_to(DOWN * 2.0)
        with self.narrate("Zoom in, and several formulas still fit. Over this repo's queries, seven ppm holds a median of 24.") as vo:
            self.play(FadeOut(db), FadeOut(ticks), FadeOut(db_lab), ReplacementTransform(axis, zaxis),
                      win.animate.stretch_to_fit_width(12.0).stretch_to_fit_height(1.5).move_to([0, y_ax + 0.6, 0]).set_stroke(opacity=0.4),
                      ReplacementTransform(near, zdots), FadeIn(zticks), run_time=vo.left(0.3))
            self.play(LaggedStart(*[FadeIn(lab, shift=0.1 * UP) for lab in zlabs], lag_ratio=0.25), run_time=vo.left(0.4))
            self.play(FadeIn(stat), run_time=vo.left(0.5))

        cands = [Molecule(s, bond_length=0.3) for s in CANDIDATES]
        row = VGroup(*cands).arrange(RIGHT, buff=0.55).move_to(DOWN * 1.3)
        formula = zlabs[0]
        with self.narrate("One formula, many structures. Here are five; one is caffeine, but we aren't told which.") as vo:
            self.play(FadeOut(VGroup(nums, labs, rule, zaxis, zticks, zdots, zlabs[1:], win, stat)),
                      formula.animate.scale(1.3).move_to(UP * 1.2), run_time=vo.left(0.25))
            self.play(LaggedStart(*[AnimationGroup(Create(c.bonds), FadeIn(c.labels)) for c in cands], lag_ratio=0.2),
                      run_time=vo.left(0.6))

        col_title = T("candidates", 22, TEAL).move_to([5.6, 3.15, 0])
        targets = [c.copy().scale(0.22 / 0.3).move_to([5.6, y, 0]) for c, y in zip(cands, ROW_Y)]
        with self.narrate('Our job: put them in order.') as vo:
            self.play(FadeOut(formula), *[Transform(c, t) for c, t in zip(cands, targets)], FadeIn(col_title),
                      run_time=vo.left(0.6))
        self.cands = cands
        self.col_title = col_title

    # ------------------------------------------------------------------------------------------
    def library(self):
        obs = self.obs
        lib45 = load_msg(CAFFEINE_CE_SERIES[45])
        lib15 = load_msg(CAFFEINE_CE_SERIES[15])
        c45, c15 = cosine(obs, lib45), cosine(obs, lib15)
        origin = np.array([-5.6, 0.25, 0])
        xr = (40, 200, 20)
        top = align_axes(SpectrumPlot(obs.mzs, obs.ints, x_range=xr, width=8.0, height=1.9,
                                      tick_labels=False, axis_labels=False), origin)
        bot = align_axes(SpectrumPlot(lib45.mzs, lib45.ints, x_range=xr, width=8.0, height=1.9,
                                      color=TEAL, mirror=True), origin)
        nums = VGroup(*[M(f"{v}", 18, GREY).move_to(bot.axes.c2p(v, -1.05) + DOWN * 0.25) for v in range(40, 201, 40)])
        mz_lab = T("m/z", 22, GREY).next_to(nums[-1], RIGHT, buff=0.25)
        q_lab = T("our spectrum   (QTOF, 30 eV)", 22, BLUE).move_to(top.axes.c2p(40, 1.05) + UP * 0.3, aligned_edge=LEFT)
        l_lab = T("library: caffeine   (Orbitrap, NCE 45)", 22, TEAL).next_to(nums, DOWN, buff=0.2).align_to(q_lab, LEFT)
        with self.narrate("Easiest case: the molecule was measured before. Lay our spectrum against the library's.") as vo:
            self.play(self.set_heading("Library search"), Create(top.axes), top.grow(), FadeIn(q_lab), run_time=vo.left(0.4))
            self.play(Create(bot.axes), bot.grow(), FadeIn(nums), FadeIn(mz_lab), FadeIn(l_lab), run_time=vo.left(0.7))

        pairs = matched_pairs(obs, lib45)
        cos_t = T("cosine", 26, GREY).move_to([3.75, 0.75, 0])
        cos_v = M(f"{c45:.2f}", 48, YELLOW).next_to(cos_t, DOWN, buff=0.2)
        with self.narrate('Match peaks by mass, and take the cosine of the intensity patterns. One means identical.') as vo:
            self.play(*[Indicate(top.peaks[i], color=YELLOW, scale_factor=1.0) for i, _ in pairs],
                      *[Indicate(bot.peaks[j], color=YELLOW, scale_factor=1.0) for _, j in pairs], run_time=vo.left(0.5))
            self.play(FadeIn(cos_t), run_time=vo.left(0.5))
        with self.narrate('Both caffeine, two instruments, different energies: 0.92.', spoken='Both caffeine, two instruments, different energies: point nine two.') as vo:
            self.play(Write(cos_v), run_time=vo.left(0.4))
        assert f"{c45:.2f}" == "0.92" and f"{c15:.2f}" == "0.60", (c45, c15)
        l_lab15 = T("library: caffeine   (Orbitrap, NCE 15)", 22, TEAL).move_to(l_lab, aligned_edge=LEFT)
        cos_v15 = M(f"{c15:.2f}", 48, RED).move_to(cos_v)
        with self.narrate('Swap in caffeine at a gentle collision setting of 15, and it drops to 0.60. Same molecule; it just broke less.', spoken='Swap in caffeine at a gentle collision setting of fifteen, and it drops to point six. Same molecule; it just broke less.') as vo:
            self.play(bot.morph_to(lib15.mzs, lib15.ints), ReplacementTransform(l_lab, l_lab15), run_time=vo.left(0.5))
            self.play(ReplacementTransform(cos_v, cos_v15), run_time=vo.left(0.4))
        self.wait(0.4)

        theo = Molecule("Cn1c(=O)c2[nH]cnc2n(C)c1=O", bond_length=0.42).move_to([-1.6, -0.1, 0])
        theo_lab = T("library spectrum of a close analog: theophylline", 22, TEAL).next_to(theo, UP, buff=0.35)
        arrow = Arrow(theo.get_right() + RIGHT * 0.2, [4.9, 0, 0], color=TEAL, stroke_width=3, buff=0.1)
        sim = T("similar spectrum → similar structure", 22, GREY).next_to(arrow, DOWN, buff=0.15)
        with self.narrate('Without an exact match, similar spectra still point to similar structures: analog search.') as vo:
            self.play(FadeOut(VGroup(top, bot, nums, mz_lab, q_lab, l_lab15, cos_t, cos_v15)), run_time=vo.left(0.15))
            self.play(Create(theo.bonds), FadeIn(theo.labels), FadeIn(theo_lab), run_time=vo.left(0.35))
            self.play(GrowArrow(arrow), FadeIn(sim), run_time=vo.left(0.35))
            self.play(*[Indicate(c, color=TEAL, scale_factor=1.08) for c in self.cands], run_time=vo.left(0.9))
        with self.narrate('But most molecules here have no reference spectrum. For those, we need models.') as vo:
            self.play(FadeOut(VGroup(theo, theo_lab, arrow, sim)), run_time=vo.left(0.4))

    # ------------------------------------------------------------------------------------------
    def inverse(self):
        small = SpectrumPlot(self.obs.mzs, self.obs.ints, x_range=(40, 200, 40), width=2.6, height=1.2,
                             tick_labels=False, axis_labels=False).move_to([-4.7, 1.75, 0])
        box = chip("inverse model", PURPLE, 26).move_to([-4.7, 0.2, 0])
        true_bits = [fp_bits(s) for s in CANDIDATES]
        pred = (true_bits[TRUE] - {42, 57}) | {7, 29}  # illustrative: two bits missed, two false alarms
        pgrid = bit_grid(set()).move_to([-4.7, -1.2, 0])
        pgrid_on = bit_grid(pred).move_to(pgrid)
        plab = T("predicted fingerprint", 20, PURPLE).next_to(pgrid, DOWN, buff=0.15)
        a1 = Arrow(small.get_bottom(), box.get_top(), buff=0.12, color=GREY, stroke_width=3)
        a2 = Arrow(box.get_bottom(), pgrid.get_top(), buff=0.12, color=GREY, stroke_width=3)
        with self.narrate('The inverse idea: train a model to read a spectrum and say which pieces the molecule contains.') as vo:
            self.play(self.set_heading("Inverse models: spectrum → structure"), Create(small.axes), small.grow(), run_time=vo.left(0.35))
            self.play(GrowArrow(a1), FadeIn(box), run_time=vo.left(0.4))
            self.play(GrowArrow(a2), FadeIn(pgrid), run_time=vo.left(0.6))
        with self.narrate('Pieces are written as a fingerprint, from part 3: one bit per small neighbourhood of atoms.') as vo:
            self.play(LaggedStart(*[Transform(pgrid[i], pgrid_on[i]) for i in sorted(pred)], lag_ratio=0.12),
                      FadeIn(plab), run_time=vo.left(0.8))

        # Candidates line up with their true fingerprints and a Tanimoto score.
        scores = [tanimoto(pred, b) for b in true_bits]
        grids = [bit_grid(b, color=GREEN).move_to([1.5, y, 0]) for b, y in zip(true_bits, ROW_Y)]
        nums = [M(f"{s:.2f}", 30, INK).move_to([3.85, y, 0]) for s, y in zip(scores, ROW_Y)]
        hdr = VGroup(T("true fingerprint", 20, GREY).move_to([1.5, 3.0, 0]), T("Tanimoto", 20, GREY).move_to([3.85, 3.0, 0]))
        with self.narrate("Compute each candidate's true fingerprint, score its Tanimoto overlap with the prediction, and sort.") as vo:
            self.play(FadeOut(self.col_title), *[c.animate.move_to([-1.3, y, 0]) for c, y in zip(self.cands, ROW_Y)],
                      run_time=vo.left(0.2))
            self.play(LaggedStart(*[FadeIn(g, shift=0.2 * RIGHT) for g in grids], lag_ratio=0.15), FadeIn(hdr),
                      run_time=vo.left(0.3))
            self.play(LaggedStart(*[FadeIn(n, shift=0.2 * RIGHT) for n in nums], lag_ratio=0.15), run_time=vo.left(0.4))
            order = sorted(range(5), key=lambda k: -scores[k])
            rows = [VGroup(self.cands[k], grids[k], nums[k]) for k in range(5)]
            self.play(*[rows[k].animate.set_y(ROW_Y[r]) for r, k in enumerate(order)], run_time=vo.left(0.8))
        gold = SurroundingRectangle(rows[TRUE], color=GOLD, buff=0.12, corner_radius=0.1)
        note = footnote("illustrative prediction: 64-bit Morgan fingerprints, two bits wrong in each direction")
        with self.narrate('I made this prediction nearly perfect. Real ones are far noisier.') as vo:
            self.play(Create(gold), nums[TRUE].animate.set_color(GOLD), FadeIn(note), run_time=vo.left(0.4))
        self.wait(0.3)
        back = [c.copy().move_to([5.6, y, 0]) for c, y in zip(self.cands, ROW_Y)]
        self.play(FadeOut(VGroup(small, box, a1, a2, pgrid, plab, hdr, gold, note, *grids, *nums)),
                  *[Transform(c, b) for c, b in zip(self.cands, back)], FadeIn(self.col_title), run_time=0.8)

        # CSI:FingerID: fragmentation tree, then one classifier per bit.
        tree_f = ["C8H11N4O2+", "C6H8N3O+", "C5H8N3+"]
        tree_y = [2.0, 0.65, -0.7]
        nodes = VGroup(*[boxed(MT(chem(f), 24, BLUE), BLUE, pad=0.12) for f in tree_f])
        for n, y in zip(nodes, tree_y):
            n.move_to([-3.6, y, 0])
        leaves = VGroup(boxed(MT(chem("C4H7N2+"), 24, BLUE), BLUE, pad=0.12).move_to([-4.6, -2.05, 0]),
                        boxed(MT(chem("C3H5N2+"), 24, BLUE), BLUE, pad=0.12).move_to([-2.4, -2.05, 0]))
        edges = VGroup(*[Arrow(a.get_bottom(), b.get_top(), buff=0.06, color=GREY, stroke_width=3)
                         for a, b in [(nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[2], leaves[0]), (nodes[2], leaves[1])]])
        losses = ["−" + chem("C2H3NO"), "−CO", "−HCN", "−" + chem("C2H3N")]
        loss_labs = VGroup(*[MT(t, 20, GREY).next_to(e, RIGHT if k < 2 else (LEFT if k == 2 else RIGHT), buff=0.08)
                             for k, (t, e) in enumerate(zip(losses, edges))])
        tree = VGroup(nodes, leaves, edges, loss_labs)
        tlab = T("fragmentation tree", 22, BLUE).next_to(nodes[0], UP, buff=0.2)
        grid = bit_grid(pred).move_to([1.6, 0.3, 0])
        svm = T("one classifier per bit", 22, PURPLE).next_to(grid, UP, buff=0.25)
        arr = Arrow([-1.9, 0.3, 0], grid.get_left(), buff=0.15, color=PURPLE, stroke_width=3)
        with self.narrate('CSI:FingerID explains the spectrum as a fragmentation tree, then predicts each bit with its own classifier.') as vo:
            self.play(FadeIn(tlab), LaggedStart(*[FadeIn(m) for m in [nodes[0], edges[0], loss_labs[0], nodes[1], edges[1],
                                                                       loss_labs[1], nodes[2], edges[2], edges[3], loss_labs[2],
                                                                       loss_labs[3], leaves]], lag_ratio=0.15),
                      run_time=vo.left(0.55))
            self.play(GrowArrow(arr), FadeIn(svm), FadeIn(grid, lag_ratio=0.02), run_time=vo.left(0.6))
        res = chip("CSI:FingerID (2015): 34.4% top-1 among same-formula PubChem structures, own test set", PURPLE, 22).move_to([0, -3.15, 0])
        with self.narrate('Formula known, it ranked the right structure first 34 percent of the time, on its own test set.') as vo:
            self.play(FadeIn(res, shift=0.1 * UP), run_time=vo.left(0.4))
        self.wait(0.3)

        # MIST: subformula-labelled peaks, attention over neutral losses.
        big = SpectrumPlot(self.obs.mzs, self.obs.ints, x_range=(40, 200, 20), width=8.4, height=2.4)
        big.move_to([-1.2, -0.75, 0])
        anno = {195.0882: "C8H11N4O2", 138.0663: "C6H8N3O", 110.0721: "C5H8N3"}
        flabs = VGroup(*[MT(chem(f), 20, BLUE).next_to(big.peak(mz), UP, buff=0.1) for mz, f in anno.items()])

        def tip(mz):
            return big.peak(mz).get_top()

        arcs = VGroup()
        arc_labs = VGroup()
        for (a, b, text, lift) in [(195.0882, 138.0663, "−" + chem("C2H3NO"), 0.55), (138.0663, 110.0721, "−CO", 0.55)]:
            pa = np.array([tip(a)[0], tip(138.0663)[1] + lift, 0])
            pb = np.array([tip(b)[0], tip(138.0663)[1] + lift, 0])
            arc = ArcBetweenPoints(pa, pb, angle=PI / 2.2, color=PURPLE, stroke_width=3)
            arcs.add(arc)
            arc_labs.add(MT(text, 20, PURPLE).next_to(arc, UP, buff=0.08))
        with self.narrate('MIST labels each peak with a subformula, and its attention looks at the differences between peaks: neutral losses.') as vo:
            self.play(FadeOut(VGroup(tree, tlab, grid, svm, arr, res)), run_time=vo.left(0.12))
            self.play(Create(big.axes), big.grow(), run_time=vo.left(0.25))
            self.play(LaggedStart(*[FadeIn(f, shift=0.1 * UP) for f in flabs], lag_ratio=0.3), run_time=vo.left(0.4))
            self.play(Create(arcs), FadeIn(arc_labs), run_time=vo.left(0.8))
        res = chip("MIST on MassSpecGym: top-1  14.64% (mass-matched candidates),  9.57% (same formula)", PURPLE, 22).move_to([0, -3.15, 0])
        with self.narrate('On MassSpecGym: 9.6 percent top-1 among same-formula candidates.', spoken='On MassSpecGym: nine point six percent top-1 among same-formula candidates.') as vo:
            self.play(FadeIn(res, shift=0.1 * UP), run_time=vo.left(0.3))
        self.wait(0.3)

        # JESTR: a shared embedding space, CLIP-style.
        plane = RoundedRectangle(corner_radius=0.2, width=6.0, height=4.6, stroke_color=DIM, stroke_width=2).move_to([-1.6, 0.0, 0])
        plabel = T("shared embedding space", 22, GREY).next_to(plane, UP, buff=0.12)
        s_dot = Dot([-1.6, 0.2, 0], radius=0.12, color=BLUE)
        s_tag = T("spectrum", 20, BLUE).next_to(s_dot, DOWN, buff=0.1)
        starts = [[-3.8, 1.5, 0], [0.6, 1.6, 0], [-3.6, -1.6, 0], [0.8, -1.5, 0], [-1.3, 1.9, 0]]
        ends = [[-4.1, 1.9, 0], [1.0, 1.9, 0], [-1.25, 0.45, 0], [1.0, -1.9, 0], [-4.0, -1.9, 0]]
        m_dots = VGroup(*[Dot(p, radius=0.1, color=GREEN) for p in starts])
        enc = VGroup(chip("spectrum encoder", PURPLE, 20), chip("molecule encoder", PURPLE, 20)).arrange(DOWN, buff=1.8)
        enc.move_to([3.0, 0.0, 0])
        with self.narrate('JESTR skips fingerprints: spectrum and molecule encoders are trained so matching pairs land close together, like CLIP.') as vo:
            self.play(FadeOut(VGroup(big, flabs, arcs, arc_labs, res)), run_time=vo.left(0.12))
            self.play(Create(plane), FadeIn(plabel), FadeIn(enc), run_time=vo.left(0.25))
            self.play(FadeIn(s_dot, scale=0.5), FadeIn(s_tag),
                      *[TransformFromCopy(c, d) for c, d in zip(self.cands, m_dots)], run_time=vo.left(0.4))
            self.play(*[m_dots[k].animate.move_to(ends[k]).set_color(GREEN if k == TRUE else RED) for k in range(5)],
                      run_time=vo.left(0.8))
        self.play(m_dots[TRUE].animate.set_color(GOLD), run_time=0.4)
        res = chip("JESTR on MassSpecGym, same formula: 11.85% vs MIST 9.57%", PURPLE, 22).move_to([0, -3.15, 0])
        with self.narrate("11.9 percent against MIST's 9.6. Low numbers; hold on to them.", spoken="Eleven point nine percent against MIST's nine point six. Low numbers; hold on to them.") as vo:
            self.play(FadeIn(res, shift=0.1 * UP), run_time=vo.left(0.3))
        self.wait(0.3)
        self.play(FadeOut(VGroup(plane, plabel, s_dot, s_tag, m_dots, enc, res, *self.cands, self.col_title)), run_time=0.7)

    # ------------------------------------------------------------------------------------------
    def forward(self):
        caf = Molecule(CAFFEINE, bond_length=0.5).move_to([-3.6, 0.3, 0])
        spec = SpectrumPlot(self.obs.mzs, self.obs.ints, x_range=(40, 200, 40), width=5.4, height=2.4)
        spec.move_to([3.4, -0.9, 0])
        spec.peaks.set_stroke(opacity=0.22)
        obs_lab = T("observed", 22, BLUE).next_to(spec.axes.c2p(40, 1.05), RIGHT, buff=0.1)
        self.fspec, self.fobs_lab = spec, obs_lab
        with self.narrate('Now the other direction. How does caffeine break?') as vo:
            self.play(self.set_heading("Forward models: structure → spectrum"), Create(caf.bonds), FadeIn(caf.labels),
                      run_time=vo.left(0.5))
            self.play(Create(spec.axes), FadeIn(spec.peaks), FadeIn(obs_lab), run_time=vo.left(0.8))

        def light(mz, text):
            return AnimationGroup(spec.peak(mz).animate.set_stroke(opacity=1.0), spec.label_peak(mz, text, BLUE, 20))

        with self.narrate('Its biggest fragment weighs 138: a ring opens, and methyl isocyanate, CH3NCO, flies off as a neutral loss.', spoken='Its biggest fragment weighs one thirty-eight: a ring opens, and methyl isocyanate, C H 3 N C O, flies off as a neutral loss.') as vo:
            self.play(spec.peak(138.0663).animate.set_stroke(opacity=1.0), run_time=vo.left(0.15))
            cut = caf.cut_bonds(LOSS_MeNCO)
            self.play(cut.animate.set_color(RED), run_time=vo.left(0.25))
            lost = caf.fragment(LOSS_MeNCO)
            self.play(FadeOut(cut), lost.animate.set_color(RED).shift(RIGHT * 1.0 + UP * 0.3), run_time=vo.left(0.4))
            self.play(FadeOut(lost), spec.label_peak(138.0663, "138", BLUE, 20), run_time=vo.left(0.9))
        with self.narrate('That piece sheds carbon monoxide, leaving 110, which loses hydrogen cyanide to give 83, or C2H3N to give 69.', spoken='That piece sheds carbon monoxide, leaving one ten, which loses hydrogen cyanide to give eighty-three, or C two H three N to give sixty-nine.') as vo:
            co = caf.fragment([2, 3])
            self.play(FadeOut(caf.bond(2, 4)), co.animate.set_color(RED).shift(DOWN * 0.6), run_time=vo.left(0.2))
            self.play(FadeOut(co), light(110.0721, "110"), run_time=vo.left(0.25))
            hcn = VGroup(caf.bond(6, 7), caf.atoms[6])
            self.play(FadeOut(caf.bond(5, 6)), FadeOut(caf.bond(7, 8)), hcn.animate.set_color(RED).shift(LEFT * 0.6 + UP * 0.3),
                      run_time=vo.left(0.3))
            self.play(FadeOut(hcn), light(83.0627, "83"), run_time=vo.left(0.5))
            self.play(light(69.0487, "69"), run_time=vo.left(0.9))

        # The fragmentation graph, built from fresh small copies.
        small = Molecule(CAFFEINE, bond_length=0.2)
        pos = {"195": [-3.6, 2.35, 0], "138": [-3.6, 0.8, 0], "110": [-3.6, -0.75, 0], "83": [-4.75, -2.4, 0], "69": [-2.45, -2.4, 0]}
        ids = {"195": list(range(14)), "138": FRAG_138, "110": FRAG_110, "83": FRAG_83, "69": FRAG_69}
        nodes = {k: small.copy().fragment(ids[k]).copy().move_to(pos[k]) for k in pos}
        node_labs = {k: M(k, 20, BLUE).next_to(nodes[k], LEFT, buff=0.25) for k in pos}
        node_labs["69"].next_to(nodes["69"], RIGHT, buff=0.25)
        links = [("195", "138", "−" + chem("CH3NCO")), ("138", "110", "−CO"), ("110", "83", "−HCN"), ("110", "69", "−" + chem("C2H3N"))]
        arrows = {}
        elabs = {}
        for a, b, t in links:
            arr = Arrow(nodes[a].get_bottom(), nodes[b].get_top(), buff=0.1, color=GREY, stroke_width=3,
                        max_tip_length_to_length_ratio=0.18)
            arrows[(a, b)] = arr
            side = LEFT if (a, b) == ("110", "83") else RIGHT
            elabs[(a, b)] = MT(t, 20, GREY).next_to(arr, side, buff=0.1)
        remaining = caf.fragment(FRAG_83)  # all that is still visible of the big caffeine
        card = term_card("fragmentation graph", "fragments as nodes, neutral losses as edges", width=5.0).move_to([3.4, 2.3, 0])
        with self.narrate('Pieces as nodes, losses as edges: a fragmentation graph.') as vo:
            self.play(ReplacementTransform(remaining, nodes["83"]), run_time=vo.left(0.3))
            seq = []
            for k in ["195", "138", "110", "69"]:
                seq.append(FadeIn(nodes[k]))
            self.play(LaggedStart(*seq, lag_ratio=0.2), *[FadeIn(lab) for lab in node_labs.values()], run_time=vo.left(0.35))
            self.play(LaggedStart(*[AnimationGroup(GrowArrow(arrows[(a, b)]), FadeIn(elabs[(a, b)])) for a, b, _ in links],
                                  lag_ratio=0.2), run_time=vo.left(0.6))
            self.play(FadeIn(card, shift=0.1 * DOWN), run_time=vo.left(0.9))
        dag = VGroup(*nodes.values(), *node_labs.values(), *arrows.values(), *elabs.values())
        with self.narrate('A forward model must build this for molecules it has never seen, and say how bright each piece is.') as vo:
            self.play(FadeOut(card), run_time=vo.left(0.2))
            self.play(LaggedStart(*[Indicate(nodes[k], color=YELLOW, scale_factor=1.1) for k in ["195", "138", "110", "83", "69"]],
                                  lag_ratio=0.2), run_time=vo.left(0.5))
            self.play(LaggedStart(*[Indicate(spec.peak(mz), color=YELLOW, scale_factor=1.0)
                                    for mz in (195.0882, 138.0663, 110.0721, 83.0627, 69.0487)], lag_ratio=0.15),
                      run_time=vo.left(0.9))

        # CFM-ID: enumerate many breaks (grey), learn transition probabilities (edge weights).
        extras = VGroup()
        for k, offs in [("195", [(-1.6, -0.55), (1.6, -0.5)]), ("138", [(-1.6, -0.5), (1.5, -0.6)]), ("110", [(1.4, -0.55)])]:
            for dx, dy in offs:
                p = np.array(pos[k]) + np.array([dx, dy, 0])
                d = Dot(p, radius=0.07, color=DIM)
                c = nodes[k].get_center()
                start = c + (p - c) / np.linalg.norm(p - c) * 0.5
                extras.add(VGroup(Line(start, p, color=DIM, stroke_width=2).set_opacity(0.6), d))
        cfm = VGroup(chip("CFM-ID", PURPLE, 24),
                     T("break bonds, learn transition probabilities", 20, GREY),
                     T("plus rules for 11 compound classes", 20, GREY)).arrange(DOWN, buff=0.12).move_to([3.4, 2.4, 0])
        weights = {("195", "138"): 6, ("138", "110"): 4.5, ("110", "83"): 3, ("110", "69"): 2}
        with self.narrate("CFM-ID, the classic, enumerates bond breaks and learns each step's probability: a random walk over fragments.") as vo:
            self.play(FadeIn(cfm[0]), LaggedStart(*[FadeIn(e) for e in extras], lag_ratio=0.15), run_time=vo.left(0.4))
            self.play(*[arrows[e].animate.set_color(PURPLE).set_stroke(width=w) for e, w in weights.items()],
                      FadeIn(cfm[1:]), run_time=vo.left(0.5))

        # ICEBERG: atom-by-atom deletion, then intensities.
        big = Molecule(CAFFEINE, bond_length=0.5).move_to([-3.6, 0.3, 0])
        with self.narrate('ICEBERG works atom by atom: a graph network scores every atom for deletion, keeps the likeliest, and cut-loose pieces fall away.') as vo:
            self.play(FadeOut(VGroup(*[m for m in dag if m is not nodes["195"]], extras, cfm)), run_time=vo.left(0.15))
            self.play(ReplacementTransform(nodes["195"], big), run_time=vo.left(0.2))
            gone = self.iceberg_step(big, 12, [13], vo, 1, rng_seed=1)
        step_lab = gone
        with self.narrate('Follow one branch: delete again, and methyl isocyanate is gone, giving 138. A third deletion, its limit, gives 110.', spoken='Follow one branch: delete again, and methyl isocyanate is gone, giving one thirty-eight. A third deletion, its limit, gives one ten.') as vo:
            step_lab = self.iceberg_step(big, 1, [0], vo, 2, rng_seed=2, old_label=step_lab, frac=0.45)
            self.play(Indicate(spec.peak(138.0663), color=YELLOW, scale_factor=1.0), run_time=0.5)
            step_lab = self.iceberg_step(big, 2, [3], vo, 3, rng_seed=3, old_label=step_lab, frac=0.8)
            self.play(Indicate(spec.peak(110.0721), color=YELLOW, scale_factor=1.0), run_time=0.5)
        magma = T("trained on graphs MAGMa annotated from real spectra", 20, GREY).next_to(step_lab, DOWN, buff=0.15)
        with self.narrate("It learned from real spectra whose peaks a program called MAGMa had explained.",
                          spoken="It learned from real spectra whose peaks a program called magma had explained.") as vo:
            self.play(FadeIn(magma), run_time=vo.left(0.4))

        # Score stage: intensities over hydrogen shifts, zoomed on fragment 138.
        H = 1.007825
        shifts = [138.0662 + k * H for k in (-2, -1, 0, 1, 2)]
        inset = SpectrumPlot(shifts, [0.3] * 5, x_range=(135, 141, 1), width=3.4, height=1.0, color=PURPLE, axis_labels=False)
        inset.move_to([3.4, 2.15, 0])
        inset_t = T("fragment 138, give or take hydrogens", 20, PURPLE).next_to(inset, UP, buff=0.12)
        with self.narrate('Then a set transformer gives the top hundred fragments intensities at several hydrogen shifts, since hydrogens hop as bonds break.') as vo:
            self.play(FadeIn(inset_t), Create(inset.axes), inset.grow(), run_time=vo.left(0.4))
            self.play(inset.morph_to(shifts, [0.04, 0.1, 1.0, 0.16, 0.03]), run_time=vo.left(0.6))
        res = chip("ICEBERG vs MassFormer, NPLIB1: cosine .568 → .627;  isomer top-1 .198 → .290", PURPLE, 22).move_to([0, -3.2, 0])
        with self.narrate('On natural products, it beat the best earlier model at both spectrum match and isomer ranking.') as vo:
            self.play(FadeIn(res, shift=0.1 * UP), run_time=vo.left(0.3))
        res2 = chip("ICEBERG 2.0, NIST'20 isomer ranking: top-1 25.1% → 40.0%", PURPLE, 22).move_to(res)
        with self.narrate("ICEBERG 2.0 added collision energy, negative mode, charge migration, a new loss and contrastive finetuning: isomer top-1 rose from 25 to 40 percent.", spoken='ICEBERG 2.0 added collision energy, negative mode, charge migration, a new loss and contrastive finetuning: isomer top-1 rose from twenty-five to forty percent.') as vo:
            self.play(ReplacementTransform(res, res2), run_time=vo.left(0.3))
        self.wait(0.3)

        # GLACIER: queries pick breakpoint atoms all at once.
        fresh = Molecule(CAFFEINE, bond_length=0.5).move_to([-3.6, 0.3, 0])
        queries = VGroup(*[Square(0.28, stroke_color=PURPLE, fill_color=PURPLE, fill_opacity=0.5) for _ in range(3)])
        queries.arrange(DOWN, buff=0.3).move_to([-6.3, 0.3, 0])
        q_lab = T("queries", 20, PURPLE).next_to(queries, UP, buff=0.15)
        with self.narrate('GLACIER borrows from object detection: learned queries each pick up to three breakpoint atoms at once; what stays connected is a fragment.') as vo:
            self.play(FadeOut(VGroup(magma, step_lab, inset, inset_t)), FadeOut(big.fragment(big._alive)), FadeIn(fresh), FadeIn(queries), FadeIn(q_lab),
                      run_time=vo.left(0.2))
            halos = VGroup(*[Circle(0.2, color=YELLOW, stroke_width=4).move_to(fresh.atom_pos(i)) for i in (1, 12)])
            beams = VGroup(*[Line(queries[0].get_right(), fresh.atom_pos(i), color=PURPLE, stroke_width=2.5, buff=0.2)
                             for i in (1, 12)])
            self.play(Create(beams), Create(halos), run_time=vo.left(0.35))
            lost = VGroup(fresh.fragment(LOSS_MeNCO), fresh.cut_bonds(LOSS_MeNCO))
            self.play(lost.animate.set_color(RED), run_time=vo.left(0.25))
            self.play(FadeOut(lost), FadeOut(halos), FadeOut(beams), Indicate(spec.peak(138.0663), color=YELLOW, scale_factor=1.0),
                      run_time=vo.left(0.9))
        res3 = chip("GLACIER: 1.3 vs 10.8 ms per spectrum;  own MassSpecGym formula test, top-1 49.88% vs 44.35%",
                    PURPLE, 22).move_to(res2)
        with self.narrate("One GPU pass, about eight times faster; in its own formula-known test, 50 percent top-1 versus ICEBERG 2.0's 44.", spoken="One GPU pass, about eight times faster; in its own formula-known test, fifty percent top-1 versus ICEBERG 2.0's forty-four.") as vo:
            self.play(ReplacementTransform(res2, res3), run_time=vo.left(0.3))
        self.wait(0.3)

        mf = VGroup(chip("MassFormer", PURPLE, 24), T("graph transformer paints a binned spectrum, no fragments", 22, INK)).arrange(RIGHT, buff=0.3)
        fi = VGroup(chip("FIORA", PURPLE, 24), T("cut each bond once, predict both halves", 22, INK)).arrange(RIGHT, buff=0.3)
        pair = VGroup(mf, fi).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([0, 2.15, 0])
        with self.narrate('Briefly: MassFormer has a graph transformer paint a binned spectrum directly; FIORA cuts each bond once and predicts both halves.', spoken='Briefly: MassFormer has a graph transformer paint a binned spectrum directly; fee-ora cuts each bond once and predicts both halves.') as vo:
            self.play(FadeOut(VGroup(fresh.fragment(FRAG_138), queries, q_lab, res3)), run_time=vo.left(0.15))
            self.play(FadeIn(mf, shift=0.1 * RIGHT), run_time=vo.left(0.4))
            self.play(FadeIn(fi, shift=0.1 * RIGHT), run_time=vo.left(0.7))
        self.play(FadeOut(pair), run_time=0.5)

    def iceberg_step(self, mol, atom, falls, vo, n, rng_seed, old_label=None, frac=0.9):
        """Score every surviving atom (purple glows), delete the winner, let cut-loose atoms fall.
        Only parts still on screen are animated: animating the parent would re-add removed parts."""
        rng = np.random.default_rng(rng_seed)
        alive = sorted(getattr(mol, "_alive", set(range(len(mol.atoms)))))
        glows = VGroup()
        for i in alive:
            s = 1.0 if i == atom else rng.uniform(0.15, 0.55)
            glows.add(Circle(0.08 + 0.2 * s, stroke_width=0, fill_color=PURPLE, fill_opacity=0.25 + 0.4 * s).move_to(mol.atom_pos(i)))
        lab = T(f"deletion {n}", 22, PURPLE).move_to([-3.6, -1.75, 0])
        anims = [ReplacementTransform(old_label, lab)] if old_label is not None else [FadeIn(lab)]
        self.play(FadeIn(glows), *anims, run_time=vo.left(frac * 0.3))
        chosen = Dot(mol.atom_pos(atom), radius=0.11, color=YELLOW)
        self.play(FadeOut(glows), FadeIn(chosen, scale=1.5), run_time=vo.left(frac * 0.36))
        bonds = [mol.bond(atom, j) for j in alive if j != atom and (min(atom, j), max(atom, j)) in mol.bond_index]
        fall = VGroup(*[mol.atoms[j] for j in falls if mol.labeled[j]],
                      *[mol.bond(a, b) for a in falls for b in falls if a < b and (a, b) in mol.bond_index])
        parts = [FadeOut(VGroup(*bonds)), FadeOut(chosen)]
        if mol.labeled[atom]:
            parts.append(FadeOut(mol.atoms[atom]))
        if len(fall):
            parts.append(FadeOut(fall, shift=DOWN * 0.5))
        self.play(*parts, run_time=vo.left(frac * 0.7))
        mol._alive = set(alive) - {atom} - set(falls)
        return lab

    # ------------------------------------------------------------------------------------------
    def forward_ranking(self):
        spec = self.fspec
        obs_lab = T("observed", 22, BLUE)
        cands = [Molecule(s, bond_length=0.22).move_to([-5.6, y, 0]) for s, y in zip(CANDIDATES, ROW_Y)]
        # Illustrative predicted spectra: caffeine's resembles the observation; the first candidate breaks into
        # pieces with the same formulas (same masses, different heights); the others differ.
        preds = [
            ([195.09, 138.07, 110.07, 83.06, 69.04, 42.03], [0.75, 0.6, 0.55, 0.2, 0.15, 0.1]),
            ([195.09, 152.06, 124.07, 96.06, 55.03], [0.5, 1.0, 0.35, 0.3, 0.2]),
            ([195.09, 138.07, 110.07, 83.06, 69.04, 42.03], [0.42, 1.0, 0.3, 0.08, 0.05, 0.06]),
            ([195.09, 167.06, 124.05, 96.06, 82.05], [0.4, 1.0, 0.45, 0.25, 0.2]),
            ([195.09, 152.06, 124.07, 97.04, 56.05], [0.6, 0.8, 1.0, 0.3, 0.15]),
        ]
        scores = [0.8, 0.45, 0.92, 0.35, 0.28]
        minis = [SpectrumPlot(m, i, x_range=(40, 200, 40), width=2.4, height=0.8, color=PURPLE,
                              tick_labels=False, axis_labels=False).move_to([-2.6, y, 0]) for (m, i), y in zip(preds, ROW_Y)]
        arrows = [Arrow([-4.95, y, 0], [-3.95, y, 0], buff=0.05, color=GREY, stroke_width=3,
                        max_tip_length_to_length_ratio=0.25) for y in ROW_Y]
        bars = [hbar(s, 2.2, PURPLE, 0.3).move_to([-0.95 + s * 1.1, y, 0]) for s, y in zip(scores, ROW_Y)]
        bar_hdr = T("match", 20, GREY).move_to([0.15, 2.8, 0])
        pred_hdr = T("predicted", 20, PURPLE).move_to([-2.6, 2.8, 0])
        with self.narrate("To rank, predict every candidate's spectrum and compare it with the observed one.") as vo:
            self.play(self.set_heading("Ranking with a forward model"), FadeOut(spec.tags), FadeOut(self.fobs_lab), run_time=vo.left(0.1))
            spec.remove(*spec.tags)
            self.play(spec.animate.scale(0.66).move_to([4.4, 1.85, 0]), run_time=vo.left(0.2))
            obs_lab.next_to(spec, UP, buff=0.1)
            self.play(FadeIn(obs_lab), LaggedStart(*[FadeIn(c) for c in cands], lag_ratio=0.1), run_time=vo.left(0.25))
            self.play(LaggedStart(*[AnimationGroup(GrowArrow(a), Create(p.axes), p.grow()) for a, p in zip(arrows, minis)],
                                  lag_ratio=0.12), FadeIn(pred_hdr), run_time=vo.left(0.8))
        formula = MT("score = Σ<sub>peaks</sub>  w · log( ion density + noise )", 21).move_to([4.15, -0.1, 0])
        f_note = T("this repo's forward likelihood", 18, GREY).next_to(formula, DOWN, buff=0.12)
        note = footnote("predicted spectra and scores are illustrative")
        with self.narrate("Score by cosine, or by likelihood: this repo's model sums the log of predicted ion density under each observed peak.") as vo:
            self.play(FadeIn(formula), FadeIn(f_note), FadeIn(note), run_time=vo.left(0.3))
            self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.12), FadeIn(bar_hdr), run_time=vo.left(0.7))
        rows = [VGroup(c, a, p, b) for c, a, p, b in zip(cands, arrows, minis, bars)]
        order = sorted(range(5), key=lambda k: -scores[k])
        with self.narrate('Sort, and the best explanation rises.') as vo:
            self.play(*[rows[k].animate.set_y(ROW_Y[r]) for r, k in enumerate(order)], run_time=vo.left(0.5))
            gold = SurroundingRectangle(rows[TRUE], color=GOLD, buff=0.1, corner_radius=0.1)
            self.play(Create(gold), bars[TRUE].animate.set_fill(GOLD), run_time=vo.left(0.8))
        strength = VGroup(T("never sees popularity,", 24, YELLOW), T("only how molecules break", 24, YELLOW)).arrange(DOWN, buff=0.1)
        strength.move_to([4.15, -1.6, 0])
        with self.narrate('Its strength: it never learns which molecules are popular, only how they break, so it transfers better to new chemistry.') as vo:
            self.play(FadeIn(strength, shift=0.1 * UP), run_time=vo.left(0.4))
        # The blind spot: the top two predictions put peaks at the same masses.
        a, b = minis[TRUE], minis[0]
        guides = VGroup(*[DashedLine(b.axes.c2p(mz, 0) + DOWN * 0.05, a.axes.c2p(mz, 1.0) + UP * 0.05, color=YELLOW,
                                     stroke_width=2, dash_length=0.06) for mz in preds[0][0]])
        blind = VGroup(T("blind spot: same fragment formulas,", 24, RED), T("same masses; only heights differ", 24, RED)).arrange(DOWN, buff=0.1)
        blind.move_to(strength)
        with self.narrate('Its blind spot: isomers that break into same-formula pieces put peaks at the same masses; only heights can tell them apart.') as vo:
            self.play(FadeOut(strength), FadeIn(blind), Create(guides), rows[0][0].animate.set_color(RED), run_time=vo.left(0.5))
        self.wait(0.4)
        self.clear_all(keep=[self.head])

    # ------------------------------------------------------------------------------------------
    def benchmark(self):
        big = VGroup(VGroup(M("231,104", 52, BLUE), T("spectra", 26, GREY)).arrange(DOWN, buff=0.12),
                     VGroup(M("28,929", 52, GREEN), T("molecules", 26, GREY)).arrange(DOWN, buff=0.12)).arrange(RIGHT, buff=1.6)
        big.move_to([0, 1.7, 0])
        with self.narrate('The field\'s shared benchmark is MassSpecGym: 231 thousand spectra of 29 thousand molecules.') as vo:
            self.play(self.set_heading("MassSpecGym: one shared benchmark"), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(g, shift=0.15 * UP) for g in big], lag_ratio=0.3), run_time=vo.left(0.5))

        def task(name, a, b, ca, cb):
            return VGroup(T(name, 26, INK, weight="MEDIUM"),
                          MT(f"{sp(a, ca)}  →  {sp(b, cb)}", 22)).arrange(DOWN, buff=0.15)

        tasks = VGroup(task("de novo", "spectrum", "molecule", BLUE, GREEN),
                       task("retrieval", "spectrum", "ranked candidates", BLUE, GREEN),
                       task("simulation", "molecule", "spectrum", GREEN, BLUE)).arrange(RIGHT, buff=0.8)
        tasks.move_to([0, -0.4, 0])
        tboxes = VGroup(*[SurroundingRectangle(t, color=DIM, buff=0.2, corner_radius=0.1) for t in tasks])
        with self.narrate('Three tasks: write the molecule from scratch, pick it from candidates, or simulate its spectrum.') as vo:
            self.play(LaggedStart(*[FadeIn(VGroup(b, t)) for b, t in zip(tboxes, tasks)], lag_ratio=0.35), run_time=vo.left(0.8))

        rng = np.random.default_rng(7)
        train = VGroup(*[Dot([-3.2 + x, 0.05 + y, 0], radius=0.05, color=GREEN).set_opacity(0.7)
                         for x, y in rng.normal(0, [1.0, 0.6], (70, 2))])
        test = VGroup(*[Dot([3.3 + x, 0.05 + y, 0], radius=0.05, color=GOLD) for x, y in rng.normal(0, [0.6, 0.5], (24, 2))])
        tr_l = T("training molecules", 22, GREEN).next_to(train, DOWN, buff=0.2)
        te_l = T("test molecules", 22, GOLD).next_to(test, DOWN, buff=0.2).set_x(3.3)
        gap = DoubleArrow([-1.0, 0.05, 0], [2.2, 0.05, 0], color=GREY, stroke_width=3, buff=0)
        gap_l = T("10 or more bond edits (MCES)", 22, INK).next_to(gap, UP, buff=0.15)
        with self.narrate("Every test molecule is ten or more bond edits from anything in training.") as vo:
            self.play(FadeOut(VGroup(tasks, tboxes)), big.animate.scale(0.7).move_to([0, 2.4, 0]), run_time=vo.left(0.2))
            self.play(FadeIn(train, lag_ratio=0.02), FadeIn(test, lag_ratio=0.02), FadeIn(tr_l), FadeIn(te_l), run_time=vo.left(0.4))
            self.play(GrowFromCenter(gap), FadeIn(gap_l), run_time=vo.left(0.6))
        stamp = boxed(T("evaluation problems in at least 18 of 26 papers", 28, RED), RED, pad=0.2).move_to([0, -2.85, 0])
        with self.narrate('Even so, an audit found evaluation problems in at least 18 of 26 papers, including the formatting leak from part 3.') as vo:
            self.play(FadeIn(stamp, scale=1.1), run_time=vo.left(0.4))
        self.wait(0.3)

        # The audit's cleaned-up retrieval table, formula known, top-1.
        scale = 6.0 / 55
        x0 = -0.6
        entries = [("MIST, spectra only", 9.57, PURPLE, "inverse"),
                   ("GLACIER", 39.47, PURPLE, "forward"),
                   ("MIST + GLACIER-simulated spectra", 40.31, PURPLE, "inverse, taught by forward"),
                   ("PubChem default order", 49.98, TEAL, "prior only; decoys are rarer than answers")]
        bar_rows = []
        for k, (name, val, color, kind) in enumerate(entries):
            y = 1.3 - 1.05 * k
            bar = hbar(val, scale, color, 0.4).move_to([x0 + val * scale / 2, y, 0])
            lab = VGroup(T(name, 24, INK), T(kind, 18, GREY)).arrange(DOWN, aligned_edge=RIGHT, buff=0.06)
            lab.next_to([x0, y, 0], LEFT, buff=0.25)
            num = M(f"{val:.2f}%", 22, color).next_to(bar, RIGHT, buff=0.15)
            bar_rows.append(VGroup(bar, lab, num))
        cap = T("the audit's cleaned-up retrieval, formula known: right molecule at rank 1", 22, GREY).move_to([0, 2.45, 0])
        audit_note = footnote("audit re-run on the full MassSpecGym retrieval set; GLACIER's own protocol gave 49.88%")
        with self.narrate('In its cleaned-up retrieval, formula known, MIST alone gets 9.6 percent top-1.', spoken='In its cleaned-up retrieval, formula known, MIST alone gets nine point six percent top-1.') as vo:
            self.play(FadeOut(VGroup(train, test, tr_l, te_l, gap, gap_l, stamp, big)), run_time=vo.left(0.2))
            self.play(FadeIn(cap), FadeIn(audit_note), FadeIn(bar_rows[0][1]), run_time=vo.left(0.3))
            self.play(GrowFromEdge(bar_rows[0][0], LEFT), FadeIn(bar_rows[0][2]), run_time=vo.left(0.6))
        with self.narrate('The forward model GLACIER gets 39.5. MIST retrained on GLACIER-simulated spectra of four million molecules: 40.3. Forward taught inverse.', spoken='The forward model GLACIER gets thirty-nine point five. MIST retrained on GLACIER-simulated spectra of four million molecules: forty point three. Forward taught inverse.') as vo:
            for r, f in ((bar_rows[1], 0.3), (bar_rows[2], 0.5)):
                self.play(FadeIn(r[1]), GrowFromEdge(r[0], LEFT), FadeIn(r[2]), run_time=vo.left(f))
        with self.narrate("And PubChem's spectrum-blind order? 50 percent: partly a quirk of the decoys, but priors carry a lot.", spoken="And PubChem's spectrum-blind order? Fifty percent: partly a quirk of the decoys, but priors carry a lot.") as vo:
            r = bar_rows[3]
            self.play(FadeIn(r[1]), GrowFromEdge(r[0], LEFT), FadeIn(r[2]), run_time=vo.left(0.5))
        self.wait(0.5)

    # ------------------------------------------------------------------------------------------
    def close(self):
        eq, parts = self.bayes_eq(30)
        eq.move_to(UP * 0.7)
        labels = VGroup()
        for key, text, color in [("post", "the answer", YELLOW), ("like", "forward evidence", PURPLE), ("prior", "prior", TEAL)]:
            b = Brace(parts[key], DOWN, buff=0.12, color=color)
            labels.add(VGroup(b, T(text, 24, color).next_to(b, DOWN, buff=0.1)))
        inv = T("+ inverse evidence, with the prior divided out (part 7)", 24, PURPLE).move_to(DOWN * 1.6)
        with self.narrate("That's Bayes again: no single direction is enough. Combine forward evidence, inverse evidence and a prior; part 7 shows how.") as vo:
            self.clear_all(run_time=vo.left(0.12))
            self.play(FadeIn(eq), run_time=vo.left(0.25))
            self.play(LaggedStart(*[FadeIn(lab) for lab in labels], lag_ratio=0.3), run_time=vo.left(0.4))
            self.play(FadeIn(inv, shift=0.1 * UP), run_time=vo.left(0.6))
        nxt = VGroup(T("Next", 26, GREY), T("DreaMS: learning to read spectra without labels", 34, INK)).arrange(DOWN, buff=0.2)
        nxt.move_to(DOWN * 0.2)
        with self.narrate("Next: what if a model learned to read spectra from a vast pile of them, with no labels at all? That's DreaMS.") as vo:
            self.play(FadeOut(VGroup(eq, labels, inv)), run_time=vo.left(0.3))
            self.play(FadeIn(nxt, shift=0.1 * UP), run_time=vo.left(0.4))
        self.wait(1.0)
