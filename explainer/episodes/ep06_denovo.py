"""Part 6. Writing molecules no database has: FRIGID and MS-GPT.

Sources: docs/papers/frigid.md (v3 numbers; Tables 1, 3, 5, 7, 8, 12, 13), docs/papers/ms-gpt.md (v2; Tables 1-4, 8,
Figs. 4/6). The worked example is N-feruloyltyramine with its MassSpecGym Orbitrap 45 eV spectrum
(data/feruloyltyramine.tsv). The draft that refinement fixes is a same-formula ester isomer; its "simulated" peaks
are the exact masses of its simple fragments (single cuts, plus 177 - CH3OH = 145; an illustration of
ICEBERG's role, not ICEBERG output), and
the matched/hallucinated calls are real comparisons against the measured peaks at 20 ppm. The predicted fingerprint
is a noisy copy of the true Morgan fingerprint, for illustration.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

from lib.charts import Bars, bit_image  # noqa: E402
from lib.mol import Molecule  # noqa: E402
from lib.spectrum import DATA, SpectrumPlot, load_msg  # noqa: E402
from lib.style import *  # noqa: E402,F403
from lib.voice import VoiceScene  # noqa: E402

# -- the worked example ------------------------------------------------------------------------
TRUTH = "COc1cc(/C=C/C(=O)NCCc2ccc(O)cc2)ccc1O"  # N-feruloyltyramine, C18H19NO4
DECOY = "COc1cc(/C=C/C(=O)OCCc2ccc(N)cc2)ccc1O"  # same formula: amide N and phenol O swapped
# SAFE spellings (verified with RDKit to round-trip to the same InChIKey-14), split into display tokens
SAFE_T = ["COc1cc2", "ccc1O", ".", "C2=C", "C(=O)", "NCC3", ".", "c13", "ccc(O)", "cc1"]
SAFE_D = ["COc1cc2", "ccc1O", ".", "C2=C", "C(=O)", "OCC3", ".", "c13", "ccc(N)", "cc1"]
FRAG_A = [0, 1, 2, 3, 4, 19, 20, 21, 22]  # guaiacol ring
FRAG_B = [5, 6, 7, 8, 9, 10, 11]  # the linker
FRAG_C = [12, 13, 14, 15, 16, 17, 18]  # phenol ring
UNMASK_ORDER = [2, 6, 4, 1, 0, 3, 9, 7, 8, 5]
REMASK = [5, 7, 8, 9]  # tokens over the atoms blamed by hallucinated peaks
OBS_ID = "MassSpecGymID0096341"  # Orbitrap, 45 eV
# decoy fragments (exact cation masses) and whether a measured peak sits within 20 ppm
DECOY_SIM = [(177.0546, 0.85, True), (149.0597, 0.25, True), (145.0284, 0.55, True),
             (120.0808, 1.00, False), (106.0651, 0.60, False)]
TRUTH_SIM = [(177.0546, 0.85), (149.0597, 0.25), (145.0284, 0.55), (121.0648, 1.00)]
POOL = [  # (smiles, formula markup, formula matches)
    ("COc1cc(/C=C/C(=O)NCc2ccc(O)cc2)ccc1O", "C<sub>17</sub>H<sub>17</sub>NO<sub>4</sub>", False),
    ("Oc1ccc(/C=C/C(=O)NCCc2ccc(O)c(OC)c2)cc1", "C<sub>18</sub>H<sub>19</sub>NO<sub>4</sub>", True),
    (DECOY, "C<sub>18</sub>H<sub>19</sub>NO<sub>4</sub>", True),
    ("COc1cc(CCC(=O)NCCc2ccc(O)cc2)ccc1O", "C<sub>18</sub>H<sub>21</sub>NO<sub>4</sub>", False),
    ("COc1cc(/C=C/NC(=O)CCc2ccc(O)cc2)ccc1O", "C<sub>18</sub>H<sub>19</sub>NO<sub>4</sub>", True),
]
FORMULA = "C<sub>18</sub>H<sub>19</sub>NO<sub>4</sub>"
MSGPT = PURPLE.interpolate(INK, 0.45)


def fingerprints():
    """True 4096-bit radius-2 Morgan bits, and an illustrative noisy posterior around them."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    true = np.array(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(TRUTH)), float)
    rng = np.random.default_rng(6)
    p = np.zeros(4096)
    on = np.flatnonzero(true)
    p[on] = rng.uniform(0.45, 0.98, on.size)
    p[rng.choice(on, 7, replace=False)] = rng.uniform(0.05, 0.3, 7)  # missed bits
    off = np.flatnonzero(true == 0)
    p[rng.choice(off, 26, replace=False)] = rng.uniform(0.15, 0.62, 26)  # false bits
    p[rng.choice(off, 250, replace=False)] = rng.uniform(0.0, 0.12, 250)  # faint noise
    return true, p


def tanimoto_to(bits, smiles) -> float:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    a = gen.GetFingerprint(Chem.MolFromSmiles(smiles))
    b = DataStructs.ExplicitBitVect(4096)
    for i in np.flatnonzero(bits):
        b.SetBit(int(i))
    return DataStructs.TanimotoSimilarity(a, b)


def formula_text(markup: str = FORMULA, size: float = 24, color=INK) -> MarkupText:
    return MarkupText(markup, font=SANS, font_size=size, color=color)


# -- token slots ---------------------------------------------------------------------------------
SLOT_W, SLOT_H = 1.16, 0.5
MASK = None


def slot(text, color=GREEN) -> VGroup:
    c = GREY if text is MASK else color
    box = RoundedRectangle(corner_radius=0.08, width=SLOT_W, height=SLOT_H, stroke_color=c, stroke_width=2,
                           fill_color=c, fill_opacity=0.10)
    lab = T("MASK", 15, GREY) if text is MASK else M(text, 19, color)
    if lab.width > SLOT_W - 0.16:
        lab.scale_to_fit_width(SLOT_W - 0.16)
    lab.move_to(box)
    return VGroup(box, lab)


def token_row(texts, color=GREEN) -> VGroup:
    return VGroup(*[slot(t, color) for t in texts]).arrange(RIGHT, buff=0.08)


def set_slot(row, i, text, color=GREEN):
    return Transform(row[i], slot(text, color).move_to(row[i]))


def note(text):
    """A footnote kept inside the frame."""
    f = footnote(text)
    if f.width > 12.6:
        f.scale_to_fit_width(12.6).to_edge(DOWN, buff=0.25)
    return f


def arrow(a, b, color=GREY, buff=0.15):
    return Arrow(a, b, buff=buff, color=color, stroke_width=3, max_tip_length_to_length_ratio=0.15)


class Denovo(VoiceScene):
    def construct(self):
        self.true_bits, self.post = fingerprints()
        self.pred_bits = (self.post > 0.2).astype(float)
        self.obs = load_msg(OBS_ID, DATA / "feruloyltyramine.tsv")
        keep = self.obs.ints >= 0.02
        self.obs_mz, self.obs_int = self.obs.mzs[keep], self.obs.ints[keep]
        base = Molecule(TRUTH)
        # mirror the depiction so the guaiacol ring, SAFE's first fragment, sits on the left
        self.xy = base.rdmol.GetConformer().GetPositions() * np.array([-1.0, 1.0, 1.0])

        self.opening()
        self.recipe()
        self.safe()
        self.frigid()
        self.pool()
        self.refine()
        self.inverter()
        self.retraction()
        self.msgpt()
        self.close()

    def mol(self, smiles=TRUTH, bond=0.36, color=INK):
        return Molecule(smiles, bond_length=bond, coords=self.xy if smiles in (TRUTH, DECOY) else None, color=color)

    def retitle(self, text):
        """Swap the section heading: the old one fades out as the new one fades in."""
        new = heading(text)
        anims = [FadeIn(new, shift=0.1 * DOWN)]
        old = getattr(self, "head", None)
        if old is not None and old in self.mobjects:
            anims.append(FadeOut(old, shift=0.1 * UP))
        self.head = new
        return AnimationGroup(*anims)

    def morph_copy(self, src, dst, **kw):
        """Morph a copy of `src` into `dst` without letting the transform reshape `dst`'s submobjects."""
        ghost = dst.copy()
        self.play(TransformFromCopy(src, ghost), **kw)
        self.remove(ghost)
        self.add(dst)

    def wipe(self, *keep):
        rest = [m for m in self.mobjects if m not in keep]
        if rest:
            self.play(*[FadeOut(m) for m in rest], run_time=0.6)

    # -- 0. the shelf ------------------------------------------------------------------------------
    def opening(self):
        rng = np.random.default_rng(3)
        shelf = RoundedRectangle(width=6.2, height=4.2, corner_radius=0.3, stroke_color=TEAL, stroke_width=2,
                                 fill_color=TEAL, fill_opacity=0.05).shift(RIGHT * 1.0 + DOWN * 0.2)
        pts = []
        while len(pts) < 150:
            p = shelf.get_center() + np.array([rng.uniform(-2.85, 2.85), rng.uniform(-1.85, 1.85), 0])
            if all(np.linalg.norm(p - q) > 0.26 for q in pts):
                pts.append(p)
        dots = VGroup(*[Dot(p, radius=0.055, color=TEAL) for p in pts])
        shelf_lab = T("every structure database", 26, TEAL).next_to(shelf, UP, buff=0.15)
        spec = SpectrumPlot(self.obs_mz, self.obs_int, x_range=(80, 200, 40), width=2.8, height=1.5,
                            axis_labels=False, tick_labels=False).move_to(LEFT * 4.9 + DOWN * 0.2)
        spec_lab = T("one unknown's spectrum", 22, BLUE).next_to(spec, UP, buff=0.2)
        self.spec = spec

        with self.narrate("In part one, we sorted answers into three kinds. For the first two, the truth sits in "
                          "some database, waiting to be ranked.") as vo:
            self.play(Create(spec.axes), spec.grow(), FadeIn(spec_lab), run_time=vo.left(0.3))
            self.play(Create(shelf), FadeIn(shelf_lab), LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.01),
                      run_time=vo.left(0.45))
            hit = dots[57]
            ring = Circle(radius=0.2, color=YELLOW, stroke_width=4).move_to(hit)
            a = arrow(spec.get_right(), hit.get_center(), color=YELLOW)
            self.play(GrowArrow(a), Create(ring), hit.animate.set_color(GOLD).scale(1.5), run_time=vo.left(0.8))
        gold = Dot(RIGHT * 5.75 + DOWN * 0.2, radius=0.1, color=GOLD)
        c3 = T("C3", 30, GOLD, weight="MEDIUM").next_to(gold, UP, buff=0.2)
        with self.narrate("For the third kind, C3, it is in no database at all.") as vo:
            self.play(FadeOut(a), FadeOut(ring), hit.animate.set_color(TEAL).scale(1 / 1.5), run_time=0.5)
            self.play(FadeIn(gold, scale=3), FadeIn(c3, shift=0.2 * DOWN), run_time=vo.left(0.6))
        with self.narrate("Retrieval can only hand back what is on the shelf.") as vo:
            picks = [dots[i] for i in (12, 88, 131, 40)]
            ring = Circle(radius=0.2, color=YELLOW, stroke_width=4).move_to(picks[0])
            self.play(Create(ring), run_time=0.3)
            for d in picks[1:]:
                self.play(ring.animate.move_to(d), run_time=vo.left(0.12))
            reach = DashedLine(spec.get_right(), gold.get_left(), color=GREY, buff=0.2)
            x = Cross(Square(0.4).move_to(shelf.get_right()), stroke_color=RED, stroke_width=6)
            self.play(FadeOut(ring), Create(reach), run_time=vo.left(0.5))
            self.play(Create(x), run_time=vo.left())
        truth = self.mol(TRUTH, bond=0.3, color=GOLD).move_to(RIGHT * 1.0 + DOWN * 0.2)
        with self.narrate("So we have to write the molecule ourselves, from the spectrum.") as vo:
            self.play(FadeOut(VGroup(dots, shelf, shelf_lab, reach, x, c3, spec_lab)), run_time=vo.left(0.3))
            self.play(ReplacementTransform(gold, truth), run_time=vo.left())
        card = title_card(6, "Writing molecules no database has", "FRIGID and MS-GPT")
        self.play(FadeOut(truth), FadeOut(spec), FadeIn(card), run_time=0.8)
        self.wait(1.4)
        self.play(FadeOut(card), run_time=0.5)

    # -- 1. spectrum -> fingerprint -> structure ---------------------------------------------------
    def recipe(self):
        head_in = self.retitle("One recipe, two halves")
        head = self.head
        y = 1.3
        spec = SpectrumPlot(self.obs_mz, self.obs_int, x_range=(80, 200, 40), width=2.3, height=1.2,
                            axis_labels=False, tick_labels=False).move_to([-5.3, y, 0])
        mist = chip("MIST", PURPLE, 26).move_to([-3.25, y, 0])
        fp = bit_image(None, PURPLE, size=2.0, probs=self.post).move_to([-1.0, y, 0])
        fp_lab = T("predicted fingerprint", 20, PURPLE).next_to(fp, UP, buff=0.15)
        fp_n = T("4,096 bits", 18, GREY).next_to(fp, DOWN, buff=0.12)
        form = boxed(formula_text(), GREY, pad=0.12).next_to(fp_n, DOWN, buff=0.2)
        dec = chip("decoder", PURPLE, 26).move_to([1.35, y, 0])
        out = self.mol(TRUTH, bond=0.19).move_to([4.75, y, 0])
        a1, a2 = arrow(spec.get_right(), mist.get_left()), arrow(mist.get_right(), fp.get_left())
        a3, a4 = arrow(fp.get_right(), dec.get_left()), arrow(dec.get_right(), out.get_left())
        half1 = Brace(Group(spec, fp), UP, color=GREY, buff=0.55)
        half2 = Brace(Group(fp, out), UP, color=GREY, buff=0.55)

        with self.narrate("Both models in this part follow one recipe, in two halves.") as vo:
            self.play(head_in, Create(spec.axes), spec.grow(), run_time=vo.left(0.4))
            self.play(LaggedStart(GrowArrow(a1), FadeIn(mist), GrowArrow(a2), FadeIn(fp), GrowArrow(a3), FadeIn(dec),
                                  GrowArrow(a4), Create(out.bonds), FadeIn(out.labels), lag_ratio=0.15),
                      run_time=vo.left())
        with self.narrate("First, MIST from part four reads the spectrum and predicts a fingerprint: 4,096 bits "
                          "marking which small atom neighbourhoods are present.",
                          spoken="First, MIST from part four reads the spectrum and predicts a fingerprint: four "
                          "thousand and ninety-six bits, marking which small atom neighbourhoods are present.") as vo:
            self.play(Indicate(mist, color=YELLOW, scale_factor=1.15), GrowFromEdge(half1, LEFT), run_time=vo.left(0.3))
            self.play(FadeIn(fp_lab), FadeIn(fp_n), fp.animate.scale(1.12), run_time=vo.left(0.4))
            self.play(fp.animate.scale(1 / 1.12), run_time=vo.left())
        with self.narrate("It also takes the molecular formula; the headline numbers assume it is given.") as vo:
            self.play(FadeIn(form, shift=0.2 * UP), run_time=vo.left(0.5))
        with self.narrate("Second, a generative model turns the fingerprint back into a structure. This half "
                          "never needs a spectrum.") as vo:
            self.play(ReplacementTransform(half1, half2), Indicate(dec, color=YELLOW, scale_factor=1.15),
                      run_time=vo.left(0.5))
            self.play(Indicate(out, color=GREEN), run_time=vo.left())

        # pretraining: structure -> exact fingerprint -> decoder -> structure
        yb = -1.9
        corpus = boxed(T("known structures", 22, TEAL), TEAL, pad=0.2, opacity=0.06).move_to([-4.6, yb, 0])
        exact = bit_image(self.true_bits, GREEN, size=1.3).move_to([-1.0, yb, 0])
        ex_lab = T("exact fingerprint", 20, GREEN).next_to(exact, DOWN, buff=0.12)
        b1 = arrow(corpus.get_right(), exact.get_left(), GREEN)
        b1_lab = T("compute", 18, GREY).next_to(b1, UP, buff=0.05)
        b2 = Arrow(exact.get_right(), dec.get_bottom() + DOWN * 0.05, buff=0.15, color=GREEN, stroke_width=3)
        back = CurvedArrow(out.get_bottom() + DOWN * 0.15, [2.9, yb, 0], color=GREEN, angle=-TAU / 6)
        back_lab = T("write it back", 20, GREEN).next_to(back, RIGHT, buff=0.1)
        no_spec = T("no spectra needed", 22, YELLOW).move_to([3.6, yb - 0.75, 0])
        with self.narrate("Take any known molecule, compute its fingerprint exactly, and train the model to "
                          "write that molecule back.") as vo:
            self.play(FadeIn(corpus), run_time=vo.left(0.2))
            self.play(GrowArrow(b1), FadeIn(b1_lab), FadeIn(exact), FadeIn(ex_lab), run_time=vo.left(0.4))
            self.play(GrowArrow(b2), Create(back), FadeIn(back_lab), run_time=vo.left(0.7))
            self.play(FadeIn(no_spec, shift=0.1 * UP), run_time=vo.left())
        n_spec = VGroup(M("28,929", 34, BLUE), T("molecules with spectra\n(MassSpecGym)", 20, GREY)).arrange(DOWN, buff=0.1)
        n_struct = VGroup(M("~1,000,000,000", 34, TEAL), T("structures in FRIGID's\nlargest training corpus", 20, GREY)).arrange(DOWN, buff=0.1)
        nums = VGroup(n_spec, n_struct).arrange(RIGHT, buff=1.2).move_to([0, -2.0, 0])
        with self.narrate("MassSpecGym has spectra for about twenty-nine thousand molecules. Structure "
                          "collections: a billion.") as vo:
            self.play(FadeOut(Group(corpus, b1, b1_lab, exact, ex_lab, b2, back, back_lab, no_spec)), run_time=0.5)
            self.play(FadeIn(n_spec, shift=0.2 * UP), run_time=vo.left(0.4))
            self.play(FadeIn(n_struct, shift=0.2 * UP), run_time=vo.left(0.6))
        self.out = out
        self.play(FadeOut(Group(head, spec, mist, fp, fp_lab, fp_n, form, dec, a1, a2, a3, a4, half2, nums)),
                  out.animate.scale(0.43 / 0.19).move_to(UP * 1.2), run_time=0.9)

    # -- 2. SAFE ---------------------------------------------------------------------------------
    def safe(self):
        head_in = self.retitle("Spelling a molecule")
        head = self.head
        m = self.out
        smi = M(TRUTH, 26, INK).move_to(DOWN * 1.1)
        with self.narrate("Models write molecules as text. Instead of SMILES, these use a variant called SAFE.") as vo:
            self.play(head_in, FadeIn(smi, shift=0.2 * UP), run_time=vo.left(0.4))
        a, b, c = m.fragment(FRAG_A), m.fragment(FRAG_B), m.fragment(FRAG_C)
        cut = VGroup(m.bond(4, 5), m.bond(11, 12))
        pa = M("COc1cc2ccc1O", 24, GREEN)
        pb = M("C2=CC(=O)NCC3", 24, GREEN)
        pc = M("c13ccc(O)cc1", 24, GREEN)
        with self.narrate("SAFE cuts the molecule into fragments and writes them one after another.") as vo:
            self.play(cut.animate.set_color(RED), run_time=vo.left(0.25))
            self.play(FadeOut(cut), a.animate.shift(LEFT * 0.9).set_color(GREEN),
                      c.animate.shift(RIGHT * 0.9).set_color(GREEN), b.animate.set_color(GREEN), FadeOut(smi),
                      run_time=vo.left(0.4))
            for p, frag in ((pa, a), (pb, b), (pc, c)):
                p.move_to([frag.get_x(), -1.1, 0])
            self.play(LaggedStart(*[FadeIn(p, shift=0.2 * DOWN) for p in (pa, pb, pc)], lag_ratio=0.3),
                      run_time=vo.left())
        digits = VGroup(pa[6], pb[1], pb[12], pc[2])
        with self.narrate("Matching numbers mark where the pieces join.") as vo:
            self.play(*[d.animate.set_color(YELLOW).scale(1.3) for d in digits], run_time=vo.left(0.5))
        joined = M("COc1cc2ccc1O.C2=CC(=O)NCC3.c13ccc(O)cc1", 26, GREEN).move_to(DOWN * 1.1)
        row = token_row(SAFE_T).move_to(DOWN * 2.6)
        with self.narrate("Then the string is chopped into frequent chunks called tokens, like word pieces.") as vo:
            self.play(ReplacementTransform(VGroup(pa, pb, pc), joined), run_time=vo.left(0.35))
            # each token slot grows out of the characters it spells
            ghosts, anims, k = [], [], 0
            for i, tok in enumerate(SAFE_T):
                ghosts.append(row[i].copy())
                anims.append(TransformFromCopy(joined[k:k + len(tok)], ghosts[-1]))
                k += len(tok)
            self.play(LaggedStart(*anims, lag_ratio=0.08), run_time=vo.left(0.8))
            self.remove(*ghosts)
            self.add(row)
        self.row = row
        self.play(FadeOut(VGroup(head, a, b, c, joined, m)), row.animate.move_to(UP * 0.5), run_time=0.8)

    # -- 3. FRIGID: masked diffusion ----------------------------------------------------------------
    def frigid(self):
        head_in = self.retitle("FRIGID: writing by unmasking")
        head = self.head
        row = self.row
        rng = np.random.default_rng(11)
        with self.narrate("FRIGID, from Connor Coley's group at MIT, writes these tokens in an unusual order.",
                          spoken="FRIGID, from Connor Coley's group at M I T, writes these tokens in an unusual order.") as vo:
            self.play(head_in, run_time=vo.left(0.5))
        form = boxed(formula_text(), GREY, pad=0.12).move_to([-4.4, -1.9, 0])
        bits = np.flatnonzero(self.pred_bits)
        bits_lab = VGroup(T("active fingerprint bits", 20, PURPLE),
                          M("{" + ", ".join(str(b) for b in bits[:5]) + ", …}", 20, PURPLE)).arrange(DOWN, buff=0.08)
        bits_box = boxed(bits_lab, PURPLE, pad=0.14).move_to([2.6, -1.9, 0])
        length = T("length ≈ 10 tokens", 20, GREY).next_to(form, DOWN, buff=0.2)
        with self.narrate("It starts from a row of blanks, called mask tokens. A small side model guesses the "
                          "length from the formula.") as vo:
            self.play(LaggedStart(*[set_slot(row, i, MASK) for i in range(10)], lag_ratio=0.06), run_time=vo.left(0.4))
            self.play(FadeIn(form), run_time=vo.left(0.3))
            self.play(FadeIn(length, shift=0.1 * DOWN), Indicate(row, color=GREY, scale_factor=1.03), run_time=vo.left())
        net = T("12-layer transformer", 20, PURPLE).move_to([0, -0.55, 0])
        lines = VGroup(*[Line(src.get_top(), s.get_bottom(), color=PURPLE, stroke_width=1.5, stroke_opacity=0.35)
                         for src in (form, bits_box) for s in row])
        masked = list(range(10))

        def conf_bars(chosen):
            hs = {i: rng.uniform(0.15, 0.7) for i in masked}
            hs[chosen] = 0.95
            return VGroup(*[Rectangle(width=0.55, height=1.1 * hs[i], stroke_width=0,
                                      fill_color=YELLOW if i == chosen else PURPLE, fill_opacity=0.8)
                            .next_to(row[i], UP, buff=0.12) for i in masked])

        with self.narrate("At each step, a twelve-layer transformer reads the row, the formula and the active "
                          "fingerprint bits, and guesses every blank.") as vo:
            self.play(FadeOut(length), FadeIn(bits_box), FadeIn(net), run_time=vo.left(0.3))
            self.play(Create(lines, lag_ratio=0.02), run_time=vo.left(0.5))
            bars = conf_bars(UNMASK_ORDER[0])
            bars.set_color(PURPLE)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.05), run_time=vo.left())
        conf = T("confidence of each guess", 20, PURPLE).next_to(row, UP, buff=1.35).align_to(row, LEFT)

        def step(k, t_bars, t_reveal):
            nonlocal bars
            i = UNMASK_ORDER[k]
            new = conf_bars(i)
            self.play(Transform(bars, new), run_time=t_bars)
            j = masked.index(i)
            gone = bars[j]
            self.play(set_slot(row, i, SAFE_D[i], YELLOW), FadeOut(gone, shift=0.2 * DOWN), run_time=t_reveal)
            bars.remove(gone)
            masked.remove(i)
            return i

        with self.narrate("It commits to the guess it is surest of, with a little randomness, and looks again.") as vo:
            self.play(FadeIn(conf), run_time=0.4)
            i = step(0, vo.left(0.3), vo.left(0.6))
            self.play(set_slot(row, i, SAFE_D[i]), run_time=vo.left())
        with self.narrate("Blank by blank, a molecule condenses out of the noise.") as vo:
            for k in range(1, 10):
                t = vo.left(1 / (10 - k + 1.5))
                step(k, t * 0.4, t * 0.6)
            self.play(*[set_slot(row, i, SAFE_D[i]) for i in range(10)], FadeOut(conf), run_time=0.4)
        card = term_card("masked diffusion language model",
                         "write by repeatedly filling in the blank you are surest of;\n"
                         "train by hiding random tokens of real molecules and predicting them",
                         color=PURPLE, width=7.2).move_to(UP * 2.15)
        with self.narrate("This is a masked diffusion language model. It trains by hiding random tokens of real "
                          "molecules and filling them back in.") as vo:
            self.play(FadeOut(net), FadeIn(card, shift=0.2 * DOWN), run_time=vo.left(0.3))
        self.wait(0.3)
        self.play(FadeOut(VGroup(card, form, bits_box, lines, row)), run_time=0.7)

        # scaling with corpus size (FRIGID v3 Table 13, NPLIB1, formula known, with refinement)
        rows = [(3.2e6, 5.25), (8e6, 8.91), (25.1e6, 10.38), (49.9e6, 12.09), (112.8e6, 13.43), (1.0e9, 14.16)]
        ax = Axes(x_range=(6, 9.3, 1), y_range=(0, 16, 5), x_length=7.5, y_length=3.6, tips=False,
                  axis_config={"color": GREY, "stroke_width": 2}).move_to(DOWN * 0.2 + RIGHT * 0.3)
        xt = VGroup(*[M(s, 18, GREY).next_to(ax.c2p(v, 0), DOWN, buff=0.15)
                      for v, s in ((6, "1M"), (7, "10M"), (8, "100M"), (9, "1B"))])
        yt = VGroup(*[M(f"{v}%", 18, GREY).next_to(ax.c2p(6, v), LEFT, buff=0.15) for v in (0, 5, 10, 15)])
        xl = T("structures in pretraining (no spectra)", 20, GREY).next_to(xt, DOWN, buff=0.15)
        yl = T("top-1, NPLIB1", 20, PURPLE).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        pts = [ax.c2p(np.log10(n), v) for n, v in rows]
        curve = VMobject(color=PURPLE, stroke_width=4).set_points_as_corners(pts)
        dots = VGroup(*[Dot(p, radius=0.07, color=PURPLE) for p in pts])
        l0 = M("5.25%", 20, PURPLE).next_to(dots[0], DOWN + RIGHT, buff=0.1)
        l1 = M("14.16%", 20, PURPLE).next_to(dots[-1], UP, buff=0.15)
        gpu = T("247M parameters, 2,778 A100 GPU-hours", 18, GREY).next_to(l1, UP, buff=0.1)
        with self.narrate("Needing no spectra, this half can scale. On NPLIB1, a natural-product benchmark, three "
                          "million training structures put the right answer first 5% of the time.",
                          spoken="Needing no spectra, this half can scale. On NPLIB1, a natural-product benchmark, three "
                          "million training structures put the right answer first five percent of the time.") as vo:
            self.play(self.retitle("FRIGID: more structures, better writing"), Create(ax), FadeIn(xt), FadeIn(yt),
                      FadeIn(xl), FadeIn(yl), run_time=vo.left(0.4))
            self.play(FadeIn(dots[0], scale=2), FadeIn(l0), run_time=vo.left(0.5))
        with self.narrate("A billion structures, with a bigger model: fourteen percent.") as vo:
            self.play(Create(curve), LaggedStart(*[FadeIn(d) for d in dots[1:]], lag_ratio=0.3), run_time=vo.left(0.8))
            self.play(FadeIn(l1), FadeIn(gpu), run_time=0.6)
        self.wait(0.4)
        self.play(FadeOut(VGroup(ax, xt, yt, xl, yl, curve, dots, l0, l1, gpu)), run_time=0.6)

    # -- 4. the pool and its ranking --------------------------------------------------------------
    def pool(self):
        row = self.row
        decoy = self.mol(DECOY, bond=0.36).move_to(UP * 1.0)
        row.move_to(DOWN * 1.6)
        with self.narrate("Decode our finished row, and we have a draft structure.") as vo:
            self.play(self.retitle("FRIGID: a pool of drafts"), FadeIn(row, shift=0.2 * UP), run_time=vo.left(0.3))
            self.morph_copy(row, decoy, run_time=vo.left())
        thumbs = VGroup(*[Molecule(smi, bond_length=0.17, coords=self.xy if smi == DECOY else None)
                          for smi, _, _ in POOL])
        for t in thumbs:
            if t.width > 2.1:
                t.scale_to_fit_width(2.1)
        thumbs.arrange(RIGHT, buff=0.45).move_to(UP * 1.2)
        di = [s for s, _, _ in POOL].index(DECOY)
        forms = VGroup(*[formula_text(f, 18, INK if ok else RED).next_to(t, DOWN, buff=0.3)
                         for t, (_, f, ok) in zip(thumbs, POOL)])
        for f in forms:
            f.set_y(forms[0].get_y())
        tans = [tanimoto_to(self.pred_bits, s) for s, _, _ in POOL]
        tlabs = VGroup(*[M(f"{t:.2f}", 20, PURPLE).next_to(f, DOWN, buff=0.2) for f, t in zip(forms, tans)])
        cap_f = T("formula", 18, GREY).next_to(forms, LEFT, buff=0.35)
        cap_t = T("Tanimoto to\npredicted FP", 16, PURPLE).next_to(tlabs, LEFT, buff=0.35)
        with self.narrate("Sample 128 drafts like this, and we have a pool.") as vo:
            self.play(FadeOut(row), ReplacementTransform(decoy, thumbs[di]), run_time=vo.left(0.4))
            others = [thumbs[k] for k in range(len(POOL)) if k != di]
            self.play(LaggedStart(*[FadeIn(t, shift=0.2 * UP) for t in others], lag_ratio=0.15), run_time=vo.left())
        with self.narrate("FRIGID ranks drafts with the right formula first, then by how well their fingerprints "
                          "match the predicted one.") as vo:
            self.play(FadeIn(forms), FadeIn(cap_f), run_time=vo.left(0.25))
            crosses = VGroup(*[Cross(thumbs[k], stroke_color=RED, stroke_width=4, scale_factor=0.6)
                               for k, (_, _, ok) in enumerate(POOL) if not ok])
            self.play(Create(crosses), run_time=vo.left(0.3))
            self.play(FadeIn(tlabs), FadeIn(cap_t), run_time=vo.left(0.4))
            good = sorted([k for k, (_, _, ok) in enumerate(POOL) if ok], key=lambda k: -tans[k])
            ranks = VGroup(*[T(f"#{r + 1}", 26, YELLOW, weight="MEDIUM").next_to(tlabs[k], DOWN, buff=0.2)
                             for r, k in enumerate(good)])
            self.play(LaggedStart(*[FadeIn(r, scale=1.5) for r in ranks], lag_ratio=0.3), run_time=vo.left())
        self.pool_rank = good
        self.wait(0.3)
        self.play(FadeOut(VGroup(*[thumbs[k] for k in range(len(POOL)) if k != di], forms, tlabs, cap_f, cap_t,
                                 crosses, ranks)), run_time=0.6)
        self.decoy = thumbs[di]

    # -- 5. ICEBERG-guided refinement -------------------------------------------------------------
    def refine(self):
        head_in = self.retitle("Checking a draft with a forward model")
        head = self.head
        draft = self.mol(DECOY, bond=0.33).move_to([-3.6, 1.3, 0])
        row = token_row(SAFE_D).move_to(DOWN * 3.0)
        with self.narrate("Is a draft right? FRIGID asks a forward model.") as vo:
            self.play(head_in, self.decoy.animate.become(draft), run_time=vo.left(0.4))
            self.play(FadeIn(row, shift=0.2 * UP), run_time=vo.left())
        self.remove(self.decoy)
        self.add(draft)
        x_range = (80, 200, 20)
        obs = SpectrumPlot(self.obs_mz, self.obs_int, x_range=x_range, width=5.6, height=1.45,
                           axis_labels=False, tick_labels=False).move_to([3.3, 1.75, 0])
        sim = SpectrumPlot([m for m, _, _ in DECOY_SIM], [i for _, i, _ in DECOY_SIM], x_range=x_range, width=5.6,
                           height=1.45, mirror=True, color=PURPLE, axis_labels=False, tick_labels=False)
        sim.shift(obs.axes.c2p(80, 0) - sim.axes.c2p(80, 0))
        obs_lab = T("measured", 20, BLUE).next_to(obs, UP, buff=0.08).align_to(obs, LEFT)
        sim_lab = T("ICEBERG's prediction", 20, PURPLE).next_to(sim, DOWN, buff=0.08).align_to(sim, RIGHT)
        ice = chip("ICEBERG", PURPLE, 22).next_to(draft, DOWN, buff=0.35)
        a = arrow(ice.get_right(), sim.axes.c2p(80, 0) + DOWN * 0.6, PURPLE)
        foot = note("Toy illustration: a real measured spectrum; the predicted peaks are exact masses of simple "
                    "fragments, matched at 20 ppm")
        with self.narrate("ICEBERG, from part four, predicts the spectrum this draft should give, laid under the "
                          "measured one.") as vo:
            self.play(FadeIn(ice), Create(obs.axes), obs.grow(), FadeIn(obs_lab), run_time=vo.left(0.4))
            self.play(GrowArrow(a), Create(sim.axes), sim.grow(), FadeIn(sim_lab), FadeIn(foot), run_time=vo.left())
        good = [k for k, (_, _, ok) in enumerate(DECOY_SIM) if ok]
        bad = [k for k, (_, _, ok) in enumerate(DECOY_SIM) if not ok]
        tags = VGroup(*[M(f"{DECOY_SIM[k][0]:.2f}", 17, RED).next_to(sim.peaks[k], DOWN, buff=0.08) for k in bad])
        with self.narrate("Predicted peaks the instrument also saw are supported. Peaks it never saw are "
                          "hallucinations.") as vo:
            self.play(*[sim.peaks[k].animate.set_color(BLUE) for k in good], run_time=vo.left(0.35))
            self.play(*[sim.peaks[k].animate.set_color(RED) for k in bad], FadeIn(tags), run_time=vo.left(0.6))
        blamed = draft.fragment(range(10, 19))
        arcs = VGroup(*[CurvedArrow(sim.peaks[k].get_bottom() + DOWN * 0.35, draft.atom_pos(14) + DOWN * 0.3 + RIGHT * 0.2,
                                    color=RED, angle=-TAU / 8, stroke_width=2.5) for k in bad])
        with self.narrate("Each predicted peak comes from a fragment, so a hallucinated peak blames that "
                          "fragment's atoms.") as vo:
            self.play(FadeOut(ice), FadeOut(a), Create(arcs), run_time=vo.left(0.45))
            self.play(blamed.animate.set_color(RED), run_time=vo.left(0.8))
        with self.narrate("Tokens spelling those atoms are likely to be masked and refilled.") as vo:
            self.play(*[row[i][0].animate.set_stroke(RED, 3) for i in REMASK], FadeOut(arcs), run_time=vo.left(0.25))
            self.play(*[set_slot(row, i, MASK) for i in REMASK], run_time=vo.left(0.35))
            self.play(LaggedStart(*[set_slot(row, i, SAFE_T[i], YELLOW) for i in REMASK], lag_ratio=0.3),
                      run_time=vo.left())
        truth = self.mol(TRUTH, bond=0.33, color=GOLD).move_to(draft)
        new_sim = SpectrumPlot([m for m, _ in TRUTH_SIM], [i for _, i in TRUTH_SIM], x_range=x_range, width=5.6,
                               height=1.45, mirror=True, color=BLUE, axis_labels=False, tick_labels=False)
        new_sim.shift(obs.axes.c2p(80, 0) - new_sim.axes.c2p(80, 0))
        name = T("N-feruloyltyramine, the true molecule", 22, GOLD).next_to(truth, DOWN, buff=0.4)
        with self.narrate("This time the draft is the true structure, and every predicted peak lines up.") as vo:
            self.play(Transform(draft, truth), *[set_slot(row, i, SAFE_T[i]) for i in REMASK], run_time=vo.left(0.4))
            self.play(Transform(sim.peaks, new_sim.peaks), FadeOut(tags), FadeIn(name), run_time=vo.left())
        rounds = T("first drafts + 10 rounds", 28, PURPLE, weight="MEDIUM").move_to([3.3, -1.6, 0])
        with self.narrate("After its first drafts, FRIGID runs ten rounds of this. ICEBERG only picks what to "
                          "rewrite; the final ranking still uses the fingerprint.") as vo:
            self.play(FadeIn(rounds, scale=1.3), run_time=vo.left(0.4))
        self.wait(0.4)
        self.wipe(head)

        # what refinement buys (v3, NPLIB1, formula known; Tables 1, 3, 5)
        top1 = Bars([13.31, 14.16], ["base", "refined"], [PURPLE.interpolate(BG, 0.4), PURPLE], y_max=28,
                    height=3.0, fmt="{:.2f}%").move_to([-4.0, -0.7, 0])
        top10 = Bars([20.15, 25.27], ["base", "refined"], [PURPLE.interpolate(BG, 0.4), PURPLE], y_max=28,
                     height=3.0, fmt="{:.2f}%").move_to([0.0, -0.7, 0])
        diff = Bars([8.34, 13.33], ["DiffMS", "refined"], [GREY, GREY.interpolate(INK, 0.4)], y_max=28,
                    height=3.0, fmt="{:.2f}%").move_to([4.2, -0.7, 0])
        for b in (top1, top10, diff):
            b.align_to(top1, DOWN)
        t1 = T("FRIGID top-1", 22, INK).next_to(top1, UP, buff=0.25)
        t10 = T("FRIGID top-10", 22, INK).next_to(top10, UP, buff=0.25)
        td = T("DiffMS top-1", 22, INK).next_to(diff, UP, buff=0.25)
        top = max(t.get_y() for t in (t1, t10, td))
        for t in (t1, t10, td):
            t.set_y(top)
        d1 = M("+0.85", 24, YELLOW).next_to(top1.bars[1], RIGHT, buff=0.12).shift(UP * 0.2)
        d10 = M("+5.12", 24, YELLOW).next_to(top10.bars[1], RIGHT, buff=0.12).shift(UP * 0.2)
        dd = M("+4.99", 24, YELLOW).next_to(diff.bars[1], RIGHT, buff=0.12).shift(UP * 0.2)
        scope = note("NPLIB1, formula given. FRIGID: corrected (v3) encoder; DiffMS: its own. "
                     "Retuning refinement's settings: top-1 13.80-15.02%")
        with self.narrate("How much does it buy? On NPLIB1, under one point of top-1 accuracy, and about five "
                          "points of top-10.",
                          spoken="How much does it buy? On NPLIB1, under one point of top-1 accuracy, and about five "
                          "points of top-ten.") as vo:
            self.play(self.retitle("What refinement buys"), FadeIn(t1), top1.grow(), FadeIn(scope),
                      run_time=vo.left(0.35))
            self.play(FadeIn(d1), run_time=0.4)
            self.play(FadeIn(t10), top10.grow(), run_time=vo.left(0.6))
            self.play(FadeIn(d10), run_time=vo.left())
        with self.narrate("That top-1 gain is smaller than the spread from retuning refinement's own settings.") as vo:
            spread = SurroundingRectangle(scope, color=YELLOW, buff=0.06)
            self.play(Create(spread), run_time=vo.left(0.5))
        with self.narrate("On a weaker sampler, DiffMS, the same loop adds five points. A strong sampler already "
                          "proposes most of what refinement can reach.") as vo:
            self.play(FadeOut(spread), FadeIn(td), diff.grow(), run_time=vo.left(0.35))
            self.play(FadeIn(dd), run_time=vo.left(0.5))
        self.wait(0.5)
        self.wipe()

    # -- 6. results and the fingerprint inverter ---------------------------------------------------
    def inverter(self):
        head_in = self.retitle("Where the accuracy comes from")
        head = self.head
        np1 = Bars([8.34, 14.16], ["DiffMS", "FRIGID"], [GREY, PURPLE], y_max=20, height=3.2, bar_width=1.0,
                   fmt="{:.2f}%").move_to([-3.2, -0.3, 0])
        msg = Bars([2.30, 9.05], ["DiffMS", "FRIGID"], [GREY, PURPLE], y_max=20, height=3.2, bar_width=1.0,
                   fmt="{:.2f}%").move_to([3.2, -0.3, 0])
        msg.align_to(np1, DOWN)
        tn = T("NPLIB1", 26, INK).next_to(np1, UP, buff=0.3)
        tm = T("MassSpecGym", 26, INK).next_to(msg, UP, buff=0.3)
        tm.set_y(tn.get_y())
        sub_m = T("test molecules far from its training set", 18, GREY).next_to(tm, DOWN, buff=0.08)
        foot = note("Top-1 exact structure, formula given. FRIGID v3, Table 1; DiffMS keeps its own, older encoder")
        with self.narrate("The headline: FRIGID ranks the true structure first 14% of the time on NPLIB1.") as vo:
            self.play(head_in, FadeIn(tn), np1.grow(), FadeIn(foot), run_time=vo.left(0.6))
        with self.narrate("On MassSpecGym, whose test molecules are kept far from its training set, 9%. DiffMS got "
                          "2.3%.",
                          spoken="On MassSpecGym, whose test molecules are kept far from its training set, nine percent. "
                          "DiffMS got two point three.") as vo:
            self.play(FadeIn(tm), FadeIn(sub_m), msg.grow(), run_time=vo.left(0.7))
        nof = T("formula predicted, not given: 12.33%", 20, PURPLE).next_to(np1.labels, DOWN, buff=0.3)
        with self.narrate("With a predicted formula instead, NPLIB1 slips to about 12%.") as vo:
            self.play(FadeIn(nof, shift=0.1 * LEFT), run_time=vo.left(0.5))
        self.wait(0.4)
        self.wipe(head)

        bins = Bars([0.0, 0.06, 8.50, 63.05], ["0 – .25", ".25 – .5", ".5 – .75", ".75 – 1"],
                    [RED, RED, PURPLE, GOLD], y_max=70, height=3.6, bar_width=1.3, gap=0.7, fmt="{:g}%",
                    value_size=26, label_size=22).move_to(DOWN * 0.1)
        xl = T("how close the predicted fingerprint was to the truth (Tanimoto)", 22, GREY) \
            .next_to(bins.labels, DOWN, buff=0.25)
        yl = T("MassSpecGym, FRIGID top-1", 22, INK).next_to(bins, UP, buff=0.3)
        foot = note("FRIGID v3, Table 8 (formula given). NPLIB1 shows the same shape: 0 / 0 / 10.7 / 52.4%")
        with self.narrate("Now sort MassSpecGym spectra by how close the predicted fingerprint came to the truth.") as vo:
            self.play(FadeIn(yl), Create(bins.baseline), FadeIn(bins.labels), FadeIn(xl), FadeIn(foot),
                      run_time=vo.left(0.6))
        with self.narrate("Below a Tanimoto of 0.5, FRIGID essentially never recovers the answer. Above 0.75, it "
                          "ranks it first 63% of the time.",
                          spoken="Below a Tanimoto of point five, FRIGID essentially never recovers the answer. Above "
                          "point seven five, it ranks it first sixty-three percent of the time.") as vo:
            self.play(GrowFromEdge(bins.bars[0], DOWN), GrowFromEdge(bins.bars[1], DOWN), FadeIn(bins.values[0]),
                      FadeIn(bins.values[1]), run_time=vo.left(0.4))
            self.wait(vo.left(0.2))
            self.play(GrowFromEdge(bins.bars[2], DOWN), GrowFromEdge(bins.bars[3], DOWN), FadeIn(bins.values[2]),
                      FadeIn(bins.values[3]), run_time=vo.left(0.8))
        self.wait(0.5)
        with self.narrate("The decoder is a fingerprint inverter. Good fingerprint in, molecule out. Bad fingerprint, "
                          "and nothing downstream recovers.") as vo:
            box = SurroundingRectangle(VGroup(bins.bars[3], bins.values[3]), color=GOLD, buff=0.1)
            self.play(Create(box), run_time=vo.left(0.4))
            box2 = SurroundingRectangle(VGroup(bins.bars[0], bins.bars[1], bins.labels[0], bins.labels[1]),
                                        color=RED, buff=0.1)
            self.play(ReplacementTransform(box, box2), run_time=vo.left(0.6))
        self.wait(0.4)
        self.wipe()

    # -- 7. the v2 -> v3 correction ---------------------------------------------------------------
    def retraction(self):
        head_in = self.retitle("A correction worth telling")
        head = self.head
        chart = Bars([25.03, 18.29], ["NPLIB1", "MassSpecGym"], [RED, RED], y_max=30, height=3.4, bar_width=1.2,
                     gap=1.2, fmt="{:.2f}%").move_to([-3.4, -0.4, 0])
        ver = T("FRIGID v2 (July 2026)", 22, RED).next_to(chart, UP, buff=0.3)
        with self.narrate("A twist: an earlier version of the FRIGID paper reported 25% on NPLIB1 and 18% on "
                          "MassSpecGym.",
                          spoken="A twist: an earlier version of the FRIGID paper reported twenty-five percent on "
                          "NPLIB1, and eighteen percent on MassSpecGym.") as vo:
            self.play(head_in, FadeIn(ver), chart.grow(), run_time=vo.left(0.6))
        # the augmentation pool: neighbours of the test molecule feed the encoder
        test = Molecule(TRUTH, bond_length=0.17, color=GOLD).move_to([3.4, 0.6, 0])
        test_lab = T("a test molecule", 18, GOLD).next_to(test, UP, buff=0.12)
        neigh_smis = [POOL[1][0], POOL[4][0], POOL[0][0], POOL[3][0], DECOY]
        neigh = VGroup()
        for k, s in enumerate(neigh_smis):
            ang = PI + k * PI / (len(neigh_smis) - 1)
            m = Molecule(s, bond_length=0.13, color=GREY).move_to(test.get_center() + np.array([2.25 * np.cos(ang), 1.9 * (np.sin(ang) * 0.75 - 0.15), 0]))
            neigh.add(m)
        mist = chip("MIST encoder", PURPLE, 22).move_to([3.4, -2.6, 0])
        pulls = VGroup(*[Arrow(m.get_bottom(), mist.get_top(), buff=0.1, color=RED, stroke_width=2,
                               max_tip_length_to_length_ratio=0.08) for m in neigh])
        sims = T("simulated spectra\nof look-alikes", 18, RED).next_to(mist, RIGHT, buff=0.25)
        with self.narrate("Its MIST encoder had been trained on extra simulated spectra of PubChem molecules, chosen "
                          "because they resembled the test molecules. Not the test molecules: close relatives.") as vo:
            self.play(FadeIn(test), FadeIn(test_lab), run_time=vo.left(0.2))
            self.play(LaggedStart(*[FadeIn(m, scale=0.5) for m in neigh], lag_ratio=0.15), run_time=vo.left(0.35))
            self.play(FadeIn(mist), LaggedStart(*[GrowArrow(p) for p in pulls], lag_ratio=0.1), FadeIn(sims),
                      run_time=vo.left())
        ghosts = VGroup(*[DashedVMobject(Rectangle(width=b.width, height=b.height).move_to(b), num_dashes=30)
                          .set_stroke(RED, 2, opacity=0.6) for b in chart.bars])
        ver3 = T("FRIGID v3, retrained (October 2026)", 22, PURPLE).move_to(ver)
        with self.narrate("The authors disclosed it themselves, retrained without favouring look-alikes, and tried "
                          "to contact everyone using the old checkpoint. The numbers fell to 14 and 9.",
                          spoken="The authors disclosed it themselves, retrained without favouring look-alikes, and tried "
                          "to contact everyone using the old checkpoint. The numbers fell to fourteen, and nine.") as vo:
            self.play(FadeOut(VGroup(pulls, sims)), test.animate.set_opacity(0.5), neigh.animate.set_opacity(0.25),
                      run_time=vo.left(0.4))
            self.add(ghosts)
            self.play(chart.set_values([14.16, 9.05], colors=[PURPLE, PURPLE]), ReplacementTransform(ver, ver3),
                      run_time=vo.left())
        self.wait(0.5)
        self.play(FadeOut(VGroup(test, test_lab, neigh, mist)), run_time=0.5)
        worth = Bars([9.24, 0.84], ["v2 → v3\nencoder change", "the whole\nrefinement loop"], [RED, PURPLE],
                     y_max=12, height=3.0, bar_width=1.2, gap=1.2, fmt="+{:.2f}", label_size=20).move_to([3.4, -0.4, 0])
        worth.align_to(chart, DOWN)
        wt = T("top-1 points, MassSpecGym", 22, INK).next_to(worth, UP, buff=0.3).set_y(ver3.get_y())
        with self.narrate("Notice the size. On MassSpecGym, the encoder change was worth about nine points; the "
                          "whole refinement loop, under one.") as vo:
            self.play(FadeIn(wt), worth.grow(lag=0.4), run_time=vo.left(0.8))
        self.wait(0.6)
        self.wipe()

    # -- 8. MS-GPT ------------------------------------------------------------------------------
    def msgpt(self):
        head_in = self.retitle("MS-GPT: same recipe, a better question")
        head = self.head
        row = token_row([MASK] * 10).move_to(UP * 2.0)
        with self.narrate("MS-GPT, from Shanghai Jiao Tong University, keeps the recipe but writes left to right, "
                          "one token at a time.") as vo:
            self.play(head_in, FadeIn(row), run_time=vo.left(0.25))
            for i in range(10):
                self.play(set_slot(row, i, SAFE_T[i]), run_time=vo.left(1 / (10 - i + 0.5)))
        gpt = chip("GPT-2, warm-started from SAFE-GPT", PURPLE, 22)
        fpe = chip("fingerprint encoder", PURPLE, 20)
        fme = chip("formula encoder", PURPLE, 20)
        VGroup(fpe, fme).arrange(RIGHT, buff=0.6)
        stack = VGroup(gpt, VGroup(fpe, fme)).arrange(DOWN, buff=0.7).move_to(UP * 0.2)
        xa = VGroup(*[Arrow(c.get_top(), gpt.get_bottom(), buff=0.08, color=PURPLE, stroke_width=3,
                            max_tip_length_to_length_ratio=0.2) for c in (fpe, fme)])
        xa_lab = T("cross-attention", 18, PURPLE).next_to(xa, RIGHT, buff=0.15).shift(RIGHT * 0.8)
        params = T("150M parameters in all", 20, GREY).next_to(gpt, RIGHT, buff=0.3)
        with self.narrate("Its writer is GPT-2, warm-started from a model fluent in SAFE, reading the fingerprint "
                          "and formula through cross-attention.") as vo:
            self.play(FadeIn(gpt), FadeIn(params), run_time=vo.left(0.4))
            self.play(FadeIn(fpe), FadeIn(fme), LaggedStart(*[GrowArrow(a) for a in xa]), FadeIn(xa_lab),
                      run_time=vo.left())
        pre = T("pretrained: ~100 million structures with exact fingerprints", 20, TEAL)
        lora = T("then a small LoRA adapter, fit on MIST's noisy fingerprints of training spectra", 20, BLUE)
        notes = VGroup(pre, lora).arrange(DOWN, buff=0.18).move_to(DOWN * 2.4)
        with self.narrate("It is pretrained on about a hundred million molecules with exact fingerprints. Then a "
                          "small LoRA adapter teaches it MIST's noisy ones.") as vo:
            self.play(FadeIn(pre, shift=0.1 * UP), run_time=vo.left(0.45))
            self.play(FadeIn(lora, shift=0.1 * UP), run_time=vo.left(0.8))
        self.wait(0.3)
        self.wipe(head)

        # the query: a posterior and where to threshold it
        n = 80
        probs = np.sort(self.post)[::-1][:n]
        D = int(self.true_bits.sum())
        lo_k, hi_k = int(round(0.85 * D)), int(round(1.25 * D))
        x0, w, H = -4.6, 0.105, 3.0
        base_y = -1.6
        axis = Line([x0 - 0.1, base_y, 0], [x0 + n * w + 0.05, base_y, 0], color=GREY, stroke_width=2)
        yax = Line([x0 - 0.1, base_y, 0], [x0 - 0.1, base_y + H, 0], color=GREY, stroke_width=2)
        y1 = M("1", 18, GREY).next_to(yax.get_top(), LEFT, buff=0.1)
        y0 = M("0", 18, GREY).next_to(yax.get_bottom(), LEFT, buff=0.1)
        tracker = ValueTracker(0.75)

        def bars():
            t = tracker.get_value()
            return VGroup(*[Rectangle(width=w * 0.72, height=max(0.01, H * p), stroke_width=0,
                                      fill_color=PURPLE if p > t else DIM, fill_opacity=0.9)
                            .move_to([x0 + (k + 0.5) * w, base_y + H * p / 2, 0]) for k, p in enumerate(probs)])

        strip = always_redraw(bars)
        thr = always_redraw(lambda: DashedLine([x0 - 0.1, base_y + H * tracker.get_value(), 0],
                                               [x0 + n * w + 0.05, base_y + H * tracker.get_value(), 0],
                                               color=YELLOW, stroke_width=3))
        count = always_redraw(lambda: VGroup(
            T("active bits:", 24, INK), M(f"{int((probs > tracker.get_value()).sum())}", 28, YELLOW),
        ).arrange(RIGHT, buff=0.15).move_to([4.6, 1.6, 0]))
        cap = T("MIST's probability for each bit (most likely first)", 20, PURPLE).next_to(axis, DOWN, buff=0.2)
        with self.narrate("Its key idea is the question it asks. MIST gives a probability for each bit. Where do you "
                          "draw the line?") as vo:
            self.play(FadeIn(VGroup(axis, yax, y1, y0, cap)), FadeIn(strip), run_time=vo.left(0.5))
            self.play(Create(thr), FadeIn(count), run_time=vo.left())
        with self.narrate("A high line gives a sparse fingerprint. A low line gives a dense one.") as vo:
            self.play(tracker.animate.set_value(0.08), run_time=vo.left(0.55), rate_func=smooth)
            self.play(tracker.animate.set_value(0.5), run_time=vo.left(), rate_func=smooth)
        band = Rectangle(width=(hi_k - lo_k) * w, height=H + 0.2, stroke_width=0, fill_color=YELLOW,
                         fill_opacity=0.12).move_to([x0 + (lo_k + hi_k) / 2 * w, base_y + (H + 0.2) / 2, 0])
        band_lab = T("0.85× to 1.25× the average\ntrue bit count (set per benchmark)", 20, YELLOW).next_to(band, UP, buff=0.1) \
            .shift(RIGHT * 0.8)
        t_hi, t_lo = (probs[lo_k - 1] + probs[lo_k]) / 2, (probs[hi_k - 1] + probs[hi_k]) / 2
        samples = T("20 thresholds × 5 samples = 100 drafts", 22, INK).move_to([4.3, 0.7, 0])
        with self.narrate("MS-GPT sweeps twenty thresholds across a band of plausible bit counts, and samples five "
                          "molecules at each.") as vo:
            self.play(tracker.animate.set_value(t_hi), run_time=vo.left(0.2))
            self.play(FadeIn(band), FadeIn(band_lab), run_time=vo.left(0.2))
            self.play(tracker.animate.set_value(t_lo), run_time=vo.left(0.5), rate_func=there_and_back_with_pause)
            self.play(FadeIn(samples, shift=0.1 * UP), run_time=vo.left())
        self.wait(0.3)
        strip.clear_updaters()
        thr.clear_updaters()
        count.clear_updaters()
        self.wipe(head)

        # voting
        vote_smis = [POOL[0][0], TRUTH, DECOY, POOL[4][0]]
        oks = [False, True, True, True]
        counts = [34, 22, 9, 5]
        vb = Bars(counts, None, [GREY, MSGPT, MSGPT, MSGPT], y_max=36, height=2.2, bar_width=1.0,
                  gap=1.6, fmt="{:g}×", value_size=22).move_to(UP * 1.1)
        thumbs = VGroup(*[Molecule(s, bond_length=0.12, color=GOLD if s == TRUTH else INK).scale_to_fit_width(1.9).next_to(vb.baseline, DOWN, buff=0.3)
                          .set_x(x + vb.get_x()) for s, x in zip(vote_smis, vb.xs)])
        marks = VGroup(*[T("formula ✓" if ok else "formula ✗", 18, GREEN if ok else RED).next_to(t, DOWN, buff=0.15)
                         for t, ok in zip(thumbs, oks)])
        for mk in marks:
            mk.set_y(marks[0].get_y())
        vt = T("times each structure was written, out of 100", 20, GREY).next_to(vb, UP, buff=0.25)
        with self.narrate("Then the drafts vote: right formula first, then the structure written most often.") as vo:
            self.play(FadeIn(vt), vb.grow(), FadeIn(thumbs), run_time=vo.left(0.45))
            self.play(FadeIn(marks), thumbs[0].animate.set_opacity(0.3), vb.bars[0].animate.set_opacity(0.3),
                      run_time=vo.left(0.5))
            win = SurroundingRectangle(VGroup(vb.bars[1], vb.values[1], thumbs[1], marks[1]), color=YELLOW, buff=0.12)
            self.play(Create(win), run_time=vo.left())
        self.wait(0.3)
        self.wipe(head)

        # results, with the same honest encoders (MS-GPT v2 Table 1; FRIGID v3 Table 1)
        cols = [PURPLE, MSGPT]
        np1 = Bars([14.16, 17.09], ["FRIGID", "MS-GPT"], cols, y_max=20, height=3.0, bar_width=1.0,
                   fmt="{:.2f}%").move_to([-3.2, 0.0, 0])
        msg = Bars([9.05, 10.22], ["FRIGID", "MS-GPT"], cols, y_max=20, height=3.0, bar_width=1.0,
                   fmt="{:.2f}%").move_to([3.2, 0.0, 0])
        msg.align_to(np1, DOWN)
        tn = T("NPLIB1", 26, INK).next_to(np1, UP, buff=0.3)
        tm = T("MassSpecGym", 26, INK).next_to(msg, UP, buff=0.3).set_y(tn.get_y())
        foot = note("Top-1, formula given, same corrected MIST encoders. Top-10: NPLIB1 25.27 vs 27.59; "
                        "MassSpecGym 12.23 vs 13.21")
        with self.narrate("With the same honest encoder, MS-GPT beats FRIGID by one to three points: 17% top-1 on "
                          "NPLIB1, 10.2% on MassSpecGym.",
                          spoken="With the same honest encoder, MS-GPT beats FRIGID by one to three points: seventeen "
                          "percent top-1 on NPLIB1, ten point two on MassSpecGym.") as vo:
            self.play(FadeIn(tn), FadeIn(tm), np1.grow(), msg.grow(), FadeIn(foot), run_time=vo.left(0.7))
        self.wait(0.3)
        self.wipe(head)

        # reach
        def hbar(frac, color, width=7.0):
            bg = Rectangle(width=width, height=0.42, stroke_color=DIM, stroke_width=1.5)
            fg = Rectangle(width=max(0.02, width * frac), height=0.42, stroke_width=0, fill_color=color,
                           fill_opacity=0.85).align_to(bg, LEFT)
            return VGroup(bg, fg)

        r100 = hbar(0.1449, GOLD)
        r1k = hbar(0.1877, GOLD)
        lab100 = T("truth anywhere in 100 drafts", 20, INK)
        lab1k = T("in 1,000 drafts", 20, INK)
        v100, v1k = M("14.5%", 22, GOLD), M("18.8%", 22, GOLD)
        reach = VGroup(VGroup(lab100, r100, v100).arrange(RIGHT, buff=0.3),
                       VGroup(lab1k, r1k, v1k).arrange(RIGHT, buff=0.3)).arrange(DOWN, buff=0.35, aligned_edge=RIGHT)
        reach.move_to(UP * 1.4)
        rt = T("MassSpecGym: is the truth even written?", 24, INK).next_to(reach, UP, buff=0.35)
        with self.narrate("But look at reach. On MassSpecGym, the truth appears anywhere among 100 drafts only "
                          "14.5% of the time; among 1,000, 18.8%.",
                          spoken="But look at reach. On MassSpecGym, the truth appears anywhere among a hundred drafts "
                          "only fourteen and a half percent of the time. Among a thousand, eighteen point eight.") as vo:
            self.play(FadeIn(rt), FadeIn(lab100), Create(r100[0]), GrowFromEdge(r100[1], LEFT), FadeIn(v100),
                      run_time=vo.left(0.55))
            self.play(FadeIn(lab1k), Create(r1k[0]), GrowFromEdge(r1k[1], LEFT), FadeIn(v1k), run_time=vo.left(0.8))
        W = 11.0
        low = Rectangle(width=W * 0.612, height=0.6, stroke_width=0, fill_color=RED, fill_opacity=0.8)
        rest = Rectangle(width=W * 0.388, height=0.6, stroke_width=0, fill_color=PURPLE, fill_opacity=0.8)
        split = VGroup(low, rest).arrange(RIGHT, buff=0.04).move_to(DOWN * 1.5)
        low_lab = T("61%: fingerprint far off, ~0% recovered", 20, RED).next_to(low, DOWN, buff=0.2) \
            .align_to(low, LEFT)
        rest_lab = T("39%: almost every hit", 20, PURPLE).next_to(rest, DOWN, buff=0.2) \
            .align_to(rest, RIGHT)
        st = T("MassSpecGym spectra", 20, GREY).next_to(split, UP, buff=0.15).align_to(split, LEFT)
        with self.narrate("For 61% of spectra, the predicted fingerprint is so far off that recovery is essentially "
                          "zero. More samples cannot fix a wrong question.",
                          spoken="For sixty-one percent of spectra, the predicted fingerprint is so far off that recovery "
                          "is essentially zero. More samples cannot fix a wrong question.") as vo:
            self.play(FadeIn(st), GrowFromEdge(low, LEFT), FadeIn(low_lab), run_time=vo.left(0.4))
            self.play(GrowFromEdge(rest, LEFT), FadeIn(rest_lab), run_time=vo.left(0.6))
        self.wait(0.4)
        self.wipe(head)

        enc = Bars([24.81, 10.22], ["old, leaky\nencoder", "corrected\nencoder"], [RED, MSGPT], y_max=30, height=3.4,
                   bar_width=1.3, gap=1.6, fmt="{:.2f}%").move_to(DOWN * 0.2)
        et = T("MS-GPT top-1 on MassSpecGym, by encoder", 22, INK).next_to(enc, UP, buff=0.35)
        with self.narrate("MS-GPT's first version used the same leaky encoder: 24.8% on MassSpecGym, against 10.2% "
                          "on the corrected one.",
                          spoken="MS-GPT's first version used the same leaky encoder: twenty-four point eight percent on "
                          "MassSpecGym, against ten point two on the corrected one.") as vo:
            self.play(FadeIn(et), Create(enc.baseline), FadeIn(enc.labels), run_time=vo.left(0.25))
            self.play(GrowFromEdge(enc.bars[0], DOWN), FadeIn(enc.values[0]), run_time=vo.left(0.4))
            self.play(GrowFromEdge(enc.bars[1], DOWN), FadeIn(enc.values[1]), run_time=vo.left())
        self.wait(0.4)
        self.wipe()

    # -- 9. close ---------------------------------------------------------------------------------
    def close(self):
        y = 0.6
        spec = SpectrumPlot(self.obs_mz, self.obs_int, x_range=(80, 200, 40), width=2.3, height=1.2,
                            axis_labels=False, tick_labels=False).move_to([-5.3, y, 0])
        mist = chip("MIST", PURPLE, 26).move_to([-3.25, y, 0])
        fp = bit_image(None, PURPLE, size=1.6, probs=self.post).move_to([-1.0, y, 0])
        dec = chip("decoder", PURPLE, 26).move_to([1.35, y, 0])
        out = self.mol(TRUTH, bond=0.19).move_to([4.75, y, 0])
        arrows = VGroup(arrow(spec.get_right(), mist.get_left()), arrow(mist.get_right(), fp.get_left()),
                        arrow(fp.get_right(), dec.get_left()), arrow(dec.get_right(), out.get_left()))
        pipe = Group(spec, mist, fp, dec, out, arrows)
        with self.narrate("So both stories end in the same place. The decoders work. The bottleneck is the "
                          "fingerprint: reading the spectrum.") as vo:
            self.play(FadeIn(pipe), run_time=1.0)
            self.play(Indicate(dec, color=GREEN, scale_factor=1.15), Indicate(out, color=GREEN), run_time=vo.left(0.45))
            neck = SurroundingRectangle(Group(spec, mist, fp), color=YELLOW, buff=0.25)
            neck_lab = T("the bottleneck: reading the spectrum", 26, YELLOW).next_to(neck, DOWN, buff=0.3)
            self.play(Create(neck), FadeIn(neck_lab), VGroup(dec, out, arrows[2:]).animate.set_opacity(0.35),
                      run_time=vo.left(0.7))
        c3 = T("for C3, a writer helps only if the spectrum is read well", 28, GOLD).move_to([0, -2.0, 0])
        with self.narrate("For the competition's C3 molecules, that is sobering: a writer helps only when the "
                          "spectrum is read well enough to point near the truth.") as vo:
            self.play(FadeIn(c3, shift=0.2 * UP), run_time=vo.left(0.3))
        nxt = VGroup(T("Part 7", 28, GREY), T("writing our own candidates, checked against the spectrum", 32, INK)) \
            .arrange(DOWN, buff=0.25)
        with self.narrate("In the last part, we will see how this project writes candidates of its own, and checks "
                          "them against the spectrum.") as vo:
            self.play(FadeOut(Group(pipe, neck, neck_lab, c3)), run_time=1.0)
            self.play(FadeIn(nxt, shift=0.2 * UP), run_time=1.0)
            self.wait(max(0.1, vo.left() - 0.8))
            self.play(FadeOut(nxt), run_time=0.8)
        self.wait(0.3)
