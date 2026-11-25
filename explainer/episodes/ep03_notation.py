"""Part 3: Writing molecules down.

Graph -> skeletal formula -> SMILES (walk, many spellings, canonical) -> the MassSpecGym spelling leak ->
InChI / InChIKey -> stereo and tautomers (the metric key) -> isomers -> Morgan fingerprints and Tanimoto ->
MCES and honest splits -> natural products and Murcko scaffolds.

Every structure, key, fingerprint bit and Tanimoto shown here is computed live with RDKit, so the picture and
the chemistry cannot drift apart. Leak numbers: docs/papers/massspecgym-wild.md (Table 3). 901 rivals:
docs/toys.md. MCES split: docs/papers/massspecgym.md.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import Descriptors, rdDepictor, rdMolDescriptors  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator as rfg  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from lib.mol import CAFFEINE, Molecule  # noqa: E402
from lib.spectrum import CAFFEINE_CE_SERIES, SpectrumPlot, load_msg  # noqa: E402
from lib.style import (  # noqa: E402
    BG, BLUE, DIM, ELEMENT, GOLD, GREEN, GREY, INK, PURPLE, RED, TEAL, YELLOW,
    M, T, chip, footnote, heading, term_card, title_card,
)
from lib.voice import VoiceScene  # noqa: E402

rdDepictor.SetPreferCoordGen(True)

# --- chemistry, computed once ------------------------------------------------------------------------------
CAF = Chem.MolFromSmiles(CAFFEINE)
PUBCHEM_CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"  # PubChem's spelling; parses to caffeine
assert Chem.MolToSmiles(Chem.MolFromSmiles(PUBCHEM_CAFFEINE)) == Chem.MolToSmiles(CAF) == CAFFEINE

# Six real C8H10N4O2 isomers of caffeine, RDKit-canonical, as MassSpecGym's decoys were; the truth keeps
# its source spelling. (Illustration of the format difference, not a real MassSpecGym candidate list.)
DECOYS = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in [
    "CCn1c(=O)[nH]c2ncn(C)c2c1=O", "CCn1c(=O)c2[nH]cnc2n(C)c1=O", "CCn1cnc2c1c(=O)[nH]c(=O)n2C",
    "Cc1nc2c(c(=O)[nH]c(=O)n2C)n1C", "CCCn1c(=O)[nH]c2nc[nH]c2c1=O", "Cc1nc2[nH]c(=O)n(C)c(=O)c2n1C",
]]
TRUTH_ROW = 3
CANDIDATES = DECOYS[:TRUTH_ROW] + [PUBCHEM_CAFFEINE] + DECOYS[TRUTH_ROW:]
assert all(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) == "C8H10N4O2" for s in CANDIDATES)

RANDOM_SPELLINGS = list(Chem.MolToRandomSmilesVect(CAF, 200, randomSeed=0))
N_DISTINCT = len(set(RANDOM_SPELLINGS))  # 184
SHOWN_SPELLINGS = [s for s in dict.fromkeys(RANDOM_SPELLINGS) if s != CAFFEINE][:5]

CAF_KEY = Chem.MolToInchiKey(CAF)
CAF_INCHI = Chem.MolToInchi(CAF)
assert CAF_KEY == "RYYVLZVUVIJVGH-UHFFFAOYSA-N"

_TAUT = rdMolStandardize.TautomerEnumerator()


def std_key14(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def metric_key(smiles: str) -> str:
    """The competition's key, as in casmi.chem.metric_key: stereo removed, canonical tautomer, InChIKey-14."""
    m = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14]


ACETONE, ENOL = "CC(=O)C", "C=C(O)C"  # same atom order: C0 C1 O2 C3
assert std_key14(ACETONE) != std_key14(ENOL) and metric_key(ACETONE) == metric_key(ENOL) == std_key14(ACETONE)

L_ALA = "C[C@@H](C(=O)O)N"
L_KEY, D_KEY = Chem.MolToInchiKey(Chem.MolFromSmiles(L_ALA)), Chem.MolToInchiKey(Chem.MolFromSmiles("C[C@H](C(=O)O)N"))
assert L_KEY[:14] == D_KEY[:14] and L_KEY != D_KEY

XANTHINES = {  # caffeine minus one methyl each; all C7H8N4O2
    "theobromine": "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "theophylline": "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
    "paraxanthine": "Cn1cnc2c1c(=O)n(C)c(=O)[nH]2",
}
# the caffeine bond (N, CH3) each one lacks: N1-methyl, N7-methyl, N3-methyl
MISSING_METHYL = {"theobromine": (1, 0), "theophylline": (8, 9), "paraxanthine": (10, 11)}
XAN_MASS = Descriptors.ExactMolWt(Chem.MolFromSmiles(XANTHINES["theobromine"]))

MORGAN = rfg.GetMorganGenerator(radius=2, fpSize=2048)


def morgan(smiles: str, info: bool = False):
    ao = rfg.AdditionalOutput()
    ao.AllocateBitInfoMap()
    fp = MORGAN.GetFingerprint(Chem.MolFromSmiles(smiles), additionalOutput=ao)
    return (fp, ao.GetBitInfoMap()) if info else fp


CAF_FP, CAF_BITINFO = morgan(CAFFEINE, info=True)
CAF_BITS = set(CAF_FP.GetOnBits())
TANI = {k: DataStructs.TanimotoSimilarity(CAF_FP, morgan(s)) for k, s in XANTHINES.items()}
FOCUS_ATOM = 1  # caffeine's N1, between the two carbonyls


def env_bit(atom: int, radius: int) -> int:
    return next(b for b, envs in CAF_BITINFO.items() if (atom, radius) in envs)


ISOQUERCITRIN = "OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O"

# --- drawing helpers ---------------------------------------------------------------------------------------


def smiles_color(ch: str):
    if ch in "Nn":
        return ELEMENT["N"]
    if ch in "Oo":
        return ELEMENT["O"]
    if ch.isdigit():
        return YELLOW
    if ch in "()=[]":
        return GREY
    return INK


def smiles_text(s: str, size: float = 30, colored: bool = True) -> Text:
    t = M(s, size)
    assert len(t) == len(s), (s, len(t))
    if colored:
        for ch, g in zip(s, t):
            g.set_color(smiles_color(ch))
    return t


def settle(scene: Scene, group: Mobject) -> None:
    """After per-part Replacement transforms, own the parts through their group again."""
    scene.remove(*group.get_family())
    scene.add(group)


def graph_view(mol: Molecule, node_r: float = 0.21, h_len: float = 0.62):
    """Caffeine as a literal graph: every atom (hydrogens too) a circled node, every bond an edge.
    Heavy-atom positions come from `mol`, so the graph collapses onto its skeletal formula."""
    rd = mol.rdmol
    pos = [mol.atom_pos(i) for i in range(rd.GetNumAtoms())]
    nodes = VGroup()
    for a in rd.GetAtoms():
        col = ELEMENT[a.GetSymbol()]
        circ = Circle(radius=node_r, stroke_color=col, stroke_width=2, fill_color=BG, fill_opacity=1)
        nodes.add(VGroup(circ, T(a.GetSymbol(), 24, col)).move_to(pos[a.GetIdx()]))
    edges = VGroup()
    for b in rd.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        u = (pos[j] - pos[i]) / np.linalg.norm(pos[j] - pos[i])
        n = np.array([-u[1], u[0], 0.0])
        p, q = pos[i] + u * node_r, pos[j] - u * node_r
        offs = [0.0] if b.GetBondTypeAsDouble() == 1 else [-0.055, 0.055]
        edges.add(VGroup(*[Line(p + o * n, q + o * n, stroke_width=3, color=INK) for o in offs]))
    h_nodes, h_edges, h_owner = VGroup(), VGroup(), []
    spread = {1: [0], 2: [-35, 35], 3: [-62, 0, 62]}
    for a in rd.GetAtoms():
        k = a.GetTotalNumHs()
        if not k:
            continue
        i = a.GetIdx()
        out = pos[i] - np.mean([pos[n.GetIdx()] for n in a.GetNeighbors()], axis=0)
        out /= np.linalg.norm(out)
        for ang in spread[k]:
            d = rotate_vector(out, ang * DEGREES)
            hp = pos[i] + d * h_len
            h_nodes.add(VGroup(
                Circle(radius=0.15, stroke_color=GREY, stroke_width=1.5, fill_color=BG, fill_opacity=1),
                T("H", 18, GREY)).move_to(hp))
            h_edges.add(Line(pos[i] + d * node_r, hp - d * 0.15, stroke_width=2.5, color=GREY))
            h_owner.append(i)
    return nodes, edges, h_nodes, h_edges, h_owner


def alanine_drawing(mirror: bool = False, scale: float = 1.15) -> VGroup:
    """L-alanine with its stereo bond as RDKit wedges it (H on a hashed bond); mirror=True reflects the
    coordinates, which is D-alanine. Labels are never mirrored."""
    m = Chem.AddHs(Chem.MolFromSmiles(L_ALA), onlyOnAtoms=(1,))
    rdDepictor.Compute2DCoords(m)
    Chem.WedgeMolBonds(m, m.GetConformer())
    xy = m.GetConformer().GetPositions()[:, :2] * scale
    xy -= xy.mean(axis=0)
    if mirror:
        xy[:, 0] *= -1
    P = [np.array([x, y, 0.0]) for x, y in xy]
    text = {0: "CH3", 3: "O", 4: "OH", 5: "NH2", 6: "H"}
    labels = {}
    for i, s in text.items():
        atom = m.GetAtomWithIdx(i)
        nbr = P[atom.GetNeighbors()[0].GetIdx()]
        flip = len(s) > 1 and nbr[0] > P[i][0] + 0.2  # bond leaves to the right: write H2N, NH2's mirror
        if flip:
            s = s[1:] + s[0]
        lab = T(s, 30, ELEMENT[atom.GetSymbol()])
        anchor = lab[-1] if flip else lab[0]
        lab.shift(P[i] - anchor.get_center())
        labels[i] = lab
    bonds = VGroup()
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        u = (P[j] - P[i]) / np.linalg.norm(P[j] - P[i])
        n = np.array([-u[1], u[0], 0.0])
        a = P[i] + (u * 0.3 if i in labels else 0)
        z = P[j] - (u * 0.3 if j in labels else 0)
        d = b.GetBondDir()
        if d == Chem.BondDir.BEGINWEDGE:
            bonds.add(Polygon(a, z + n * 0.11, z - n * 0.11, stroke_width=0, fill_color=INK, fill_opacity=1))
        elif d == Chem.BondDir.BEGINDASH:
            hashes = VGroup(*[
                Line(a + (z - a) * t + n * 0.11 * t, a + (z - a) * t - n * 0.11 * t, stroke_width=2.5, color=INK)
                for t in np.linspace(0.12, 1.0, 6)])
            bonds.add(hashes)
        elif b.GetBondTypeAsDouble() == 2:
            bonds.add(VGroup(*[Line(a + o * n, z + o * n, stroke_width=3.5, color=INK) for o in (-0.06, 0.06)]))
        else:
            bonds.add(Line(a, z, stroke_width=3.5, color=INK))
    return VGroup(bonds, VGroup(*labels.values()))


def key_text(key: str, size: float = 34, first=YELLOW, rest=GREY) -> Text:
    t = M(key, size)
    for k, g in enumerate(t):
        g.set_color(first if k < 14 else rest)
    return t


class Notation(VoiceScene):
    def construct(self):
        self.cold_open()
        self.graph_section()
        self.smiles_section()
        self.leak_section()
        self.inchi_section()
        self.stereo_section()
        self.tautomer_section()
        self.isomer_section()
        self.fingerprint_section()
        self.mces_section()
        self.scaffold_section()
        self.recap()

    # ------------------------------------------------------------------------------------------------------
    def candidate_list(self) -> VGroup:
        rows = VGroup()
        for k, s in enumerate(CANDIDATES):
            rows.add(VGroup(T(f"{k + 1}.", 26, GREY), smiles_text(s, 26, colored=False)).arrange(RIGHT, buff=0.3))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        return rows

    def cold_open(self):
        rows = self.candidate_list().move_to(LEFT * 2.3 + DOWN * 0.1)
        s = load_msg(CAFFEINE_CE_SERIES[45])
        plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 40), width=3.6, height=2.2).move_to(RIGHT * 4.4 + UP * 0.2)
        with self.narrate("Here are seven candidate molecules, written as text. One is the true structure behind a "
                          "measured spectrum.") as vo:
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.15), run_time=vo.left(0.55))
            self.play(Create(plot.axes), plot.grow(), run_time=vo.left(0.8))
        cross = VGroup(Line(plot.get_corner(UL), plot.get_corner(DR)), Line(plot.get_corner(DL), plot.get_corner(UR)))
        cross.set_stroke(RED, 6)
        blind = T("never shown to the model", 22, RED).next_to(plot, DOWN, buff=0.3)
        score = T("99.66% correct", 40, PURPLE, weight="MEDIUM").next_to(blind, DOWN, buff=0.45)
        with self.narrate("A model on a public benchmark never saw the spectrum, only lists like this, of up to 256 "
                          "candidates. It still picked the right one 99.66% of the time.",
                          spoken="A model on a public benchmark never saw the spectrum, only lists like this, of up "
                                 "to two hundred fifty six candidates. It still picked the right one ninety nine "
                                 "point six six percent of the time.") as vo:
            self.play(Create(cross), plot.animate.set_opacity(0.35), FadeIn(blind), run_time=vo.left(0.35))
            self.play(FadeIn(score, scale=1.2), run_time=vo.left(0.3))
        with self.narrate("How? The answer hides in how molecules are written down.") as vo:
            self.play(Circumscribe(rows, color=YELLOW, time_width=0.6), run_time=vo.left(0.6))
        self.play(FadeOut(rows), FadeOut(plot), FadeOut(cross), FadeOut(blind), FadeOut(score), run_time=0.7)
        card = title_card(3, "Writing molecules down")
        with self.narrate("Part three: writing molecules down.") as vo:
            self.play(FadeIn(card, shift=UP * 0.2), run_time=vo.left(0.5))
        self.wait(0.4)
        self.play(FadeOut(card), run_time=0.45)

    # ------------------------------------------------------------------------------------------------------
    def graph_section(self):
        head = heading("A molecule is a graph")
        caf = Molecule(CAFFEINE, bond_length=0.85).move_to(DOWN * 0.2)
        nodes, edges, h_nodes, h_edges, h_owner = graph_view(caf)
        with self.narrate("Chemists think of a molecule as a graph: atoms are the nodes, bonds are the edges. Here "
                          "is caffeine, every atom drawn.") as vo:
            self.play(FadeIn(head), run_time=0.6)
            self.play(LaggedStart(*[GrowFromCenter(n) for n in [*nodes, *h_nodes]], lag_ratio=0.04),
                      run_time=vo.left(0.45))
            self.play(LaggedStart(*[Create(e) for e in [*edges, *h_edges]], lag_ratio=0.04), run_time=vo.left(0.8))
        with self.narrate("Carbon makes four bonds, so the hydrogens can be inferred. Drop them.") as vo:
            self.wait(vo.left(0.45))
            self.play(*[VGroup(h, e).animate.move_to(caf.atom_pos(o)).scale(0.2).set_opacity(0)
                        for h, e, o in zip(h_nodes, h_edges, h_owner)], run_time=vo.left(0.8))
            self.remove(h_nodes, h_edges)
        hetero = [i for i in range(CAF.GetNumAtoms()) if caf.labeled[i]]
        carbons = [i for i in range(CAF.GetNumAtoms()) if not caf.labeled[i]]
        with self.narrate("Carbons go too: every unlabelled corner or line end is a carbon. This is the skeletal "
                          "formula.") as vo:
            self.play(*[nodes[i].animate.scale(0).set_opacity(0) for i in carbons],
                      *[FadeOut(nodes[i][0]) for i in hetero],
                      *[ReplacementTransform(nodes[i][1], caf.atoms[i]) for i in hetero],
                      *[ReplacementTransform(edges[k], caf.bonds[k]) for k in range(len(edges))],
                      run_time=vo.left(0.4))
            self.remove(nodes)
            settle(self, caf)
            card = term_card("skeletal formula", "carbons are corners, hydrogens implied", color=GREEN, width=5)
            card.to_corner(DR, buff=0.5)
            self.play(FadeIn(card), run_time=vo.left(0.4))
        self.wait(0.4)
        self.play(FadeOut(card), run_time=0.5)
        self.caf, self.head = caf, head

    # ------------------------------------------------------------------------------------------------------
    def smiles_section(self):
        caf = self.caf
        head = heading("SMILES: spell the graph")
        smi = smiles_text(CAFFEINE, 46).move_to(DOWN * 2.75)
        with self.narrate("To store, search, and feed molecules to language models, we want text. So walk through the "
                          "graph and spell what you pass. That is SMILES.") as vo:
            caf.generate_target()
            caf.target.move_to(UP * 0.55).scale(0.95)
            caf.target[0].set_color(DIM)  # the bonds: one animation, so the move and the dimming cannot fight
            self.play(Transform(self.head, head), MoveToTarget(caf), run_time=vo.left(0.5))
        pen = Dot(radius=0.1, color=YELLOW).move_to(caf.atom_pos(0))
        tags = {}

        def tag_for(atom: int, digit: str) -> Text:
            c = caf.get_center()
            d = caf.atom_pos(atom) - c
            d = d / np.linalg.norm(d)
            return T(digit, 26, YELLOW, weight="BOLD").move_to(caf.atom_pos(atom) + d * 0.45 + UP * 0.05)

        walk = [  # (char index, kind, atom (or ring bond), bond crossed (or ring digit))
            [(0, "atom", 0, None), (1, "atom", 1, (0, 1)), (2, "open", 1, "1"), (3, "atom", 2, (1, 2))],
            [(4, "push", 2, None), (5, "sym", None, None), (6, "atom", 3, (2, 3)), (7, "pop", 2, None),
             (8, "atom", 4, (2, 4))],
            [(9, "open", 4, "2"), (10, "atom", 5, (4, 5)), (11, "push", 5, None), (12, "atom", 6, (5, 6)),
             (13, "atom", 7, (6, 7)), (14, "atom", 8, (7, 8)), (15, "close", (8, 4), "2"), (16, "atom", 9, (8, 9)),
             (17, "pop", 5, None)],
            [(18, "atom", 10, (5, 10)), (19, "push", 10, None), (20, "atom", 11, (10, 11)), (21, "pop", 10, None),
             (22, "atom", 12, (10, 12)), (23, "close", (12, 1), "1"), (24, "sym", None, None),
             (25, "atom", 13, (12, 13))],
        ]
        lines = [
            ("Start at a methyl carbon: capital C. RDKit counts the next ring as aromatic, so its nitrogen is written "
             "lowercase. Leave a bookmark, the digit one, and step on."),
            "A branch, the double-bonded oxygen, goes in parentheses; then the main path carries on.",
            ("Bookmark two. The rest of the five-membered ring is a branch: n, c, n, and digit two closes it. "
             "A methyl hangs off."),
            "Back on the main path: a methylated nitrogen, a carbon, digit one closes the first ring, and a final oxygen.",
        ]
        first = True
        for seg, text in zip(walk, lines):
            with self.narrate(text) as vo:
                if first:
                    self.play(FadeIn(pen, scale=2), run_time=0.4)
                    first = False
                for n_left, (ci, kind, ref, extra) in zip(range(len(seg), 0, -1), seg):
                    rt = vo.left(0.92 / n_left) if n_left > 1 else vo.left(0.85)
                    rt = min(rt, 1.6)
                    anims = [FadeIn(smi[ci], shift=UP * 0.15)]
                    if kind == "atom":  # extra: the bond the pen crosses to reach this atom
                        anims.append(pen.animate.move_to(caf.atom_pos(ref)))
                        if extra is not None:
                            anims.append(caf.bond(*extra).animate.set_color(GREEN))
                        if caf.labeled[ref]:
                            anims.append(Indicate(caf.atoms[ref], color=YELLOW, scale_factor=1.25))
                    elif kind == "open":  # extra: the ring digit
                        tags[extra] = tag_for(ref, extra)
                        anims.append(FadeIn(tags[extra], scale=1.5))
                    elif kind == "close":
                        anims += [caf.bond(*ref).animate.set_color(GREEN),
                                  ShowPassingFlash(caf.bond(*ref).copy().set_color(YELLOW).set_stroke(width=9),
                                                   time_width=0.8),
                                  tags[extra].animate.set_opacity(0.0)]
                    elif kind == "pop":
                        anims.append(pen.animate.move_to(caf.atom_pos(ref)))
                    self.play(*anims, run_time=rt)
        self.play(FadeOut(pen), run_time=0.4)
        self.remove(*tags.values())
        card = term_card("SMILES", "a walk through the graph, written as a string", color=GREEN, width=5.5)
        card.to_corner(UR, buff=0.4).shift(DOWN * 0.5)
        with self.narrate("From the string alone, you can rebuild the graph exactly.") as vo:
            self.play(FadeIn(card), Indicate(smi, color=YELLOW, scale_factor=1.05), run_time=vo.left(0.6))
        self.play(FadeOut(card), run_time=0.4)

        # many spellings
        col = VGroup(*[smiles_text(s, 26) for s in SHOWN_SPELLINGS])
        col.arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(RIGHT * 2.6 + DOWN * 0.15)
        with self.narrate("But the walk could start anywhere and branch in any order: each choice, a different valid "
                          "string.") as vo:
            self.play(caf.animate.scale(0.8).move_to(LEFT * 3.9 + DOWN * 0.15),
                      smi.animate.scale(26 / 46).next_to(col, UP, buff=0.3, aligned_edge=LEFT),
                      run_time=vo.left(0.3))
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in col], lag_ratio=0.25), run_time=vo.left(0.9))
        count = T(f"200 random walks: {N_DISTINCT} different spellings", 24, GREY).next_to(col, DOWN, buff=0.35,
                                                                                        aligned_edge=LEFT)
        with self.narrate(f"All caffeine. Two hundred random walks gave {N_DISTINCT} different spellings.") as vo:
            arrows = VGroup(*[Arrow(caf.get_right(), r.get_left(), buff=0.25, color=DIM, stroke_width=2,
                                    max_tip_length_to_length_ratio=0.05) for r in [smi, *col]])
            self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.1), run_time=vo.left(0.5))
            self.play(FadeIn(count), run_time=vo.left(0.6))
        box = SurroundingRectangle(smi, color=YELLOW, buff=0.1)
        lab_rd = T("canonical (RDKit)", 22, YELLOW).next_to(box, UP, buff=0.12, aligned_edge=LEFT)
        with self.narrate("So toolkits pick one spelling by fixed rules: the canonical SMILES. RDKit's is the walk we "
                          "just took.") as vo:
            self.play(FadeOut(col), FadeOut(count), FadeOut(arrows), run_time=vo.left(0.25))
            self.play(Create(box), FadeIn(lab_rd), run_time=vo.left(0.5))
        pub = smiles_text(PUBCHEM_CAFFEINE, 26).next_to(smi, DOWN, buff=1.0, aligned_edge=LEFT)
        lab_pub = T("PubChem's spelling", 22, TEAL).next_to(pub, UP, buff=0.12, aligned_edge=LEFT)
        with self.narrate("But every toolkit has its own rules. PubChem writes caffeine like this.") as vo:
            self.play(FadeIn(pub, shift=DOWN * 0.2), FadeIn(lab_pub), run_time=vo.left(0.5))
        self.wait(0.3)
        self.smi_parts = (smi, box, lab_rd, pub, lab_pub)

    # ------------------------------------------------------------------------------------------------------
    def leak_section(self):
        smi, box, lab_rd, pub, lab_pub = self.smi_parts
        head = heading("The spelling leaked the answer")
        rows = self.candidate_list().move_to(LEFT * 1.6 + DOWN * 0.1)
        truth = rows[TRUTH_ROW][1]
        target = pub.copy().set_color(INK).scale(1.0).move_to(truth)
        with self.narrate("Now look again at the candidates. Six were written by RDKit; one was copied from its "
                          "source database.") as vo:
            self.play(Transform(self.head, head), FadeOut(self.caf), FadeOut(smi), FadeOut(box), FadeOut(lab_rd),
                      FadeOut(lab_pub), run_time=vo.left(0.25))
            self.play(ReplacementTransform(pub, target),
                      LaggedStart(*[FadeIn(r) for k, r in enumerate(rows) if k != TRUTH_ROW], lag_ratio=0.1),
                      FadeIn(rows[TRUTH_ROW][0]), run_time=vo.left(0.5))
            self.remove(target)
            self.add(rows)
            self.play(*[rows[k][1].animate.set_color(RED) for k in range(len(rows)) if k != TRUTH_ROW],
                      run_time=vo.left(0.8))
        with self.narrate("That one is the answer.") as vo:
            self.play(truth.animate.set_color(GOLD), Circumscribe(rows[TRUTH_ROW], color=GOLD), run_time=vo.left(0.9))
        self.wait(0.4)
        dec = T("decoys: RDKit canonical", 22, RED)
        tru = T("truth: repository spelling", 22, GOLD)
        VGroup(dec, tru).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(rows, RIGHT, buff=0.6)
        with self.narrate("That happened in MassSpecGym's retrieval benchmark: answers kept their repository "
                          "spelling, while decoys were RDKit canonical.") as vo:
            self.play(FadeIn(dec), FadeIn(tru), run_time=vo.left(0.5))

        # bars: inflated -> corrected hit@1
        self.play(FadeOut(rows), FadeOut(dec), FadeOut(tru), run_time=0.6)
        unit = 7.0 / 100
        x0 = LEFT * 2.6
        specs = [("ChemBERTa, SMILES only", 99.66, 8.20, UP * 1.0),
                 ("DreaMS + ChemBERTa", 82.41, 6.70, DOWN * 1.0)]
        bars, nums, names = [], [], []
        for name, hi, lo, y in specs:
            bar = Rectangle(width=hi * unit, height=0.55, stroke_width=0, fill_color=RED, fill_opacity=0.85)
            bar.move_to(x0 + y, aligned_edge=LEFT)
            nm = T(name, 24, PURPLE).next_to(bar, UP, buff=0.15, aligned_edge=LEFT)
            num = T(f"{hi:.2f}%", 28, INK).next_to(bar, RIGHT, buff=0.2)
            bars.append(bar), nums.append(num), names.append(nm)
        axis_lab = T("correct at rank 1, MassSpecGym retrieval", 22, GREY).move_to(DOWN * 2.6)
        foot = footnote("Inflated vs corrected hit@1, MassSpecGym in the wild audit, Table 3. Fixed in MassSpecGym 1.5.")
        with self.narrate("A ChemBERTa classifier reading only the SMILES put the answer first 99.66% of the time. "
                          "With every candidate spelled the same way, it got 8.20%.",
                          spoken="A ChemBERTa classifier reading only the smiles put the answer first ninety nine "
                                 "point six six percent of the time. With every candidate spelled the same way, it "
                                 "got eight point two percent.") as vo:
            self.play(FadeIn(names[0]), GrowFromEdge(bars[0], LEFT), FadeIn(nums[0]), FadeIn(axis_lab),
                      FadeIn(foot), run_time=vo.left(0.4))
            lo_bar = bars[0].copy().stretch_to_fit_width(specs[0][2] * unit, about_edge=LEFT).set_fill(GREY)
            lo_num = T("8.20%", 28, INK).next_to(lo_bar, RIGHT, buff=0.2)
            self.wait(vo.left(0.3))
            self.play(Transform(bars[0], lo_bar), Transform(nums[0], lo_num), run_time=vo.left(0.8))
        with self.narrate("DreaMS paired with ChemBERTa fell from 82.41% to 6.70%.",
                          spoken="Dreams paired with ChemBERTa fell from eighty two point four one percent to six "
                                 "point seven percent.") as vo:
            self.play(FadeIn(names[1]), GrowFromEdge(bars[1], LEFT), FadeIn(nums[1]), run_time=vo.left(0.4))
            lo_bar = bars[1].copy().stretch_to_fit_width(specs[1][2] * unit, about_edge=LEFT).set_fill(GREY)
            lo_num = T("6.70%", 28, INK).next_to(lo_bar, RIGHT, buff=0.2)
            self.play(Transform(bars[1], lo_bar), Transform(nums[1], lo_num), run_time=vo.left(0.8))
        lesson = T("The spelling leaked the answer.", 36, YELLOW, weight="MEDIUM").move_to(UP * 2.6)
        with self.narrate("The spelling leaked the answer, not the chemistry.") as vo:
            self.play(FadeIn(lesson, shift=DOWN * 0.2), run_time=vo.left(0.4))
        self.wait(0.3)
        self.play(*[FadeOut(m) for m in [*bars, *nums, *names, axis_lab, foot, lesson]], run_time=0.45)

    # ------------------------------------------------------------------------------------------------------
    def inchi_section(self):
        head = heading("InChI and the InChIKey")
        caf = Molecule(CAFFEINE, bond_length=0.6).move_to(LEFT * 4.6 + UP * 1.2)
        inchi = M(CAF_INCHI, 22)
        inchi.scale_to_fit_width(min(inchi.width, 8.3)).move_to(RIGHT * 1.85 + UP * 1.2)
        inchi_lab = T("InChI: one standard description per structure", 22, GREY).next_to(inchi, UP, buff=0.3)
        arrow1 = Arrow(caf.get_right(), inchi.get_left(), buff=0.2, color=GREY, stroke_width=3)
        key = key_text(CAF_KEY, 46, first=INK, rest=INK).move_to(DOWN * 0.9)
        arrow2 = Arrow(inchi.get_bottom(), key.get_top(), buff=0.2, color=GREY, stroke_width=3)
        hash_lab = T("hash", 22, GREY).next_to(arrow2, RIGHT, buff=0.15)
        with self.narrate("We want a name that does not depend on who wrote it: the InChI, one standard description "
                          "per structure.") as vo:
            self.play(Transform(self.head, head), FadeIn(caf), run_time=vo.left(0.3))
            self.play(GrowArrow(arrow1), FadeIn(inchi_lab), AddTextLetterByLetter(inchi), run_time=vo.left(0.85))
        with self.narrate("Hash it into a fixed-length InChIKey. This is caffeine's.") as vo:
            self.play(GrowArrow(arrow2), FadeIn(hash_lab), run_time=vo.left(0.3))
            self.play(FadeIn(key, shift=DOWN * 0.2), run_time=vo.left(0.6))
        b1 = Brace(key[:14], DOWN, color=YELLOW)
        b2 = Brace(key[15:25], DOWN, color=GREY)
        b3 = Brace(key[26:], DOWN, color=GREY)
        l1 = T("skeleton: atoms, bonds, hydrogens", 22, YELLOW).next_to(b1, DOWN, buff=0.15)
        l2 = T("stereo, isotopes", 22, GREY).next_to(b2, DOWN, buff=0.15)
        l3 = T("protonation", 22, GREY).next_to(b3, DOWN, buff=0.15).shift(RIGHT * 0.35)
        with self.narrate("The first fourteen letters encode the skeleton: which atoms bond to which, and where the "
                          "hydrogens sit. The rest hashes stereochemistry, isotopes and protonation.") as vo:
            self.play(key[:14].animate.set_color(YELLOW), GrowFromCenter(b1), FadeIn(l1), run_time=vo.left(0.35))
            self.play(GrowFromCenter(b2), FadeIn(l2), run_time=vo.left(0.5))
            self.play(GrowFromCenter(b3), FadeIn(l3), run_time=vo.left(0.8))
        chips = VGroup(chip("stereo removed", YELLOW), chip("tautomer made canonical", YELLOW)).arrange(RIGHT, buff=0.4)
        chips.move_to(DOWN * 3.05)
        with self.narrate("A guess counts as correct when its first block matches the answer's, after removing "
                          "stereochemistry and making the tautomer canonical. What are those?") as vo:
            self.play(FadeOut(b2), FadeOut(l2), FadeOut(b3), FadeOut(l3), key[14:].animate.set_opacity(0.3),
                      run_time=vo.left(0.25))
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in chips], lag_ratio=0.5), run_time=vo.left(0.6))
        self.wait(0.3)
        self.play(*[FadeOut(m) for m in [caf, inchi, inchi_lab, arrow1, arrow2, hash_lab, key, b1, l1, chips]],
                  run_time=0.45)

    # ------------------------------------------------------------------------------------------------------
    def stereo_section(self):
        head = heading("Stereochemistry: handedness")
        left = alanine_drawing().move_to(LEFT * 3.3 + UP * 0.6)
        right = alanine_drawing(mirror=True).move_to(RIGHT * 3.3 + UP * 0.6)
        mirror = DashedLine(UP * 2.7, DOWN * 1.2, color=GREY, dash_length=0.12)
        name_l = T("L-alanine", 24, GREY).next_to(left, UP, buff=0.35)
        name_r = T("D-alanine", 24, GREY).next_to(right, UP, buff=0.35)
        with self.narrate("This is alanine. The hashed bond points away from you, into the screen.") as vo:
            self.play(Transform(self.head, head), FadeIn(left), FadeIn(name_l), run_time=vo.left(0.4))
            self.play(Indicate(left[0], color=YELLOW), run_time=vo.left(0.8))
        with self.narrate("Its mirror image has the same atoms and bonds, yet no rotation lays one on the other, "
                          "like your left and right hands.") as vo:
            self.play(Create(mirror), run_time=vo.left(0.15))
            self.play(TransformFromCopy(left, right), FadeIn(name_r), run_time=vo.left(0.45))
        kl = key_text(L_KEY, 26, first=YELLOW, rest=RED).next_to(left, DOWN, buff=0.75)
        kr = key_text(D_KEY, 26, first=YELLOW, rest=RED).next_to(right, DOWN, buff=0.75)
        VGroup(kl, kr).set_y(-2.2)
        with self.narrate("Their keys share the first block. The metric ignores stereochemistry, and mass spectra "
                          "cannot tell mirror images apart anyway.") as vo:
            self.play(FadeIn(kl), FadeIn(kr), run_time=vo.left(0.3))
            self.play(Indicate(kl[:14], color=YELLOW), Indicate(kr[:14], color=YELLOW), run_time=vo.left(0.4))
        self.wait(0.3)
        self.play(*[FadeOut(m) for m in [left, right, mirror, name_l, name_r, kl, kr]], run_time=0.45)

    # ------------------------------------------------------------------------------------------------------
    def tautomer_section(self):
        head = heading("Tautomers: a hydrogen and a double bond move")
        m = Chem.MolFromSmiles(ACETONE)
        rdDepictor.Compute2DCoords(m)
        xy = m.GetConformer().GetPositions()
        keto = Molecule(ACETONE, bond_length=1.0, coords=xy).move_to(UP * 0.7)
        enol = Molecule(ENOL, bond_length=1.0, coords=xy).move_to(UP * 0.7)
        name = T("acetone", 24, GREY).next_to(keto, DOWN, buff=0.5)
        c0 = keto.atom_pos(0)
        out = c0 - keto.atom_pos(1)
        hyd = T("H", 30, YELLOW).move_to(c0 + out / np.linalg.norm(out) * 0.45)
        with self.narrate("Now acetone. Move a hydrogen from a carbon to the oxygen, and shift the double bond to "
                          "match: its enol form, a tautomer.") as vo:
            self.play(Transform(self.head, head), FadeIn(keto), FadeIn(name), run_time=vo.left(0.15))
            self.play(FadeIn(hyd, scale=1.5), run_time=vo.left(0.2))
            self.play(Transform(keto, enol), hyd.animate(path_arc=-1.2).move_to(enol.atoms[2][1]),
                      Transform(name, T("its enol", 24, GREY).move_to(name)), run_time=vo.left(0.55))
            self.play(FadeOut(hyd), run_time=0.3)
        self.remove(keto)
        self.add(enol)
        keto2 = Molecule(ACETONE, bond_length=1.0, coords=xy).move_to(LEFT * 3.2 + UP * 0.7)
        name2 = T("acetone", 24, GREY)
        k1 = M(std_key14(ACETONE), 30, INK)
        k2 = M(std_key14(ENOL), 30, RED)
        swap = VGroup(Arrow(LEFT * 0.7, RIGHT * 0.7, color=GREY, stroke_width=3).shift(UP * 0.1),
                      Arrow(RIGHT * 0.7, LEFT * 0.7, color=GREY, stroke_width=3).shift(DOWN * 0.1)).move_to(UP * 0.7)
        with self.narrate("Tautomers interconvert, so they are often treated as one compound. Standard InChI merges "
                          "some, but not this pair.") as vo:
            self.play(enol.animate.move_to(RIGHT * 3.2 + UP * 0.7), FadeIn(keto2), FadeIn(swap), run_time=vo.left(0.35))
            name2.next_to(keto2, DOWN, buff=0.5)
            self.play(name.animate.next_to(enol, DOWN, buff=0.5), FadeIn(name2), run_time=0.4)
            k1.next_to(name2, DOWN, buff=0.4)
            k2.move_to([name.get_x(), k1.get_y(), 0])
            self.play(FadeIn(k1), FadeIn(k2), run_time=vo.left(0.6))
        k2b = M(metric_key(ENOL), 30, YELLOW).move_to(k2)
        step = T("canonical tautomer first", 22, YELLOW).next_to(swap, DOWN, buff=1.25)
        with self.narrate("So the metric first rewrites each structure as one canonical tautomer. Now both give the "
                          "same key.") as vo:
            self.play(FadeIn(step), run_time=vo.left(0.3))
            self.play(Transform(k2, k2b), k1.animate.set_color(YELLOW), run_time=vo.left(0.6))
        caveat = T("Merged, yet two tautomers can fragment differently in the instrument.", 24, INK)
        caveat.move_to(DOWN * 3.0)
        with self.narrate("That is a choice: two tautomers can fragment differently in the instrument, yet they "
                          "count as one answer.") as vo:
            self.play(FadeIn(caveat), run_time=vo.left(0.4))
        card = term_card("metric key", "InChIKey first block, stereo removed, canonical tautomer", width=6.8)
        card.move_to(DOWN * 0.3)
        with self.narrate("Together, that is the metric key: the identity the leaderboard scores.") as vo:
            self.play(*[m.animate.set_opacity(0.15) for m in [keto2, enol, name, name2, swap, step, caveat]],
                      FadeIn(card), run_time=vo.left(0.5))
        self.wait(0.3)
        self.play(*[FadeOut(m) for m in [keto2, enol, name, name2, swap, step, caveat, card, k1, k2]], run_time=0.45)

    # ------------------------------------------------------------------------------------------------------
    def isomer_section(self):
        head = heading("Same formula, different structure")
        xs = [-4.4, 0.0, 4.4]
        mols = {k: Molecule(s, bond_length=0.55).move_to(RIGHT * x + UP * 0.35) for (k, s), x in zip(XANTHINES.items(), xs)}
        formula = MarkupText("C<sub>7</sub>H<sub>8</sub>N<sub>4</sub>O<sub>2</sub>", font="Fira Sans", font_size=40,
                             color=INK)
        mass = T(f"{XAN_MASS:.4f} Da", 30, GREY)
        banner = VGroup(formula, mass).arrange(RIGHT, buff=0.6).move_to(UP * 2.55)
        names = {k: T(k, 24, GREY).next_to(mols[k], DOWN, buff=0.4) for k in mols}
        for k in names:
            names[k].set_y(-1.55)
        keys = {k: M(std_key14(XANTHINES[k]), 22, INK).next_to(names[k], DOWN, buff=0.25) for k in mols}
        with self.narrate("What the metric never merges is different heavy-atom wiring. These three share the formula "
                          "C7H8N4O2, and the same exact mass.",
                          spoken="What the metric never merges is different heavy-atom wiring. These three share the "
                                 "formula C 7 H 8 N 4 O 2, and the same exact mass.") as vo:
            self.play(Transform(self.head, head), run_time=0.5)
            self.play(LaggedStart(*[FadeIn(m) for m in mols.values()], lag_ratio=0.3), run_time=vo.left(0.45))
            self.play(FadeIn(banner, shift=DOWN * 0.2), run_time=vo.left(0.6))
        card = term_card("constitutional isomers", "same atoms, different connections", color=GREEN, width=4.5).move_to(DOWN * 3.0)
        with self.narrate("Theobromine, from chocolate. Theophylline, first isolated from tea. Paraxanthine, the main "
                          "thing your liver turns caffeine into. Three keys, three answers: constitutional isomers.") as vo:
            for k in mols:
                self.play(FadeIn(names[k]), Indicate(mols[k], color=GREEN, scale_factor=1.06), run_time=vo.left(0.2))
            self.play(LaggedStart(*[FadeIn(keys[k]) for k in mols], lag_ratio=0.3), run_time=vo.left(0.6))
            self.play(FadeIn(card), run_time=vo.left(0.9))
        self.wait(0.5)
        self.play(*[FadeOut(m) for m in [*names.values(), *keys.values(), card]],
                  *[m.animate.scale(0.75).move_to(RIGHT * x + DOWN * 2.6) for m, x in zip(mols.values(), [-4.6, -2.6, -0.6])],
                  FadeOut(banner), run_time=0.8)
        # 901 rivals
        dots = VGroup(*[Dot(radius=0.04, color=TEAL) for _ in range(902)])  # 901 rivals + the answer
        dots.arrange_in_grid(cols=53, buff=0.085).to_edge(LEFT, buff=0.6).shift(UP * 0.75)
        rng = np.random.default_rng(3)
        star = dots[int(rng.integers(0, 902))]
        cap = T("901", 44, TEAL, weight="MEDIUM").next_to(dots, RIGHT, buff=0.35)
        cap2 = T("median database rivals\nsharing a natural product's\nformula (part 2)", 20, GREY,
                 line_spacing=0.8).next_to(cap, DOWN, buff=0.15, aligned_edge=LEFT)
        with self.narrate("Recall part two: a typical natural product's formula is shared by a median of 901 other "
                          "database structures.") as vo:
            self.play(FadeOut(VGroup(*mols.values())), run_time=0.4)
            self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.002), run_time=vo.left(0.45))
            self.play(FadeIn(cap), FadeIn(cap2), run_time=vo.left(0.35))
            self.play(star.animate.set_color(GOLD).scale(3), run_time=vo.left(0.8))
        self.wait(0.3)
        self.play(FadeOut(dots), FadeOut(cap), FadeOut(cap2), run_time=0.6)

    # ------------------------------------------------------------------------------------------------------
    def fingerprint_section(self):
        head = heading("Morgan fingerprints and Tanimoto")
        caf = Molecule(CAFFEINE, bond_length=0.78).move_to(LEFT * 3.9 + UP * 0.1)
        cols, rows, step = 64, 32, 0.088
        grid = VGroup(*[Square(side_length=0.068, stroke_width=0, fill_color=DIM, fill_opacity=0.55)
                        for _ in range(cols * rows)])
        grid.arrange_in_grid(rows=rows, cols=cols, buff=step - 0.068).move_to(RIGHT * 3.0 + UP * 0.1)
        glab = T("2048 bits", 22, GREY).next_to(grid, UP, buff=0.2)
        with self.narrate("To measure how close two molecules are, turn each into a vector: a Morgan fingerprint.") as vo:
            self.play(Transform(self.head, head), FadeIn(caf), run_time=vo.left(0.35))
            self.play(FadeIn(grid, lag_ratio=0.0005), FadeIn(glab), run_time=vo.left(0.8))
        centre = caf.atom_pos(FOCUS_ATOM)
        bl = 0.78
        rd = caf.rdmol
        nbr1 = [n.GetIdx() for n in rd.GetAtomWithIdx(FOCUS_ATOM).GetNeighbors()]
        env1 = [(FOCUS_ATOM, j) for j in nbr1]
        env2 = [(j, n.GetIdx()) for j in nbr1 for n in rd.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx() != FOCUS_ATOM]
        envs = [[], env1, env2]
        circles = [DashedVMobject(Circle(radius=0.32 + r * bl, color=YELLOW, stroke_width=3), num_dashes=24 + 12 * r)
                   .move_to(centre) for r in range(3)]

        def light(bit: int, color=YELLOW):
            return grid[bit].animate.set_fill(color, opacity=1).scale(1.6)

        lines = [
            "Pick an atom. Its radius-zero neighbourhood is just itself. Hash that description to one of 2048 bits, "
            "and switch the bit on.",
            "Grow the circle by one bond: another hash, another bit.",
            "And again, to radius two.",
        ]
        hash_arrow = None
        for r, text in enumerate(lines):
            bit = env_bit(FOCUS_ATOM, r)
            with self.narrate(text) as vo:
                anims = [Create(circles[r])]
                if r:
                    anims.append(FadeOut(circles[r - 1]))
                anims += [caf.bond(i, j).animate.set_color(YELLOW) for i, j in envs[r]]
                if r == 0:
                    anims.append(Indicate(caf.atoms[FOCUS_ATOM], color=YELLOW, scale_factor=1.4))
                self.play(*anims, run_time=vo.left(0.4))
                new_arrow = CurvedArrow(centre + UP * (0.32 + r * bl), grid[bit].get_center(), angle=-0.6,
                                        color=YELLOW, stroke_width=2.5, tip_length=0.15)
                self.play(Create(new_arrow) if hash_arrow is None else ReplacementTransform(hash_arrow, new_arrow),
                          light(bit), run_time=vo.left(0.7))
                hash_arrow = new_arrow
        others = sorted(CAF_BITS - {env_bit(FOCUS_ATOM, r) for r in range(3)})
        methyls = [0, 9, 11]
        count = T(f"caffeine: {len(CAF_BITS)} of 2048 bits on", 24, GREEN).next_to(grid, DOWN, buff=0.3)
        with self.narrate("Do this around every atom. Identical neighbourhoods, like the three methyls, share a bit. "
                          f"Caffeine switches on {len(CAF_BITS)} of 2048.") as vo:
            self.play(FadeOut(circles[2]), FadeOut(hash_arrow), caf.bonds.animate.set_color(INK),
                      *[grid[b].animate.set_fill(GREEN, opacity=1)
                        for b in (env_bit(FOCUS_ATOM, r) for r in range(3))], run_time=vo.left(0.15))
            self.play(LaggedStart(*[grid[b].animate.set_fill(GREEN, opacity=1).scale(1.6) for b in others],
                                  lag_ratio=0.12), run_time=vo.left(0.3))
            mbit = env_bit(0, 0)
            rings = VGroup(*[Circle(radius=0.2, color=YELLOW, stroke_width=3).move_to(caf.atom_pos(i)) for i in methyls])
            self.play(Create(rings), Indicate(grid[mbit], color=YELLOW, scale_factor=3), run_time=vo.left(0.45))
            self.play(FadeOut(rings), FadeIn(count), run_time=vo.left(0.8))

        # Tanimoto against theobromine
        theo = Molecule(XANTHINES["theobromine"], bond_length=0.5).move_to(LEFT * 4.7 + DOWN * 1.9)
        theo_lab = T("theobromine", 22, GREY).next_to(theo, RIGHT, buff=0.25)
        theo_bits = set(morgan(XANTHINES["theobromine"]).GetOnBits())
        shared, only_t = CAF_BITS & theo_bits, theo_bits - CAF_BITS
        legend = VGroup(*[VGroup(Square(0.16, stroke_width=0, fill_color=c, fill_opacity=1), T(s, 20, c))
                          .arrange(RIGHT, buff=0.12)
                          for c, s in [(YELLOW, "both"), (GREEN, "caffeine only"), (INK, "theobromine only")]])
        legend.arrange(RIGHT, buff=0.4).next_to(grid, DOWN, buff=0.3)
        formula = M(f"Tanimoto = both / either = {len(shared)} / {len(shared | theo_bits | CAF_BITS)}"
                    f" = {TANI['theobromine']:.2f}", 26, YELLOW).move_to(DOWN * 3.0 + RIGHT * 1.6)
        assert len(shared | theo_bits | CAF_BITS) == len(CAF_BITS | theo_bits)
        with self.narrate(f"Against theobromine: {len(shared)} bits are on in both, {len(CAF_BITS | theo_bits)} in "
                          f"either. Shared over total is the Tanimoto similarity: {TANI['theobromine']:.2f}.",
                          spoken=f"Against theobromine: {len(shared)} bits are on in both, {len(CAF_BITS | theo_bits)} "
                                 "in either. Shared over total is the Tanimoto similarity: point five three.") as vo:
            self.play(caf.animate.scale(0.7).move_to(LEFT * 4.7 + UP * 1.5), FadeIn(theo), FadeIn(theo_lab),
                      FadeOut(count), run_time=vo.left(0.25))
            self.play(*[grid[b].animate.set_fill(YELLOW) for b in shared],
                      *[grid[b].animate.set_fill(INK, opacity=1).scale(1.6) for b in only_t],
                      FadeIn(legend), run_time=vo.left(0.35))
            self.play(Write(formula), run_time=vo.left(0.8))
        assert f"{TANI['theobromine']:.2f}" == "0.53"
        self.wait(0.3)

        # all three
        xs = [-4.0, 0.0, 4.0]
        row = {k: (theo if k == "theobromine" else Molecule(s, bond_length=0.5)) for k, s in XANTHINES.items()}
        targets = {k: RIGHT * x + DOWN * 1.2 for k, x in zip(XANTHINES, xs)}
        labels = {k: T(k, 22, GREY).move_to(targets[k] + DOWN * 1.25) for k in XANTHINES}
        scores = {k: T(f"{TANI[k]:.2f}", 34, YELLOW, weight="MEDIUM").move_to(targets[k] + DOWN * 1.8) for k in XANTHINES}
        spoken = {"theophylline": "point four six", "paraxanthine": "point four nine"}
        with self.narrate(f"Theophylline gets {TANI['theophylline']:.2f}, paraxanthine {TANI['paraxanthine']:.2f}. "
                          "Each lacks one of caffeine's methyls, and which one matters.",
                          spoken=f"Theophylline gets {spoken['theophylline']}, paraxanthine {spoken['paraxanthine']}. "
                                 "Each lacks one of caffeine's methyls, and which one matters.") as vo:
            self.play(*[FadeOut(m) for m in [grid, glab, legend, formula, theo_lab]],
                      caf.animate.scale(1.25).move_to(UP * 1.55), theo.animate.move_to(targets["theobromine"]),
                      *[FadeIn(row[k].move_to(targets[k])) for k in XANTHINES if k != "theobromine"],
                      *[FadeIn(labels[k]) for k in XANTHINES], FadeIn(scores["theobromine"]), run_time=0.9)
            self.play(FadeIn(scores["theophylline"], scale=1.3), run_time=vo.left(0.25))
            self.play(FadeIn(scores["paraxanthine"], scale=1.3), run_time=vo.left(0.25))
            for k in XANTHINES:
                self.play(Indicate(caf.bond(*MISSING_METHYL[k]), color=RED, scale_factor=1.6),
                          Indicate(scores[k], color=RED), run_time=vo.left(0.3))
        self.caf, self.row, self.row_parts = caf, row, (labels, scores)

    # ------------------------------------------------------------------------------------------------------
    def mces_section(self):
        caf, row = self.caf, self.row
        labels, scores = self.row_parts
        head = heading("MCES: counting bond edits")
        theo, theoph = row["theobromine"], row["theophylline"]
        with self.narrate("MCES is more literal: how many bonds you must delete or add to turn one graph into the "
                          "other.") as vo:
            self.play(Transform(self.head, head), *[FadeOut(s) for s in scores.values()],
                      FadeOut(row["paraxanthine"]), FadeOut(labels["paraxanthine"]), run_time=vo.left(0.4))
            self.play(caf.animate.move_to(LEFT * 3.8 + UP * 1.2),
                      VGroup(theo, labels["theobromine"]).animate.move_to(UP * 1.2 + RIGHT * 0.9),
                      VGroup(theoph, labels["theophylline"]).animate.move_to(UP * 1.2 + RIGHT * 4.9),
                      run_time=vo.left(0.8))
        a1 = Arrow(caf.get_right(), theo.get_left(), buff=0.25, color=GREY, stroke_width=3)
        a2 = Arrow(theo.get_right(), theoph.get_left(), buff=0.25, color=GREY, stroke_width=3)
        e1 = T("1 edit", 26, YELLOW).next_to(a1, UP, buff=0.12)
        e2 = T("2 edits", 26, YELLOW).next_to(a2, UP, buff=0.12)
        with self.narrate("Caffeine to theobromine: delete one bond, one edit. Theobromine to theophylline: move a "
                          "methyl, two edits.") as vo:
            self.play(caf.bond(1, 0).animate.set_color(RED), run_time=vo.left(0.12))
            self.play(GrowArrow(a1), FadeIn(e1), run_time=vo.left(0.25))
            self.play(theo.bond(0, 1).animate.set_color(RED), theoph.bond(0, 1).animate.set_color(GREEN),
                      run_time=vo.left(0.35))
            self.play(GrowArrow(a2), FadeIn(e2), run_time=vo.left(0.8))
        # train / test splits as a cloud of molecules
        rng = np.random.default_rng(11)
        centres = [np.array([x, y, 0]) for x, y in [(-4.6, 0.2), (-2.2, -1.4), (0.3, 0.4), (2.6, -1.2), (4.7, 0.3), (1.0, -2.1)]]
        pts = [c + np.r_[rng.normal(0, 0.38, 2), 0] for c in centres for _ in range(11)]
        cluster = [k for k in range(len(centres)) for _ in range(11)]
        dots = VGroup(*[Dot(p, radius=0.07, color=GREY) for p in pts]).shift(DOWN * 0.35)
        cap = T("each dot a molecule; nearby = few bond edits", 22, GREY).move_to(UP * 2.35)
        with self.narrate("Why it matters: picture each molecule as a point, with neighbours a few edits apart.") as vo:
            self.play(*[FadeOut(m) for m in [caf, theo, theoph, a1, a2, e1, e2, labels["theobromine"],
                                              labels["theophylline"]]], run_time=vo.left(0.3))
            self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.02), FadeIn(cap), run_time=vo.left(0.8))
        test = rng.random(len(pts)) < 0.25
        legend = VGroup(VGroup(Dot(radius=0.07, color=INK), T("train", 20, INK)).arrange(RIGHT, buff=0.12),
                        VGroup(Dot(radius=0.07, color=YELLOW), T("test", 20, YELLOW)).arrange(RIGHT, buff=0.12)
                        ).arrange(RIGHT, buff=0.4).to_corner(DR, buff=0.5)

        def near_links(is_test):
            P = np.array([d.get_center() for d in dots])
            links = VGroup()
            for k in np.flatnonzero(is_test):
                train = np.flatnonzero(~is_test)
                j = train[np.argmin(np.linalg.norm(P[train] - P[k], axis=1))]
                links.add(Line(P[k], P[j], color=RED, stroke_width=3))
            return links

        rand_title = T("random split", 26, INK).move_to(UP * 2.35)
        links = near_links(test)
        with self.narrate("Split at random, and many test molecules have a near copy in training to remember.") as vo:
            self.play(FadeOut(cap), FadeIn(rand_title), FadeIn(legend),
                      *[d.animate.set_color(YELLOW if t else INK) for d, t in zip(dots, test)], run_time=vo.left(0.35))
            self.play(LaggedStart(*[Create(ln) for ln in links], lag_ratio=0.05), run_time=vo.left(0.8))
        test2 = np.array([c in (1, 4) for c in cluster])
        mces_title = T("split by MCES clusters", 26, INK).move_to(UP * 2.35)
        foot = footnote("MassSpecGym: single-linkage clustering at MCES distance 10")
        with self.narrate("MassSpecGym holds out whole MCES clusters, so every test molecule is at least ten edits "
                          "from every training molecule. A harder, more honest test.") as vo:
            self.play(FadeOut(links), Transform(rand_title, mces_title), FadeIn(foot), run_time=vo.left(0.2))
            self.play(*[d.animate.set_color(YELLOW if t else INK) for d, t in zip(dots, test2)], run_time=vo.left(0.3))
            hulls = VGroup(*[SurroundingRectangle(VGroup(*[d for d, c in zip(dots, cluster) if c == k]), color=YELLOW,
                                                  buff=0.15, corner_radius=0.3, stroke_width=2) for k in (1, 4)])
            self.play(Create(hulls), run_time=vo.left(0.5))
            self.play(Create(far := near_links(test2)), run_time=vo.left(0.8))
        self.wait(0.3)
        self.play(*[FadeOut(m) for m in [dots, rand_title, legend, foot, hulls, far]], run_time=0.45)

    # ------------------------------------------------------------------------------------------------------
    def scaffold_section(self):
        head = heading("Natural products and scaffolds")
        iq = Molecule(ISOQUERCITRIN, bond_length=0.5).move_to(DOWN * 0.15)
        rd = iq.rdmol
        name = T("isoquercitrin: a flavonoid joined to a glucose", 24, GREY).move_to(DOWN * 3.15)
        with self.narrate("Enveda hunts in natural products, made by plants and microbes. This is isoquercitrin, a "
                          "flavonoid glucoside.") as vo:
            self.play(Transform(self.head, head), run_time=0.5)
            self.play(Create(iq.bonds), FadeIn(iq.labels), run_time=vo.left(0.6))
            self.play(FadeIn(name), run_time=vo.left(0.8))
        rings = rd.GetRingInfo().AtomRings()
        aromatic = Chem.MolFromSmiles(ISOQUERCITRIN)  # iq.rdmol is kekulized, so its aromatic flags are cleared
        sugar = next(r for r in rings if any(rd.GetAtomWithIdx(i).GetSymbol() == "O" for i in r)
                     and all(aromatic.GetAtomWithIdx(i).GetHybridization() == Chem.HybridizationType.SP3 for i in r))
        ring_fills = VGroup(*[Polygon(*[iq.atom_pos(i) for i in r], stroke_width=0, fill_color=YELLOW, fill_opacity=0.18)
                              for r in rings])
        stereo = [i for i, _ in Chem.FindMolChiralCenters(Chem.MolFromSmiles(ISOQUERCITRIN), includeUnassigned=True)]
        marks = VGroup(*[Circle(radius=0.15, color=YELLOW, stroke_width=3).move_to(iq.atom_pos(i)) for i in stereo])
        tally = VGroup(T(f"{len(rings)} rings", 26, YELLOW), T("1 sugar", 26, YELLOW),
                       T(f"{len(stereo)} stereocentres", 26, YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        tally.to_edge(RIGHT, buff=0.5).shift(UP * 1.6)
        with self.narrate("Natural products are often ring-dense, carry sugars, and are full of stereocentres. "
                          f"Here: {len(rings)} rings, a glucose, and {len(stereo)} stereocentres.") as vo:
            self.play(FadeIn(ring_fills), FadeIn(tally[0]), run_time=vo.left(0.35))
            self.play(ring_fills[rings.index(sugar)].animate.set_fill(TEAL, opacity=0.4), FadeIn(tally[1]),
                      run_time=vo.left(0.4))
            self.play(Create(marks), FadeIn(tally[2]), run_time=vo.left(0.8))
        scaf = MurckoScaffold.GetScaffoldForMol(rd)
        keep = set(rd.GetSubstructMatch(scaf))
        assert len(keep) == scaf.GetNumAtoms()
        strip = [i for i in range(rd.GetNumAtoms()) if i not in keep]
        side = VGroup(iq.fragment(strip), iq.cut_bonds(strip))
        with self.narrate("Strip the side chains, here the hydroxyls and the sugar's CH2OH, and keep the rings and "
                          "the links between them.",
                          spoken="Strip the side chains, here the hydroxyls and the sugar's C H 2 O H, and keep the "
                                 "rings and the links between them.") as vo:
            self.play(FadeOut(marks), FadeOut(tally), side.animate.set_color(RED), run_time=vo.left(0.4))
            self.play(FadeOut(side, shift=DOWN * 0.1), run_time=vo.left(0.8))
        card = term_card("Murcko scaffold", "rings plus linkers: a molecule's family", color=GREEN, width=4.6)
        card.to_corner(UR, buff=0.4).shift(DOWN * 0.6)
        with self.narrate("That is the Murcko scaffold, a common way to sort molecules into families.") as vo:
            self.play(FadeIn(card), Transform(name, T("its Murcko scaffold", 24, GREY).move_to(name)),
                      run_time=vo.left(0.6))
        self.wait(0.3)
        self.play(*[FadeOut(m) for m in [iq, ring_fills, card, name]], run_time=0.45)

    # ------------------------------------------------------------------------------------------------------
    def recap(self):
        head = heading("One molecule, many writings")
        caf = Molecule(CAFFEINE, bond_length=0.65).move_to(LEFT * 4.4 + DOWN * 0.1)
        bar = VGroup(*[Line(UP * 0.18, DOWN * 0.18, stroke_width=2, color=GREEN if b in CAF_BITS else DIM)
                       .shift(RIGHT * b * 0.0026) for b in range(0, 2048, 1) if b in CAF_BITS])
        bar.add(Line(LEFT * 0.01, RIGHT * 2048 * 0.0026, stroke_width=1, color=DIM).align_to(bar, DOWN))
        items = [
            ("SMILES", smiles_text(CAFFEINE, 24)),
            ("InChIKey", key_text(CAF_KEY, 24)),
            ("fingerprint", bar),
        ]
        rows = VGroup(*[VGroup(T(lab, 22, GREY), obj) for lab, obj in items])
        for k, r in enumerate(rows):
            r[0].move_to(LEFT * 0.9 + DOWN * k * 0.85, aligned_edge=RIGHT)
            r[1].next_to(r[0], RIGHT, buff=0.4)
        rows.move_to(RIGHT * 1.7 + UP * 0.6)
        sims = T("compared by Tanimoto or MCES, grouped by scaffold", 24, GREY).next_to(rows, DOWN, buff=0.55,
                                                                                    aligned_edge=LEFT)
        with self.narrate("One molecule, many writings: a graph, spelled as SMILES, named by an InChIKey, summarised "
                          "by a fingerprint, compared by Tanimoto or MCES, grouped by scaffold.") as vo:
            self.play(Transform(self.head, head), FadeIn(caf), run_time=vo.left(0.15))
            for r in rows:
                self.play(TransformFromCopy(caf, r[1]), FadeIn(r[0]), run_time=vo.left(0.25))
            self.play(FadeIn(sims), run_time=vo.left(0.8))
        with self.narrate("Next: using these to move between spectra and structures.") as vo:
            self.wait(vo.left(0.5))
            self.play(*[FadeOut(m) for m in [caf, rows, sims, self.head]], run_time=vo.left(0.9))
        self.wait(0.5)

