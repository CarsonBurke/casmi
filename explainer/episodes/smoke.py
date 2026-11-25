import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manim import *  # noqa: E402,F403

from lib.mol import CAFFEINE, Molecule  # noqa: E402
from lib.spectrum import CAFFEINE_CE_SERIES, SpectrumPlot, load_msg  # noqa: E402
from lib.style import BLUE, GOLD, RED, T, heading, term_card, title_card  # noqa: E402
from lib.voice import VoiceScene  # noqa: E402


class Smoke(VoiceScene):
    def construct(self):
        card = title_card(0, "Smoke test", "does every helper work?")
        with self.narrate("This is caffeine. Its tandem mass spectrum, at thirty electron volts, looks like this.") as vo:
            self.play(FadeIn(card), run_time=vo.left(0.3))
            self.play(FadeOut(card), run_time=0.5)
            caf = Molecule(CAFFEINE).to_edge(LEFT, buff=1)
            self.play(Create(caf.bonds), FadeIn(caf.labels), run_time=vo.left(0.4))
        s = load_msg(CAFFEINE_CE_SERIES[30])
        plot = SpectrumPlot(s.mzs, s.ints, x_range=(40, 210, 20), width=6.5, height=3).to_edge(RIGHT, buff=0.6)
        with self.narrate("The tallest peak, at m/z 138, is caffeine minus 57 daltons: CH3NCO flew away.") as vo:
            self.play(Create(plot.axes), plot.grow(), run_time=vo.left(0.4))
            self.play(plot.label_peak(138.0662), plot.peak(138.0662).animate.set_color(GOLD), caf.fragment([0, 1, 12, 13]).animate.set_color(RED), run_time=vo.left(0.5))
        hi = load_msg(CAFFEINE_CE_SERIES[90])
        with self.narrate("Turn the collision energy up to ninety, and it shatters into small pieces.") as vo:
            self.play(FadeOut(plot.tags), plot.morph_to(hi.mzs, hi.ints), run_time=vo.left(0.6))
        card2 = term_card("m/z", "mass divided by charge; with charge one, just the mass")
        with self.narrate("A quick definition card.") as vo:
            self.play(FadeIn(card2), run_time=vo.left(0.5))
        self.add(heading("Smoke"))
        self.wait(0.5)
