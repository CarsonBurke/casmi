"""Hold the full race recipe fixed, initializing only the chemical encoder."""

from scripts.discovery import atom_race, masked_partners_release

NAME = "partners"
MODULES = (masked_partners_release,)
model = atom_race.base.model.AtomIon


def make(pin):
    fit = atom_race.Race(correct=True)
    masked_partners_release.apply(fit.net, pin)
    return fit
