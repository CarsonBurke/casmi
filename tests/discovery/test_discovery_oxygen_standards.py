import polars as pl
import pytest

from scripts.discovery.oxygen_standards import registry, scans

INVENTORY = {"LMFA00000001": ("A" * 14 + "-example", "CCO")}
ION = """BEGIN IONS
SPECTRUMID=1
NAME=example (LMFA00000001)
SMILES=CCO
FORMULA=C2H6O
INCHI=InChI=1S/C2H6O
ADDUCT=[M-H]-
PEPMASS=45.0346
COLLISION_ENERGY=15
CHARGE=-1
SOURCE_INSTRUMENT=Q Exactive Plus
ION_SOURCE=ESI
IONMODE=Negative
PI=Laboratory of Metabolism of Bioactive Lipids
Num peaks=2
10.1234 1
15.5678 8
END IONS
"""


def test_legacy_registry_and_evidence():
    ion, missing, charge = list(
        scans(
            (ION + ION.replace("PI=Lab", "PI=BadLab") + ION.replace("CHARGE=-1", "CHARGE=1")).splitlines(),
            INVENTORY,
        )
    )
    assert ion.key == "A" * 14 and ion.qualified and not missing.qualified and not charge.qualified
    assert ion.inchi.startswith("InChI=1S/") and ion.power.tolist() == [1.0, 8.0]


@pytest.mark.parametrize(
    "text",
    [
        ION.replace("=CCO", "=CC"),
        ION.replace("peaks=2", "peaks=1"),
        ION.replace("SPECTRUMID=1", "SPECTRUMID=1\nSPECTRUMID=2"),
        ION.replace("END IONS", ""),
    ],
)
def test_ambiguous_ions_refused(text):
    with pytest.raises(ValueError):
        list(scans(text.splitlines(), INVENTORY))


def test_registry_resolves_synonyms_and_fails_closed_on_different_drawings():
    table = pl.DataFrame(
        dict(lm_id=["L", "L"], inchi_key=["K", "K"], smiles=["CO", "CO"], obsolete_id=["M", "N"])
    )
    assert registry(table) == {"L": ("K", "CO")}
    with pytest.raises(ValueError):
        registry(table.with_columns(pl.Series("smiles", ["CO", "CCC"])))


def test_declared_empty_ions_are_kept_for_vetoes():
    text = ION[: ION.index("Num peaks=")] + "Num peaks=0\nEND IONS"
    (ion,) = scans(text.splitlines(), INVENTORY)
    assert ion.mz.shape == (0,) and ion.power.shape == (0,)
