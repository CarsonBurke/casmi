"""Extend only uncached stereo-free scaffolds for open-library suffix families."""

from __future__ import annotations

import argparse
import contextlib
from time import perf_counter

import polars as pl

from casmi import usage
from casmi.cache import CACHE, cached_values
from casmi.compile_cache import grant
from scripts.discovery import external_prior as base


def murcko(smiles):
    """As far_panel_chemistry.cache_missing, omitting the unused Hill formula."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    output = []
    for name in smiles:
        mol = Chem.MolFromSmiles(name)
        core = None
        if mol is not None:
            Chem.RemoveStereochemistry(mol)
            with contextlib.suppress(RuntimeError, ValueError):
                core = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False)
        output.append((core,))
    return output


def fill(*, profile):
    base.verify()
    names = base.owners()["smiles"]
    missing = names.filter(base.scaffolds(names).is_null())
    selected = missing[::32] if profile else missing
    print("Uncached", len(missing), "assigned", len(selected), usage.process(), flush=True)
    start = perf_counter()
    table = cached_values(
        CACHE / "murcko_scaffolds_stereo_free",
        selected.to_list(),
        murcko,
        {"scaffold": pl.String},
        workers=1 if profile else grant(),
        chunk=128,
    )
    print(
        "Measured",
        len(table),
        "unresolved",
        table["scaffold"].null_count(),
        "wall",
        perf_counter() - start,
        usage.process(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile", action="store_true")
    with usage.Scope() as scope:
        fill(profile=p.parse_args().profile)
    print(scope.report())
