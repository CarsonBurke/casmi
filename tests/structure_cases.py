"""Structures the `casmi.structure` tests share: drawn graphs whose features, digests and records RDKit fixes."""

SMILES = [
    "CCO", "c1ccccc1", "c1ccncc1", "c1cc[nH]c1", "CC(=O)N", "CC(=O)O", "C[N+](=O)[O-]", "NS(=O)(=O)c1ccccc1",
    "C12C3C4C1C5C2C3C45", "C1CC2CCC1CC2", "c1ccc2ccccc2c1", "c1ccc2cccc2cc1", "C[N+](C)(C)C", "OP(=O)(O)OC",
    "c1ccsc1", "c1ccoc1", "O=c1cccc[nH]1", "CC#N", "C=C=C", "c1c[nH]cn1", "c1ccc2[nH]ccc2c1",
    "CC12CCC3C(CCC4CC(O)CCC34C)C1CCC2O", "C1C2CC3CC1CC(C2)C3", "C1CCC2(CC1)CCCC2", "C1CCCCCCCCCCC1",
    "[O-]C(=O)c1ccccc1", "C=CC=O", "OC=CC", "c1ccc(-c2ccccc2)cc1", "O=S1(=O)CCCC1", "c1cc[n+](C)cc1",
    "[B-](F)(F)(F)F", "C[Si](C)(C)O", "[Se]1C=CC=C1", "CC(=O)Oc1ccccc1C(=O)O", "C1=CC=CC=CC=C1",
    # halogens on unsaturated atoms: never conjugation candidates (RDKit 2026.03), so their bonds are not conjugated
    "C(=CCl)C(=O)O", "CN(C)CC(=O)F", "C=CBr", "FC(F)=C(F)F", "c1ccccc1I", "N#CCl", "C=C[Si](C)(C)C", "C=CB(O)O",
]


def drawn_chunk(smiles: list[str]):
    """A chunk's drawn-graph store columns (`CSRCache.extend`'s compute in tests that lay a store out in order)."""
    from casmi.structure import featurise

    return featurise.features(smiles, ["drawn"])["drawn"]
