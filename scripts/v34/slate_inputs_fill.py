"""Resolve only the missing Direct drawings through the shared cache."""


def run():
    import numpy as np

    from casmi.compile_cache import grant
    from casmi.molstore import mol_cache
    from casmi.usage import process
    from scripts.discovery.ion_transfer_policy import direct

    _, rows, *_ = direct()
    cache = mol_cache()
    names = rows["smiles"].unique(maintain_order=True)
    pos = cache.rows(names, workers=min(4, grant()), chunk=128, commit_rows=2048)
    print(len(names), np.unique(cache.columns()["status"][pos], return_counts=True), process())


if __name__ == "__main__":
    from casmi.usage import Scope

    with Scope() as usage:
        run()
    print(usage.report())
