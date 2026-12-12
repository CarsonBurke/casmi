"""Diagnose the single raw parent control mismatch, independent of labels."""

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes_codes as tables
from scripts.discovery import observed_bank, observed_bank_release, observed_bundle, observed_search
from scripts.discovery import rival_mask_bits as bits


def source():
    sid = 54805639
    g = 344014
    grid = observed_search.catalogue()
    pos = int(grid.reps[:g].sum()) + sid - int(grid.off[g])
    bank = observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    i, j = divmod(pos, observed_bank.TILE)
    with bank.file.open("rb") as f:
        f.seek(bank.off[i])
        control = bank.unpack(i, f.read(bank.off[i + 1] - bank.off[i]))[j]
    return control


def probe():
    sid = 54805639
    control = source()
    p = bits.p
    x = p.load(bits.PRODUCTS)
    k = x.index[29192, 2]
    assert x.sid[k] == sid
    projected = np.memmap(bits.ROOT / "parents.u8", np.uint8, "r", shape=(len(x.sid), 1152))[k]
    print("bit difference", np.flatnonzero(np.unpackbits(control ^ projected)))
    print(observed_bundle.read_smiles(tables.ASSETS / "identity", np.array([sid]), tables.PINS["identity"]))
    print(*p.native.graph_arrays(p.native.model.store_columns(), sid))
    print("products", np.diff(x.ptr)[k], np.nonzero(x.index == k))


if __name__ == "__main__":
    with usage.Scope() as scope:
        probe()
    print(usage.process(), scope.report())
