import numpy as np

from casmi import usage
from scripts.discovery import atom_menu_inputs as menus


def plan():
    menu, labels = menus.fit()
    for mask in [labels.train, labels.validation]:
        rows = np.flatnonzero(mask)
        ix = (rows, labels.target[rows])
        sid = menu.sid[ix]
        f = menu.groups[ix]
        _, sizes = np.unique(f, return_counts=True)
        print(
            len(rows),
            len(np.unique(sid)),
            len(sizes),
            f.min(),
            f.max(),
            sizes.max(),
            np.bincount(sizes.clip(max=16)),
        )
        print(
            "families",
            len(np.unique(labels.family[rows])),
            "pair identities",
            len(np.unique(np.stack((f, sid), 1), axis=0)),
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        plan()
    print(scope.report(), usage.process())
