"""Verify role joins without opening any exposed labels."""

import numpy as np

from casmi import usage
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery.refit_model_data import require, sha


def run():
    menu, labels = inputs.fit()
    print(
        menu.identity(),
        "held",
        labels.held.sum(),
        "train",
        labels.train.sum(),
        "validation",
        labels.validation.sum(),
        flush=True,
    )
    require(
        not np.intersect1d(labels.family[labels.train], labels.family[labels.held]).size,
        "family crossed validation",
    )
    prod = inputs.products()
    posted = inputs.w1()
    require(np.array_equal(prod["history"].owners, posted.owners), "different historical axes")
    for x in (*prod.values(), posted):
        print(
            x.identity(),
            x.sid.shape,
            x.valid.sum(),
            (~x.valid.any(1)).sum(),
            sha(x.price) if x.price is not None else None,
            flush=True,
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
