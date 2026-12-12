"""Read both public model-input contracts without touching any answers."""

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory, analog_memory_local, rel_issue
from scripts.discovery.refit_model_data import require


def verify(provider):
    for role in ("fit", "receiver"):
        menu = getattr(rel_issue, "load_" + role)()
        for controls in (False, True):
            table = provider.load(role, controls=controls)
            require(
                not table.values.flags.writeable
                and not table.owners.flags.writeable
                and np.array_equal(table.owners, menu.owners)
                and table.menu == menu.sha256
                and table.values.shape[:2] == menu.sid.shape,
                "wrong evidence channel",
            )
            print(role, "controls" if controls else "model", table.sha256, table.values.shape, table.names)
            del table
        del menu


if __name__ == "__main__":
    with usage.Scope() as scope:
        verify(analog_memory)
        verify(analog_memory_local)
    print(usage.process(), scope.report())
