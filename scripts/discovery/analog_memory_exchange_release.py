"""Signed exchange positions for raw development calibration."""

from scripts.discovery.analog_memory_exchange import BITS, NAMES
from scripts.discovery.analog_memory_exchange import load as _load

PINS = {
    "history": "ad490a07a288f30810d97950d7e53a05abd5b048d3d225d60b24cebdcad86027",
    "prospective": "6ecd6c3befe348456b88cb1b0eaa305c109a7b633348449e8da4056a49466cd5",
}
__all__ = ("BITS", "NAMES", "PINS", "load")


def load(role):
    return _load(role, PINS[role])
