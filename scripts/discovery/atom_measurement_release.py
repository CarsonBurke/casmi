"""Signed physical inputs. Both historical menus share the same acquisition axis."""

from scripts.discovery import atom_measurement_store as store

PINS = {
    "fit": "d9fa0158146ec96d623f56640fe9eb52a55d510cfbe56f71e3e9356560f8844e",
    "history": "0d28c2700340c0804125249e1234b4333e74fbf156a97cbe2fd78d5b348b420f",
    "prospective": "ec5e7cb7bdcbcf4002c0a9cd00ffc3bd7fdfa3c37440e990dcf4dfdfeb50cdab",
}


def load(role):
    return store.load(role, PINS[role])
