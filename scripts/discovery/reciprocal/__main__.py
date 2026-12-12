"""Runs this group's `__init__.py`, formerly `scripts/discovery/reciprocal/__init__.py`, as the main module:
`python -m scripts.discovery.reciprocal` runs it as it ran before it became a package (`casmi.lab.layout`).

Its code runs in this module's namespace, so `__main__` holds its definitions (for pickles and `multiprocessing`)
and its relative imports resolve within its package."""

import importlib.util

_spec = importlib.util.find_spec(__package__)
__file__ = _spec.origin
exec(_spec.loader.get_code(__package__), globals())
