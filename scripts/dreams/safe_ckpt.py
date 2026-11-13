"""Load an untrusted Lightning checkpoint without executing pickled code.

Only tensor-rebuild functions, storages and plain containers resolve to real objects; every other global
(Lightning modules, argparse.Namespace, DreaMS preprocessors) becomes an inert `Stub` that records the
constructor arguments and state, so hyperparameters stay readable and nothing from the file runs.
"""

from __future__ import annotations

import collections
import pickle
import types

import torch

ALLOWED = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
    ("torch", "Size"): torch.Size,
    ("torch", "float32"): torch.float32,
    ("torch", "float64"): torch.float64,
    ("builtins", "set"): set,
    ("builtins", "frozenset"): frozenset,
    ("builtins", "slice"): slice,
}


class Stub:
    def __init__(self, *args, **kwargs):
        self._args, self._kwargs = args, kwargs

    def __setstate__(self, state):
        self._state = state
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __call__(self, *args, **kwargs):
        return Stub(*args, **kwargs)

    def __repr__(self):
        return f"Stub({self._name}, {self.__dict__.get('_state', self._args)!r})"


def stub_type(module: str, name: str) -> type:
    return type(name, (Stub,), {"_name": f"{module}.{name}"})


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return ALLOWED[(module, name)]
        if module == "torch" and name.endswith("Storage"):
            return getattr(torch, name)
        return stub_type(module, name)


safe_pickle = types.ModuleType("safe_pickle")
safe_pickle.Unpickler = Unpickler
safe_pickle.load = lambda f, **kw: Unpickler(f, **kw).load()
safe_pickle.__name__ = "pickle"  # torch.load checks the module name only for its own pickle protocol handling


def load(path) -> dict:
    return torch.load(path, map_location="cpu", pickle_module=safe_pickle, weights_only=False)
