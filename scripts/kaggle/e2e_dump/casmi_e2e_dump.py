from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys

TARGET = "casmi.submit"


def _wrap(module) -> None:
    import functools
    import itertools
    import json
    from pathlib import Path

    real = module.predict
    out = Path(os.environ["CASMI_WORK"]).resolve().parent / "stage2"
    counter = itertools.count()

    @functools.wraps(real)
    def predict(ranker, table, *args, **kwargs):
        scores = real(ranker, table, *args, **kwargs)
        if Path(ranker).name == "ranker_s2":
            try:
                import polars as pl

                out.mkdir(parents=True, exist_ok=True)
                stem = out / f"{os.getpid()}-{next(counter)}"
                table.with_columns(pl.Series("stage2_score", scores)).write_parquet(stem.with_suffix(".parquet"))
                stem.with_suffix(".json").write_text(json.dumps(
                    {"ranker": str(Path(ranker).resolve()), "rows": table.height, "module": module.__file__,
                     "args": [repr(a) for a in args], "kwargs": sorted(kwargs)}) + "\n")
                print(f"casmi_e2e_dump: stage 2 on {table.height} rows -> {stem}.parquet", flush=True)
            except Exception as e:  # noqa: BLE001 - the dump must never fail the run it observes
                print(f"casmi_e2e_dump: dump failed: {e!r}", flush=True)
        return scores

    module.predict = predict


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _wrap(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


if os.environ.get("CASMI_TREE") and os.environ.get("CASMI_WORK"):
    sys.meta_path.insert(0, _Finder())
