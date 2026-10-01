"""Dataclass configs with nested `key=value` command-line overrides."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields, is_dataclass
from pathlib import Path


def _apply(obj, overrides: dict, prefix: str = "") -> None:
    names = {f.name for f in fields(obj)}
    for k, v in overrides.items():
        if k not in names:
            raise KeyError(f"unknown option {prefix}{k}")
        cur = getattr(obj, k)
        if is_dataclass(cur):
            _apply(cur, v, f"{prefix}{k}.")
        else:
            setattr(obj, k, v)


def parse_config[T](cfg: T, argv: list[str] | None = None) -> T:
    """`--config file.json` and `--set a=1 model.b=2` (values parsed as JSON, else kept as strings)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    overrides: dict = json.loads(args.config.read_text()) if args.config else {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        *path, last = k.split(".")
        node = overrides
        for p in path:
            node = node.setdefault(p, {})
        try:
            node[last] = json.loads(v)
        except json.JSONDecodeError:
            node[last] = v
    _apply(cfg, overrides)
    return cfg
