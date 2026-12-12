"""Single-use in-memory contrasts against a final v13 issue. Never writes candidate data."""

from __future__ import annotations

import json
from importlib import import_module
from time import perf_counter

import numpy as np
import polars as pl


def change(base, arm, keys):
    """Count ordered metric changes even if providers choose different literal spellings."""
    if not base["qid"].equals(arm["qid"]):
        raise ValueError("different owner axes")
    first = lists = replacements = positions = 0
    count = 0
    for left, right in zip(base["smiles"], arm["smiles"], strict=True):
        a, b = ([keys[s] for s in sequence] for sequence in (left, right))
        first += a[:1] != b[:1]
        lists += a != b
        replacements += len(set(b) - set(a))
        positions += sum(x != y for x, y in zip(a, b, strict=False)) + abs(len(a) - len(b))
        count += len(b)
    return dict(
        owners=base.height, first=first, lists=lists, new=replacements, positions=positions, output=count
    )


def read(name):
    return import_module("casmi.discovery_" + name).evidence


def combine(terms, get):
    delta = None
    offers = []
    for name, weight in terms.items():
        d, extra = get(name)
        if d is not None:
            if d.dtype != np.float64 or d.ndim != 1 or not np.isfinite(d).all():
                raise ValueError("malformed source delta")
            value = d if weight == 1.0 else weight * d
            if delta is not None and delta.shape != value.shape:
                raise ValueError("different source axes")
            delta = value if delta is None else delta + value
        if extra is not None:
            if weight != 1.0:
                raise ValueError("new candidates require absolute pricing")
            offers.append(extra)
    return delta, pl.concat(offers) if offers else None


def issue(slots, scores, *, apply, issuer, selected, plans, visible, loader=read, **context):
    tape = {}
    timings = {}

    def get(name):
        if name not in tape:
            t0 = perf_counter()
            view = np.asarray(scores, dtype=np.float64).copy()
            view.flags.writeable = False
            d, extra = loader(name)(slots.clone(), view, **context)
            if d is not None and (not isinstance(d, np.ndarray) or d.shape != view.shape):
                raise ValueError("unaligned provider output")
            tape[name] = (d, extra)
            timings[name] = round(perf_counter() - t0, 3)
        return tape[name]

    def replay(name, keys):
        terms = plans[name]
        provider = (lambda *_: combine(terms, get)) if terms else None
        offers, values, audit = apply(slots, scores, provider)
        if not np.isfinite(values).all():
            raise ValueError("invalid final score")
        listed, keys = issuer(offers, values, key_map=keys, workers=context["workers"])
        return offers, values, listed, keys, audit

    # Freeze the actual submission before considering any optional visible-only comparison.
    final, values, issued, keys, audit = replay(selected, None)
    if visible:
        reports = {}
        for name in plans:
            if name == selected:
                continue
            _, _, arm, keys, info = replay(name, keys)
            reports[name] = dict(**change(issued, arm, keys), **info)
        print(
            "v13 contrasts "
            + json.dumps(
                dict(selected=selected, issue=audit, comparisons=reports, seconds=timings), allow_nan=False
            ),
            flush=True,
        )
    return final, values, issued
