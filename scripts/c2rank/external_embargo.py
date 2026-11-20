"""The frozen external Enveda confirmation embargo for new c2 training rows."""

import hashlib
from pathlib import Path

import polars as pl

from casmi.chem import hill, parse_formula
from casmi.receipt import file_digest

PANEL = Path("data/splits/panel_enveda_ext_frozen.parquet")
PANEL_SHA = "36e61d184bb2d7cc8ae1785b61437c55f6b028a1ea03f5647a85c869f854441a"
KEY_SHA = "c4f9230dfe1ee56d498c32a0e0759d4308411de3ce2747ce3717a02dd4f89d30"


def normalized_formula(formula):
    return hill(parse_formula(formula))


def load():
    digest = file_digest(PANEL)
    if digest["sha256"] != PANEL_SHA:
        raise ValueError("Frozen Enveda confirmation panel digest changed")
    panel = pl.read_parquet(PANEL, columns=["key", "formula"]).unique()
    keys = sorted(panel["key"].unique().to_list())
    formulas = panel["formula"].unique().to_list()
    normalized = {normalized_formula(f) for f in formulas}
    if (len(keys) != 110 or len(formulas) != 109 or len(normalized) != 109
            or hashlib.sha256("\n".join(keys).encode()).hexdigest() != KEY_SHA):
        raise ValueError("Frozen Enveda confirmation key/formula binding changed")
    receipt = {"path": str(PANEL), "source": digest, "key_list_sha256": KEY_SHA,
               "keys": len(keys), "normalized_formulas": len(normalized),
               "formula_sha256": hashlib.sha256("\n".join(sorted(normalized)).encode()).hexdigest()}
    return frozenset(keys), frozenset(normalized), receipt


def partition(rows, key, formula, guard):
    """Return the permitted rows and aggregate veto counts without exporting denied identities."""
    keys, formulas, _ = guard
    # Normalize each distinct formula once. An unresolved identity or formula cannot be admitted.
    normalized = {}
    for f in rows[formula].drop_nulls().unique():
        try:
            normalized[f] = normalized_formula(f)
        except ValueError:
            normalized[f] = None
    mapped = rows[formula].replace_strict(normalized, default=None)
    key_hit = rows[key].is_in(sorted(keys)).fill_null(False)
    formula_hit = mapped.is_in(sorted(formulas)).fill_null(False)
    resolved_key = rows[key].str.contains(r"^[A-Z]{14}$").fill_null(False)
    unresolved = ~resolved_key | mapped.is_null() | (mapped == "").fill_null(False)
    denied = key_hit | formula_hit | unresolved
    return rows.filter(~denied), {
        "rows_examined": len(rows), "key_overlaps": int(key_hit.sum()),
        "formula_overlaps": int(formula_hit.sum()), "unresolved": int(unresolved.sum()),
        "rows_vetoed": int(denied.sum()),
    }


def assert_clear(rows, key, formula, guard, *, name):
    _, counts = partition(rows, key, formula, guard)
    if counts["rows_vetoed"]:
        raise ValueError(f"Frozen Enveda confirmation embargo in {name}: {counts}")
    return counts
