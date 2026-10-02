"""Instrument domains: free-text instrument strings mapped to fragmentation/analyser families."""

from __future__ import annotations

import re

DOMAINS = ("timstof", "qtof", "orbitrap", "itft", "iontrap", "qqq", "unknown", "other")
DOMAIN_INDEX = {d: i for i, d in enumerate(DOMAINS)}
# Domains whose m/z values are precise enough for fragment-formula matching.
HIGH_RES = frozenset({"timstof", "qtof", "orbitrap", "itft"})

_RULES: tuple[tuple[str, str], ...] = (
    (r"timstof", "timstof"),
    (r"maldi|fab|ei-|gc-ei|in source|ebeb", "other"),
    (r"ittof", "qtof"),
    (r"itft|it-ft|apci-itft", "itft"),
    (r"orbitrap|qft|q-exactive|exactive|qehf|hybrid ft|esi-ft|lc-esi-ft|\bft\b", "orbitrap"),
    (r"tof|maxis|impact|synapt", "qtof"),
    (r"qqq|qq|quattro|triple", "qqq"),
    (r"ion trap|iontrap|\blit\b|qit|esi-it|lc-esi-it|\bit\b", "iontrap"),
    (r"lc-esi-q$|esi-q$", "qqq"),
)


def instrument_domain(instrument: str | None) -> str:
    if instrument is None:
        return "unknown"
    s = instrument.strip().lower()
    if s in ("", "nan", "n/a", "none", "null"):
        return "unknown"
    for pattern, domain in _RULES:
        if re.search(pattern, s):
            return domain
    return "unknown"
