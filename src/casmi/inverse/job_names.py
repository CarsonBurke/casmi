"""Readable experiment labels, separate from exact execution identities."""

import re


def experiment_name(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
        raise ValueError("experiment name must be a nonempty lowercase kebab-case label")
    return value
