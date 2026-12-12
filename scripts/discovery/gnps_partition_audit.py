"""Aggregate naming conventions in public GNPS2 metadata only.

Partition 7 has no confirmed depositor trail in our sources. Never request
peak data or retain a catalogue row, structure, owner key or accession.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from subprocess import PIPE, Popen

import polars as pl

from casmi import usage
from casmi.data.gnps import _ISOMERS
from scripts.discovery import panel_allowlist

URL = "https://library.gnps2.org/api/libraries/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-7/spectra"
PUBLIC = Path("data/library_open_v2/structures.parquet")
SIZE = 103263994
COUNT = 133671


def catalogue(stream, digest, chunk=1 << 19):
    """Stream a single JSON array of metadata objects. Discard consumed text."""
    decoder = json.JSONDecoder()
    utf = codecs.getincrementaldecoder("utf-8")()
    buf, pos, expect = "", 0, "["
    while True:
        data = stream.read(chunk)
        digest.update(data)
        buf, pos = buf[pos:] + utf.decode(data, final=not data), 0
        while pos < len(buf):
            char = buf[pos]
            if char.isspace():
                pos += 1
                continue
            if char == "]" and expect == ",":
                pos += 1
                expect = "end"
            elif char == expect and char in "[,":
                pos += 1
                expect = "row"
            elif char == "{" and expect == "row":
                try:
                    row, pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if not data or len(buf) - pos > 65536:
                        raise ValueError("invalid catalogue record") from None
                    break
                if any(isinstance(v, (dict, list)) for v in row.values()):
                    raise ValueError("expected flat metadata only")
                yield row
                expect = ","
            else:
                raise ValueError("invalid catalogue layout")
        if not data:
            break
    if expect != "end":
        raise ValueError("truncated catalogue")


def declaration(name):
    match = _ISOMERS.search(name or "")
    return tuple(map(int, match.groups())) if match else None


def census(rows, existing):
    totals, owners, histogram = Counter(), {}, Counter()
    for row in rows:
        totals["assignments"] += 1
        totals["unknown_instrument"] += (row["instrument"] or "").lower() in {"", "unknown", "n/a"}
        raw, label = (declaration(row[f]) for f in ("submitted_name", "compound_name"))
        totals["missing_original"] += raw is None
        totals["missing_rendered"] += label is None
        key = (row["inchikey"] or "").split("-")[0]
        valid = bool(re.fullmatch("[A-Z]{14}", key))
        totals["invalid_key"] += not valid
        totals["known_assignment"] += valid and key in existing
        if valid:
            owners.setdefault(key, 0)
        if raw != label or raw is None:
            totals["unresolved"] += 1
            if valid:
                owners[key] |= 8
            continue
        n, peaks = raw
        single = n == 0
        totals["single"] += single
        totals["multiple_peaks"] += peaks > 1
        totals["single_multiple_peaks"] += single and peaks > 1
        totals["single_one_peak"] += single and peaks == 1
        totals["zero_peaks"] += not peaks
        histogram[f"{min(n, 10)}:{min(peaks, 5)}"] += 1
        if valid:
            owners[key] |= (1 if single else 2) | (4 if single and peaks == 1 else 0)
    return dict(
        assignments=totals,
        owner_keys=len(owners),
        known_keys=sum(k in existing for k in owners),
        single_only=sum(v in (1, 5) for v in owners.values()),
        mixed=sum(v & 3 == 3 for v in owners.values()),
        single_only_with_one_peak_example_new=sum(v == 5 and k not in existing for k, v in owners.items()),
        other_isomers_by_observed_peaks_capped_10_5=histogram,
    )


def main():
    with usage.Scope() as scope:
        with PUBLIC.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != panel_allowlist.STRUCTURES_SHA:
                raise ValueError("wrong public reference")
        data = pl.read_parquet(PUBLIC, columns=["key", "train_ik14s"])
        existing = set(data["key"])
        existing.update(data["train_ik14s"].explode(empty_as_null=False).drop_nulls())
        digest = hashlib.sha256()
        command = [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--max-filesize",
            str(SIZE),
            "--max-time",
            "107",
            URL,
        ]
        with Popen(command, stdout=PIPE) as response:
            report = census(catalogue(response.stdout, digest), existing)
            if response.wait():
                raise ValueError("catalogue transfer failed")
        if report["assignments"]["assignments"] != COUNT:
            raise ValueError("different list")
        print(json.dumps(dict(metadata_sha256=digest.hexdigest(), **report, usage=usage.process())))
    print(scope.report())


if __name__ == "__main__":
    main()
