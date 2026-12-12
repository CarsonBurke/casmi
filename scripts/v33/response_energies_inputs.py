"""Read one authorized energy cohort. Role zero opens only after a signed freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require

ROLES = Path("data/tmp/v33_energy_roles_20261211")
TARGET = Path("data/tmp/v34_energies_20261211")
SEAL = TARGET / "frozen.json"
ORIGINAL = Path("data/tmp/v34_physics_20261211")
TRAINING = "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f"
RESPONSE = Path("data/tmp/v34_response_20261211")
PARENT = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"
SCHEMA = "casmi.v34.energy.v1"
CHANNEL = ("lib", "domain", "adduct", "charge", "lib_id", "domain_id", "adduct_id")


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked(path, expected):
    require(sha(path) == expected, f"changed {path}")
    return path


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["fit", "held"], required=True)
    parser.add_argument("--cohort", required=True, help="SHA256 of the role-specific matched table")
    parser.add_argument("--seal", help="SHA256 of the sealed fit model, required for held")
    return parser


def authorize(role, cohort, seal):
    if role == "fit":
        require(not seal, "unexpected evaluation token")
        return
    require(role == "held" and bool(seal), "held requires a signed freeze")
    model = json.loads(checked(SEAL, seal).read_bytes())
    require(
        model["schema"] == SCHEMA and model["fit_folds"] == [1, 2, 3, 4] and model["held"] == cohort,
        "model has no matching held authorization",
    )
    for path, expected in model["sources"].items():
        checked(Path(path), expected)


def eligible(table, role):
    folds = (1, 2, 3, 4) if role == "fit" else (0,)
    require(
        role in ("fit", "held") and set(table["fold"]) == set(folds),
        "role contains wrong folds",
    )
    require(
        table["pair"].min() >= 0
        and table["pair"].max() < 16_850
        and table.equals(table.sort("pair", "s", "t"))
        and table.filter("selected")["pair"].n_unique()
        == table["pair"].n_unique()
        == table["selected"].sum(),
        "incomplete or unordered cohort",
    )
    for name in ("component", "formula", "owner_x", "owner_y"):
        require(table.group_by(name).agg(pl.col("fold").n_unique())["fold"].max() == 1, "fold crossover")
    identity = ("fold", "row_x", "row_y", "owner_x", "owner_y", "component", "formula", "similarity")
    require(
        table.group_by("pair").agg(pl.struct(*identity).n_unique().alias("k"))["k"].max() == 1,
        "changes within pair",
    )
    # Preserve the original evaluation denominator. The exception cannot
    # admit a quarantined training anchor or a new held measurement.
    out = table.filter(pl.col("eligible") | (pl.col("selected") & (role == "held")))
    ids = out.select("s", "t").to_numpy().ravel()
    require(
        len(ids) > 0
        and len(np.unique(ids)) == len(ids)
        and np.min(ids) >= 0
        and (out["row_x"] != out["row_y"]).all()
        and (out["energy"] > 0).all(),
        "invalid physical slots",
    )
    return out


def cohort(args):
    authorize(args.role, args.cohort, args.seal)
    proof = json.loads((ROLES / f"{args.role}.json").read_bytes())
    require(
        proof["cohort"] == "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"
        and proof["nominations"] == "62869731bfc8195994a4c29728a169f70ad4673aa56399c2ae4009f2b48897b2"
        and proof["role"] == args.role
        and proof["artifact"]["sha256"] == args.cohort,
        "incorrect guard or cohort",
    )
    source = checked(ROLES / f"{args.role}.parquet", args.cohort)
    rows = eligible(pl.read_parquet(source), args.role)
    require(int(rows["eligible"].sum()) == proof["eligible"]["n"], "eligibility count changed")
    return rows


def arrays(table):
    ids = table.select("s", "t").to_numpy().ravel().astype(np.int64)
    rows = table.select("row_x", "row_y").to_numpy().ravel().astype(np.int64)
    return ids, rows
