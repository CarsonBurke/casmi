"""Project observed attachment sites from public NP structures, without sample rows."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import source_selection_issue as source
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_bio_position_20261212")
WORLD = Path("data/tmp/mmp_20261109/world")
PIN = "3b46960d9d2a3b311074ac9cb93031f10e7a653bd60e308d968eb0b0a87ed85e"
C = pl.col


def authenticate():
    parts = sorted(WORLD.glob("*.parquet"))
    signature = hashlib.sha256("".join(f"{digest(p)}  {p}\n" for p in parts).encode()).hexdigest()
    require(signature == PIN and len(parts) == 64, "different NP world")


def cuts(i, blocked):
    mol = pl.read_parquet(WORLD / f"mols-{i:03d}.parquet", columns=["id", "ik14", "key"])
    available = mol.filter(~C("ik14").is_in(blocked.implode()) & ~C("key").is_in(blocked.implode()))
    selected = (
        pl.scan_parquet(WORLD / f"cuts-{i:03d}.parquet")
        .filter((C("n_core") >= C("n_sub")) & (C("n_core") >= 6) & (C("n_sub") > 0) & C("free").is_not_null())
        .select("id", "core", "free", "sub", "sub_formula", "n_core")
        .collect()
        .join(available, on="id", how="inner", validate="m:1")
    )
    return selected, len(mol) - len(available)


def support(frame):
    # The candidate's own branch composition and every positional isomer of it
    # are removed together. A marked core fixes its own formula.
    return frame.with_columns((C("sub_formula").n_unique().over("core") - 1).alias("other"))


def build(profile):
    authenticate()
    banned = source.mask(source.data.index())
    blocked = pl.Series(np.char.decode(banned, "ascii"))
    needed = pl.concat(
        [
            source.data.axes(panel).filter(C("member") & ~C("written")).select("ik14")
            for panel in source.data.PANELS
        ]
    ).unique()
    offers, witnesses = [], []
    masked = 0
    for i in range(4 if profile else 32):
        frame, n = cuts(i, blocked)
        masked += n
        offers.append(frame.join(needed, on="ik14", how="semi"))
        witnesses.append(frame.select("core", "sub_formula").unique())
    targets = pl.concat(offers).unique()
    exact = pl.concat(witnesses).join(targets.select("core").unique(), on="core", how="semi")
    counts = support(exact).select("core", "other").unique()
    result = targets.join(counts, on="core", how="left", validate="m:1")
    require(result["other"].null_count() == 0, "unseen position")
    report = dict(
        block=sha(banned),
        masked=masked,
        keys=result["ik14"].n_unique(),
        cuts=len(result),
        sites=len(counts),
        nonzero=int((result["other"] > 0).sum()),
    )
    print(report, usage.process(), flush=True)
    if not profile:
        path = ROOT / "offers.parquet"
        with path.open("xb") as f:
            result.write_parquet(f)
        path.chmod(0o444)
        return dict(
            stats=report,
            payload=digest(path),
            world=PIN,
            program=digest(__file__),
            mask=digest(source.__file__),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = build(args.profile)
        if result:
            source.io.publish(ROOT / "issue.json", scope, **result)
        else:
            print(scope.report())
