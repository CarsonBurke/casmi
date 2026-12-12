"""Issue grade-only cached support counts from the registered old acquisition filter."""

from __future__ import annotations

import json
from io import BytesIO

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import prospective
from scripts.discovery import prospective_audit as audit
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_frame as frame
from scripts.discovery import prospective_judge as judge
from scripts.discovery import prospective_masks as masks
from scripts.discovery.prospective_frame import require, sha

OUTPUT = frame.ROOT / "counts.parquet"
AUDIT = "0b7e12e5b36d558a63663fbd50b9a87af4f95de302174c5d330bf9c2ff973152"
MAP = {
    "n_raw": "total",
    "n_supported": "supported",
    "n_dimers": "dimer",
    "n_in_corpus": "in_corpus",
    "n_known": "known_adduct_in_corpus",
    "n_high": "high_res_and_known",
    "n_high_min3": "high_res_known_3_peaks",
    "n_old_usable": "old_usable",
}


def counts(raw, meta, owners, screen):
    n = len(owners)
    group = meta["group"].to_numpy()
    require(np.array_equal(owners["molecule_id"].to_numpy(), screen["owners"]), "wrong draw")
    known = (meta["adduct_id"].fill_null(-1) >= 0).to_numpy()
    high = known & meta["high_res"].fill_null(False).to_numpy()
    minimum = high & (meta["n_peaks"].fill_null(0) >= 3).to_numpy()
    ppm = (meta["ppm"].abs() <= 20).fill_null(False).to_numpy()
    flags = {
        "n_raw": np.ones(len(meta), bool),
        "n_supported": raw["adduct"].is_in(frame.VOCAB.read_text().splitlines()).to_numpy(),
        "n_dimers": raw["adduct"].str.starts_with("[2M").to_numpy(),
        "n_in_corpus": meta["scan"].is_not_null().to_numpy(),
        "n_known": known,
        "n_high": high,
        "n_high_min3": minimum,
        "n_old_usable": minimum & ppm,
        "n_in_corpus_20": ppm & meta["scan"].is_not_null().to_numpy(),
        "n_known20": ppm & known,
    }
    output = {k: np.bincount(group[mask], minlength=n).astype(np.int32) for k, mask in flags.items()}
    for i, label in enumerate(("fit", "development")):
        hits = [pair["query"] for pair in screen["contacts"] if pair["role"] == i]
        output["n_" + label + "_contacts"] = np.bincount(hits, minlength=n).astype(np.int32)
    table = owners.select("molecule_id").hstack(pl.DataFrame(output))
    return table.with_columns(
        failed_only_ppm=(pl.col("n_high_min3") > 0) & (pl.col("n_old_usable") == 0),
        failed_before_ppm=pl.col("n_high_min3") == 0,
    )


def run():
    require(not OUTPUT.exists(), "existing support counts")
    doc = json.loads(custody.bound(audit.OUTPUT, AUDIT))
    screen = json.loads(custody.bound(masks.SCREEN, masks.DIGEST))
    require(doc["receipt"] == screen["receipt"] == judge.PIN, "different input population")
    raw = pl.read_parquet(prospective.load(judge.PIN), columns=["molecule_id", "adduct"])
    ids = raw["molecule_id"].unique(maintain_order=True).to_numpy()
    owners = judge.attach(ids, judge.PIN)
    _, scans = judge.private(judge.PIN)
    table = counts(raw, audit.metadata(scans, owners), owners, screen)
    for name in ("all", *custody.NAMES):
        observed = table if name == "all" else table.filter(owners["source"] == name)
        expected = doc["summary"][name]
        for col, field in MAP.items():
            require(
                observed[col].sum() == expected["scans"][field]
                and (observed[col] > 0).sum() == expected["owners"][field],
                "failed old-selector replay",
            )
    data = BytesIO()
    table.write_parquet(data)
    with OUTPUT.open("xb") as file:
        file.write(data.getbuffer())
    print(sha(OUTPUT), table.select(pl.exclude("molecule_id")).sum().row(0, named=True))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
