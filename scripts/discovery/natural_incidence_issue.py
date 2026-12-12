"""One blind physical arm. Inputs are the coefficient packet, fixed formula index and raw scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import natural_incidence as ni
from scripts.discovery.lineage_core import check

RAW = Path("data/tmp/discovery_far_panel_20261211/frozen")
ARM = {
    "query": "88dd2becbdb1854d91f1c5553b2c04207758fdb8bfffcf495d80eebe8e682db7",
    "placebo": "1cac7e25a7d9987833b86563766d8243afb338f30ee51821c370a3cc0417fcab",
}


def packed(raw):
    names = raw["molecule_id"].unique(maintain_order=True)
    counts = raw["molecule_id"].rle().struct.field("len").to_numpy().astype(np.int64)
    check(len(counts) == len(names) and raw["spectrum_id"].is_unique().all(), "broken scan roster")
    mass = []
    weight = []
    for m, intensity in raw.select("ms2_mzs", "ms2_normalized_intensities").iter_rows():
        m, it = np.asarray(m), np.asarray(intensity, np.float32)
        check(len(m) == len(it) > 0 and np.all(it >= 0) and it.max() > 0 and np.isfinite(m).all(), "bad peak")
        if len(m) > 128:
            index = np.sort(np.argpartition(-it, 128)[:128])
            m, it = m[index], it[index]
        w = np.sqrt(it.astype(np.float64))
        mass.append(m)
        weight.append((w / w.sum()).astype(np.float32))
    return names, ni.Physical(
        np.arange(len(raw)),
        raw["precursor_mz"].to_numpy(),
        raw["adduct"],
        np.r_[0, np.cumsum([len(x) for x in mass])],
        np.concatenate(mass),
        np.concatenate(weight),
        np.r_[0, counts.cumsum()],
    )


def issue(arm, packet_path, digest, root):
    scope = usage.Scope()
    dest = root / (arm + ".parquet")
    check(not dest.exists() and not dest.with_suffix(".json").exists(), "arm already issued")
    packet = json.loads(checked(packet_path, digest).read_bytes())
    check(
        packet["physical_code"] == receipt.file_digest(Path(ni.__file__))
        and packet["inventory"] == ni.INVENTORY
        and packet["features"] == list(ni.FEATURES),
        "wrong physical reporter",
    )
    data = checked(RAW / arm / "test.parquet", ARM[arm])
    ids, observations = packed(pl.read_parquet(data))
    check(len(ids) == 739 and len(observations.rows) == 1398, "incomplete physical roster")
    x = ni.transform(ni.catalogue(), observations)
    response = pl.DataFrame({"id": ids, **ni.scores(x, packet["models"])})
    response.write_parquet(dest)
    report = {
        "code": receipt.file_digest(Path(__file__)),
        "arm": arm,
        "input": ARM[arm],
        "packet": digest,
        "scores": receipt.file_digest(dest),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(dest.with_suffix(".json"), report)
    print(receipt.file_digest(dest.with_suffix(".json")), report["process"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=ARM)
    cli.add_argument("--packet", type=Path, default=ni.ROOT / "reporter.json")
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--root", type=Path, default=ni.ROOT)
    args = cli.parse_args()
    issue(args.arm, args.packet, args.sha256, args.root)
