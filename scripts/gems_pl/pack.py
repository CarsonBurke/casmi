"""Share one CPU-built calibration pack across the open and closed scoring contexts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.data.domains import DOMAIN_INDEX
from casmi.e2s.kpack import rows_id
from casmi.forward.refit import signed
from casmi.omni.evaluate import pack
from casmi.spectra import SpectrumStore


class SingleAcquisitions:
    """Physical peaks are shared by the tested adduct and candidate-context hypotheses."""

    def __init__(self, data: Path, rows: pl.DataFrame, logical_path: Path):
        self.path = logical_path
        sources = {name: SpectrumStore(data / name) for name in rows["store"].unique().to_list()}
        source = next(iter(sources.values()))
        self.adducts = source.adducts
        self.precursor_mz = rows["precursor_mz"].to_numpy()
        self.adduct_id = np.array([self.adducts.names.index(a) for a in rows["hypothesis"]], dtype=np.int16)
        self.ce = np.full((len(rows), source.ce.shape[1]), np.nan, np.float32)
        self.domain_id = np.full(len(rows), DOMAIN_INDEX["unknown"], np.int64)
        self.lib_id = np.full(len(rows), -1, np.int64)
        physical = {}
        self.arrays = []
        for name, scan in rows.select("store", "source_scan").iter_rows():
            key = name, scan
            if key not in physical:
                mz, intensity = sources[name].peaks(scan)
                keep = np.argsort(-intensity, kind="stable")[:60]
                keep.sort()
                physical[key] = mz[keep], intensity[keep]
            self.arrays.append(physical[key])

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.arrays[i]


def contexts(rivals: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    pair = truth.select("case_id").unique()
    closed = pl.concat((rivals.join(pair, on="case_id", how="semi").with_columns(is_true=pl.lit(False)), truth))
    opened = rivals.with_columns(is_true=pl.lit(False), state=pl.lit("open"))
    return pl.concat((opened, closed.with_columns(state=pl.lit("closed"))))


def build(data: Path, roster: Path, grounding: Path, out: Path) -> dict:
    manifest = json.loads((roster / "manifest.json").read_text())
    meta = json.loads((grounding / "manifest.json").read_text())
    if meta["input"] != receipt.file_digest(roster / "manifest.json"):
        raise ValueError("grounding addresses a different mass roster")
    paths = {k: signed(roster / f"{k}.parquet", manifest["outputs"][f"{k}.parquet"])
             for k in ("cases", "open", "inserts")}
    shares = signed(grounding / "grounded.parquet", meta["scores"])
    case_fields = ["case_id", "source_scan", "precursor_mz", "store"]
    cases = pl.read_parquet(paths["cases"]).filter(pl.col("open_size").is_between(1, 7))
    fields = ["case_id", "hypothesis", "metric_key", "formula", "smiles"]
    open_rows, inserts = (pl.read_parquet(paths[k], columns=fields)
                          .filter(pl.col("case_id").is_in(cases["case_id"].implode())) for k in ("open", "inserts"))
    rows = contexts(open_rows, inserts.with_columns(is_true=pl.lit(True)))
    if rows.select("case_id", "state", "hypothesis", "metric_key").n_unique() != len(rows):
        raise ValueError("a candidate occurs twice in a calibration context")
    physical = (rows.select("case_id", "hypothesis").unique().sort("case_id", "hypothesis")
                .with_row_index("acquisition").join(cases.select(case_fields), on="case_id", validate="m:1")
                .sort("acquisition"))
    state_fields = ["case_id", "state", "hypothesis"]
    ledger = (rows.select(*state_fields).unique().sort(*state_fields).with_row_index("qid")
              .join(physical.select("case_id", "hypothesis", "acquisition"), on=["case_id", "hypothesis"], validate="m:1"))
    queries = ledger.select("qid", spectra=pl.concat_list(pl.col("acquisition").cast(pl.Int64))).sort("qid")
    t = (rows.join(ledger.select(*state_fields, "qid"), on=state_fields, validate="m:1")
         .rename({"metric_key": "ik14"})
         .join(pl.read_parquet(shares), on=["case_id", "hypothesis", "formula"], validate="m:1")
         .with_columns(key=pl.col("ik14")).sort("qid", "ik14"))
    if t.height != rows.height:
        raise ValueError("calibration hypotheses have missing grounding records")
    spectra = SingleAcquisitions(data, physical, paths["cases"])
    pack(out, t, queries, spectra, SimpleNamespace(max_peaks=60, intensity_power=.5),
         {"roster": roster / "manifest.json", "grounding": grounding / "manifest.json"}, workers=grant())
    np.save(out / "raw_peaks.npy", np.array([len(mz) for mz, _ in spectra.arrays], np.int32), allow_pickle=False)
    ledger.write_parquet(out / "contexts.parquet")
    physical.write_parquet(out / "acquisitions.parquet")
    meta_path = out / "build.json"
    result = json.loads(meta_path.read_text()) | {"rows_id": rows_id(out / "packed")}
    receipt.write(meta_path, result)
    return result | {"open_closed_rows": len(rows), "distinct_physical_hypotheses": len(physical)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--grounding", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp, usage.Scope() as scope:
        out = Path(tmp)
        result = build(args.data, args.roster, args.grounding, out)
        result["usage"] = scope.report()
        receipt.write(out / "manifest.json", result)
        out.rename(args.out)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
