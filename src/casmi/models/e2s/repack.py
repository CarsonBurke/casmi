from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.models.e2s.kpack import PackedSpectra
from casmi.core.spectra import CORPUS, SpectrumStore

DERIVED = ("spectra", "edges*.npz", "count.json", "scores", "report*.json", "panelread*.json", "same_formula*.json",
           "repack.json")


def source_store(src: Path) -> Path:
    build = src / "build.json"
    store = json.loads(build.read_text()).get("store") if build.exists() else None
    return Path(store) if store else CORPUS / "spectra_store"


def check(old: PackedSpectra, spectra, ids: np.ndarray, power: float, sample: int = 2000) -> None:
    conditions = PackedSpectra._conditions(spectra, PackedSpectra._kept(spectra, ids))
    for k, v in conditions.items():
        if not np.array_equal(np.asarray(getattr(old, k)), v, equal_nan=v.dtype.kind == "f"):
            raise ValueError(f"the store's {k} differs from the source pack's: not the store it was packed from")
    old_len = np.diff(old.off)
    for s in ids[np.linspace(0, len(ids) - 1, min(sample, len(ids))).astype(int)] if len(ids) else []:
        mz, w, _ = PackedSpectra._peaks(spectra, s, int(old_len[s]), power, False, 0.0, 0.0)
        a, b = old.off[s], old.off[s + 1]
        if not (np.array_equal(old.mz[a:b], mz) and np.array_equal(old.w[a:b], w)):
            raise ValueError(f"spectrum {s}: the source's peaks or weights differ from the store's at power {power}")


def repack(src: Path, out: Path, max_peaks: int, power: float = 0.5) -> dict:
    if out.exists():
        raise FileExistsError(f"{out} exists")
    old = PackedSpectra.load(src / "spectra")
    if old.feat is not None:
        raise ValueError("the source pack has per-peak features: repack does not rebuild them")
    store = source_store(src)
    spectra = SpectrumStore(store)
    ids = np.flatnonzero(np.asarray(old.kept))
    check(old, spectra, ids, power)
    out.mkdir(parents=True)
    linked = []
    for entry in sorted(src.iterdir()):
        if not any(entry.match(p) for p in DERIVED):
            (out / entry.name).symlink_to(entry.resolve())
            linked.append(entry.name)
    new = PackedSpectra.write(spectra, out / "spectra", ids, max_peaks=max_peaks, power=power)
    n_old, n_new = int(old.off[-1]), int(new.off[-1])
    record = {"src": str(src.resolve()), "store": str(store.resolve()), "max_peaks": max_peaks, "power": power,
              "spectra": len(ids), "peaks": n_new, "source_peaks": n_old, "factor": n_new / max(n_old, 1),
              "cut": int((np.diff(spectra.peak_off)[ids] > max_peaks).sum()), "linked": linked}
    (out / "repack.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def past_cap(spectra: PackedSpectra, queries: pl.DataFrame, cap: int) -> pl.DataFrame:
    n = np.diff(spectra.off)
    share = np.zeros(len(n))
    for s in np.flatnonzero(n > cap):
        w = np.sort(np.asarray(spectra.w[spectra.off[s]: spectra.off[s + 1]], np.float64))[::-1]
        share[s] = w[cap:].sum() / w.sum()
    return (queries.explode("spectra", empty_as_null=True).drop_nulls("spectra")
            .with_columns(cut=pl.col("spectra").map_batches(lambda x: pl.Series(n[x.to_numpy()] > cap)),
                          past=pl.col("spectra").map_batches(lambda x: pl.Series(share[x.to_numpy()])))
            .group_by("qid", maintain_order=True).agg(cut=pl.col("cut").any(), n_cut=pl.col("cut").sum(),
                                                       past=pl.col("past").mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-peaks", type=int)
    ap.add_argument("--power", type=float, default=0.5, help="the intensity power the source was packed at")
    ap.add_argument("--strata", type=int, metavar="CAP", help="instead: write `--out`/peak_strata.parquet, what a "
                    "CAP-peak pack drops per query of the evaluation build `--out` (`past_cap`)")
    args = ap.parse_args()
    if args.strata:
        cap = args.strata
        t = past_cap(PackedSpectra.load(args.out / "spectra"), pl.read_parquet(args.out / "queries.parquet"), cap)
        t.write_parquet(args.out / "peak_strata.parquet")
        print(json.dumps({"cap": cap, "queries": t.height, "cut": int(t["cut"].sum()), "past_mean": t["past"].mean()}))
        return
    if args.src is None or args.max_peaks is None:
        ap.error("a repack needs --src and --max-peaks")
    print(json.dumps({k: v for k, v in repack(args.src, args.out, args.max_peaks, args.power).items() if k != "linked"}))


if __name__ == "__main__":
    main()
