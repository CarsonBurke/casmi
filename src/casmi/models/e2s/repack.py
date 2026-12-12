"""A packed directory (kgroups, ksel, an omni evaluation build) again under another peak cap, beside the original.

    python -m casmi.e2s.repack --src data/e2s/kgroups --out data/e2s/kgroups512 --max-peaks 512
    python -m casmi.e2s.repack --out data/e2s/omni/w1-512 --strata 128   # per query, what the 128 cap drops

Every pack today keeps each spectrum's 128 strongest peaks (fwd-v2's `max_peaks`); the corpus store keeps up to 512.
The repack writes `spectra/` again (`PackedSpectra.write`, streamed) for exactly the spectra the source kept, from
the store the source was packed from: the corpus's, or the `store` an evaluation build recorded in build.json. Every
other entry of the source is linked, except what the peaks determine and must be made again under the new cap: edge
counts (`edges*.npz`, `count.json`, recounted by their own stages) and anything read from them (scores, reports).

Checks, before anything is written: every per-spectrum column the new pack would hold equals the source's (the same
store and spectra), and a spread sample of the source's spectra, recomputed from the store at the lengths the source
kept, has its peaks and weights (the same intensity power). `repack.json` records the source, the cap, and the peak totals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.kpack import PackedSpectra
from casmi.spectra import CORPUS, SpectrumStore

# What the peaks determine: not linked, made again under the new cap.
DERIVED = ("spectra", "edges*.npz", "count.json", "scores", "report*.json", "panelread*.json", "same_formula*.json",
           "repack.json")


def source_store(src: Path) -> Path:
    """The spectrum store `src` was packed from: an evaluation build's recorded `store`, else the corpus's."""
    build = src / "build.json"
    store = json.loads(build.read_text()).get("store") if build.exists() else None
    return Path(store) if store else CORPUS / "spectra_store"


def check(old: PackedSpectra, spectra, ids: np.ndarray, power: float, sample: int = 2000) -> None:
    """Raises unless the store and power reproduce the source pack: its per-spectrum columns, and the peaks and
    weights of a spread sample of its spectra, each recomputed at the length the source kept."""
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
    """Per query of an evaluation build (`queries.parquet`: qid, spectra) what a `cap`-peak pack of its spectra drops
    from this (wider) pack: `cut` whether any of its spectra holds more than `cap` peaks here (a query with none reads
    the same peaks under both caps), `n_cut` how many, and `past` the mean over its spectra of the weight share past
    the `cap` strongest peaks (0 for an uncut spectrum)."""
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
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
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
