"""Build paired single-acquisition mass windows for labelled open-set calibration."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES, formula_vector, parse_adduct, parse_formula
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.forward.refit import signed
from scripts.bench.refit_inverse import AUDIT, CORPUS_KEYS_SHA, bound
from scripts.gems_pl.public_audit import eligible_public


ADDUCTS = ("[M+H]+", "[M+Na]+")
PPM = 10e-6
SIM = Path("tmp/simdata_20261124")
NP_STORE = Path("bench/np-series/input-v1/input/spectra_store")
PUBLIC_STORE = Path("corpus/spectra_store")
PUBLIC_LIBRARIES = ("gnps", "pluskal_ms2", "riken", "spectraverse", "massbank", "mona", "masaryk", "msdial")


def neutral(formula: str) -> float:
    return float(formula_vector(parse_formula(formula)) @ ELEMENT_MASSES)


def windows(mass: np.ndarray, precursor: np.ndarray, adduct_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate slices equivalent to |observed - theoretical| <= 10 ppm of theoretical."""
    adduct = parse_adduct(adduct_name)
    low = adduct.neutral_mass(precursor / (1 + PPM))
    high = adduct.neutral_mass(precursor / (1 - PPM))
    return np.searchsorted(mass, low), np.searchsorted(mass, high, side="right")


def read_inputs(data: Path) -> tuple[dict[str, Path], dict]:
    pool_dir, guard_dir = data / SIM / "pool-v2", data / SIM / "guard-v2"
    pool_meta = json.loads((pool_dir / "manifest.json").read_text())
    guard_meta = json.loads((guard_dir / "manifest.json").read_text())
    if pool_meta["inputs"]["guard"] != receipt.file_digest(guard_dir / "manifest.json"):
        raise ValueError("the mass pool is bound to another holdout audit")
    archive = bound(data / AUDIT / "corrected_corpus_metric_keys.parquet", CORPUS_KEYS_SHA)
    native = data / SIM / "np500-native"
    native_meta = json.loads((native / "manifest.json").read_text())
    series = data / "bench/series-guard/v2"
    series_meta = json.loads((series / "manifest.json").read_text())
    catalogue = data / "e2s/isomers"
    anchors = json.loads((catalogue / "anchors/manifest.json").read_text())
    build = json.loads((catalogue / "meta.json").read_text())["build"]
    if (anchors["corpus"] != receipt.file_digest(data / "corpus/structures.parquet")
            or anchors["build"] != build or pool_meta["catalogue"] != build):
        raise ValueError("the NP membership index addresses another corpus or catalogue generation")
    paths = {
        "mass": signed(pool_dir / "neutral-mass.npy", pool_meta["outputs"]["neutral-mass.npy"]),
        "pool": signed(pool_dir / "np-catalogue.parquet", pool_meta["outputs"]["np-catalogue.parquet"]),
        "outer": signed(guard_dir / "outer-keys.parquet", guard_meta["outputs"]["outer-keys.parquet"]),
        "np_rows": signed(native / "panel.parquet", native_meta["inputs"]["panel.parquet"]),
        "np_queries": signed(native / "queries.parquet", native_meta["inputs"]["queries.parquet"]),
        "public_queries": data / "eval_lists/v1/queries.parquet",
        "public_keys": archive,
        "np_metadata": data / NP_STORE / "meta.parquet",
        "public_metadata": data / PUBLIC_STORE / "meta.parquet",
        "np_formula": data / "tmp/verifier_20261122/np500/query_list.parquet",
        "extra_series": signed(series / "held-corpus.parquet", series_meta["outputs"]["held-corpus.parquet"]),
        "anchor_rows": catalogue / "anchors/own.npy",
        "pool_receipt": pool_dir / "manifest.json",
        "guard_receipt": guard_dir / "manifest.json",
    }
    inputs = {k: receipt.file_digest(p) for k, p in paths.items()}
    # The catalogue flags are large and shared. Their released build and this file's identity bind the lookup.
    flags = catalogue / "flags.npy"
    stamp = flags.stat()
    inputs["anchor_flags"] = {"bytes": stamp.st_size, "mtime_ns": stamp.st_mtime_ns, "build": anchors["build"]}
    paths["anchor_flags"] = flags
    return paths, inputs


def bind_np_owners(data: Path, queries: pl.DataFrame, paths: dict[str, Path], inputs: dict) -> pl.DataFrame:
    root = data / "bench/np-series/input-v1"
    manifest = json.loads((root / "manifest.json").read_text())
    answers, owners = (signed(root / n, manifest["outputs"][n]) for n in ("answers.parquet", "input/queries.parquet"))
    keys = pl.read_parquet(paths["np_formula"], columns=["qid", "key", "formula"])
    release = (pl.read_parquet(answers, columns=["key", "molecule_id"])
               .join(pl.read_parquet(owners, columns=["mol_id", "molecule_id"]), on="molecule_id", validate="1:1"))
    inputs.update(np_answers=receipt.file_digest(answers), np_owners=receipt.file_digest(owners))
    return queries.join(keys, on="qid", validate="1:1").join(release, on="key", validate="m:1")


def acquire(queries: pl.DataFrame, meta: Path, panel: str, store: Path) -> pl.DataFrame:
    if "panel" not in queries.columns:
        queries = queries.with_columns(panel=pl.lit(panel))
    scans = queries.explode("spectra", empty_as_null=False).drop_nulls("spectra").rename({"spectra": "source_scan"})
    meta = (pl.scan_parquet(meta).with_row_index("source_scan")
            .select("source_scan", "mol_id", "precursor_mz", "adduct", "domain", "lib", "high_res", "mode", "n_peaks"))
    rows = scans.join(meta.collect(), on="source_scan", validate="m:1", suffix="_observed")
    if rows.height != scans.height or ("mol_id_observed" in rows and (rows["mol_id"] != rows["mol_id_observed"]).any()):
        raise ValueError(f"{panel}: a spectrum points outside its registered source owner")
    return (rows.filter(pl.col("high_res") & (pl.col("n_peaks") >= 8) & (pl.col("mode") == "positive")
                        & pl.col("domain").is_in(["orbitrap", "qtof"])
                        & pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0))
            .with_columns(usable_peaks=pl.col("n_peaks").clip(upper_bound=60))
            .sort(["metric_key", "usable_peaks", "source_scan"], descending=[False, True, False])
            .unique("metric_key", keep="first", maintain_order=True)
            .select("qid", "metric_key", "smiles", "formula", "source_scan", "precursor_mz", "adduct",
                    "domain", "lib", "usable_peaks", "panel", store=pl.lit(str(store))))


def stage(data: Path, out: Path) -> dict:
    paths, inputs = read_inputs(data)
    base = pl.read_parquet(paths["pool"])
    mass = np.load(paths["mass"], mmap_mode="r")
    outer = pl.read_parquet(paths["outer"])["metric_key"]
    if (len(base) != 391_095 or base["metric_key"].n_unique() != len(base)
            or not np.array_equal(mass, base["neutral_mass"].to_numpy())
            or (np.diff(mass) < 0).any() or base["metric_key"].is_in(outer.implode()).any()):
        raise ValueError("invalid guarded mass pool")
    truths = (pl.read_parquet(paths["np_rows"]).filter("is_true")
              .select("qid", "smiles", metric_key="mkey").unique("qid", maintain_order=True))
    np_queries = bind_np_owners(data, pl.read_parquet(paths["np_queries"], columns=["qid", "spectra"])
                               .join(truths, on="qid", validate="1:1"), paths, inputs)
    if len(np_queries) != 500:
        raise ValueError("NP500 requires every truth identity before acquisition selection")

    w1 = (pl.read_parquet(paths["public_queries"], columns=["qid", "mol_id", "pool", "spectra"])
          .filter(pl.col("pool") == "pub").select("qid", "mol_id", "spectra", panel=pl.lit("w1-public-np")))
    held = pl.read_parquet(paths["extra_series"], columns=["mol_id"]).filter(
        ~pl.col("mol_id").is_in(w1["mol_id"].implode()))
    extra = (pl.scan_parquet(paths["public_metadata"]).with_row_index("scan")
             .select("scan", "mol_id", "lib", "high_res", "mode", "domain", "n_peaks")
             .filter(pl.col("lib").is_in(PUBLIC_LIBRARIES) & pl.col("high_res") & (pl.col("mode") == "positive")
                     & pl.col("domain").is_in(["orbitrap", "qtof"]) & (pl.col("n_peaks") >= 8))
             .join(held.lazy(), on="mol_id", how="semi").group_by("mol_id").agg(pl.col("scan").cast(pl.Int64).alias("spectra"))
             .select(qid=pl.col("mol_id") + 1_000_000, mol_id="mol_id", spectra="spectra",
                     panel=pl.lit("series-public-np")).collect())
    members = pl.concat((w1, extra), how="vertical_relaxed")
    own = np.load(paths["anchor_rows"], mmap_mode="r")[members["mol_id"].to_numpy()]
    flags = np.load(paths["anchor_flags"], mmap_mode="r")
    use = np.flatnonzero((own >= 0) & ((flags[np.maximum(own, 0)] & (COCONUT | LOTUS)) != 0))
    public = members[use].join(pl.read_parquet(paths["public_keys"], columns=["mol_id", "metric_key", "smiles", "formula"]),
                               on="mol_id", validate="m:1")
    if len(public) != len(use) or public["metric_key"].null_count():
        raise ValueError("the public NP panel lacks audited truth identities")
    public = (public.filter(~pl.col("metric_key").is_in(np_queries["metric_key"].implode()))
              .sort("qid").unique("metric_key", keep="first", maintain_order=True))
    public, exposure = eligible_public(data, public, paths["public_keys"])
    cases = pl.concat((acquire(np_queries, paths["np_metadata"], "np500", NP_STORE),
                       acquire(public, paths["public_metadata"], "public", PUBLIC_STORE)))
    if cases["metric_key"].n_unique() != len(cases) or not cases["metric_key"].is_in(outer.implode()).all():
        raise ValueError("panel truths must be disjoint and protected by the registered guard")
    cases = cases.with_row_index("case_id")
    truth_mass = cases.select("formula").unique().with_columns(
        neutral_mass=pl.col("formula").map_elements(neutral, return_dtype=pl.Float64))
    cases = cases.join(truth_mass, on="formula", validate="m:1", maintain_order="left")
    observed, actual = cases["precursor_mz"].to_numpy(), cases["neutral_mass"].to_numpy()

    rivals, inserts = [], []
    for name in ADDUCTS:
        lo, hi = windows(mass, observed, name)
        sizes = hi - lo
        start = np.cumsum(sizes) - sizes
        if sizes.sum():
            positions = np.repeat(lo - start, sizes) + np.arange(sizes.sum())
            rivals.append(base[positions].with_columns(
                case_id=pl.Series(np.repeat(cases["case_id"].to_numpy(), sizes)), hypothesis=pl.lit(name)))
        theo = parse_adduct(name).ion_mz(actual)
        keep = np.flatnonzero(np.abs(observed - theo) <= PPM * theo)
        inserts.append(cases[keep].select("case_id", "metric_key", "smiles", "formula", "neutral_mass",
                                          hypothesis=pl.lit(name)))
    rows = pl.concat(rivals).sort("case_id", "hypothesis", "metric_key")
    positives = pl.concat(inserts).sort("case_id", "hypothesis", "metric_key")
    counts = (cases.select("case_id", "panel").join(rows.group_by("case_id").len(name="open_size"), how="left", on="case_id")
              .join(positives.group_by("case_id").len(name="possible_inserts"), how="left", on="case_id")
              .fill_null(0))
    staged_cases = cases.join(counts.drop("panel"), on="case_id", validate="1:1").sort("case_id")
    staged_cases.write_parquet(out / "cases.parquet")
    rows.write_parquet(out / "open.parquet")
    positives.write_parquet(out / "inserts.parquet")
    census = (counts.group_by("panel").agg(
        cases=pl.len(), has_rivals=(pl.col("open_size") > 0).sum(), singleton_rival=(pl.col("open_size") == 1).sum(),
        has_insert=(pl.col("possible_inserts") > 0).sum(),
        paired_low_ambiguity=((pl.col("open_size") <= 7) & (pl.col("open_size") > 0)
                              & (pl.col("possible_inserts") > 0)).sum(),
        max_open=pl.col("open_size").max()).sort("panel")).to_dicts()
    return {"inputs": inputs, "records": len(rows), "census": census, "adducts": ADDUCTS, "ppm": PPM * 1e6,
            "public_exposure_audit": exposure, "calibration_scores": False,
            "outputs": {p.name: receipt.file_digest(p) for p in out.glob("*.parquet")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp, usage.Scope() as scope:
        out = Path(tmp)
        result = stage(args.data, out)
        result["usage"] = scope.report()
        receipt.write(out / "manifest.json", result)
        out.rename(args.out)
    print(json.dumps({"census": result["census"], "usage": result["usage"]}))


if __name__ == "__main__":
    main()
