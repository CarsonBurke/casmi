"""Count 10 ppm Stage 3 bag and rival supply from signed Omni V4 assets."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_mass, formula_vector, parse_adduct, parse_formula
from casmi.e2s.isomers import IsomerStore
from casmi.e2s.ktrain import keys_of
from casmi.forward.refit import signed
from scripts.iso_rag.c1_census import output, read
from scripts.iso_unified.lists_s3 import make_slates

V4 = Path("tmp/omni_np_v4_20261125")
KEYS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
SCAN_META = Path("corpus/spectra_store/meta.parquet")
PPM = 10.


def ion_windows(scans: pl.DataFrame) -> pl.DataFrame:
    """Project the observed-ion tolerance, including charge and carrier mass."""
    mz = scans["precursor_mz"].to_numpy()
    adducts = scans["adduct"].to_numpy()
    lo, hi = np.full(len(scans), np.nan), np.full(len(scans), np.nan)
    for adduct in scans["adduct"].drop_nulls().unique():
        ion = parse_adduct(adduct)
        if ion is None:
            continue
        at = adducts == adduct
        center = mz[at]
        tol = center * (PPM * 1e-6)
        lo[at] = ion.neutral_mass(center - tol)
        hi[at] = ion.neutral_mass(center + tol)
    return scans.with_columns(lo=pl.Series(lo), hi=pl.Series(hi))


def windows(masses: np.ndarray, sizes: np.ndarray, own: np.ndarray, lo: np.ndarray, hi: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """Count distinct formula groups and rows after excluding the true formula."""
    left = np.searchsorted(masses, lo, side="left")
    right = np.searchsorted(masses, hi, side="right")
    included = (own >= left) & (own < right)
    prefix = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    return right - left - included, prefix[right] - prefix[left] - np.where(included, sizes[own], 0)


def prototype(peek: pl.DataFrame, bank: pl.DataFrame, index: pl.DataFrame, out: Path) -> tuple[int, int, np.ndarray]:
    """Build actual S3-format one-scan K16 bags with the native ABSENT swap."""
    masses = index["mass"].to_numpy()
    names = index["formula"].to_list()
    prefixes = (bank.sort("formula", "row").group_by("formula", maintain_order=True).head(17)
                .partition_by("formula", as_dict=True))
    row_keys = {f: t.select("row", "key").rows() for (f,), t in prefixes.items()}
    candidates = []
    for q in peek.iter_rows(named=True):
        left = np.searchsorted(masses, q["lo"])
        right = np.searchsorted(masses, q["hi"], side="right")
        neighbors = sorted((j for j in range(left, right) if j != q["native_group"]),
                           key=lambda j: (abs(masses[j] - (q["lo"] + q["hi"]) / 2), j))
        ion = parse_adduct(q["adduct"])
        for j in neighbors[:2]:
            ppm = (ion.ion_mz(masses[j]) / q["precursor_mz"] - 1) * 1e6
            candidates.extend((q["mol_id"], row, key, names[j], 2, "mass_window", ppm)
                              for row, key in row_keys[names[j]][:2])
        candidates.extend((q["mol_id"], row, key, q["formula"], 1, "same_formula", None)
                          for row, key in row_keys[q["formula"]] if key != q["metric_key"])
    rivals = pl.DataFrame(candidates, schema={"mol_id": pl.Int64, "row": pl.Int64, "key": pl.String,
                                             "formula": pl.String, "kind": pl.Int64, "origin": pl.String,
                                             "precursor_ppm": pl.Float64}, orient="row")
    bags, lists = make_slates(peek.with_columns(truth_key=pl.col("metric_key"),
                                               fit_spectra=pl.concat_list("scan")), rivals, 16)
    counts = lists.group_by("bag_id").agg(pl.len(), truths=pl.col("is_true").sum(),
                                        wrong=pl.col("formula").filter("is_wrong_formula").n_unique())
    counts = counts.join(bags.select("bag_id", "bag_has_truth"), on="bag_id", validate="1:1")
    if (len(bags) != len(peek) or bags["bag_has_truth"].n_unique() != 2
            or counts.filter((pl.col("len") != 16) | (pl.col("truths") != pl.col("bag_has_truth"))
                             | (pl.col("wrong") != 2)).height
            or lists.select("bag_id", "key").is_duplicated().any()):
        raise ValueError("native sample changed width, truth presence or formula diversity")
    bags.write_parquet(out / "bags.parquet")
    lists.write_parquet(out / "lists_s3.parquet")
    pairs = (lists.select("bag_id", "row").join(bags.select("bag_id", pl.col("spectra").list.first().alias("scan")),
                                               on="bag_id", validate="m:1"))
    wanted = np.unique(keys_of(pairs["row"], pairs["scan"]))
    return len(bags), int(lists["is_wrong_formula"].sum()), wanted


def geometry(data: Path, out: Path, wanted: np.ndarray, fit: dict, rival: dict,
             bound: Callable[[Path, dict | None], Path]) -> dict:
    root = data / V4 / "joint-geometry"
    plan_path = bound(root / "manifest.json", None)
    plan = read(plan_path)
    seal = read(bound(root / "counted.json", None))
    joint = read(bound(data / V4 / "joint/manifest.json", plan["fit"]))
    if (seal["plan"] != receipt.file_digest(plan_path) or joint["packed_rows"] != rival["packed_rows"]
            or joint["inputs"]["positive"] != rival["fitrows"]
            or any(fit["layout"]["spectrum_files"][name] != proof["identity"]
                   for name, proof in joint["spectra"].items())):
        raise ValueError("joint geometry uses a different V4 graph or spectrum namespace")
    sources = (("known.npz", plan["outputs"]["known.npz"]), ("counted.npz", seal["output"]))
    have = np.zeros(len(wanted), dtype=bool)
    edges = np.zeros(len(wanted), dtype=np.int64)
    coverage = {}
    for name, digest in sources:
        with np.load(bound(root / name, digest), allow_pickle=False) as archive:
            keys = archive["keys"]
            pos = np.searchsorted(keys, wanted).clip(max=len(keys) - 1)
            found = keys[pos] == wanted
            if (have & found).any():
                raise ValueError("joint geometry reused and new pair sets overlap in the sample")
            edges[found] = archive["edges"][pos[found]]
            have |= found
            coverage[name] = int(found.sum())
    np.savez(out / "known_edges.npz", keys=wanted[have], edges=edges[have])
    np.save(out / "missing_edges.npy", wanted[~have], allow_pickle=False)
    return {"pairs": len(wanted), "reused": int(have.sum()), "missing": int((~have).sum()), "archive": coverage}


def run(data: Path, out: Path) -> dict:
    corpus, rivals = data / V4 / "corpus", data / V4 / "rivals"
    fit, rival = read(corpus / "manifest.json"), read(rivals / "manifest.json")
    inputs = {}

    def bound(path: Path, expected: dict | None = None) -> Path:
        identity = receipt.file_digest(path)
        if expected is not None and identity != {field: expected[field] for field in identity}:
            raise ValueError(f"registered input changed: {path}")
        inputs[str(path.relative_to(data))] = identity
        return path

    def table(root: Path, authority: dict, name: str) -> Path:
        return bound(root / name, authority["outputs"][name])

    bound(corpus / "manifest.json", rival["fitrows"])
    bound(rivals / "manifest.json")
    member_path = table(corpus, fit, "donor-members.parquet")
    signed(member_path, rival["donor_members"])
    if any(fit["report"]["overlap"].values()) or any(rival["overlap"].values()):
        raise ValueError("positive or negative V4 role has an embargo intersection")
    members = pl.read_parquet(member_path).filter(pl.col("spectra").list.len() > 0)
    keys = pl.read_parquet(bound(data / KEYS, rival["inputs"][f"data/{KEYS}"]),
                           columns=["mol_id", "metric_key", "formula"])
    members = members.join(keys.cast({"mol_id": pl.Int64}), on=["mol_id", "formula"],
                           how="left", validate="1:1", maintain_order="left")
    veto = pl.read_parquet(table(corpus, fit, "blocked-keys.parquet"))["metric_key"]
    if (not members["metric_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or members["metric_key"].is_in(veto.implode()).any()):
        raise ValueError("active member has no eligible corrected owner")
    source = members.select("mol_id", "metric_key", "formula", "e180", "group", "row", "list_row", "spectra")
    scans = source.explode("spectra", empty_as_null=False).rename({"spectra": "scan"})
    meta = (pl.read_parquet(bound(data / SCAN_META, rival["inputs"][f"data/{SCAN_META}"]),
                            columns=["mol_id", "precursor_mz", "adduct", "lib_id"])
            .with_row_index("scan").cast({"scan": pl.Int64, "mol_id": pl.Int64}))
    scans = scans.join(meta, on=["scan", "mol_id"], how="inner", validate="1:1")
    blocked = np.load(table(corpus, fit, "blocked-copy-scans.npy"), allow_pickle=False)
    with np.load(table(corpus, fit, "copy-components.npz"), allow_pickle=False) as copies:
        roots = pl.DataFrame({"scan": copies["scan"].astype(np.int64), "root": copies["root"].astype(np.int64)})
    scans = scans.join(roots, on="scan", how="inner", validate="1:1")
    if (len(scans) != fit["report"]["donor_projection"]["retained_scans"]
            or np.isin(scans["scan"].to_numpy(), blocked).any()
            or scans.filter(pl.col("e180") != (pl.col("lib_id") == fit["report"]["physical_source"]["e180_lib_id"])).height):
        raise ValueError("the source-pure physical scan projection does not reproduce V4")
    # Entire components filed under conflicting corrected owners are excluded.
    # Within a key, multiple physical rows are alternative pivots for one bag.
    conflicted = scans.select("root", "metric_key").unique().group_by("root").len().filter(pl.col("len") > 1)
    usable = scans.join(conflicted.select("root"), on="root", how="anti")
    del scans, meta, blocked, roots

    native = pl.read_parquet(table(rivals, rival, "lists.parquet"), columns=["group", "key", "row"])
    groups = pl.read_parquet(table(rivals, rival, "composition.parquet"), columns=["group", "formula"])
    native = native.join(groups, on="group", how="left", validate="m:1").drop("group")
    bank = pl.concat([native, members.select(key="metric_key", row="row", formula="formula")])
    if (bank["formula"].null_count() or bank["key"].is_in(veto.implode()).any()
            or bank.select("row", "key").unique()["row"].is_duplicated().any()):
        raise ValueError("native bank has held identities or conflicting graph row keys")
    bank = bank.sort("row").unique(["formula", "key"], keep="first", maintain_order=True)
    if bank["key"].is_duplicated().any():
        raise ValueError("a corrected key belongs to more than one native formula group")
    index = bank.group_by("formula").len().rename({"len": "native_size"})
    formulae = index["formula"].to_list()
    parts = [parse_formula(formula) for formula in formulae]
    index = index.with_columns(mass=pl.Series([formula_mass(counts) for counts in parts])).sort("mass", "formula")
    index = index.with_row_index("native_group")
    store_path = data / "e2s/isomers"
    bound(store_path / "meta.json", fit["inputs"]["e2s/isomers/meta.json"])
    store = IsomerStore.open(store_path, unmasked=True)
    by_formula = dict(zip(formulae, parts, strict=True))
    vectors = np.stack([formula_vector(by_formula[formula]) for formula in index["formula"]])
    catalogue_groups = store.groups_of(vectors)
    for name in ("group_mass", "group_rep", "group_formula", "formula_key", "formula_group"):
        bound(store_path / f"{name}.npy")
    index = index.with_columns(catalogue_group=pl.Series(catalogue_groups))

    views = ion_windows(usable).join(index, on="formula", how="inner", validate="m:1")
    views = views.filter(pl.col("lo").is_finite() & pl.col("hi").is_finite()
                         & pl.col("mass").is_between(pl.col("lo"), pl.col("hi")))
    arrays = {name: views[name].to_numpy() for name in ("lo", "hi", "native_group", "catalogue_group")}
    groups_ok, rows_ok = windows(index["mass"].to_numpy(), index["native_size"].to_numpy(),
                                 arrays["native_group"], arrays["lo"], arrays["hi"])
    _, full = windows(store.group_mass, store.group_rep, arrays["catalogue_group"], arrays["lo"], arrays["hi"])
    views = views.with_columns(native_wrong_formulas=pl.Series(groups_ok), native_wrong_keys=pl.Series(rows_ok),
                               catalogue_wrong_reps=pl.Series(full))
    # Optimize the pivot only for the capacity read, with a deterministic physical tie break.
    best = (views.sort(["metric_key", "native_wrong_formulas", "native_wrong_keys", "scan"],
                       descending=[False, True, True, False])
            .unique("metric_key", keep="first", maintain_order=True))
    if best["root"].is_duplicated().any():
        raise ValueError("two independent pivots share a registered copy component")
    catalogue = views.group_by("metric_key").agg(catalogue_wrong_reps=pl.col("catalogue_wrong_reps").max())
    units = source.select("metric_key").unique().join(
        best.drop("catalogue_wrong_reps"), on="metric_key", how="left", validate="1:1",
    ).join(catalogue, on="metric_key", how="left", validate="1:1").sort("metric_key")
    units.write_parquet(out / "supply.parquet")

    peek = best.filter((pl.col("native_wrong_formulas") >= 2) & (pl.col("native_size") >= 17)).sort("e180", "metric_key").group_by(
        "e180", maintain_order=True).head(64)
    n_bags, n_wrong, pair_keys = prototype(peek, bank, index, out)
    pair_coverage = geometry(data, out, pair_keys, fit, rival, bound)
    total_negative = pl.col("native_size") + pl.col("native_wrong_keys") - 1
    stats = {name: frame.select(
        n=pl.len(), native_one_formula=(pl.col("native_wrong_formulas") >= 1).sum(),
        native_two_formulas=(pl.col("native_wrong_formulas") >= 2).sum(),
        native_four_keys=(pl.col("native_wrong_keys") >= 4).sum(),
        native_twelve_keys=(pl.col("native_wrong_keys") >= 12).sum(),
        catalogue_one_rep=(pl.col("catalogue_wrong_reps") >= 1).sum(),
        catalogue_twelve_reps=(pl.col("catalogue_wrong_reps") >= 12).sum(),
        *(((pl.col("native_wrong_formulas") > 0) & (total_negative >= width)).sum().alias(f"native_k{width}")
          for width in (5, 8, 16, 32, 64, 128)),
    ).row(0, named=True) for name, frame in (("all", units), ("public_pivot", units.filter(~pl.col("e180"))),
                                             ("synthetic_pivot", units.filter("e180")))}
    return {"format": "casmi.stage3.bag-capacity.v1", "inputs": inputs, "ppm": PPM, "positive_owners": members.height,
            "positive_keys": source["metric_key"].n_unique(), "usable_ion_pivots": len(views),
            "usable_ion_keys": len(best), "conflicting_components": len(conflicted), "bank_rows": len(bank),
            "bank_formulas": len(index), "prototype_bags": n_bags, "prototype_wrong_terms": n_wrong,
            "supply": stats, "geometry": pair_coverage,
            "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.iterdir())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=".stage3-capacity-") as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        with usage.Scope() as scope:
            report = run(args.data.resolve(), stage)
        report["usage"] = scope.report()
        receipt.write(stage / "manifest.json", report)
        stage.rename(args.out)
    print(report["supply"], flush=True)


if __name__ == "__main__":
    main()
