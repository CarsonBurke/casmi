"""Seal measured formula-supervision bags disjoint from clean-z and selection series."""

from __future__ import annotations

import argparse
from hashlib import blake2b
from pathlib import Path

import numpy as np
import polars as pl
from numba import config as numba_config
from numba import set_num_threads

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.holdout import nearest_of
from casmi.chem import ELECTRON, parse_adduct
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_macro_inputs import CORPUS_META
from scripts.editsearch.c3_mixed_pack import FORMAT as RECIPIENT_FORMAT
from scripts.editsearch.c3_mixed_pack import copy_guard
from scripts.editsearch.c3_neighbor_inputs import C3
from scripts.editsearch.c3_preference_pack import fit_role_counts

FORMAT = "c3-formula-fit-input-v1"
RECIPIENTS = Path("tmp/c3_parent_pmi_20261125/full-copy/recipients")
SERIES = Path("bench/series-guard/v2/manifest.json")
FINGERPRINTS = Path("e2s/isomers/anchors/fp.npy")
SERIES_LIMIT = .70
MASS_BANDS = np.array([200., 350., 500., 700.])
SCAN_FIELDS = ("qid", "spectrum_row", "adduct", "domain", "high_res", "precursor_mz", "lib", "neutral_mass")


def _bound(path: Path, stamp: dict) -> Path:
    return require_digest(path, {field: stamp[field] for field in ("bytes", "sha256")})


def _cohort_path(panels: dict, local: Path) -> Path:
    return _bound(local, panels["inputs"][str(local.resolve())])


def _fingerprint_rows(fingerprints: np.ndarray, ids: np.ndarray) -> np.ndarray:
    if (len(ids) == 0 or ids.min() < 0 or ids.max() >= len(fingerprints)
            or fingerprints.ndim != 2 or fingerprints.dtype != np.uint64):
        raise ValueError("The cached Morgan bank does not address these physical owners")
    rows = fingerprints[ids]
    if not np.any(rows, axis=1).all():
        raise ValueError("An admitted owner has no measured-corpus Morgan fingerprint")
    return rows


def _series_mask(candidates: pl.DataFrame, held: pl.DataFrame, fingerprints: np.ndarray) -> tuple[np.ndarray, dict]:
    if (candidates["scaffold"].null_count() or held["scaffold"].null_count()
            or candidates["metric_key"].null_count() or held["metric_key"].null_count()):
        raise ValueError("Series exclusion requires complete canonical identities and scaffold rows")
    key = candidates["metric_key"].is_in(held["metric_key"].implode()).to_numpy()
    scaffold = candidates["scaffold"].is_in(held["scaffold"].filter(held["scaffold"] != "").unique().implode()).to_numpy()
    left = _fingerprint_rows(fingerprints, candidates["qid"].to_numpy())
    right = _fingerprint_rows(fingerprints, held["qid"].to_numpy())
    similarity = nearest_of(left, right, np.nextafter(SERIES_LIMIT, 0.))
    morgan = similarity >= SERIES_LIMIT
    reject = key | scaffold | morgan
    # Disallow linked recipients even when their files use a different owner label.
    excluded = candidates["fit_copy_group"].filter(pl.Series(reject)).unique()
    closed = candidates["fit_copy_group"].is_in(excluded.implode()).to_numpy()
    return closed, {"keys": int(key.sum()), "scaffold": int(scaffold.sum()), "morgan": int(morgan.sum()),
                    "linked_copy_additions": int((closed & ~reject).sum()), "withheld": int(closed.sum())}


def _verify_copy_roles(recipients: pl.DataFrame, roots: np.ndarray, blocked: np.ndarray) -> pl.DataFrame:
    expanded = (recipients.select("qid", "fit_dev", "spectra").explode("spectra", empty_as_null=False)
                .rename({"spectra": "spectrum_row"}))
    rows = expanded["spectrum_row"].to_numpy()
    if not len(rows) or rows.min() < 0 or rows.max() >= len(roots) or expanded["spectrum_row"].is_duplicated().any():
        raise ValueError("The signed recipient roster has invalid or shared physical scan ordinals")
    groups = roots[rows]
    selection = expanded["fit_dev"].to_numpy()
    if np.intersect1d(groups[selection], groups[~selection]).size or np.isin(groups, blocked, kind="table").any():
        raise ValueError("Recipient physical copies cross the outer or selection guard")
    return expanded.with_columns(pl.Series("copy", groups))


def _physical(expanded: pl.DataFrame, metadata_path: Path, max_scans: int) -> pl.DataFrame:
    rows = (pl.scan_parquet(metadata_path).with_row_index("spectrum_row")
            .select(pl.col("spectrum_row").cast(pl.Int64), "mol_id", "adduct", "domain", "lib",
                    "high_res", "mode", "precursor_mz", "n_peaks")
            .join(expanded.select("spectrum_row").lazy(), on="spectrum_row", how="semi").collect())
    linked = expanded.join(rows, on="spectrum_row", validate="1:1")
    if len(linked) != len(expanded) or not linked.select((pl.col("qid") == pl.col("mol_id")).fill_null(False).all()).item():
        raise ValueError("The recipient scans disagree with the signed physical corpus prefix")
    linked = linked.filter(pl.col("high_res") & (pl.col("n_peaks") > 0) & (pl.col("precursor_mz") > 0)
                           & pl.col("precursor_mz").is_finite()).with_columns(
                               pl.col("adduct").str.strip_chars(), pl.col("mode").str.strip_chars().str.to_lowercase())
    ion_by_name = {name: parse_adduct(name) for name in linked["adduct"].drop_nulls().unique()}
    supported = [(name, ion.mode, ion.charge, ion.delta_mass) for name, ion in ion_by_name.items()
                 if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1]
    ions = pl.DataFrame(supported, schema={"adduct": pl.String, "polarity": pl.String, "charge": pl.Int8,
                                          "ion_delta": pl.Float64}, orient="row")
    ranked = (linked.join(ions, on="adduct", validate="m:1")
              .with_columns(neutral_mass=pl.col("precursor_mz") + pl.col("charge") * ELECTRON - pl.col("ion_delta"))
              .filter((pl.col("neutral_mass") > 0) & (pl.col("mode") == pl.col("polarity")))
              .sort("qid", "n_peaks", "spectrum_row", descending=[False, True, False])
              .unique(["qid", "copy"], keep="first", maintain_order=True)
              .with_columns(first_ion=pl.col("spectrum_row").cum_count().over("qid", "adduct") == 1)
              .sort("qid", "first_ion", "n_peaks", "spectrum_row", descending=[False, True, True, False]))
    return ranked.group_by("qid", maintain_order=True).head(max_scans)


def _family(source: str) -> str:
    if source.startswith("enveda"):
        return "enveda"
    if source.startswith("gnps"):
        return "gnps"
    return "curated" if source in ("pluskal_ms2", "spectraverse") else "other"


def _families_quota(available: dict[str, int], count: int) -> dict[str, int]:
    """Equal family quotas with surplus redistributed when a family is small."""
    active = sorted(available)
    quota = dict.fromkeys(active, 0)
    remaining = min(count, sum(available.values()))
    while remaining:
        share, extra = divmod(remaining, len(active))
        saturated = [name for name in active if available[name] <= share]
        if not saturated:
            quota.update({name: share + (i < extra) for i, name in enumerate(active)})
            break
        for name in saturated:
            quota[name] = available[name]
            remaining -= quota[name]
        active = [name for name in active if name not in saturated]
    return quota


def _choose(owners: pl.DataFrame, count: int) -> pl.DataFrame:
    parts = {name: block for (name,), block in owners.group_by("family")}
    limits = _families_quota({name: len(block) for name, block in parts.items()}, count)
    samples = []
    for name, block in sorted(parts.items()):
        strata = sorted((key, part) for key, part in block.group_by("mass_band", "mode"))
        quota, remainders = zip(*(divmod(limits[name] * len(part), len(block)) for _, part in strata), strict=True)
        quota = list(quota)
        priority = sorted(range(len(strata)), key=lambda i: (-remainders[i], strata[i][0]))
        for i in priority[:limits[name] - sum(quota)]:
            quota[i] += 1
        for (_, part), n in zip(strata, quota, strict=True):
            samples.append(part.sort("digest", "qid").head(n))
    return pl.concat(samples).sort("qid") if samples else owners.head(0)


def _owners(recipients: pl.DataFrame, selected_scans: pl.DataFrame) -> pl.DataFrame:
    census = selected_scans.group_by("qid", maintain_order=True).agg(
        spectra=pl.col("spectrum_row"), query_mass=pl.col("neutral_mass").median(),
        library=pl.col("lib").first(), mode=pl.col("mode").first())
    data = recipients.drop("spectra").join(census, on="qid", validate="1:1")
    return data.with_columns(
        pl.Series("family", [_family(lib) for lib in data["library"]]),
        pl.Series("mass_band", np.searchsorted(MASS_BANDS, data["query_mass"].to_numpy(), side="right")),
        pl.Series("digest", [blake2b(str(qid).encode("ascii"), digest_size=8, person=b"c3-form-fit").hexdigest()
                             for qid in data["qid"]]))


def stage(data: Path, recipients: Path, c3: Path, out: Path, fit_count: int, select_count: int, max_scans: int) -> None:
    set_num_threads(min(grant(), numba_config.NUMBA_NUM_THREADS))
    with usage.Scope() as used:
        parent = recipients / "meta.json"
        signed = read_json(parent)
        panels_path = c3 / "panels.json"
        if signed["format"] != RECIPIENT_FORMAT:
            raise ValueError("Expected a signed measured-only recipient roster")
        require_digest(panels_path, signed["inputs"]["c3"])
        panels = read_json(panels_path)
        recipient_table = require_digest(recipients / "queries.parquet", signed["outputs"]["queries.parquet"])
        rows = pl.read_parquet(recipient_table, columns=["qid", "mol_id", "metric_key", "formula", "spectra",
                                                        "fit_dev", "fit_copy_group"])
        if (any(rows.null_count().row(0)) or rows["qid"].is_duplicated().any() or rows["metric_key"].is_duplicated().any()
                or not (rows["qid"] == rows["mol_id"]).all() or not rows["spectra"].list.len().gt(0).all()):
            raise ValueError("The measured roster must have one formula and one physical owner per query")
        roles = fit_role_counts(rows)
        if any(signed["counts"][key] != value for key, value in roles.items()):
            raise ValueError("Signed fit and selection census changed")

        copy_roots, held_roots, copy_binding = copy_guard(data, panels_path)
        if copy_binding != signed["inputs"]["copy_closure"]:
            raise ValueError("The roster points to another full physical copy closure")
        expanded = _verify_copy_roles(rows, copy_roots, held_roots)
        corpus_meta = _cohort_path(panels, data / CORPUS_META)
        scan_payload = _physical(expanded, corpus_meta, max_scans)

        series_path = _cohort_path(panels, data / SERIES)
        series = read_json(series_path)
        anchor_path = require_digest(data / FINGERPRINTS, series["fingerprints"])
        fingerprints = np.load(anchor_path, mmap_mode="r", allow_pickle=False)
        scaffold_path = require_digest(data / f"tmp/e2s_20261109/scaffolds_{series['corpus']['sha256'][:16]}.parquet",
                                       series["scaffolds"])
        require_digest(scaffold_path, panels["inputs"][str(scaffold_path.resolve())])
        scaffold = pl.read_parquet(scaffold_path, columns=["mol_id", "scaffold"]).with_columns(
            qid=pl.col("mol_id").cast(pl.Int64)).select("qid", "scaffold")
        clean_path = _bound(c3 / "truths.parquet", panels["outputs"]["truths.parquet"])
        held = (pl.scan_parquet(clean_path).filter(pl.col("panel") == "clean_z")
                .select("qid", metric_key="mkey").collect().join(scaffold, on="qid", how="left", validate="1:1"))
        if len(held) != 738:
            raise ValueError("The series exclusion must cover all signed clean-z owners")
        keys_path = _bound(c3 / "guard_keys.parquet", panels["outputs"]["guard_keys.parquet"])
        guard_keys = pl.read_parquet(keys_path, columns=["mkey"])["mkey"]
        if rows["metric_key"].is_in(guard_keys.implode()).any():
            raise ValueError("An exact protected metric key entered the signed recipients")
        rows = rows.join(scaffold, on="qid", how="left", validate="1:1")
        veto, outer = _series_mask(rows, held, fingerprints)
        candidates = _owners(rows.filter(pl.Series(~veto)), scan_payload)
        selection = _choose(candidates.filter("fit_dev"), select_count)
        fit = candidates.filter(~pl.col("fit_dev"))
        veto_fit, inner = _series_mask(fit, selection, fingerprints)
        train = _choose(fit.filter(pl.Series(~veto_fit)), fit_count)
        if train.is_empty() or selection.is_empty():
            raise ValueError("Guarded measured spectra are required in both disjoint roles")
        pools = pl.concat([train.with_columns(pool=pl.lit("fit")), selection.with_columns(pool=pl.lit("select"))])
        queries = pools.select("qid", "formula", "pool", "spectra", "query_mass").sort("qid")
        scans = (scan_payload.join(queries.select("qid"), on="qid", how="semi", maintain_order="left")
                 .select(*SCAN_FIELDS))
        counts = {"parent": roles, "physical_eligible_scans": len(scan_payload),
                  "outer_series_veto": outer, "fit_vs_selection_series_veto": inner,
                  "selected": pools.group_by("pool", "family").len().sort("pool", "family").to_dicts(),
                  "fit_queries": len(train), "selection_queries": len(selection), "scans": len(scans)}

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        queries.write_parquet(dest / "queries.parquet")
        scans.write_parquet(dest / "scans.parquet")
        proof = receipt.receipt(
            {"recipient_manifest": parent, "recipient_queries": recipient_table, "c3_panels": panels_path,
             "held_identities": clean_path, "guard_keys": keys_path, "morgan_series": series_path,
             "fingerprints": anchor_path, "scaffolds": scaffold_path, "corpus_meta": corpus_meta},
            {"format": FORMAT, "fit_cap": fit_count, "selection_cap": select_count, "scan_cap": max_scans,
             "series_limit_inclusive": SERIES_LIMIT, "mass_bands": MASS_BANDS.tolist(),
             "family_balance": "equal then redistribute, proportional mass/polarity strata",
             "physical_selection": "recorded matching polarity, monomer +/-1, high resolution, peak-rich, distinct copy then adduct",
             "copy_guard": copy_binding, "counts": counts, "scope": used.report()},
        )
        proof["outputs"] = {p.name: receipt.file_digest(p) for p in dest.glob("*.parquet")}
        receipt.write(dest / "manifest.json", proof)
    print(counts, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--recipients", type=Path)
    parser.add_argument("--c3", type=Path)
    parser.add_argument("--fit", type=int, default=6000)
    parser.add_argument("--selection", type=int, default=1500)
    parser.add_argument("--scans", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.fit, args.selection, args.scans) < 1:
        parser.error("fit, selection and scan caps must be positive")
    data = args.data.resolve()
    stage(data, (args.recipients or data / RECIPIENTS).resolve(), (args.c3 or data / C3).resolve(), args.out.resolve(),
          args.fit, args.selection, args.scans)


if __name__ == "__main__":
    main()
