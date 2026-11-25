"""Review exact W1 public-source witnesses for physical copies in the served reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data import hmdb, mirrors
from casmi.forward.refit import require_reference_prefix
from scripts.bench.series_copies import MIN_PEAKS, Reference, audit
from scripts.editproposer.copy_screen import Selection, selected_reference
from scripts.iso_rag import source_spectra as sources
from scripts.iso_rag.c1_census import checked, output, read

BAGS = Path("tmp/iso_unified_20261124/w1-pair/eval/four/bags.parquet")
RELEASES = {
    "hmdb_experimental": ("source-spectra-hmdb", (
        sources.HMDB_PATH, sources.HMDB_STRUCTURES, sources.MASSBANK_CATALOG, sources.MASSBANK_MSP, sources.MONA_PATH,
    )),
    "lipidmaps_standards": ("source-spectra-fast", (sources.LMSD_SPECTRA, sources.LMSD_STRUCTURES)),
}
KEYS = ["source", "record_id", "smiles", "ik14", "formula", "admissible_ms2", "copy_of_corpus"]


def load_candidates(data: Path, first_pass: Path, parent: dict) -> tuple[pl.DataFrame, dict]:
    queries = pl.read_parquet(output(first_pass, parent, "queries.parquet")).filter(
        (pl.col("panel") == "w1") & pl.col("ranked_panel_miss")
    )
    candidates = pl.read_parquet(output(first_pass, parent, "exact-source-witnesses.parquet")).filter(
        "new_experimental"
    ).join(queries.select("qid", "truth_key", "db_present"), left_on="metric_key", right_on="truth_key")
    if candidates.is_empty() or not candidates["db_present"].all():
        raise ValueError("the frozen W1 witnesses must be nonempty and already in the structure DB")
    if set(candidates["source"].unique()) != set(RELEASES):
        raise ValueError("an unregistered source entered the target witness set")

    bound_parts, bindings = [], {}
    for source, (directory, raw_paths) in RELEASES.items():
        part_root = first_pass.parent / directory
        signed = parent["inputs"]["spectral_sources"][directory]
        manifest = read(checked(part_root / "manifest.json", signed))
        if manifest["format"] != sources.FORMAT:
            raise ValueError(f"unrecognized spectral ledger format for {source}")
        raw_bindings = manifest["inputs"][source]
        if set(raw_bindings) != {f"raw/{name}" for name in raw_paths}:
            raise ValueError(f"unexpected release dependencies for {source}")
        for path, digest in raw_bindings.items():
            checked(data / path, digest)
        part_name = f"{source}.parquet"
        part = pl.read_parquet(output(part_root, manifest, part_name))
        subset = candidates.filter(pl.col("source") == source)
        match = subset.join(part, on=KEYS, how="inner", nulls_equal=True, validate="m:1")
        if (match.height != len(subset) or not match["admissible_ms2"].all() or match["copy_of_corpus"].any()
                or match.filter(pl.col("metric_key_right").is_not_null()
                                & (pl.col("metric_key_right") != pl.col("metric_key"))).height):
            raise ValueError(f"signed witness differs from its licensed physical ledger for {source}")
        bound_parts.append(match.drop("metric_key_right"))
        bindings[source] = {"manifest": signed, "raw": raw_bindings, "corpus": manifest["inputs"]["corpus_store"],
                            "ledger": manifest["outputs"][part_name]}
    return pl.concat(bound_parts).sort("source", "record_id", "qid"), bindings


def hmdb_peaks(archive: ZipFile, row: dict) -> tuple[list[float], list[float]]:
    # Decode only the individual files authorized by the signed licence ledger.
    member = f"{row['record_id']}_experimental.xml"
    payload = archive.read(member)
    if b"<!DOCTYPE" in payload or b"<!ENTITY" in payload:
        raise ValueError(f"{member} declares a DTD")
    root = ET.fromstring(payload)
    origin = ":".join(filter(None, (hmdb._text(root, "data-source"), hmdb._text(root, "data-source-id"))))
    if (origin != row["provenance"] or hmdb._text(root, "predicted") != "false"
            or float(hmdb._text(root, "adduct-mass")) != row["precursor_mz"]
            or hmdb._text(root, "ionization-mode").lower() != row["mode"]):
        raise ValueError(f"raw HMDB metadata differs from signed witness {member}")
    peaks = root.findall("ms-ms-peaks/ms-ms-peak")
    mz = [float(peak.findtext("mass-charge")) for peak in peaks]
    intensity = [float(peak.findtext("intensity")) for peak in peaks]
    base = max(intensity)
    return mz, [value / base for value in intensity]


def load_peaks(data: Path, candidates: pl.DataFrame) -> Reference:
    raw = data / "raw"
    ids = candidates.filter(pl.col("source") == "lipidmaps_standards")["record_id"]
    lmsd = sources.lipidmaps_records(raw / sources.LMSD_SPECTRA, raw / sources.LMSD_STRUCTURES).filter(
        pl.col("accession").is_in(ids.implode())
    )
    lipid = {row["accession"]: row for row in lmsd.iter_rows(named=True)}
    if len(lipid) != len(ids.unique()) or len(lipid) != lmsd.height:
        raise ValueError("ambiguous or missing LIPID MAPS accession")
    values = []
    with ZipFile(raw / sources.HMDB_PATH) as archive:
        for row in candidates.iter_rows(named=True):
            if row["source"] == "hmdb_experimental":
                values.append(hmdb_peaks(archive, row))
            else:
                entry = lipid[row["record_id"]]
                if any(entry[left] != row[right] for left, right in (
                    ("normalized_smiles", "smiles"), ("inchikey14", "ik14"), ("adduct", "adduct"),
                    ("precursor_mz", "precursor_mz"), ("ionization_mode", "mode"),
                )):
                    raise ValueError(f"raw LIPID MAPS metadata differs from signed witness {row['record_id']}")
                values.append((entry["ms2_mzs"], entry["ms2_normalized_intensities"]))
    peaks = pl.DataFrame(values, schema={"ms2_mzs": pl.List(pl.Float64),
                                         "ms2_normalized_intensities": pl.List(pl.Float64)}, orient="row")
    off, mz, intensity = sources._peaks(peaks.with_columns(candidates["precursor_mz"]))
    if not np.array_equal(np.diff(off), candidates["n_peaks"]):
        raise ValueError("raw peaks differ from signed source peak counts")
    return Reference(candidates.select("mode", "precursor_mz"), candidates["precursor_mz"].to_numpy(),
                     mz, intensity, off)


def reference_window_rows(serving: Reference, external: Reference) -> np.ndarray:
    """Gather only precursor windows that either registered predicate can use."""
    mask = np.zeros(len(serving), dtype=bool)
    mode = serving.meta["mode"].to_numpy()
    limit = mirrors.PREC + np.spacing(np.float32(mirrors.PREC))
    for rows in external.meta.partition_by("mode"):
        target = np.sort(rows["precursor_mz"].to_numpy())
        polarity = np.flatnonzero(mode == rows["mode"][0])
        pmz = serving.precursor_mz[polarity]
        at = np.searchsorted(target, pmz - limit)
        mask[polarity] = (at < len(target)) & (target[np.minimum(at, len(target) - 1)] <= pmz + limit)
    return np.flatnonzero(mask)


def physical_links(serving: Reference, external: Reference) -> tuple[pl.DataFrame, dict]:
    served_rows = reference_window_rows(serving, external)
    packed, places = selected_reference([
        Selection("serving", serving, served_rows),
        Selection("witness", external, np.arange(len(external), dtype=np.int64)),
    ])
    split = int(places[1])
    # Same-count comparison uses the project's indexed rule on the narrowed serving prefix.
    base = Reference(packed.meta.head(split), packed.precursor_mz[:split], packed.mz, packed.intensity,
                     packed.peak_off[:split + 1])
    pairs = mirrors.pairs_with(base, external.mz, external.intensity, external.peak_off,
                              external.precursor_mz, external.meta["mode"].to_numpy())
    equal = mirrors.is_copy(pairs, n_min=1)
    same_count = pl.DataFrame({
        "left": pairs["a"][equal], "right": pairs["b"][equal],
        "cosine": pairs["icos"][equal].astype(np.float64), "method": "equal_count",
    })

    processed, count = audit(packed, np.arange(split, len(packed), dtype=np.int64), np.ones(len(packed), dtype=bool))
    contained = processed.filter(pl.col("reference_row") < pl.col("query_row")).select(
        left="reference_row", right="query_row", cosine="cosine", method=pl.lit("contained"),
    )
    links = pl.concat([same_count, contained.join(same_count, on=["left", "right"], how="anti")])
    translate = np.r_[served_rows, len(serving) + np.arange(len(external), dtype=np.int64)]
    return links.with_columns(left=pl.Series(translate[links["left"].to_numpy()]),
                              right=pl.Series(translate[links["right"].to_numpy()])), count | {
        "packed_served_rows": len(served_rows), "packed_fragments": len(packed.mz),
    }


def provenance_links(candidates: pl.DataFrame, served_n: int) -> pl.DataFrame:
    """Two HMDB copies of the same signed upstream accession share one acquisition node."""
    # The approved HMDB resolver chooses a unique MassBank suffix first,
    # otherwise a MoNA DB#; both branches use the same data-source-id string.
    return (candidates.with_row_index("row").with_columns(
        node_id=pl.col("row").cast(pl.Int64) + served_n,
        upstream=pl.when(pl.col("source") == "hmdb_experimental")
        .then(pl.col("provenance").str.split_exact(":", 1).struct.field("field_1"))
        .otherwise(pl.col("record_id")),
    ).drop_nulls("upstream").with_columns(
        root=pl.col("node_id").min().over("source", "upstream", "metric_key", "mode", "adduct"),
    ).filter(pl.col("node_id") != pl.col("root")).select(
        left="root", right="node_id", cosine=pl.lit(None, pl.Float64), method=pl.lit("source_accession"),
    ))


def classify(candidates: pl.DataFrame, links: pl.DataFrame, served_n: int,
             held: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Count linked witnesses once and separate inconclusive short peak lists."""
    ids = served_n + np.arange(candidates.height, dtype=np.int64)
    a, b = (links[name].to_numpy() for name in ("left", "right"))
    nodes = np.union1d(ids, np.union1d(a, b))
    group = nodes[mirrors.groups(len(nodes), np.searchsorted(nodes, a), np.searchsorted(nodes, b))]
    ownership = pl.DataFrame({"node_id": nodes, "acquisition_group": group})
    held_groups = held.join(ownership, left_on="held_row", right_on="node_id").select(
        "qid", "acquisition_group"
    ).unique()
    parts = candidates.with_columns(node_id=pl.Series(ids)).join(
        ownership, on="node_id", maintain_order="left", validate="1:1"
    ).join(held_groups.with_columns(held_copy=pl.lit(True)).select("acquisition_group", "held_copy").unique(),
           on="acquisition_group", how="left", validate="m:1", maintain_order="left").join(
        held_groups.with_columns(own_held_copy=pl.lit(True)), on=["qid", "acquisition_group"],
        how="left", validate="m:1", maintain_order="left",
    ).with_columns(pl.col("held_copy", "own_held_copy").fill_null(False),
                   served_copy=pl.col("acquisition_group") < served_n)
    return parts.with_columns(status=
        pl.when("served_copy").then(pl.lit("served_copy"))
        .when(pl.col("n_peaks").max().over("acquisition_group") >= MIN_PEAKS)
        .then(pl.lit("no_copy_at_registered_thresholds"))
        .otherwise(pl.lit("containment_inconclusive"))
    ), ownership


def run(data: Path, first_pass: Path, out: Path) -> dict:
    first_path = first_pass / "manifest.json"
    first = read(first_path)
    candidates, sources_bound = load_candidates(data, first_pass, first)
    external = load_peaks(data, candidates)

    bags_sig = first["inputs"]["panels"]["inputs"][str(BAGS)]
    bags = pl.read_parquet(checked(data / BAGS, bags_sig), columns=["qid", "truth_key", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64))
    if candidates.join(bags, left_on=["qid", "metric_key"], right_on=["qid", "truth_key"], how="anti").height:
        raise ValueError("witness qids do not match the signed W1 physical input bags")
    held = bags.select("qid", held_row="spectra").explode("held_row").drop_nulls().unique()

    published_path = data / "eval/analog_index/index.json"
    served_digests = read(published_path)["definition"]["inputs"]
    library_path = data / "library/library.json"
    library = read(library_path)
    serving = data / "library/spectra_store"
    for name in ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy"):
        checked(serving / name, served_digests[name])
    reference = Reference.open(serving)
    corpus_sig = library["corpus"]["files"]["spectra_store/meta.parquet"]
    if any(binding["corpus"]["meta.parquet"] != corpus_sig for binding in sources_bound.values()):
        raise ValueError("different physical corpus versions in the witness and serving receipts")
    corpus = pl.read_parquet(checked(data / "corpus/spectra_store/meta.parquet", corpus_sig),
                             columns=reference.meta.columns)
    require_reference_prefix(corpus, reference.meta)
    if (not corpus.equals(reference.meta.head(len(corpus))) or library["first_added_row"] != len(corpus)
            or held.filter((pl.col("held_row") < 0) | (pl.col("held_row") >= len(corpus))).height):
        raise ValueError("the signed W1 scan rows do not bind to the served prefix")
    del corpus

    links, counts = physical_links(reference, external)
    links = pl.concat([links, provenance_links(candidates, len(reference))])
    status, groups = classify(candidates, links, len(reference), held)
    links = links.with_columns(left_peaks=pl.Series(
        np.r_[np.diff(reference.peak_off), np.diff(external.peak_off)][links["left"].to_numpy()]),
        right_peaks=pl.Series(np.diff(external.peak_off)[links["right"].to_numpy() - len(reference)]),
    )
    served_rows = links.filter(pl.col("left") < len(reference))["left"].unique().sort()
    served_meta = reference.meta[served_rows.to_numpy()].with_columns(left=served_rows).select(
        "left", served_spec_id="spec_id", served_mol_id="mol_id",
    )
    links = links.join(served_meta, on="left", how="left", validate="m:1")
    summary = {
        "audited_w1_qids": status["qid"].n_unique(), "audited_source_records": len(status),
        "held_w1_scans": held["held_row"].n_unique(),
        "status": status.group_by("status").agg(pl.len().alias("source_records"), pl.col("qid").n_unique().alias("qids"),
                  pl.col("acquisition_group").n_unique().alias("acquisition_groups")).sort("status").to_dicts(),
        "held_copy_records": int(status["held_copy"].sum()), "own_held_copy_records": int(status["own_held_copy"].sum()),
        "copies": links.group_by("method", pl.col("served_spec_id").is_not_null().alias("to_serving")).agg(
            pl.len().alias("links"), (pl.col("left_peaks") != pl.col("right_peaks")).sum().alias("unequal_peaks"),
        ).sort("method", "to_serving").to_dicts(),
        "status_by_query": status.group_by("qid", "source", "status").agg(pl.len().alias("source_records"),
                           pl.col("acquisition_group").n_unique().alias("acquisition_groups"))
                           .sort("qid", "source", "status").to_dicts(),
    } | counts

    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as directory:
        staging = Path(directory) / "check"
        staging.mkdir()
        outputs = {}
        for name, table in (
            ("candidates.parquet", status),
            ("copies.parquet", links.sort("right", "left", "method")),
            ("groups.parquet", groups.sort("acquisition_group", "node_id")),
        ):
            table.write_parquet(staging / name)
            outputs[name] = receipt.file_digest(staging / name)
        manifest = {"format": "iso-rag-public-source-refcheck-v1", "summary": summary, "outputs": outputs,
                    "inputs": {"first_pass": receipt.file_digest(first_path), "source_releases": sources_bound,
                               "w1_bags": bags_sig, "library": receipt.file_digest(library_path),
                               "served_index": receipt.file_digest(published_path), "served_arrays": served_digests,
                               "corpus_meta": corpus_sig}, "source": receipt.source_digests(),
                    "scope": "Cross-label held and served physical copies under equal-count and 8+ peak containment. "
                             "Unmatched groups are screening results, not proof of independent acquisition."}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.rename(out)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    with usage.Scope() as scope:
        summary = run(args.data, args.audit, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(scope.report(), sort_keys=True))


if __name__ == "__main__":
    main()
