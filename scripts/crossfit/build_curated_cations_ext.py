from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import zipfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from casmi.core.chem import ELEMENTS, PROTON, formula_vector, metric_keys, parse_formula
from casmi.pipeline.crossfit import OUT, ROOT, catalogue

RDLogger.DisableLog("rdApp.*")

COCONUT_10_CSV = ROOT / "data/raw/coconut/coconut_csv-10-2026.csv"
COCONUT_11_ZIP = ROOT / "data/raw/coconut/coconut_csv_lite-11-2026.zip"
LOTUS_CSV_GZ = ROOT / "data/raw/lotus/260413_frozen_metadata.csv.gz"
CHEBI_PQ = ROOT / "data/db/external/chebi.parquet"
HMDB_PQ = ROOT / "data/db/external/hmdb.parquet"
LIPIDMAPS_PQ = ROOT / "data/db/external/lipidmaps.parquet"
LIPIDMAPS_2026_TSV = ROOT / "data/raw/lipidmaps/lipidmaps_ids_cc0-2026-11-24.tsv"
NPATLAS_PQ = ROOT / "data/db/external/npatlas.parquet"

STORE_DIR = catalogue.STORE
CAT_V2_DIR = OUT / "catalogue_v2"
ROSTER_PQ = OUT / "roster.parquet"
CORPUS_STRUCT_PQ = ROOT / "data/corpus/structures.parquet"
CURATED_PRIOR_PQ = ROOT / "data/cache/curated_prior_v2.parquet"

OUT_CATIONS = OUT / "curated_cations_ext.parquet"

MIN_MASS = 90.0
MAX_MASS = 1600.0
MAX_HEAVY = 96
ALLOWED_ELEMENTS = frozenset(ELEMENTS)

SOURCE_PRIORITY: dict[str, int] = {
    "coconut_2026": 0,
    "coconut_2026_11": 1,
    "lotus": 2,
    "npatlas": 3,
    "lipidmaps_2026": 4,
    "chebi": 5,
    "hmdb": 6,
}

CATIONS_SCHEMA = {
    "metric_key": pl.String,
    "ik14": pl.String,
    "smiles": pl.String,
    "formula": pl.String,
    "charge": pl.Int32,
    "exact_mass": pl.Float64,
    "neutral_mass": pl.Float64,
    "charge_adj_mass": pl.Float64,
    "was_salt_stripped": pl.Boolean,
    "primary_source": pl.String,
    "in_coconut": pl.Boolean,
    "in_lotus": pl.Boolean,
    "in_chebi": pl.Boolean,
    "in_hmdb": pl.Boolean,
    "in_lipidmaps": pl.Boolean,
    "in_npatlas": pl.Boolean,
    "in_catalogue_v2_ext": pl.Boolean,
}


def parse_curated_candidate(
    raw_smiles: str | None,
) -> tuple[str, str, str, int, float, float, bool] | None:
    if not raw_smiles:
        return None
    s = str(raw_smiles).strip()
    if not s:
        return None
    was_salt = "." in s
    if was_salt:
        parts = [p for p in s.split(".") if p]
        best_mol = None
        best_rank = (-1, -1, -1.0)
        for p in parts:
            m = Chem.MolFromSmiles(p)
            if m is None:
                continue
            has_c = int(any(a.GetAtomicNum() == 6 for a in m.GetAtoms()))
            nh = int(m.GetNumHeavyAtoms())
            ew = float(Descriptors.ExactMolWt(m))
            rank = (has_c, nh, ew)
            if rank > best_rank:
                best_rank = rank
                best_mol = m
        mol = best_mol
    else:
        mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    n_heavy = int(mol.GetNumHeavyAtoms())
    if n_heavy < 2 or n_heavy > MAX_HEAVY:
        return None
    has_carbon = False
    for atom in mol.GetAtoms():
        if atom.GetIsotope() != 0:
            return None
        sym = atom.GetSymbol()
        if sym not in ALLOWED_ELEMENTS:
            return None
        if sym == "C":
            has_carbon = True
    if not has_carbon:
        return None
    chg = int(Chem.GetFormalCharge(mol))
    if chg == 0 and not was_salt:
        return None
    exact_mass = float(Descriptors.ExactMolWt(mol))
    neutral_mass = exact_mass - float(chg) * PROTON
    if not np.isfinite(neutral_mass) or neutral_mass < MIN_MASS or neutral_mass > MAX_MASS:
        return None
    formula = rdMolDescriptors.CalcMolFormula(mol)
    try:
        formula_vector(parse_formula(formula))
    except (ValueError, KeyError):
        return None
    can_smi = Chem.MolToSmiles(mol, isomericSmiles=False)
    if not can_smi or "." in can_smi:
        return None
    ik = Chem.MolToInchiKey(mol)
    if not ik or len(ik) < 14:
        return None
    return (can_smi, ik[:14], formula, chg, exact_mass, neutral_mass, was_salt)


def _parse_chunk(smis: list[str]) -> list[tuple[str, str, str, int, float, float, bool] | None]:
    RDLogger.DisableLog("rdApp.*")
    return [parse_curated_candidate(s) for s in smis]


def parse_candidates_batch(
    smis: Sequence[str],
    workers: int = 4,
) -> dict[str, tuple[str, str, str, int, float, float, bool]]:
    uniq = sorted({s for s in smis if s})
    if not uniq:
        return {}
    if workers <= 1 or len(uniq) <= 2048:
        res = _parse_chunk(uniq)
    else:
        step = max(512, (len(uniq) + workers * 4 - 1) // (workers * 4))
        chunks = [uniq[i : i + step] for i in range(0, len(uniq), step)]
        with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as ex:
            res = [item for part in ex.map(_parse_chunk, chunks) for item in part]
    out: dict[str, tuple[str, str, str, int, float, float, bool]] = {}
    for s, rec in zip(uniq, res, strict=True):
        if rec is not None:
            out[s] = rec
    return out


def find_store_keys(query_keys: set[str], store_dir: Path) -> set[str]:
    if not query_keys:
        return set()
    rem_b = np.sort(np.fromiter((k.encode("ascii", "ignore") for k in query_keys), dtype="S14", count=len(query_keys)))
    hit_mask = np.zeros(len(rem_b), dtype=np.bool_)
    for fname in ("ik14.npy", "key.npy"):
        fp = store_dir / fname
        if not fp.is_file():
            continue
        arr = np.load(fp, mmap_mode="r")
        step = 4_000_000
        for lo in range(0, len(arr), step):
            chunk = np.asarray(arr[lo : lo + step], dtype="S14")
            idx = np.searchsorted(rem_b, chunk)
            valid = idx < len(rem_b)
            if valid.any():
                vi = idx[valid]
                eq = rem_b[vi] == chunk[valid]
                if eq.any():
                    hit_mask[vi[eq]] = True
            if hit_mask.all():
                break
        if hit_mask.all():
            break
    if not hit_mask.any():
        return set()
    return {b.decode("ascii", "ignore") for b in rem_b[hit_mask].tolist()}


def collect_curated_raw_candidates(
    *,
    coconut_10_csv: Path | None = COCONUT_10_CSV,
    coconut_11_zip: Path | None = COCONUT_11_ZIP,
    lotus_csv_gz: Path | None = LOTUS_CSV_GZ,
    chebi_pq: Path | None = CHEBI_PQ,
    hmdb_pq: Path | None = HMDB_PQ,
    lipidmaps_pq: Path | None = LIPIDMAPS_PQ,
    lipidmaps_2026_tsv: Path | None = LIPIDMAPS_2026_TSV,
    npatlas_pq: Path | None = NPATLAS_PQ,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    smi_sources: dict[str, set[str]] = {}
    db_all_ik14s: dict[str, set[str]] = {
        "in_coconut": set(),
        "in_lotus": set(),
        "in_chebi": set(),
        "in_hmdb": set(),
        "in_lipidmaps": set(),
        "in_npatlas": set(),
    }

    def _add(smis: Sequence[str], src_name: str) -> None:
        for s in smis:
            if s:
                smi_sources.setdefault(s, set()).add(src_name)

    if coconut_10_csv is not None and coconut_10_csv.is_file():
        c10 = (
            pl.scan_csv(coconut_10_csv)
            .select("standard_inchi_key", "canonical_smiles", "formal_charge")
            .collect(engine="streaming")
        )
        db_all_ik14s["in_coconut"].update(
            c10["standard_inchi_key"].str.slice(0, 14).drop_nulls().to_list()
        )
        sub = c10.filter(
            (pl.col("formal_charge").cast(pl.Int32, strict=False).fill_null(0) != 0)
            | pl.col("canonical_smiles").str.contains(r"[+.\-]").fill_null(False)
        )
        _add(sub["canonical_smiles"].drop_nulls().unique().to_list(), "coconut_2026")

    if coconut_11_zip is not None and coconut_11_zip.is_file():
        with zipfile.ZipFile(coconut_11_zip) as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as fh:
                c11 = pl.read_csv(
                    fh,
                    columns=["standard_inchi_key", "canonical_smiles", "formal_charge"],
                    infer_schema_length=1000,
                )
        db_all_ik14s["in_coconut"].update(
            c11["standard_inchi_key"].str.slice(0, 14).drop_nulls().to_list()
        )
        sub = c11.filter(
            (pl.col("formal_charge").cast(pl.Int32, strict=False).fill_null(0) != 0)
            | pl.col("canonical_smiles").str.contains(r"[+.\-]").fill_null(False)
        )
        _add(sub["canonical_smiles"].drop_nulls().unique().to_list(), "coconut_2026_11")

    if lotus_csv_gz is not None and lotus_csv_gz.is_file():
        lot = (
            pl.scan_csv(lotus_csv_gz, infer_schema_length=1000)
            .select("structure_inchikey", "structure_smiles_2D")
            .collect(engine="streaming")
        )
        db_all_ik14s["in_lotus"].update(
            lot["structure_inchikey"].str.slice(0, 14).drop_nulls().to_list()
        )
        sub = lot.filter(pl.col("structure_smiles_2D").str.contains(r"[+.\-]").fill_null(False))
        _add(sub["structure_smiles_2D"].drop_nulls().unique().to_list(), "lotus")

    for pq_path, flag_col, src_name in (
        (chebi_pq, "in_chebi", "chebi"),
        (hmdb_pq, "in_hmdb", "hmdb"),
        (lipidmaps_pq, "in_lipidmaps", "lipidmaps_2026"),
        (npatlas_pq, "in_npatlas", "npatlas"),
    ):
        if pq_path is None or not pq_path.is_file():
            continue
        df = pl.read_parquet(pq_path, columns=["smiles", "ik14", "metric_key", "charge"])
        db_all_ik14s[flag_col].update(df["ik14"].drop_nulls().to_list())
        db_all_ik14s[flag_col].update(df["metric_key"].drop_nulls().to_list())
        sub = df.filter(
            (pl.col("charge").fill_null(0) != 0)
            | pl.col("charge").is_null()
            | pl.col("smiles").str.contains(r"[+.\-]").fill_null(False)
        )
        _add(sub["smiles"].drop_nulls().unique().to_list(), src_name)

    if lipidmaps_2026_tsv is not None and lipidmaps_2026_tsv.is_file():
        lm26 = pl.read_csv(lipidmaps_2026_tsv, separator="\t", columns=["inchi_key", "smiles"])
        db_all_ik14s["in_lipidmaps"].update(
            lm26["inchi_key"].str.slice(0, 14).drop_nulls().to_list()
        )
        sub = lm26.filter(pl.col("smiles").str.contains(r"[+.\-]").fill_null(False))
        _add(sub["smiles"].drop_nulls().unique().to_list(), "lipidmaps_2026")

    return smi_sources, db_all_ik14s


def _primary_source_from_set(sources: set[str]) -> str:
    return min(sources, key=lambda s: (SOURCE_PRIORITY.get(s, 99), s))


def _verify_store_dropped_recovery(
    df: pl.DataFrame,
    roster_pq: Path | None,
    corpus_struct_pq: Path | None,
) -> dict:
    if roster_pq is None or corpus_struct_pq is None:
        return {}
    if not (roster_pq.is_file() and corpus_struct_pq.is_file()):
        return {}
    rt = pl.read_parquet(roster_pq, columns=["mol_id", "store_dropped", "charge"])
    sd = rt.filter(pl.col("store_dropped")).select("mol_id", "charge").unique("mol_id")
    st = pl.read_parquet(corpus_struct_pq, columns=["mol_id", "key"])
    sd_j = sd.join(st, on="mol_id", how="inner")
    all_sd_keys = set(sd_j["key"].drop_nulls().to_list())
    chg_sd_keys = set(sd_j.filter(pl.col("charge") != 0)["key"].drop_nulls().to_list())
    ext_keys = set(df["metric_key"].to_list()) | set(df["ik14"].to_list())
    ext_new_keys = set(df.filter(~pl.col("in_catalogue_v2_ext"))["metric_key"].to_list()) | set(
        df.filter(~pl.col("in_catalogue_v2_ext"))["ik14"].to_list()
    )
    return {
        "store_dropped_total_unique_mols": len(all_sd_keys),
        "store_dropped_charged_unique_mols": len(chg_sd_keys),
        "recovered_total": len(all_sd_keys & ext_keys),
        "recovered_charged": len(chg_sd_keys & ext_keys),
        "recovered_charged_netnew_vs_cat_v2": len(chg_sd_keys & ext_new_keys),
        "missing_charged_keys": sorted(chg_sd_keys - ext_keys),
    }


def build_curated_cations_ext(
    *,
    out_path: Path = OUT_CATIONS,
    workers: int = 4,
    store_dir: Path = STORE_DIR,
    cat_v2_dir: Path | None = CAT_V2_DIR,
    curated_prior_pq: Path | None = CURATED_PRIOR_PQ,
    roster_pq: Path | None = ROSTER_PQ,
    corpus_struct_pq: Path | None = CORPUS_STRUCT_PQ,
    coconut_10_csv: Path | None = COCONUT_10_CSV,
    coconut_11_zip: Path | None = COCONUT_11_ZIP,
    lotus_csv_gz: Path | None = LOTUS_CSV_GZ,
    chebi_pq: Path | None = CHEBI_PQ,
    hmdb_pq: Path | None = HMDB_PQ,
    lipidmaps_pq: Path | None = LIPIDMAPS_PQ,
    lipidmaps_2026_tsv: Path | None = LIPIDMAPS_2026_TSV,
    npatlas_pq: Path | None = NPATLAS_PQ,
) -> dict:
    t0 = time.time()
    smi_sources, db_all_ik14s = collect_curated_raw_candidates(
        coconut_10_csv=coconut_10_csv,
        coconut_11_zip=coconut_11_zip,
        lotus_csv_gz=lotus_csv_gz,
        chebi_pq=chebi_pq,
        hmdb_pq=hmdb_pq,
        lipidmaps_pq=lipidmaps_pq,
        lipidmaps_2026_tsv=lipidmaps_2026_tsv,
        npatlas_pq=npatlas_pq,
    )
    print(
        f"[curated_cations] collected {len(smi_sources):,} raw candidate SMILES ({time.time() - t0:.1f}s)",
        flush=True,
    )

    parsed_map = parse_candidates_batch(list(smi_sources.keys()), workers=workers)
    print(
        f"[curated_cations] parsed {len(parsed_map):,} valid charged/salt-stripped candidates ({time.time() - t0:.1f}s)",
        flush=True,
    )

    uniq_can = sorted({rec[0] for rec in parsed_map.values()})
    mk_arr = metric_keys(uniq_can, workers) if uniq_can else np.zeros(0, dtype="S14")
    can_to_mk = {
        s: (k.decode() if k else "")
        for s, k in zip(uniq_can, mk_arr.tolist(), strict=True)
    }

    by_mk: dict[str, dict] = {}
    for raw_smi, rec in parsed_map.items():
        can_smi, ik14, form, chg, exact_mass, neutral_mass, was_salt = rec
        mk = can_to_mk.get(can_smi) or ik14
        if not mk:
            continue
        srcs = smi_sources[raw_smi]
        prev = by_mk.get(mk)
        if prev is None:
            by_mk[mk] = {
                "metric_key": mk,
                "ik14": ik14,
                "smiles": can_smi,
                "formula": form,
                "charge": chg,
                "exact_mass": exact_mass,
                "neutral_mass": neutral_mass,
                "was_salt_stripped": was_salt,
                "sources": set(srcs),
                "all_iks": {mk, ik14},
            }
        else:
            prev["sources"].update(srcs)
            prev["all_iks"].add(ik14)
            prev["was_salt_stripped"] = prev["was_salt_stripped"] or was_salt
            if prev["charge"] == 0 and chg != 0:
                prev["ik14"] = ik14
                prev["smiles"] = can_smi
                prev["formula"] = form
                prev["charge"] = chg
                prev["exact_mass"] = exact_mass
                prev["neutral_mass"] = neutral_mass

    all_query_keys: set[str] = set()
    for rec in by_mk.values():
        all_query_keys.update(rec["all_iks"])
    in_store_keys = find_store_keys(all_query_keys, store_dir)

    cat_v2_keys: set[str] = set()
    if cat_v2_dir is not None and (cat_v2_dir / "ext.parquet").is_file():
        v2_ext = pl.read_parquet(cat_v2_dir / "ext.parquet", columns=["metric_key", "ik14"])
        cat_v2_keys.update(v2_ext["metric_key"].drop_nulls().to_list())
        cat_v2_keys.update(v2_ext["ik14"].drop_nulls().to_list())

    prior_flags: dict[str, tuple[bool, bool, bool, bool, bool, bool]] = {}
    if curated_prior_pq is not None and curated_prior_pq.is_file():
        pcols = set(pl.read_parquet_schema(curated_prior_pq).names())
        req_f = ("in_coconut", "in_lotus", "in_chebi", "in_hmdb", "in_lipidmaps", "in_npatlas")
        if all(c in pcols for c in req_f) and "metric_key" in pcols:
            cp = pl.read_parquet(curated_prior_pq, columns=["metric_key", *req_f]).filter(
                pl.col("metric_key").is_in(list(by_mk.keys()))
            )
            for row in cp.iter_rows(named=True):
                mk_p = row["metric_key"]
                if mk_p:
                    prior_flags[mk_p] = tuple(bool(row[c]) for c in req_f)

    out_rows: list[dict] = []
    for mk, rec in by_mk.items():
        if rec["all_iks"] & in_store_keys:
            continue
        psrc = _primary_source_from_set(rec["sources"])
        if catalogue.is_spectral_lib_ext_source(psrc):
            raise ValueError(f"forbidden spectral library source in curated cations ext: {psrc}")
        iks_r = rec["all_iks"]
        pf = prior_flags.get(mk, (False, False, False, False, False, False))
        in_coc = bool(
            ("coconut_2026" in rec["sources"])
            or ("coconut_2026_11" in rec["sources"])
            or bool(iks_r & db_all_ik14s["in_coconut"])
            or pf[0]
        )
        in_lot = bool(("lotus" in rec["sources"]) or bool(iks_r & db_all_ik14s["in_lotus"]) or pf[1])
        in_che = bool(("chebi" in rec["sources"]) or bool(iks_r & db_all_ik14s["in_chebi"]) or pf[2])
        in_hmd = bool(("hmdb" in rec["sources"]) or bool(iks_r & db_all_ik14s["in_hmdb"]) or pf[3])
        in_lip = bool(("lipidmaps_2026" in rec["sources"]) or bool(iks_r & db_all_ik14s["in_lipidmaps"]) or pf[4])
        in_npa = bool(("npatlas" in rec["sources"]) or bool(iks_r & db_all_ik14s["in_npatlas"]) or pf[5])
        nm = float(rec["neutral_mass"])
        out_rows.append(
            {
                "metric_key": mk,
                "ik14": rec["ik14"],
                "smiles": rec["smiles"],
                "formula": rec["formula"],
                "charge": int(rec["charge"]),
                "exact_mass": float(rec["exact_mass"]),
                "neutral_mass": nm,
                "charge_adj_mass": nm,
                "was_salt_stripped": bool(rec["was_salt_stripped"]),
                "primary_source": psrc,
                "in_coconut": in_coc,
                "in_lotus": in_lot,
                "in_chebi": in_che,
                "in_hmdb": in_hmd,
                "in_lipidmaps": in_lip,
                "in_npatlas": in_npa,
                "in_catalogue_v2_ext": bool(iks_r & cat_v2_keys),
            }
        )

    if out_rows:
        df = pl.DataFrame(out_rows, schema=CATIONS_SCHEMA).sort("neutral_mass", "metric_key")
    else:
        df = pl.DataFrame(schema=CATIONS_SCHEMA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp_path)
    tmp_path.replace(out_path)

    charge_dist = {
        str(k): int(v)
        for k, v in df.group_by("charge").len().sort("len", descending=True).iter_rows()
    }
    src_dist = {
        str(k): int(v)
        for k, v in df.group_by("primary_source").len().sort("len", descending=True).iter_rows()
    }
    sd_check = _verify_store_dropped_recovery(df, roster_pq, corpus_struct_pq)
    stats = {
        "out_path": str(out_path),
        "total_rows": df.height,
        "unique_metric_keys": int(df["metric_key"].n_unique()),
        "netnew_vs_catalogue_v2_ext": int((~df["in_catalogue_v2_ext"]).sum()),
        "charged_rows": int((df["charge"] != 0).sum()),
        "permanent_cation_rows": int((df["charge"] > 0).sum()),
        "permanent_anion_rows": int((df["charge"] < 0).sum()),
        "salt_stripped_neutral_rows": int(((df["charge"] == 0) & df["was_salt_stripped"]).sum()),
        "salt_stripped_total_rows": int(df["was_salt_stripped"].sum()),
        "salt_smiles_remaining": int(df["smiles"].str.contains(r"\.").sum()),
        "spectral_lib_rows": int(
            sum(1 for s in df["primary_source"].to_list() if catalogue.is_spectral_lib_ext_source(s))
        ),
        "db_counts": {
            "in_coconut": int(df["in_coconut"].sum()),
            "in_lotus": int(df["in_lotus"].sum()),
            "in_chebi": int(df["in_chebi"].sum()),
            "in_hmdb": int(df["in_hmdb"].sum()),
            "in_lipidmaps": int(df["in_lipidmaps"].sum()),
            "in_npatlas": int(df["in_npatlas"].sum()),
        },
        "charge_dist": charge_dist,
        "primary_source_dist": src_dist,
        "store_dropped_recovery": sd_check,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(
        f"[curated_cations] wrote {out_path}: {df.height:,} rows "
        f"(+{stats['netnew_vs_catalogue_v2_ext']:,} net-new vs cat_v2), "
        f"cations={stats['permanent_cation_rows']:,}, anions={stats['permanent_anion_rows']:,}, "
        f"salt_neutral={stats['salt_stripped_neutral_rows']:,} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_CATIONS)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    stats = build_curated_cations_ext(out_path=args.out, workers=args.workers)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
