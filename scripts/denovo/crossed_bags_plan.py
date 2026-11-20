"""Bind archived F own/donor observations to physically identical writer inputs."""

import argparse
import json
from functools import cache
from hashlib import blake2b
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.structure.graph import graph_cache
from casmi.usage import Scope, process
from scripts.denovo.td_decode import digest


def scans(data, wanted):
    store = data / "corpus/spectra_store"
    meta = (
        pl.scan_parquet(store / "meta.parquet").with_row_index("spec")
        .filter(pl.col("spec").cast(pl.Int64).is_in(wanted.implode()))
        .select("spec", "mol_id", "lib", "domain", "adduct", "high_res", "mode", "precursor_mz")
        .collect(engine="streaming")
    )
    ce = np.load(store / "ce.npy", mmap_mode="r")
    ce = ce[meta["spec"].to_numpy()]
    means = np.divide(np.nansum(ce, axis=1), np.isfinite(ce).sum(1), out=np.full(len(ce), np.nan),
                      where=np.isfinite(ce).any(1))
    meta = meta.with_columns(pl.Series("ce", means))
    pack = (
        pl.scan_parquet(data / "aligned/wpack2/spectra.parquet").with_row_index("pack_row")
        .filter(pl.col("spec_id").is_in(wanted.implode()))
        .select(pl.col("spec_id").cast(pl.UInt32).alias("spec"), "pack_row")
        .collect(engine="streaming")
    )
    if pack["spec"].n_unique() != len(pack):
        raise ValueError("Duplicate physical wpack2 scan")
    off = np.load(store / "peak_off.npy", mmap_mode="r")
    mz, intensity = (np.load(store / f"{name}.npy", mmap_mode="r") for name in ("mz", "intensity"))

    @cache
    def peaks(spec):
        lo, hi = off[spec:spec + 2]
        a, w = np.asarray(mz[lo:hi]), np.asarray(intensity[lo:hi])
        order = np.argsort(a, kind="stable")
        return a[order], w[order]

    return meta.join(pack, on="spec", how="left", validate="1:1"), peaks


def copy_pair(a, b, x, y):
    if x["mode"] != y["mode"] or abs(x["precursor_mz"] - y["precursor_mz"]) > 1.5:
        return False
    ma, wa = a
    mb, wb = b
    if len(ma) < 4 or len(ma) != len(mb) or np.max(np.abs(ma - mb)) > .001:
        return False
    norm = np.linalg.norm(wa) * np.linalg.norm(wb)
    return norm > 0 and float(wa @ wb) / norm >= .99


def pair_scans(data, tc, universe):
    eligible = pl.read_parquet(tc / "result.parquet").filter(pl.col("donor_tanimoto") <= .30)
    candidates = (
        pl.read_parquet(tc / "donors.parquet").join(universe.select("qid", "formula"), on="qid", validate="m:1")
        .join(eligible.select("qid", "donor_tanimoto"), on="qid", validate="m:1")
        .sort("qid", "own", "donor")
    )
    wanted = pl.concat([candidates["own"], candidates["donor"]]).unique()
    meta, peaks = scans(data, wanted)
    lookup = {x["spec"]: x for x in meta.iter_rows(named=True)}
    mols = (
        pl.scan_parquet(data / "corpus/structures.parquet")
        .filter(pl.col("mol_id").cast(pl.Int64).is_in(candidates["donor_mol"].unique().implode()))
        .select("mol_id", "formula").collect(engine="streaming")
    )
    formulas = dict(mols.iter_rows())
    used_molecules = set()
    stats = dict(dissimilar=len(candidates), strict_metadata=0, ce=0, packed=0, direct_copy=0, kept=0)
    rows = []
    for (qid,), group in candidates.group_by("qid", maintain_order=True):
        molecule = group["donor_mol"][0]
        if molecule in used_molecules:
            continue
        selected = []
        donors = set()
        owns = set()
        for entry in group.iter_rows(named=True):
            own, donor = entry["own"], entry["donor"]
            a, b = lookup[own], lookup[donor]
            if (entry["level"] != 0 or a["mol_id"] != qid or b["mol_id"] != molecule
                    or formulas.get(molecule) != entry["formula"]
                    or any(a[k] != b[k] for k in ("lib", "domain", "adduct", "high_res", "mode"))):
                continue
            stats["strict_metadata"] += 1
            gap = abs(a["ce"] - b["ce"])
            if not np.isfinite(gap) or gap > 5:
                continue
            stats["ce"] += 1
            if a["pack_row"] is None or b["pack_row"] is None:
                continue
            stats["packed"] += 1
            if own == donor or copy_pair(peaks(own), peaks(donor), a, b):
                stats["direct_copy"] += 1
                continue
            if own in owns or donor in donors:
                continue
            selected.append((qid, own, donor, a["pack_row"], b["pack_row"], molecule, gap))
            owns.add(own)
            donors.add(donor)
            if len(selected) == 2:
                break
        if selected:
            used_molecules.add(molecule)
            rows.extend(selected)
    stats["kept"] = len(rows)
    schema = {"qid": pl.UInt32, "own": pl.Int64, "donor": pl.Int64, "pack_own": pl.UInt32,
              "pack_donor": pl.UInt32, "donor_mol": pl.Int64, "ce_gap": pl.Float64}
    return pl.DataFrame(rows, schema=schema, orient="row"), stats


def candidates(data, tc, pairs):
    qid = pairs["qid"].unique()
    roster = pl.read_parquet(tc / "plan.parquet").filter(pl.col("qid").is_in(qid.implode()))
    basin = data / "tmp/basin_20261119/l2/written.parquet"
    writes = (
        pl.scan_parquet(basin).filter(pl.col("qid").is_in(qid.implode()))
        .select("qid", "ik14", "smiles").collect(engine="streaming")
    )
    truth = (
        pl.scan_parquet(data / "corpus/structures.parquet").filter(pl.col("mol_id").is_in(qid.implode()))
        .select(qid="mol_id", ik14="key", smiles="smiles").collect(engine="streaming")
    )
    strings = pl.concat([truth, writes]).unique(subset=["qid", "ik14"], keep="first")
    rows = roster.join(strings, on=["qid", "ik14"], validate="1:1")
    verified = graph_cache().found(rows["smiles"]).select("smiles", graph=pl.col("row").cast(pl.Int64))
    rows = rows.join(verified, on=["smiles", "graph"], validate="m:1")
    vocab = Vocab(tuple(json.loads((data / "aligned/wpack2/vocab.json").read_text())["tokens"]))
    records = []
    for (_,), group in rows.group_by("qid"):
        options = []
        for row in group.iter_rows(named=True):
            path = vocab.encode(row["smiles"])
            if path is not None and len(path) <= 162:
                options.append((*[row[k] for k in ("qid", "ik14", "graph", "role")],
                                path.astype(np.uint8).tobytes()))
        truth = [r for r in options if r[3] == "truth"]
        rivals = [r for r in options if r[3] != "truth"]
        rivals.sort(key=lambda r: blake2b(f"d10:{r[0]}:{r[1]}".encode(), digest_size=8).digest())
        if len(truth) == 1 and len(rivals) >= 2:
            records.extend([*truth, *rivals[:4]])
    schema = {"qid": pl.UInt32, "ik14": pl.String, "graph": pl.Int64, "role": pl.String, "tokens": pl.Binary}
    return pl.DataFrame(records, schema=schema, orient="row").sort("qid", "role", "ik14")


def plan(data, out):
    tc = data / "tmp/frigid_audit_20261119/tc"
    universe = pl.read_parquet(data / "tmp/denovo_20261119/probability_wall.parquet").select(
        "qid", "pool", "formula", "near", readable=pl.col("f_writer_rr").fill_null(0) > 0,
    )
    pairs, counts = pair_scans(data, tc, universe)
    rows = candidates(data, tc, pairs)
    qids = rows["qid"].unique()
    pairs = pairs.filter(pl.col("qid").is_in(qids.implode())).join(universe, on="qid").sort("qid", "own")
    rows.write_parquet(out / "drawings.parquet")
    pairs.write_parquet(out / "pairs.parquet")
    return {"pair_screen": counts, "queries": len(qids), "drawings": len(rows), "paired_scans": len(pairs),
            "np_queries": pairs.filter(pl.col("pool") == "z_np")["qid"].n_unique(),
            "f_readable_queries": pairs.filter("readable")["qid"].n_unique(),
            "active_path_positions_per_view": sum(len(p) - 1 for p in rows["tokens"]),
            "inputs": {name: digest(out / name) for name in ("drawings.parquet", "pairs.parquet")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        result = plan(args.data, args.out)
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "plan.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
