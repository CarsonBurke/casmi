"""Stage frozen Omni evaluation panels and compare their standalone score channels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_mass, parse_formula
from casmi.compile_cache import grant
from casmi.forward.refit import signed
from casmi.metric import MAX_RANK, place
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from scripts.setrank import current_w1
from scripts.simdata.compact_eval import shard_queries
from scripts.simdata.evaluate import Panel

NP500 = Path("tmp/verifier_20261122/np500")
SIMDATA = Path("tmp/simdata_20261124")
H1 = Path("tmp/lead/h1e2e/run")
CLEAN_Z_QIDS = Path("tmp/aligned_20261116/agents/one/clean_z_qids.parquet")
CLEAN_Z_ROWS = Path("aligned/cands_holdout/table.parquet")
KIN2 = "omni-kin2/ema_2822.pt"
ID = ["qid", "ik14"]
NP500_VIEWS = ("right", "perm")
NP500_ROWS = 303_162
Z_POOLS = {"z_np": 171, "z_other": 517}
H1_DOMINANT_ADDUCTS = ("[M+H]+", "[M-H]-")


def frozen_panel(path: Path) -> tuple[Path, Path]:
    manifest = json.loads((path / "manifest.json").read_text())
    return tuple(signed(path / name, manifest["inputs"][name]) for name in ("panel.parquet", "queries.parquet"))


def table_view(src: Path, panel: Path, destination: Path) -> dict:
    """Project the DB-only read onto the existing packed graphs and exact kinetic counts."""
    from casmi.e2s.ktrain import keys_of
    from casmi.omni import evaluate as omni

    frozen = pl.read_parquet(panel, columns=[*ID, "mkey", "is_true"])
    original = pl.read_parquet(src / "table.parquet").drop("is_true")
    view = frozen.join(original, on=ID, how="left", validate="1:1")
    if len(view) != NP500_ROWS or view["row"].null_count() or view["mkey"].str.len_bytes().ne(14).any():
        raise ValueError("the NP500 score pack lacks frozen DB candidates or their exact keys")
    packed_queries = pl.read_parquet(src / "queries.parquet")
    terms = (view.filter("ok").select("qid", "row")
             .join(packed_queries.select("qid", "spectra"), on="qid", validate="m:1")
             .explode("spectra", empty_as_null=False))
    needed = np.unique(keys_of(terms["row"].to_numpy(), terms["spectra"].to_numpy()))
    archived = json.loads((src / "count.json").read_text())
    adducts = archived["basis"]["adducts"]
    if archived["basis"] != omni.count_basis(src, adducts):
        raise ValueError("the archived edge counts address a different packed table")
    with np.load(src / "edges.npz", allow_pickle=False) as base:
        indexed = base["keys"]
        at = np.searchsorted(indexed, needed)
        if (at == len(indexed)).any() or not np.array_equal(indexed[at], needed):
            raise ValueError("the archived edge table lacks a required (row, scan) pair")
        edges = base["edges"][at]
        widest, hits = int(base["widest"]), int(base["hits"])
    if hits != omni.COUNT_HITS or widest != archived["widest"]:
        raise ValueError("archived kinetic window metadata changed")

    destination.mkdir()
    for entry in ("packed", "spectra", "queries.parquet"):
        (destination / entry).symlink_to((src / entry).resolve())
    view.write_parquet(destination / "table.parquet")
    parent = json.loads((src / "build.json").read_text())
    inputs = {name: receipt.file_digest(path) for name, path in (
        ("panel", panel), ("table", src / "table.parquet"), ("queries", src / "queries.parquet"),
        ("build", src / "build.json"), ("count", src / "count.json"), ("edges", src / "edges.npz"),
    )}
    build = {"rows": len(view), "queries": len(packed_queries), "truths": int(view["is_true"].sum()),
             "scored_rows": int(view["ok"].sum()), "instances": len(terms),
             "store": parent["store"], "rows_id": parent.get("rows_id"), "inputs": inputs}
    receipt.write(destination / "build.json", build)
    np.savez(destination / "edges.npz", keys=needed, edges=edges, widest=np.int64(widest), hits=np.int64(hits))
    receipt.write(destination / "count.json", {"instances": len(needed), "from_base": len(needed), "widest": widest,
                                               "basis": omni.count_basis(destination, adducts)})
    return build


def np500_prepare(data: Path, out: Path) -> dict:
    panel, qids = frozen_panel(data / SIMDATA / "np500-native")
    paths = (data / NP500 / "table", data / NP500 / "table_perm")
    expected = pl.read_parquet(qids, columns=["qid"]).sort("qid")
    for path in paths:
        q = pl.read_parquet(path / "queries.parquet", columns=["qid"]).sort("qid")
        if len(q) != 500 or not q.equals(expected):
            raise ValueError("a packed view addresses a different NP500 query roster")
    return {view: table_view(path, panel, out / view) for view, path in zip(NP500_VIEWS, paths, strict=True)}


def prepare_panel(data: Path, name: str, pool: str | None, shard: int, shards: int) -> tuple[Panel, dict]:
    if name == "h1":
        panel, queries = frozen_panel(data / SIMDATA / "h1-compact")
        q = pl.read_parquet(queries)
        t = pl.read_parquet(panel, columns=[*ID, "smiles", "mkey", "is_true"])
        if len(q) != 154 or len(t) != 76_600:
            raise ValueError("the frozen H1 panel changed size")
        return Panel(t, q, data / H1 / "tree/data/test/spectra_store"), {"panel": panel, "queries": queries}

    from casmi.e2s.isomers import IsomerStore

    panel, queries = frozen_panel(data / SIMDATA / "clean-z-compact")
    roster = data / CLEAN_Z_QIDS
    q = clean_z_queries(data, pool)
    source = data / CLEAN_Z_ROWS
    rows = (pl.scan_parquet(source).join(q.lazy().select("qid"), on="qid", how="semi")
            .filter(pl.col("bucket") | pl.col("is_true"))
            .select(*ID, "is_true", isomer_row="row").collect())
    q = shard_queries(q, rows, shard, shards)
    rows = rows.join(q.select("qid"), on="qid", how="semi")
    injected = rows.filter("is_true")
    db = rows.filter(~pl.col("is_true"))
    if (len(injected) != len(q) or not (injected["isomer_row"] < 0).all() or (db["isomer_row"] < 0).any()
            or injected["qid"].n_unique() != len(q)):
        raise ValueError("a clean-z bucket does not have one frozen truth and DB rivals")
    truth = pl.read_parquet(panel).cast({"qid": pl.UInt32})
    inserted = injected.join(truth.select("qid", "smiles", "mkey"), on="qid", validate="1:1")
    if len(inserted) != len(q):
        raise ValueError("the clean-z truth roster is incomplete")
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    idx = db["isomer_row"].to_numpy()
    if (idx >= len(store)).any() or not np.array_equal(store.ik14[idx], np.asarray(db["ik14"], "S14")):
        raise ValueError("clean-z rows index a different isomer catalogue")
    distinct = np.unique(idx)
    drawings = pl.DataFrame({"isomer_row": distinct, "smiles": store.smiles(distinct)})
    db = db.join(drawings, on="isomer_row", validate="m:1").with_columns(mkey=pl.lit(None, pl.String))
    table = pl.concat([inserted, db.select(inserted.columns)]).sort(ID)
    return Panel(table, q, data / "corpus/spectra_store"), {
        "panel": panel, "queries": queries, "roster": roster, "bucket": source, "catalogue": store.path / "meta.json",
    }


def clean_z_queries(data: Path, pool: str | None) -> pl.DataFrame:
    _, queries = frozen_panel(data / SIMDATA / "clean-z-compact")
    q = pl.read_parquet(queries).cast({"qid": pl.UInt32})
    roster = pl.read_parquet(data / CLEAN_Z_QIDS, columns=["qid", "pool"]).cast({"qid": pl.UInt32})
    if not q.select("qid", "pool").sort("qid").equals(roster.sort("qid")):
        raise ValueError("clean-z acquisition and selection rosters differ")
    if dict(q.group_by("pool").len().iter_rows()) != Z_POOLS:
        raise ValueError("the clean-z constituent panel counts changed")
    return q if pool is None else q.filter(pl.col("pool") == pool)


def prepare(args) -> dict:
    from casmi.e2s.kpack import pack_store
    from casmi.omni.evaluate import prepare as stage_table
    from casmi.omni.evaluate import readable_spectra

    out = args.out
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / out.name
        stage.mkdir()
        if args.panel == "np500":
            report = np500_prepare(args.data, stage)
        else:
            panel, inputs = prepare_panel(args.data, args.panel, args.pool, args.shard, args.shards)
            spectra = SpectrumStore(panel.spectrum_path)
            panel.acquisitions(spectra)
            vocab = args.data / "corpus/spectra_store/adducts.txt"
            if spectra.adducts.names != vocab.read_text().splitlines():
                raise ValueError("panel adduct ordinals do not match the Omni training corpus")
            usable = readable_spectra(spectra, True)
            # Use a per-query list of all readable acquisitions; repeated numeric IDs are never replaced.
            q = panel.queries.with_columns(spectra=pl.Series(
                [sorted(int(s) for s in scans if usable[s]) for scans in panel.queries["spectra"]],
                dtype=pl.List(pl.Int64),
            ))
            t = panel.candidates
            if t.select(ID).is_duplicated().any():
                raise ValueError("the fixed panel repeats a physical score row")
            started = time.monotonic()
            workers = grant()
            p = stage_table(t, q, spectra, SimpleNamespace(max_peaks=128, intensity_power=.5), workers)
            pack_store([(p.mols, int(i)) for i in p.rows], stage / "packed", threads=workers)
            p.t.write_parquet(stage / "table.parquet")
            p.q.write_parquet(stage / "queries.parquet")
            p.spectra.save(stage / "spectra")
            inputs |= {"spectrum_release": spectra.path / "meta.parquet", "adducts": vocab}
            report = p.summary | {"inputs": {k: receipt.file_digest(f) for k, f in inputs.items()},
                                  "seconds": time.monotonic() - started}
            receipt.write(stage / "build.json", report)
        stage.rename(out)
    return report


def score_path(pack: Path, name: str, checkpoint: str | Path) -> tuple[Path, Path]:
    score = pack / "scores" / f"{name}_channels.parquet"
    metadata = pack / "scores" / f"{name}.json"
    m = json.loads(metadata.read_text())
    net = m["network"]
    seen = net["path"] if net.get("read_as") == "omni-control" else net["ckpt"]
    if isinstance(checkpoint, Path):
        matches = Path(seen).resolve() == checkpoint.resolve()
    else:
        matches = seen.endswith("/" + checkpoint)
    if not matches or m["precision"] != "float16":
        raise ValueError(f"{score}: expected the named checkpoint at fp16")
    return score, metadata


def join_score(rows: pl.DataFrame, score: Path, name: str, column: str = "score",
               index: list[str] = ID) -> pl.DataFrame:
    src = pl.read_parquet(score, columns=[*index, column]).rename({column: name})
    joined = rows.join(src.with_columns(pl.lit(True).alias("_found")), on=index, how="left", validate="1:1")
    if joined["_found"].null_count():
        raise ValueError(f"{score}: score table omits a frozen physical row")
    # The scorer can explicitly return null, but a missing key is the wrong artifact.
    return joined.drop("_found")


def query_rr(queries: pl.DataFrame, rows: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
    """Expected tie RR with one best drawing per metric key and the full query denominator."""
    from scripts.setrank.audit import rank_rows

    q = queries.sort("qid")
    rrs = rank_rows(rows, q["qid"], columns)
    truth = rows.filter("is_true").group_by("qid").agg(
        *[pl.col(c).is_finite().fill_null(False).any().alias(f"{c}_scored") for c in columns])
    return (q.with_columns(*(pl.Series(c, values) for c, values in rrs.items()))
            .join(truth.with_columns(pl.lit(True).alias("truth_present")), on="qid", how="left", validate="1:1")
            .with_columns(pl.col("truth_present", *(f"{c}_scored" for c in columns)).fill_null(False)))


def summaries(per: pl.DataFrame, groups: dict[str, pl.Expr], columns: tuple[str, ...],
              comparisons: tuple[tuple[str, str], ...] = ()) -> dict:
    from scripts.analog_ctx.report import read_summary

    result = {}
    for label, where in groups.items():
        q = per.filter(where)
        rec = (read_summary(q, columns, comparisons) if comparisons else
               {"queries": len(q), "mrr_at_25": {c: q[c].mean() for c in columns}})
        if len(q):
            rec["truth_present"] = int(q["truth_present"].sum())
            rec["truth_scored"] = {c: int(q[f"{c}_scored"].sum()) for c in columns}
            rec["top64_reach"] = {c: int(q[f"{c}_top64"].sum()) for c in columns if f"{c}_top64" in q}
        result[label] = rec
    return result


def spearman(rows: pl.DataFrame, cols: tuple[str, str]) -> dict:
    """Median querywise right/perm rank agreement on paired finite metric identities."""
    a, b = cols
    if rows["mkey"].null_count():
        raise ValueError("spectrum-permutation correlation requires exact candidate identities")
    key_scores = (rows.group_by("qid", "mkey").agg(
        pl.when(pl.col(a).is_finite()).then(pl.col(a)).max().alias(a),
        pl.when(pl.col(b).is_finite()).then(pl.col(b)).max().alias(b),
    ).drop_nulls([a, b]))
    per = (key_scores.group_by("qid").agg(
        n=pl.len(), a_distinct=pl.col(a).n_unique(), b_distinct=pl.col(b).n_unique(),
        rho=pl.corr(a, b, method="spearman"),
    ).filter((pl.col("n") >= 10) & (pl.col("a_distinct") > 1) & (pl.col("b_distinct") > 1))["rho"])
    return {"queries": len(per), "median": per.median(),
            "iqr": [per.quantile(p, interpolation="linear") for p in (.25, .75)]}


def np500_query_metadata(root: Path, roster: Path) -> tuple[pl.DataFrame, list[Path]]:
    query_path, nearest_path = root / "query_list.parquet", root / "nn.parquet"
    queries = pl.read_parquet(query_path, columns=["qid", "formula", "stratum"]).join(
        pl.read_parquet(roster, columns=["qid"]), on="qid", validate="1:1")
    mass = {f: formula_mass(parse_formula(f)) for f in queries["formula"].unique()}
    nearest = pl.read_parquet(nearest_path).filter(pl.col("pool") == "db").select("qid", "nn_tanimoto")
    return (queries.with_columns(mass=pl.col("formula").replace_strict(mass))
            .join(nearest, on="qid", how="left", validate="1:1")), [query_path, nearest_path]


def np500_read(args) -> tuple[dict, list[Path]]:
    root = args.data / NP500
    frozen, query_roster = frozen_panel(args.data / SIMDATA / "np500-native")
    rows = pl.read_parquet(frozen, columns=[*ID, "mkey", "is_true"])
    queries, metadata = np500_query_metadata(root, query_roster)
    if len(rows) != NP500_ROWS or len(queries) != 500:
        raise ValueError("unexpected NP500 DB roster")
    inputs = [frozen, query_roster, *metadata]
    archive = (root / "table", root / "table_perm")
    packs = tuple(args.pack) if args.pack else archive
    comparisons = [("omni_np_right", "kin2_right"), ("omni_np_perm", "kin2_perm")]
    series = ["kin2", "omni_np"]
    if args.compare_checkpoint is not None:
        series.append("omni_base")
        comparisons.extend((f"omni_np_{label}", f"omni_base_{label}") for label in NP500_VIEWS)
    if len(packs) != 2:
        raise ValueError("NP500 needs right and permutation packs, in that order")
    for label, old, own in zip(NP500_VIEWS, archive, packs, strict=True):
        physical = old / "queries.parquet"
        new_q = pl.read_parquet(own / "queries.parquet").sort("qid")
        if not new_q.equals(pl.read_parquet(physical).sort("qid")):
            raise ValueError(f"NP500 {label} reads the wrong acquisitions")
        baseline = score_path(old, "kin2", KIN2)
        treatment = score_path(own, args.score_name, args.checkpoint)
        rows = join_score(rows, baseline[0], f"kin2_{label}")
        rows = join_score(rows, treatment[0], f"omni_np_{label}")
        inputs.extend([physical, own / "build.json", *baseline, *treatment])
        if args.compare_checkpoint is not None:
            other = score_path(own, args.compare_name, args.compare_checkpoint)
            rows = join_score(rows, other[0], f"omni_base_{label}")
            inputs.extend(other)
        if label == "right":
            queries = queries.join(new_q.select("qid", n_scans=pl.col("spectra").list.len()),
                                   on="qid", validate="1:1")
    scores = tuple(f"{name}_{label}" for label in NP500_VIEWS for name in series)
    per = query_rr(queries, rows, scores)
    groups = {"all": pl.lit(True), "heavy_ge550": pl.col("mass") >= 550, "heavy_ge650": pl.col("mass") >= 650,
              "light_lt650": pl.col("mass") < 650, "near_ge08": pl.col("nn_tanimoto") >= .8,
              "other_nearest": (pl.col("nn_tanimoto") < .8).fill_null(True),
              "one_or_two_scans": pl.col("n_scans") <= 2, "three_or_more_scans": pl.col("n_scans") >= 3}
    return {"groups": summaries(per, groups, scores, tuple(comparisons)),
            "candidates": len(rows), "right_perm_spearman": {
                name: spearman(rows, (f"{name}_right", f"{name}_perm")) for name in series
            }}, inputs


def acquisitions_match(queries: pl.DataFrame, packed: pl.DataFrame, store_path: Path) -> pl.DataFrame:
    from casmi.omni.evaluate import readable_spectra

    store = SpectrumStore(store_path)
    usable = readable_spectra(store, True)
    control = queries.select("qid", spectra=pl.Series(
        [sorted(int(i) for i in bag if usable[i]) for bag in queries["spectra"]], dtype=pl.List(pl.Int64)))
    seen = packed.select("qid", pl.col("spectra").cast(pl.List(pl.Int64))).sort("qid")
    if not control.sort("qid").equals(seen):
        raise ValueError("packed spectra do not match the frozen readable acquisition bags")
    return seen


def h1_query_conditions(queries: pl.DataFrame, scan_meta: pl.DataFrame, masses: pl.DataFrame) -> pl.DataFrame:
    """Use the modal ion of each frozen physical bag and its served neutral query mass."""
    acquisitions = (queries.select("qid", "mol_id", "spectra").explode("spectra", empty_as_null=False)
                    .join(scan_meta.with_row_index("spectra"), on="spectra", how="left", validate="m:1"))
    invalid = (pl.col("adduct").is_null() | (pl.col("adduct") == "") |
               (pl.col("mol_id") != pl.col("mol_id_right")).fill_null(True))
    if acquisitions.filter(invalid).height:
        raise ValueError("H1 adduct metadata does not address its frozen measured owners")
    counts = acquisitions.group_by("qid", "adduct").agg(n=pl.len(), first=pl.col("spectra").min())
    mode = (counts.sort(["qid", "n", "first"], descending=[False, True, False])
            .unique("qid", keep="first").select("qid", "adduct"))
    q = (queries.join(mode, on="qid", how="left", validate="1:1")
         .join(masses.select("qid", "query_mass").unique(), on="qid", how="left", validate="1:1"))
    if q["adduct"].null_count() or not q["query_mass"].is_finite().fill_null(False).all():
        raise ValueError("H1 lacks measured adduct or neutral query mass metadata")
    return q


def h1_groups(q: pl.DataFrame) -> dict[str, pl.Expr]:
    dominant = pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS)
    return {"all": pl.lit(True), "one_or_two_scans": pl.col("n_scans") <= 2,
            "three_or_more_scans": pl.col("n_scans") >= 3, "mass_lt550": pl.col("query_mass") < 550,
            "mass_ge550": pl.col("query_mass") >= 550, "dominant_adducts": dominant, "minor_adducts": ~dominant} | {
        f"adduct_{adduct}": pl.col("adduct") == adduct for adduct in q["adduct"].unique().sort()
    }


def h1_panel(data: Path, pack: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[Path]]:
    frozen, query_path = frozen_panel(data / SIMDATA / "h1-compact")
    rows = pl.read_parquet(frozen)
    queries = pl.read_parquet(query_path)
    view = pack / "table.parquet"
    keys = pl.read_parquet(view, columns=[*ID, "mkey", "is_true"])
    columns = [*ID, "mkey", "is_true"]
    if not keys.sort(ID).equals(rows.select(columns).sort(ID)):
        raise ValueError("H1 pack is not the complete matched candidate roster")
    spectra = data / H1 / "tree/data/test/spectra_store"
    bags = acquisitions_match(queries, pl.read_parquet(pack / "queries.parquet"), spectra)
    incumbent = data / H1 / "stage2/3308800-0.parquet"
    scan_meta = spectra / "meta.parquet"
    archive = pl.read_parquet(incumbent, columns=[*ID, "smiles", "query_mass", "formula", "omni_total"])
    queries = h1_query_conditions(queries, pl.read_parquet(scan_meta, columns=["mol_id", "adduct"]), archive)
    queries = queries.drop("spectra").join(
        bags.select("qid", n_scans=pl.col("spectra").list.len()), on="qid", validate="1:1",
    )
    matched = rows.join(archive.select(*ID, "smiles", "formula", kin2="omni_total"),
                        on=[*ID, "smiles"], validate="1:1")
    if len(matched) != len(rows):
        raise ValueError("H1 archive omits a frozen physical candidate")
    return matched, queries, [frozen, query_path, incumbent, scan_meta, view, pack / "queries.parquet",
                              pack / "build.json"]


def h1_read(args) -> tuple[dict, list[Path]]:
    pack, = args.pack
    matched, queries, inputs = h1_panel(args.data, pack)
    new = score_path(pack, args.score_name, args.checkpoint)
    rows = join_score(matched, new[0], "omni_np")
    names = ("kin2", "omni_np")
    pairs = (("omni_np", "kin2"),)
    if args.compare_checkpoint is not None:
        other = score_path(pack, args.compare_name, args.compare_checkpoint)
        rows = join_score(rows, other[0], "omni_base")
        names += ("omni_base",)
        pairs += (("omni_np", "omni_base"),)
        new += other
    per = query_rr(queries, rows, names)
    truth_formula = rows.filter("is_true").select("qid", "formula").unique()
    same_formula = query_rr(queries, rows.join(truth_formula, on=["qid", "formula"], how="semi"), names)
    groups = h1_groups(per)
    groups["heavy_minor"] = (pl.col("query_mass") >= 550) & ~pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS)
    result = summaries(per, groups, names, pairs)
    for label, where in groups.items():
        recalled = per.filter(where & pl.col("truth_present"))
        sf_group = same_formula.filter(where)
        sf_recalled = sf_group.filter("truth_present")
        result[label]["mrr_at_25_on_recalled"] = {name: recalled[name].mean() for name in names}
        result[label]["truth_formula_diagnostic"] = {
            "mrr_at_25": {name: sf_group[name].mean() for name in names},
            "mrr_at_25_on_recalled": {name: sf_recalled[name].mean() for name in names},
        }
    return {"groups": result, "candidates": len(rows)}, [*inputs, *new]


def exact_frontier(rows: pl.DataFrame, store, column: str = "omni_np",
                   remembered: dict[int, str] | None = None) -> pl.DataFrame:
    """Resolve exact DB keys until unseen rows cannot change expected MRR@25."""
    s = rows[column].to_numpy()
    labelled = rows["is_true"].to_numpy()
    truth = (rows.select(pl.when(pl.col("is_true") & pl.col(column).is_finite())
                         .then(pl.col(column)).max().over("qid").fill_null(-np.inf))
             .to_series().to_numpy())
    above, tied = place(s, truth)
    selected = np.flatnonzero(~labelled & np.isfinite(s) & (above | tied))
    if not len(selected):
        return rows
    qids = rows["qid"].to_numpy()
    order = selected[np.lexsort((-s[selected], qids[selected]))]
    frontiers = np.split(order, np.flatnonzero(np.diff(qids[order])) + 1)
    keys = rows["mkey"].to_numpy().copy()
    truth_keys = dict(rows.filter("is_true").select("qid", "mkey").iter_rows())
    drawings = rows["isomer_row"].to_numpy()

    def resolve(indices: np.ndarray) -> None:
        unique, inverse = np.unique(drawings[indices], return_inverse=True)
        if remembered is None:
            exact = store.metric_keys(unique, grant()).astype(str)
        else:
            missing = [int(row) for row in unique if row not in remembered]
            if missing:
                found = store.metric_keys(np.asarray(missing), grant()).astype(str)
                remembered.update(zip(missing, found.tolist(), strict=True))
            exact = np.asarray([remembered[row] for row in unique])
        if np.any(np.char.str_len(exact) != 14):
            raise ValueError("a rank-relevant clean-z candidate has no metric key")
        keys[indices] = exact[inverse]

    prefix = 64
    resolve(np.concatenate([f[:prefix] for f in frontiers]))
    unresolved = []
    for f in frontiers:
        if len(f) <= prefix:
            continue
        head, tail = f[:prefix], f[prefix:]
        aliases = keys[head] == truth_keys[qids[head[0]]]
        best_truth = max(truth[head[0]], s[head[aliases]].max(initial=-np.inf))
        tail_max = s[tail[0]]
        if not any(place(tail_max, best_truth)):
            continue
        # Any unseen truth alias scores at most tail_max. Distinct known rivals
        # strictly above both bounds already force zero expected RR at the cutoff.
        strict, _ = place(s[head], max(tail_max, best_truth))
        if not np.isfinite(best_truth) or len(set(keys[head[strict & ~aliases]])) < MAX_RANK:
            unresolved.append(tail)
    if unresolved:
        resolve(np.concatenate(unresolved))
    return rows.with_columns(mkey=pl.Series(keys.tolist(), dtype=pl.String))


def clean_z_read(args, additional: tuple[tuple[str, str, Path], ...] = (),
                 comparisons: tuple[tuple[str, str], ...] = ()) -> tuple[dict, list[Path]]:
    from casmi.e2s.isomers import IsomerStore

    data = args.data
    query_roster = clean_z_queries(data, args.pool)
    frozen, queries = frozen_panel(data / SIMDATA / "clean-z-compact")
    frozen_truth = pl.read_parquet(frozen).cast({"qid": pl.UInt32}).select("qid", "mkey")
    truth = frozen_truth.join(query_roster.select("qid"), on="qid", how="semi")
    source = data / CLEAN_Z_ROWS
    archive = (pl.scan_parquet(source).join(query_roster.lazy().select("qid"), on="qid", how="semi")
               .filter(pl.col("bucket") | pl.col("is_true")).select(*ID, "is_true", isomer_row="row"))
    inputs = [frozen, queries, source, data / CLEAN_Z_QIDS]
    qparts, rparts = [], []
    reads = (("omni_np", args.score_name, args.checkpoint), *additional)
    for pack in args.pack:
        table = pack / "table.parquet"
        rows = pl.read_parquet(table, columns=[*ID, "is_true", "isomer_row", "mkey"])
        q = pl.read_parquet(pack / "queries.parquet")
        qparts.append(q.select("qid", "spectra"))
        for alias, name, checkpoint in reads:
            score = score_path(pack, name, checkpoint)
            rows = join_score(rows, score[0], alias)
            inputs.extend(score)
        rparts.append(rows)
        inputs.extend([table, pack / "queries.parquet", pack / "build.json"])
    q = pl.concat(qparts)
    acquisitions_match(query_roster, q, data / "corpus/spectra_store")
    rows = pl.concat(rparts)
    physical = rows.select(*ID, "is_true", "isomer_row").sort(ID)
    if not physical.equals(archive.collect().sort(ID)):
        raise ValueError("clean-z candidate shards do not exactly cover the fixed roster")
    if not rows.filter("is_true").select("qid", "mkey").sort("qid").equals(truth.sort("qid")):
        raise ValueError("clean-z injected truth keys changed")
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    remembered = {} if additional else None
    resolved = {}
    per = query_roster
    for c, _, _ in reads:
        relevant = exact_frontier(rows.select("qid", "is_true", "mkey", "isomer_row", c), store, c, remembered)
        relevant = (relevant.join(truth.rename({"mkey": "truth_mkey"}), on="qid", validate="m:1")
                    .with_columns(is_true=(pl.col("mkey") == pl.col("truth_mkey")).fill_null(False)))
        read = query_rr(query_roster, relevant, (c,))
        fields = ["qid", c, f"{c}_scored"]
        if c == "omni_np":
            fields.append("truth_present")
        per = per.join(read.select(fields), on="qid", validate="1:1")
        resolved[c] = relevant.filter(~pl.col("is_true"))["mkey"].is_not_null().sum()
    groups = {"clean_z": pl.lit(True)} if args.pool is None else {}
    groups |= {k: pl.col("pool") == k for k in Z_POOLS if args.pool in (None, k)}
    return {"groups": summaries(per, groups, tuple(resolved), comparisons), "candidates": len(rows),
            "resolved_rank_relevant_db_rivals": resolved if additional else resolved["omni_np"]}, [
        *inputs, store.path / "meta.json",
    ]


def hit64(rows: pl.DataFrame, column: str) -> pl.DataFrame:
    """Nomination uses one best drawing per metric key and a stable ik14 tiebreak."""
    top = (rows.filter(pl.col(column).is_finite())
           .sort(["qid", column, "ik14"], descending=[False, True, False])
           .unique(["qid", "mkey"], keep="first", maintain_order=True)
           .group_by("qid", maintain_order=True).head(64))
    return top.group_by("qid").agg(pl.col("is_true").any().alias(f"{column}_top64"))


def w1_copy_flags(path: Path, queries: pl.DataFrame) -> tuple[pl.DataFrame, Path]:
    manifest = json.loads(path.read_text())
    if path.name == "copy-closure.json" and "additional_veto" in manifest["counts"]:
        fit = path.with_name("manifest.json")
        signed(path, json.loads(fit.read_text())["new_acquisition_components"])
        qids = sorted(manifest["counts"]["w1_source_qids"])
        flags = queries.select("qid", exclude_from_strict_w1=pl.col("qid").is_in(qids))
        if flags.filter("exclude_from_strict_w1")["qid"].sort().to_list() != qids:
            raise ValueError("copy-component sources do not address the frozen W1 queries")
        return flags, fit
    if manifest.get("format") != "iso-rag-fit-impact-v1":
        raise ValueError("expected a signed fit-component W1 exposure report")
    table = path.with_name("w1-query-flags.parquet")
    signed(table, manifest["outputs"][table.name])
    flags = pl.read_parquet(table, columns=["qid", "exclude_from_strict_w1"])
    actual = flags.filter("exclude_from_strict_w1")["qid"].sort().to_list()
    if (not flags["qid"].sort().equals(queries["qid"].sort()) or
            actual != sorted(manifest["counts"]["w1_source_copy_qids"])):
        raise ValueError("copy flags do not span the frozen W1 queries")
    return flags, table


def w1_read(args) -> tuple[dict, list[Path]]:
    data = args.data
    queries, rows, paths, stale = current_w1.current_rows(data)
    queries = queries.with_columns(n_scans=pl.col("scans").list.len())
    masses = read_queries(data / "splits/queries.parquet").select(pl.col("qid").cast(pl.UInt32), "mass")
    queries = queries.join(masses, on="qid", validate="1:1")
    parts, added = [], []
    for source in current_w1.SOURCES:
        pack = data / "e2s/omni" / source
        new = score_path(pack, args.score_name, args.checkpoint)
        live = rows.filter(pl.col("source") == source).select(*ID)
        scored = join_score(live, new[0], "omni_np")
        if args.compare_checkpoint is not None:
            other = score_path(pack, args.compare_name, args.compare_checkpoint)
            scored = join_score(scored, other[0], "omni_base")
            added.extend(other)
        parts.append(scored.with_columns(source=pl.lit(source)))
        added.extend(new)
    rows = (rows.rename({"score": "kin2"}).join(pl.concat(parts), on=[*ID, "source"], validate="1:1")
            .join(queries.select("qid", "metric_key"), on="qid", validate="m:1")
            .with_columns(is_true=pl.col("mkey") == pl.col("metric_key")))
    if len(rows) != 1_370_803 or len(queries) != 2750:
        raise ValueError("W1 differs from the frozen current-slate population")
    scores = ("kin2", "omni_np")
    pairs = (("omni_np", "kin2"),)
    if args.compare_checkpoint is not None:
        scores += ("omni_base",)
        pairs += (("omni_np", "omni_base"),)
    per = query_rr(queries, rows, scores)
    for s in scores:
        col = f"{s}_top64"
        per = per.join(hit64(rows, s), on="qid", how="left", validate="1:1").with_columns(pl.col(col).fill_null(False))
    groups = {"all": pl.lit(True)}
    groups |= {f"{p}/{c}": (pl.col("pool") == p) & (pl.col("cls") == c)
               for p, c in queries.select("pool", "cls").unique().sort("pool", "cls").iter_rows()}
    groups |= {p: pl.col("pool") == p for p in ("np", "pub", "e180")}
    for p in ("np", "pub"):
        groups[f"{p}/heavy_ge650"] = groups[p] & (pl.col("mass") >= 650)
        groups[f"{p}/heavy_ge550"] = groups[p] & (pl.col("mass") >= 550)
        groups[f"{p}/one_or_two_scans"] = groups[p] & (pl.col("n_scans") <= 2)
        groups[f"{p}/three_or_more_scans"] = groups[p] & (pl.col("n_scans") >= 3)
    qualified = {}
    if args.copy_audit is not None:
        flags, table = w1_copy_flags(args.copy_audit, queries)
        per = per.join(flags, on="qid", validate="1:1")
        qualified = summaries(per, {name: cond & ~pl.col("exclude_from_strict_w1") for name, cond in groups.items()},
                              scores, pairs)
        added.extend((args.copy_audit, table))
    return {"groups": summaries(per, groups, scores, pairs), "unimplicated_query_groups": qualified,
            "candidates": len(rows), "stale_acquisitions_by_source": stale}, [*paths.values(), *added]


PANEL_READS = {"np500": np500_read, "h1": h1_read, "clean-z": clean_z_read, "w1": w1_read}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "read"))
    ap.add_argument("--panel", choices=tuple(PANEL_READS), required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", choices=tuple(Z_POOLS), help="run on one clean-z constituent panel")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--pack", type=Path, action="append", default=[])
    ap.add_argument("--score-name", default="omni-np")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--compare-name", default="omni-np")
    ap.add_argument("--compare-checkpoint", type=Path, help="paired additional score from the same physical pack")
    ap.add_argument("--copy-audit", type=Path, help="signed W1 query-source containment flags")
    args = ap.parse_args()
    if args.copy_audit is not None and (args.stage, args.panel) != ("read", "w1"):
        ap.error("the additional copy audit is for a W1 read")
    if args.compare_checkpoint is not None and (args.stage != "read" or args.panel == "clean-z"):
        ap.error("the additional paired checkpoint requires an NP500, H1 or W1 read")
    if args.panel != "clean-z" and (args.pool or args.shard or args.shards != 1):
        ap.error("--pool, --shard and --shards are clean-z settings")
    if not 0 <= args.shard < args.shards:
        ap.error("require 0 <= shard < shards")
    if args.stage == "prepare" and args.panel == "w1":
        ap.error("W1 uses the existing w1-fix, w1-rest and w1 packs")
    if args.stage == "read" and (args.checkpoint is None or (args.panel == "h1" and len(args.pack) != 1)
                                 or (args.panel == "clean-z" and not args.pack)):
        ap.error("read requires --checkpoint and the H1 or clean-z pack(s) when relevant")
    with usage.Scope() as scope:
        if args.stage == "prepare":
            result = prepare(args)
        else:
            report, inputs = PANEL_READS[args.panel](args)
            checkpoints = [args.checkpoint] if args.compare_checkpoint is None else [args.checkpoint, args.compare_checkpoint]
            result = {"panel": args.panel, "metric": "metric-key expected-tie MRR@25", **report,
                      "inputs": {str(p): receipt.file_digest(p) for p in dict.fromkeys([*checkpoints, *inputs])}}
    result["usage"] = scope.report()
    if args.stage == "read":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        receipt.write(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
