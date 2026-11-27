"""Seal metric-key truth and rival draws before inspecting physical emission evidence."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

from casmi import receipt, usage

PANELS = {"w1": "full", "np500-k128": "kin2", "h1-k128": "stage2_score"}
ID = ("bag_id", "qid", "ik14", "key", "formula")
LEAD = Path("tmp/lead_ideas_20261126")
WIDE = Path("tmp/iso_rag_20261125/wide-donors")
V2 = Path("tmp/toys_20261119/astra/challenge_native_sim/v2_exposure")
OMNI = Path("tmp/omni_np_20261124/eval")
COUNT = {
    "w1": Path("tmp/iso_unified_20261124/w1-packed"),
    "np500-k128": OMNI / "np500-db/right",
    "h1-k128": OMNI / "h1",
}


class Inputs:
    def __init__(self) -> None:
        self.digests: dict[str, dict] = {}

    def bind(self, path: Path, expected: dict | str | None = None) -> Path:
        path = path.resolve()
        key = str(path)
        if key not in self.digests:
            self.digests[key] = receipt.file_digest(path)
        actual = self.digests[key]
        if expected is not None and expected != (actual["sha256"] if isinstance(expected, str) else actual):
            raise ValueError(f"signed input changed: {path}")
        return path


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def graph_and_scans(data: Path, panel: str, inputs: Inputs) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    source = data / WIDE / f"{panel}-input"
    manifest = read(inputs.bind(source / "input.json"))
    if manifest["format"] != "iso-rag-input-v1":
        raise ValueError(f"{panel}: unknown signed input format")

    def table(name, columns):
        spec = manifest["tables"][name]
        return pl.read_parquet(inputs.bind(source / spec["path"], spec["digest"]), columns=columns)

    stores = {k: source / v["path"] for k, v in manifest["stores"].items() if k != "reference_store"}
    for role, names in (("graph", ("packed.json",)), ("packed", ("kept.npy", "off.npy")),
                        ("query_store", ("adducts.txt", "meta.parquet", "ce.npy"))):
        for name in names:
            inputs.bind(stores[role] / name, manifest["stores"][role]["files"][name])
    graph_id = read(stores["graph"] / "packed.json")["rows_id"]
    if not graph_id:
        raise ValueError(f"{panel}: missing physical drawing generation")
    inputs.bind(stores["graph"] / "status.npy")
    count_dir = data / COUNT[panel]
    count = read(inputs.bind(count_dir / "count.json"))
    inputs.bind(count_dir / "build.json", count["basis"]["build"])
    edge_path = inputs.bind(count_dir / "edges.npz", count.get("output"))
    count_graph = count_dir / "packed"
    count_graph_id = read(inputs.bind(count_graph / "packed.json")).get("rows_id")
    if count_graph_id is None:
        arrays = ("status.npy", "formula_off.npy", "formulas.npy", "formula_mass.npy",
                  "frag_off.npy", "frag_formula.npy", "frag_cuts.npy")
        if any((count_graph / name).resolve() != (stores["graph"] / name).resolve() for name in arrays):
            raise ValueError(f"{panel}: legacy count addresses different physical graph arrays")
    elif count_graph_id != graph_id:
        raise ValueError(f"{panel}: signed count and readout graph rows differ")
    if (count_dir / "spectra").resolve() != stores["packed"].resolve():
        raise ValueError(f"{panel}: signed edge counts use different packed spectra")
    bags = table("bags", ["bag_id", "spectra"])
    candidates = table("candidates", [*ID, "row", "ok"])
    drawings = table("drawings", ["row", "smiles"])
    return ({**{k: str(v.resolve()) for k, v in stores.items()}, "graph_rows_id": graph_id,
             "edge_counts": str(edge_path)}, bags,
            candidates.join(drawings, on="row", how="left", validate="m:1"))


def choose_pairs(rows: pl.DataFrame, incumbent: str, panel: str) -> pl.DataFrame:
    truth = rows.filter(pl.col("is_true") & pl.col(incumbent).is_finite())
    if panel == "w1":
        finite = rows.filter(pl.col("e2e").is_finite() & pl.col("writer_analog_mixed").is_finite())
        ranks = finite.with_columns(
            _rival_score=pl.col("e2e").rank(method="average").over("bag_id")
            + pl.col("writer_analog_mixed").rank(method="average").over("bag_id")
        )
        rival = ranks.filter(~pl.col("is_true"))
    else:
        rival = rows.filter(~pl.col("is_true") & pl.col("neural_analog_mixed").is_finite())
        rival = rival.with_columns(_rival_score=pl.col("neural_analog_mixed"))
    order = ["bag_id", incumbent, "ik14", "row"]
    truth = truth.sort(order, descending=[False, True, False, False]).unique("bag_id", keep="first")
    rival = rival.sort(["bag_id", "_rival_score", "ik14", "row"], descending=[False, True, False, False])
    rival = rival.unique("bag_id", keep="first")
    pairs = truth.select("bag_id", truth_ik14="ik14", truth_key="key", truth_row="row").join(
        rival.select("bag_id", rival_ik14="ik14", rival_key="key", rival_row="row"), on="bag_id", validate="1:1"
    )
    if panel != "w1":
        return pairs.with_columns(physics_case=pl.lit(None, dtype=pl.String))
    wins = []
    for col in ("e2e", "writer_analog_mixed", incumbent):
        t = pl.col(col).filter(pl.col("is_true")).max()
        r = pl.col(col).filter(~pl.col("is_true")).max().fill_null(float("-inf"))
        wins.append((t > r).alias(col))
    by_bag = finite.group_by("bag_id").agg(*wins).with_columns(
        physics_case=pl.when(pl.col("e2e").is_null() | pl.col("writer_analog_mixed").is_null())
        .then(pl.lit("outside_common_score"))
        .when(pl.col("e2e") & pl.col("writer_analog_mixed")).then(pl.lit("both"))
        .when(pl.col("e2e")).then(pl.lit("iso_only"))
        .when(pl.col("writer_analog_mixed")).then(pl.lit("writer_only"))
        .when(pl.col(incumbent)).then(pl.lit("lgbm_only"))
        .otherwise(pl.lit("all_fail"))
    )
    return pairs.join(by_bag.select("bag_id", "physics_case"), on="bag_id", validate="1:1")


def panel_pairs(data: Path, panel: str, incumbent: str, inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    notes = data / LEAD
    stores, native_bags, native_rows = graph_and_scans(data, panel, inputs)
    labels = pl.read_parquet(inputs.bind(notes / f"error_budget_{panel}.parquet"))
    if panel == "w1":
        labels = labels.with_columns(candidate_donor_disjoint=~pl.col("any_candidate_identity_donor"))
    else:
        labels = labels.with_columns(candidate_donor_disjoint=pl.lit(None, dtype=pl.Boolean))
    labels = labels.select("bag_id", "qid", "family", "guarded", "candidate_donor_disjoint", "truth_formula", "truth_key",
                           "spectra", "mass", "adducts", "pool" if panel != "h1-k128" else pl.lit("h1").alias("pool"),
                           case="isomer_case")
    labels = labels.join(native_bags.rename({"spectra": "_spectra"}), on="bag_id", how="left", validate="1:1")
    if labels.filter(pl.col("_spectra").is_null() | (pl.col("_spectra") != pl.col("spectra"))).height:
        raise ValueError(f"{panel}: diagnostic labels address a different ordered acquisition bag")
    keep = labels.filter("guarded")
    if panel == "h1-k128":
        specific = pl.col("adducts").list.eval(pl.element().is_in(("[M+Na]+", "[M+Cl]-"))).list.any()
        keep = keep.filter((pl.col("mass") >= 550) | specific)
    keep = keep.drop("_spectra")
    row_path = inputs.bind(notes / f"frontier_{panel}_rows.parquet")
    read_columns = list(dict.fromkeys([*ID, "row", "ok", "is_true", incumbent, "e2e", "writer_analog_mixed",
                                      "neural_analog_mixed"]))
    if panel == "w1":
        read_columns.append("source")
    ranked = (pl.scan_parquet(row_path).select(read_columns).join(
        keep.lazy().select("bag_id", "qid", "truth_formula", "truth_key"), on=["bag_id", "qid"], validate="m:1"
    ).filter(pl.col("formula") == pl.col("truth_formula")).collect())
    rows = ranked.join(native_rows.rename({"row": "_row", "ok": "_ok"}), on=ID, how="left", validate="1:1")
    if rows.filter(pl.col("_ok").is_null() | (pl.col("_ok") != pl.col("ok"))).height:
        raise ValueError(f"{panel}: score and signed graph identities disagree")
    remapped = rows.filter(pl.col("_row") != pl.col("row")).height
    if panel == "w1":
        # The frontier keeps each input shard's source row. The physical
        # unified reader deliberately projects those onto one graph store.
        pack = data / COUNT[panel]
        build = read(pack / "build.json")
        table = inputs.bind(pack / "table.parquet", build["outputs"]["table.parquet"])
        projection = pl.scan_parquet(table).select(
            "qid", "ik14", "formula", p_key="mkey", p_source="source", p_old="source_row", p_new="row"
        ).filter(pl.col("qid").is_in(rows["qid"].unique().implode())).collect()
        rows = rows.join(
            projection, on=["qid", "ik14", "formula"], how="left", validate="m:1"
        )
        bad = pl.col("p_new").is_null() | (pl.col("key") != pl.col("p_key")) | (
            pl.col("source") != pl.col("p_source")
        ) | (pl.col("row") != pl.col("p_old")) | (pl.col("_row") != pl.col("p_new"))
        if rows.filter(bad).height:
            raise ValueError("w1: the signed source-row projection disagrees with the archive")
        rows = rows.with_columns(pl.col("_row").alias("row"))
    elif remapped:
        raise ValueError(f"{panel}: count and score use different graph ordinals")
    if rows.filter(pl.col("is_true") != (pl.col("key") == pl.col("truth_key"))).height:
        raise ValueError(f"{panel}: archived labels differ from metric keys")
    geometry = rows.filter(pl.col("ok") & pl.col("row").ge(0) & pl.col("smiles").is_not_null())
    pairs = choose_pairs(geometry, incumbent, panel).join(
        keep.rename({"truth_key": "_truth"}), on="bag_id", validate="1:1"
    )
    all_truths = labels.filter("guarded").select("truth_key")
    if pairs.filter((pl.col("truth_key") != pl.col("_truth")) | (pl.col("truth_key") == pl.col("rival_key"))).height:
        raise ValueError(f"{panel}: pair endpoints do not bind the benchmark metric key")
    pairs = pairs.drop("_truth").sort("bag_id")
    graph = Path(stores["graph"])
    status = np.load(graph / "status.npy", mmap_mode="r", allow_pickle=False)
    kept = np.load(Path(stores["packed"]) / "kept.npy", mmap_mode="r", allow_pickle=False)
    with np.load(stores["edge_counts"], allow_pickle=False) as counts:
        keys, edges = counts["keys"], counts["edges"]
    scans = pairs["spectra"].to_list()
    if any(not xs or len(set(xs)) != len(xs) or min(xs) < 0 or max(xs) >= len(kept) for xs in scans):
        raise ValueError(f"{panel}: duplicate, empty or invalid physical acquisition roster")
    scan = np.concatenate(scans).astype(np.int64)
    if not kept[scan].all():
        raise ValueError(f"{panel}: a paired scan is not in the signed packed spectrum store")
    extra = {}
    for role in ("truth", "rival"):
        physical = pairs[f"{role}_row"].to_numpy().astype(np.int64)
        if physical.min() < 0 or physical.max() >= len(status):
            raise ValueError(f"{panel}: {role} has invalid graph row")
        extra[f"{role}_frag_status"] = pl.Series(status[physical])
        address = (np.repeat(physical, [len(xs) for xs in scans]) << 32) | scan
        slot = np.searchsorted(keys, address).clip(max=len(keys) - 1)
        if not np.array_equal(keys[slot], address):
            raise ValueError(f"{panel}: missing physical candidate/scan score support")
        extra[f"{role}_edge_counts"] = pl.Series(
            [v.tolist() for v in np.split(edges[slot], np.cumsum([len(xs) for xs in scans])[:-1])],
            dtype=pl.List(pl.Int64),
        )
    pairs = pairs.with_columns(panel=pl.lit(panel), n_scans=pl.col("spectra").list.len(),
                               family=pl.col("family").cast(pl.String), **extra)
    return pairs, all_truths, {
        **stores, "archival_bags": labels.height, "scope_bags": keep.height, "pair_bags": pairs.height,
        "missing_pair": keep.height - pairs.height, "n_pair_scans": int(pairs["n_scans"].sum()),
        "true_formula_score_rows": ranked.height, "source_graph_ordinal_remaps": remapped,
        "cases": {k: int(v) for k, v in pairs.group_by("case").len().iter_rows()},
    }


def fwd_exposure(data: Path, pairs: pl.DataFrame, inputs: Inputs) -> tuple[pl.DataFrame, dict]:
    path = data / V2
    seal = read(inputs.bind(path / "receipt.json"))
    train = read(inputs.bind(path / "training/receipt.json", seal["source_hashes"][str(V2 / "training/receipt.json")]))
    if seal["checkpoint"] != train["hashes"]["runs/forward/v2/best.pt"]:
        raise ValueError("forward exposure reconstruction names a different checkpoint")

    def signed_output(name, cols):
        return pl.read_parquet(inputs.bind(path / name, seal["output_sha256"][name]), columns=cols)

    aq = signed_output("acquisitions.parquet", ["qid", "spectrum_row"])
    aq = aq.group_by("qid").agg(pl.col("spectrum_row").sort().alias("scans"))
    q = signed_output("queries.parquet", ["qid", "key", "query_exposure"]).join(aq, on="qid", validate="1:1")
    query_state = {(k, tuple(ids)): label for k, label, ids in q.select("key", "query_exposure", "scans").iter_rows()}
    corpus_path = Path("corpus/structures.parquet")
    scans_path = Path("corpus/spectra_store/meta.parquet")
    corpus = pl.read_parquet(inputs.bind(data / corpus_path, seal["source_hashes"][str(corpus_path)]),
                            columns=["mol_id", "key"])
    scans = pl.read_parquet(inputs.bind(data / scans_path, train["hashes"][f"data/{scans_path}"]), columns=["mol_id"])
    mask_path = V2 / "training/exposure.npz"
    with np.load(inputs.bind(data / mask_path, seal["source_hashes"][str(mask_path)]), allow_pickle=False) as z:
        used, selected = z["graph_used_by_step5180"], z["scan_read_at_selection"]
    if len(used) != corpus.height or len(selected) != scans.height or corpus["key"].n_unique() != corpus.height:
        raise ValueError("forward exposure arrays do not match the reconstructed corpus")
    if not np.array_equal(corpus["mol_id"].to_numpy(), np.arange(corpus.height)):
        raise ValueError("forward exposure graph order differs from the normalized corpus")
    selected_owner = np.bincount(scans["mol_id"].to_numpy()[selected.astype(bool)], minlength=corpus.height) > 0
    state = corpus.select("key").with_columns(
        pl.Series("trained", used > 0), pl.Series("selected", selected_owner),
    ).with_columns(
        exposure=pl.when(pl.col("trained")).then(pl.lit("trained"))
        .when(pl.col("selected")).then(pl.lit("validation"))
        .otherwise(pl.lit("in_corpus_no_training_or_selection"))
    ).select("key", "exposure")

    out = pairs.with_columns(
        fwd_query_exposure=pl.Series(
            [query_state.get((t, tuple(sorted(ids)))) if p == "w1" else None
             for p, t, ids in pairs.select("panel", "truth_key", "spectra").iter_rows()], dtype=pl.String
        )
    )
    for role in ("truth", "rival"):
        key = f"{role}_key"
        name = f"fwd_{role}_exposure"
        out = out.join(state.rename({"key": key, "exposure": name}), on=key, how="left", validate="m:1")
        out = out.with_columns(pl.col(name).fill_null("absent_from_corpus"))
    key_clean = ~(
        pl.col("fwd_truth_exposure").is_in(("trained", "validation"))
        | pl.col("fwd_rival_exposure").is_in(("trained", "validation"))
    )
    out = out.with_columns(
        fwd_pair_clean=pl.when(~key_clean).then(pl.lit(False))
        .otherwise(pl.col("fwd_query_exposure") == "unexposed_under_replay")
    )
    return out, {
        "checkpoint_sha256": seal["checkpoint"],
        "scope": "Truth and rival flags compare the exact metric keys to the reconstructed v2 optimizer and selection draws. "
                 "The query/copy flag requires the W1 truth key and full signed physical acquisition set to match the audit. "
                 "Other acquisition exposure is unknown. Historical learned peak-readout calibration is outside this receipt.",
        "pair_clean": {p: {str(k): n for k, n in g.group_by("fwd_pair_clean").len().iter_rows()}
                       for (p,), g in out.group_by("panel")},
    }


def fold_groups(pairs: pl.DataFrame, folds: int = 5) -> pl.DataFrame:
    """Keep families, endpoint keys, and shared scans inside indivisible folds."""
    components = list(range(pairs.height))

    def find(i):
        while components[i] != i:
            components[i] = components[components[i]]
            i = components[i]
        return i

    seen: dict[tuple, int] = {}
    ids = pairs.select("panel", "family", "truth_key", "rival_key", "spectra")
    for i, (panel, family, truth, rival, spectra) in enumerate(ids.iter_rows()):
        keys = [("family", panel, family), ("key", truth), ("key", rival)]
        keys.extend(("scan", panel, int(s)) for s in spectra)
        for key in keys:
            root = find(seen.setdefault(key, i))
            components[find(i)] = root

    groups = [find(i) for i in range(len(components))]
    sizes = Counter(groups)
    totals = [0] * folds
    assignments = {}
    for group, size in sorted(sizes.items(), key=lambda row: (-row[1], row[0])):
        fold = min(range(folds), key=totals.__getitem__)
        assignments[group] = fold
        totals[fold] += size
    return pairs.with_columns(
        family_component=pl.Series(groups, dtype=pl.UInt32),
        fold=pl.Series([assignments[g] for g in groups], dtype=pl.UInt8),
    )


def run(data: Path, out: Path) -> dict:
    inputs = Inputs()
    parts, summary = [], {}
    transfer = set()
    for panel, incumbent in PANELS.items():
        pairs, truths, stats = panel_pairs(data, panel, incumbent, inputs)
        if panel != "w1":
            transfer.update(truths["truth_key"].to_list())
            transfer.update(pairs["rival_key"].to_list())
        parts.append(pairs)
        summary[panel] = stats
    pairs = pl.concat(parts, how="vertical_relaxed").sort("panel", "bag_id")
    pairs, exposure = fwd_exposure(data, pairs, inputs)
    pairs = pairs.with_columns(
        transfer_key_disjoint=pl.when(pl.col("panel") == "w1")
        .then(~(pl.col("truth_key").is_in(sorted(transfer)) | pl.col("rival_key").is_in(sorted(transfer))))
        .otherwise(None)
    ).sort("panel", "bag_id")
    pairs = fold_groups(pairs)
    out.mkdir(parents=True, exist_ok=True)
    pairs_path = out / "pairs.parquet"
    with NamedTemporaryFile(dir=out, suffix=".parquet", delete=False) as temp:
        staged = Path(temp.name)
    try:
        pairs.write_parquet(staged)
        staged.replace(pairs_path)
    finally:
        staged.unlink(missing_ok=True)
    return {
        "format": "frag-physics-pair-roster-v1", "inputs": inputs.digests, "panels": summary,
        "candidate_selection": "Best finite incumbent drawing of the exact truth metric key. Distinct same-formula rival by "
                               "archived W1 sum of finite v7 and writer-q within-bag ranks; archived blend elsewhere. "
                               "Break ties by drawing InChIKey then physical row. No filter on physical outcome.",
        "split": "Connected components of each panel family, both endpoint metric keys and panel acquisition roles. "
                 "Largest groups placed first into the least populated fold. Transfer key disjoint excludes both "
                 "W1 endpoints against all guarded NP500/H1 truth keys and selected transfer rival keys.",
        "fwd_exposure": exposure, "source": receipt.source_digests(), "versions": receipt.versions(),
        "pairs": receipt.file_digest(pairs_path), "fold_sizes": pairs.group_by("panel", "fold").len().sort("panel", "fold").to_dicts(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with usage.Scope() as scope:
        result = run(a.data, a.out)
    result["usage"] = scope.report()
    receipt.write(a.out / "roster.json", result)
    print(json.dumps({"panels": result["panels"], "fwd_exposure": result["fwd_exposure"]}, indent=2))


if __name__ == "__main__":
    main()
