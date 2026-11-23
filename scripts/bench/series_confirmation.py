"""Audit panel-family links and previous learned reads before reserving confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.chem import tanimoto
from casmi.data.mirrors import groups, is_copy
from casmi.queries import read_queries
from scripts.bench import series_copies

ARMS = ("enveda-series", "np-series")
IDS = ("arm", "panel_qid")
THRESHOLD = .70
FOLDS = 5
ARM_FAMILIES = 450


def sign(path: Path, inputs: dict, expected: dict | None = None) -> Path:
    sig = receipt.file_digest(path)
    if expected is not None and expected != sig:
        raise ValueError(f"signature mismatch: {path}")
    inputs[str(path)] = sig
    return path


def info(path: Path, inputs: dict, expected: dict | None = None) -> dict:
    return json.loads(sign(path, inputs, expected).read_text())


def membership(data: Path, guard: dict, weights: dict, inputs: dict) -> pl.DataFrame:
    path = data / "bench/series-guard/weights-v3/per-query.parquet"
    q = pl.read_parquet(sign(path, inputs, weights["outputs"][path.name])).rename({"panel": "arm", "qid": "panel_qid"})
    extra = []
    for arm in ARMS:
        home = data / "bench" / arm
        split = info(home / "v1/manifest.json", inputs)
        if inputs[str(home / "v1/manifest.json")] not in guard["panels"].values():
            raise ValueError(f"unregistered panel: {home}")
        keys = ("qid", "mol_id", "key", "formula", "scaffold")
        draws = pl.read_parquet(sign(home / "v1/queries.parquet", inputs, split["outputs"]["queries.parquet"]), columns=list(keys))
        native = info(home / "input-v1/manifest.json", inputs)
        if native["split"] != inputs[str(home / "v1/manifest.json")]:
            raise ValueError(f"{arm} blind input addresses a different panel")
        ans = pl.read_parquet(sign(home / "input-v1/answers.parquet", inputs, native["outputs"]["answers.parquet"]))
        native_q = read_queries(sign(home / "input-v1/input/queries.parquet", inputs, native["outputs"]["input/queries.parquet"]))
        truth = draws.join(ans.select("qid", "key", "formula", "molecule_id"), on=["qid", "key", "formula"], validate="1:1")
        mapped = truth.join(native_q.select("qid", "molecule_id").rename({"qid": "native_qid"}),
                            on="molecule_id", validate="1:1").rename({"qid": "panel_qid"})
        if len(mapped) != len(draws) or len(mapped) != len(native_q):
            raise ValueError(f"{arm} panel and native ordinals are not bijective")
        extra.append(mapped.with_columns(arm=pl.lit(arm)))
    ids = [*IDS, "mol_id", "key"]
    out = q.join(pl.concat(extra), on=ids, validate="1:1").sort(*IDS).with_row_index("node")
    if len(out) != len(q) or len(out) != sum(len(x) for x in extra):
        raise ValueError("the guard weight cluster map does not cover the bound arm members")
    return out


def exposure(data: Path, queries: pl.DataFrame, inputs: dict) -> pl.DataFrame:
    """Read only query IDs and archive receipts, never learned score columns."""
    frames = [queries.filter(pl.col("native_qid") < 128).select(*IDS).with_columns(source=pl.lit("native-first-128"))]
    for arm in ARMS:
        roster = queries.filter(pl.col("arm") == arm).select("panel_qid")
        home = data / "tmp/dc2_20261120/panel" / arm
        for stage in ("mle", "listwise", "twoterm"):
            calibrated = stage == "twoterm"
            record = info(home / stage / ("twoterm.json" if calibrated else "read.json"), inputs)
            if not calibrated and (Path(record["panel"]).resolve() != data / "bench" / arm or record["dry"] or record["scored"] <= 0):
                raise ValueError(f"{arm}/{stage} is not an actual learned read")
            source = home / stage / ("queries.parquet" if calibrated else "eval.parquet")
            score_qids = (pl.scan_parquet(sign(source, inputs)).select(pl.col("qid").alias("panel_qid")).unique()
                          .collect(engine="streaming").cast(roster.schema))
            if score_qids.join(roster, on="panel_qid", how="anti").height:
                raise ValueError(f"{source} uses unregistered panel qids")
            frames.append(score_qids.with_columns(arm=pl.lit(arm), source=pl.lit(f"dc2-{stage}")).select(*IDS, "source"))
    home = data / "e2s/omni/enveda-s1"
    built = info(home / "build.json", inputs)
    info(home / "scores/kin2.json", inputs)
    known = queries.filter(pl.col("arm") == ARMS[0])
    recorded = (pl.scan_parquet(sign(home / "scores/kin2.parquet", inputs)).select(pl.col("qid").alias("native_qid"))
                .unique().collect(engine="streaming").cast({"native_qid": known.schema["native_qid"]}))
    selected = known.join(recorded, on="native_qid", how="semi")
    if len(recorded) != len(selected) or len(selected) != built["queries"] or selected["native_qid"].max() >= 128:
        raise ValueError("Omni read no longer matches the registered Enveda pilot")
    frames.append(selected.select(*IDS).with_columns(source=pl.lit("omni2-kin2")))
    return pl.concat(frames).unique().sort(*IDS, "source")


def group_links(table: pl.DataFrame, group: str, node: str) -> np.ndarray:
    rows = table.select(group, node).unique().with_columns(first=pl.col(node).min().over(group)).filter(pl.col(node) != pl.col("first"))
    return rows.select("first", node).to_numpy()


def morgan_links(data: Path, q: pl.DataFrame, guard: dict, inputs: dict) -> np.ndarray:
    path = data / "e2s/isomers/anchors/fp.npy"
    fps = np.load(sign(path, inputs, guard["fingerprints"]), mmap_mode="r", allow_pickle=False)[q["mol_id"].to_numpy()]
    if not (fps != 0).any(axis=1).all():
        raise ValueError("a panel member has no cached Morgan fingerprint")
    edges = []
    for lo in range(0, len(fps), 16):
        i, j = np.where(tanimoto(fps[lo:lo + 16], fps[lo:]) >= THRESHOLD)
        keep = i < j
        edges.append(np.column_stack([i[keep] + lo, j[keep] + lo]))
    return np.concatenate(edges)


def copy_links(data: Path, q: pl.DataFrame, guard: dict, weights: dict, inputs: dict) -> tuple[np.ndarray, dict]:
    path = data / "library/spectra_store"
    sign(path / "meta.parquet", inputs, guard["reference"])
    ref = series_copies.Reference.open(path)
    owner = ref.meta["mol_id"].to_numpy()
    by_owner = np.full(int(owner.max()) + 1, -1, np.int32)
    by_owner[q["mol_id"].to_numpy()] = q["node"].to_numpy()
    node = by_owner[owner]
    selected = np.flatnonzero(node >= 0)
    signed = weights["inputs"]["mirrors"]
    directory = Path(signed["path"])
    pairs = {name: np.load(sign(directory / f"{name}.npy", inputs, sig), mmap_mode="r", allow_pickle=False)
             for name, sig in signed["arrays"].items()}
    valid = is_copy(pairs, n_min=1)
    a, b = [pairs[name][valid] for name in ("a", "b")]
    witnesses = []
    peak_signatures = {}
    for arm in ARMS:
        root = data / "bench" / arm
        for version in ("processed-v1", "processed-guard-v2"):
            manifest = root / version / "manifest.json"
            if not manifest.exists() and version == "processed-v1":
                continue
            alias = info(manifest, inputs)
            if alias["reference"]["meta.parquet"] != guard["reference"]:
                raise ValueError(f"processed witnesses index another library: {manifest}")
            for name in ("peak_off.npy", "mz.npy", "intensity.npy"):
                if peak_signatures.setdefault(name, alias["reference"][name]) != alias["reference"][name]:
                    raise ValueError(f"processed witnesses use different peaks: {manifest}")
            f = manifest.parent / "witnesses.parquet"
            signed_rows = pl.read_parquet(sign(f, inputs, alias["outputs"][f.name]))
            for side in ("query", "reference"):
                indices = signed_rows[f"{side}_row"].to_numpy()
                if ((ref.meta[indices]["spec_id"] != signed_rows[f"{side}_spec_id"]).any()
                        or (ref.meta[indices]["mol_id"] != signed_rows[f"{side}_mol_id"]).any()):
                    raise ValueError(f"processed witness physical identities disagree: {f}")
            witnesses.append(signed_rows.select("query_row", "reference_row"))
    for name, sig in peak_signatures.items():
        sign(path / name, inputs, sig)
    local, count = series_copies.audit(ref, selected, node >= 0)
    local = local.filter((pl.col("query_row") < pl.col("reference_row")) &
                         pl.Series(node[local["query_row"].to_numpy()] != node[local["reference_row"].to_numpy()]))
    all_processed = pl.concat([*witnesses, local.select("query_row", "reference_row")]).unique()
    component = groups(len(owner), np.r_[a, all_processed["query_row"].to_numpy()], np.r_[b, all_processed["reference_row"].to_numpy()])
    edges = group_links(pl.DataFrame({"node": node[selected], "component": component[selected]}), "component", "node")
    return edges, count | {"equal_count_edges": len(a), "processed_witness_edges": len(all_processed),
                          "direct_enrolled_processed_edges": len(local), "family_copy_edges": len(edges)}


def outer_folds(members: pl.DataFrame) -> pl.Series:
    """Place entire families while balancing arm totals and arm/domain/NP strata."""
    cols = ("arm", "domain", "np_db")
    labels = sorted(set(members.select(cols).iter_rows()))
    strata = {label: i for i, label in enumerate(labels)}
    counts = {int(c): np.zeros(len(ARMS) + len(strata), np.float64) for c in members["cluster"].unique()}
    for cluster, *label in members.select("cluster", *cols).iter_rows():
        counts[cluster][ARMS.index(label[0])] += 1
        counts[cluster][len(ARMS) + strata[tuple(label)]] += 1
    total = sum(counts.values())
    criterion = np.r_[np.full(len(ARMS), 4.), np.ones(len(strata))] / np.maximum(total / FOLDS, 1.) ** 2
    tally = np.zeros((FOLDS, len(criterion)), np.float64)
    order = sorted(counts, key=lambda c: (-sum(counts[c]), hashlib.sha256(f"series-outer-v1/{c}".encode()).digest()))
    assignments = {}
    for cluster in order:
        contribution = counts[cluster]
        fold = int(np.argmin((tally * (contribution * criterion)).sum(axis=1)))
        tally[fold] += contribution
        assignments[cluster] = fold
    return pl.Series("outer_fold", [assignments[c] for c in members["cluster"]], dtype=pl.UInt8)


def sample_strata(buckets: dict, size: int, seed: str) -> set[int]:
    """Proportional integer quotas, then hash-random order within each declared stratum."""
    if not size:
        return set()
    n = sum(len(rows) for rows in buckets.values())
    if not 0 < size <= n:
        raise ValueError("confirmation family quota exceeds candidate support")

    def draw(*fields: object) -> bytes:
        return hashlib.sha256(json.dumps([seed, *fields]).encode()).digest()

    quotas = {key: divmod(size * len(rows), n) for key, rows in buckets.items()}
    extra = size - sum(q for q, _ in quotas.values())
    remainder = sorted(quotas, key=lambda key: (-quotas[key][1], draw(key)))[:extra]
    return {c for key, rows in buckets.items()
            for c in sorted(rows, key=lambda c: draw(key, c))[:quotas[key][0] + (key in remainder)]}


def reserve(members: pl.DataFrame, barred: pl.Series, seed: str, per_arm: int = ARM_FAMILIES) -> set[int]:
    """Stratify complete families by arm support and their modal per-arm instrument and NP flags."""
    eligible = members.filter(~pl.col("cluster").is_in(barred.implode()))
    vectors: dict[tuple[str, ...], dict[tuple, list[int]]] = {}
    for (cluster,), rows in eligible.group_by("cluster"):
        stratum = (rows.group_by("arm", "domain", "np_db").len()
                   .sort("arm", "len", "domain", "np_db", descending=[False, True, False, False])
                   .unique("arm", keep="first", maintain_order=True)).select("arm", "domain", "np_db").rows()
        support = tuple(arm for arm, *_ in stratum)
        vectors.setdefault(support, {}).setdefault(tuple(stratum), []).append(cluster)
    both = vectors.get(ARMS, {})
    n_both = min(round(.25 * sum(len(rows) for rows in both.values())), 2 * per_arm - 800)
    held = sample_strata(both, n_both, seed)
    for arm in ARMS:
        held |= sample_strata(vectors.get((arm,), {}), per_arm - n_both, seed)
    if not 800 <= len(held) <= 1000:
        raise ValueError(f"only {len(held)} joint families meet the confirmation design")
    return held


def build(data: Path, out: Path, seed: str) -> dict:
    inputs: dict = {}
    base = data / "bench/series-guard"
    weights = info(base / "weights-v3/report.json", inputs)
    guard = info(base / "v2/manifest.json", inputs, weights["inputs"]["guard"])
    q = membership(data, guard, weights, inputs)
    seen = exposure(data, q, inputs)
    edges = {"weights_v3": group_links(q, "cluster", "node"), "exact_key": group_links(q, "key", "node"),
             "exact_owner": group_links(q, "mol_id", "node"), "exact_scaffold": group_links(q.filter(pl.col("scaffold") != ""), "scaffold", "node"),
             "direct_morgan_070": morgan_links(data, q, guard, inputs)}
    edges["copy"], copy = copy_links(data, q, guard, weights, inputs)
    xy = np.concatenate(list(edges.values())).astype(np.int64)
    family = groups(len(q), xy[:, 0], xy[:, 1])
    mapped = q.with_columns(cluster=pl.Series(family, dtype=pl.UInt32))
    pilot = seen.filter(~pl.col("source").str.starts_with("dc2-")).select(*IDS).unique()
    barred = mapped.join(pilot, on=IDS, how="semi")["cluster"].unique()
    held = reserve(mapped, barred, seed)
    test = mapped.filter(pl.col("cluster").is_in(sorted(held)))
    dev = mapped.filter(~pl.col("cluster").is_in(sorted(held)))
    members = pl.concat([dev.with_columns(role=pl.lit("dev"), outer_fold=outer_folds(dev)),
                         test.with_columns(role=pl.lit("confirmation"), outer_fold=pl.lit(None, pl.UInt8))])
    members = members.select(*IDS, "molecule_id", "cluster", "role", "outer_fold").sort(*IDS)
    if (len(members) != len(q) or members.select(pl.struct(*IDS).n_unique()).item() != len(q)
            or members.group_by("cluster").agg(pl.struct("role", "outer_fold").n_unique().alias("n"))["n"].max() != 1
            or test.filter(pl.col("cluster").is_in(barred.implode())).height):
        raise ValueError("a family crosses role or fold, or a pilot is in confirmation")
    members.write_parquet(out / "members.parquet")
    receipt.write(out / "private-randomness.json", {"seed": seed})
    return {"format": 1, "status": "confirmation frozen", "inputs": inputs,
            "catalogue_only_prior_aggregates_precede_audit": True, "threshold": THRESHOLD,
            "family_edges": {k: len(v) for k, v in edges.items()}, "copy": copy, "families": int(np.unique(family).size),
            "family_size_max": int(np.bincount(family).max()), "native_or_omni_pilot_families_dev_only": len(barred),
            "confirmation_families": len(held), "dev_families": int(dev["cluster"].n_unique()),
            "confirmation_counts": test.group_by("arm").agg(pl.len(), families=pl.n_unique("cluster")).sort("arm").to_dicts(),
            "sampling": "hash-randomized proportional quotas over arm support and modal per-arm instrument/NP cells",
            "policy": "dc2 retrospective score and two-term tuning archives predate this freeze; confirmation is reserved for shipping selection",
            "query_read_counts": seen.group_by("arm", "source").len().sort("arm", "source").to_dicts(),
            "dev_fold_counts": members.filter(pl.col("role") == "dev").group_by("arm", "outer_fold").agg(pl.len(), families=pl.n_unique("cluster"))
            .sort("arm", "outer_fold").to_dicts()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--private-randomness", type=Path, help="prior private seed for byte-stable membership reproduction")
    args = parser.parse_args()
    dest = args.out.resolve()
    seed = json.loads(args.private_randomness.read_text())["seed"] if args.private_randomness else secrets.token_hex(32)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with locked(dest.with_name(f".{dest.name}.lock")):
        if dest.exists():
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=dest.parent) as tmp:
            stage = Path(tmp)
            with usage.Scope(whole=True) as scope:
                report = build(args.data.resolve(), stage, seed)
                outputs = {p.name: receipt.file_digest(p) for p in stage.iterdir()}
            receipt.write(stage / "manifest.json", report | {"outputs": outputs, "scope": scope.report(),
                                                               "builder": receipt.file_digest(Path(__file__))})
            for p in stage.iterdir():
                p.chmod(0o600)
            stage.rename(dest)


if __name__ == "__main__":
    main()
