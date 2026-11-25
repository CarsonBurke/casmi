"""Reconstruct training exposure for Kin2 and the three sealed Omni fits."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.e2s.ktrain import CostTables, Groups, KConfig, build_plan, held_groups, list_keys
from casmi.omni import data as omni
from casmi.omni.train import OConfig
from scripts.iso_rag import c1_census
from scripts.iso_rag.reference_guard import copy_components
from scripts.omni_np import evaluate, fitrows

GROUPS = Path("data/e2s/kgroups")
SEL = Path("data/e2s/ksel")
KIN = Path("runs/e2s/ktrain/kin2")
JOINT = Path("runs/omni/ladder/omni-kin2")
SEALED = Path("runs/omni/omni-np")
FIRST = Path("data/tmp/omni_np_20261124")
SECOND = Path("data/tmp/omni_np_v2_20261124")
THIRD = Path("data/tmp/omni_np_v3_20261125")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def config(cls, path: Path):
    """Relocate the two inputs originally addressed through a discontinued worktree."""
    original = read(path)
    allowed = {field.name for field in fields(cls)}
    return cls(**{k: v for k, v in original.items() if k in allowed and k not in ("groups", "sel")},
               groups=str(GROUPS), sel=str(SEL))


@dataclass
class Draws:
    counts: np.ndarray
    bags: dict[int, int]

    @classmethod
    def stream(cls, size: int, spec: np.ndarray, offsets: np.ndarray, ends: np.ndarray,
               steps: int, member_ends: np.ndarray | None = None, matched: np.ndarray | None = None) -> Draws:
        cycles, remaining = divmod(steps, len(ends))
        end = int(ends[remaining - 1]) if remaining else 0
        width = np.diff(offsets)
        if member_ends is not None:
            end = int(member_ends[end])
        ids = spec
        prefix = ids[:offsets[end]]
        if matched is not None:
            ordinary = ~np.repeat(matched, np.diff(member_ends))
            keep = np.repeat(ordinary, width)
            ids, prefix = ids[keep], prefix[keep[:offsets[end]]]
            width, prefix_width = width[ordinary], width[:end][ordinary[:end]]
        else:
            prefix_width = width[:end]
        counts = cycles * np.bincount(ids, minlength=size) + np.bincount(prefix, minlength=size)
        widths = cycles * np.bincount(width, minlength=16) + np.bincount(prefix_width, minlength=16)
        return cls(counts, {int(k): int(widths[k]) for k in np.flatnonzero(widths)})


def archive_draws(path: Path, size: int, steps: int) -> dict[str, Draws]:
    with np.load(path, allow_pickle=False) as plan:
        solo = Draws.stream(size, plan["nll.spec"], plan["nll.spec_off"], plan["nll.ends"], steps)
        params = tuple(plan[k] for k in ("rank.spec", "rank.spec_off", "rank.ends"))
        members = plan["rank.m_off"]
        rank = Draws.stream(size, *params, steps, members)
        likelihood_rank = (Draws.stream(size, *params, steps, members, plan["rank.matched"])
                           if "rank.matched" in plan else rank)
    return {"solo": solo, "donor": rank, "likelihood": Draws(solo.counts + likelihood_rank.counts, {})}


def groups_draws(counts: np.ndarray, meta: pl.DataFrame, owners: pl.DataFrame) -> dict:
    scan_rows = np.flatnonzero(counts)
    sub = meta[scan_rows].with_columns(draws=pl.Series(counts[scan_rows]))
    sub = sub.join(owners, on="mol_id", validate="m:1")
    if sub.height != len(scan_rows):
        raise ValueError("a training acquisition has no chemical metadata")
    aggs = (pl.len().alias("scans"), pl.col("draws").sum(), pl.col("mol_id").n_unique().alias("owners"))
    return {"draws": int(counts.sum()), "scans": len(scan_rows), "owners": sub["mol_id"].n_unique(),
            "libraries": sub.group_by("lib").agg(*aggs).sort("draws", descending=True).to_dicts(),
            "nmass": sub.group_by("np_member", "heavy", "minor", "e180").agg(*aggs)
            .sort("e180", "np_member", "heavy", "minor").to_dicts()}


def scan_counts(members: Path, size: int, meta: pl.DataFrame) -> np.ndarray:
    table = pl.read_parquet(members, columns=["mol_id", "spectra"])
    scans = table["spectra"].explode(empty_as_null=False).to_numpy()
    if not np.array_equal(meta["mol_id"].to_numpy()[scans],
                          np.repeat(table["mol_id"].to_numpy(), table["spectra"].list.len().to_numpy())):
        raise ValueError("members do not bind the raw acquired-spectrum store")
    counts = np.bincount(scans, minlength=size)
    if counts.max() != 1:
        raise ValueError("one physical scan has multiple fit owners")
    return counts


def w1_copy_scope(data: Path, raw_meta: Path) -> tuple[np.ndarray, dict[str, pl.DataFrame], list[Path]]:
    proof = THIRD / "fit/copy-closure.json"
    c1_census.checked(proof, read(proof.with_name("manifest.json"))["new_acquisition_components"])
    signed = {Path(p): digest for p, digest in read(proof)["inputs"].items()}

    def bound(path: Path) -> Path:
        return c1_census.checked(path, signed[path])

    root = data / "tmp/iso_rag_20261124"
    fit = read(bound(root / "fit-input/input.json"))
    library_path = bound(data / c1_census.LIBRARY / "meta.parquet")
    library = pl.read_parquet(library_path, columns=["spec_id", "mol_id", "adduct", "lib", "high_res"])
    raw = pl.read_parquet(raw_meta, columns=["spec_id", "mol_id"])
    if not library.head(len(raw)).select(raw.columns).equals(raw):
        raise ValueError("W1 copy witnesses address a different spectrum store")
    analog = read(bound(data / c1_census.ANALOG))
    exact, legacy, registry = c1_census.source_snapshots(data, library, analog["guard"]["mirrors"])
    if registry != fit["inputs"]["registered_processed"]:
        raise ValueError("W1 copy witnesses mix acquisition registries")
    inputs = [proof, proof.with_name("manifest.json"), raw_meta, library_path, data / c1_census.ANALOG,
              root / "fit-input/input.json"]
    relation = [legacy]
    for directory, name in (
        ("c1-fit", "contained-copy-witnesses.parquet"), ("fit-input", "fit-copy-witnesses.parquet"),
        ("selection", "copy-witnesses.parquet"), ("eval-w1-input", "contained-copy-witnesses.parquet"),
        ("c1-w1-cross-adduct", "contained-copy-witnesses.parquet"),
    ):
        path = bound(root / directory / name)
        inputs.append(path)
        relation.append(pl.read_parquet(path, columns=["query_row", "reference_row"]).to_numpy())
    path = bound(root / "open-source-c3-refcheck/groups.parquet")
    inputs.append(path)
    bridge = pl.read_parquet(path).filter((pl.col("node_id") < len(library)) &
                                         (pl.col("node_id") != pl.col("acquisition_group")))
    relation.append(bridge.select("acquisition_group", "node_id").to_numpy())
    components = copy_components(exact, np.concatenate(relation))
    qp = bound(data / c1_census.W1)
    inputs.append(qp)
    q = c1_census.read_queries(qp)
    active = q.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "spectrum"})
    source = c1_census.full_lists(q, library)
    if (len(active), len(source)) != (6759, 21870):
        raise ValueError("the W1 copy source roster changed")
    return components, {"active": active, "source": source}, inputs


def copy_exposure(draws: np.ndarray, components: np.ndarray, scopes: dict[str, pl.DataFrame]) -> dict:
    measured = np.flatnonzero(draws)
    seen = components[measured]
    summaries = {}
    for name, table in scopes.items():
        scope = components[table["spectrum"].to_numpy()]
        used = np.isin(seen, np.unique(scope))
        qids = table.filter(pl.Series(np.isin(scope, np.unique(seen[used]))))["qid"].unique().sort()
        summaries[name] = {"scans": int(used.sum()), "draws": int(draws[measured[used]].sum()),
                           "queries": qids.to_list()}
    return summaries


def report(data: Path) -> dict:
    meta_path = data / "corpus/spectra_store/meta.parquet"
    meta = (pl.read_parquet(meta_path, columns=["lib", "mol_id", "adduct"])
            .with_columns(e180=pl.col("lib") == fitrows.E180_LIB,
                          minor=~pl.col("adduct").is_in(evaluate.H1_DOMINANT_ADDUCTS)))
    size = len(meta)
    corpus_path, keys_path = data / fitrows.CORPUS, data / fitrows.CORPUS_KEYS
    corpus = pl.read_parquet(corpus_path, columns=["mol_id", "mass"])
    keys = pl.read_parquet(fitrows.bound(keys_path, fitrows.CORPUS_KEYS_SHA), columns=["mol_id", "metric_key"])
    anchors = data / "e2s/isomers/anchors/own.npy"
    flags = data / "e2s/isomers/flags.npy"
    own = np.load(anchors, mmap_mode="r")
    catalogue = np.load(flags, mmap_mode="r")
    if not np.array_equal(corpus["mol_id"], np.arange(len(corpus))) or len(own) != len(corpus):
        raise ValueError("NP catalogue anchors address another corpus")
    owners = corpus.select("mol_id", heavy=pl.col("mass") >= 550).with_columns(
        np_member=pl.Series((own >= 0) & ((catalogue[np.maximum(own, 0)] & (fitrows.COCONUT | fitrows.LOTUS)) != 0)))

    panel_paths = {
        "w1": (data / "tmp/ranker_20261121/queries.parquet", "truth_key"),
        "np500": (FIRST / "eval/np500-db/right/table.parquet", "mkey"),
        "h1_keyable_truth_on_slate": (FIRST / "eval/h1/table.parquet", "mkey"),
        "z_np": (FIRST / "eval/z-np/table.parquet", "mkey"),
    }
    panels = {}
    for name, (path, column) in panel_paths.items():
        scan = pl.scan_parquet(path)
        if name != "w1":
            scan = scan.filter("is_true")
        panels[name] = scan.select("qid", pl.col(column).alias("metric_key")).unique().collect()
    w1 = evaluate.read_queries(data / "splits/queries.parquet")
    raw_active = w1.select("qid", "spectra").explode("spectra", empty_as_null=False)
    inputs = [meta_path, corpus_path, keys_path, anchors, flags, data / "splits/queries.parquet",
              *(entry[0] for entry in panel_paths.values())]
    h1_policy = data / "splits/panel_policy_fresh.parquet"
    sim_guard = data / "tmp/simdata_20261124/guard-v2/manifest.json"
    h1 = pl.read_parquet(c1_census.checked(
        h1_policy, read(sim_guard)["inputs"][str(h1_policy.relative_to(data))]), columns=["key", "strict_family"])
    h1_keys = pl.concat([h1["key"], h1["strict_family"]]).drop_nulls().unique().rename("metric_key")
    panels["h1_protected_source_keys"] = h1_keys.to_frame().with_row_index("qid")
    cz = data / "tmp/c3_search_20261124/inputs/panels.json"
    clean_z = c1_census.output(cz.parent, read(cz), "truths.parquet")
    panels["clean_z_archive"] = (pl.read_parquet(clean_z, columns=["qid", "panel", "mkey"])
                                 .filter(pl.col("panel") == "clean_z").select("qid", metric_key="mkey"))
    components, scopes, copy_inputs = w1_copy_scope(data, meta_path)
    inputs.extend((h1_policy, sim_guard, cz, clean_z, *copy_inputs))

    def summarize(draws: Draws, *, exposure: bool = True):
        report = groups_draws(draws.counts, meta, owners) | {"bags": draws.bags}
        if exposure:
            ids = meta["mol_id"].gather(np.flatnonzero(draws.counts))
            seen = keys.filter(pl.col("mol_id").is_in(ids.unique().implode())).select("metric_key").unique()
            report["panel_truths"] = {name: {"denominator": frame["qid"].n_unique(),
                                            "seen": frame.join(seen, on="metric_key", how="semi")["qid"].n_unique()}
                                      for name, frame in panels.items()}
            report["w1_direct"] = int(np.count_nonzero(draws.counts[raw_active["spectra"].to_numpy()]))
            report["w1_copy"] = copy_exposure(draws.counts, components, scopes)
        return report

    legacy_cfg = config(KConfig, KIN / "config.json")
    excluded = legacy_cfg.excluded()
    members = GROUPS / "members.parquet"
    spec = PackedSpectra.load(GROUPS / "spectra")
    store = PackedStore(GROUPS / "packed")
    g = Groups.load(held_groups(SEL, GROUPS), GROUPS, excluded)
    physical = scan_counts(members, size, meta)
    pool = np.repeat(g.trains, np.diff(g.spec_off))
    legacy_counts = np.bincount(g.spec[pool], minlength=size)
    strict_path = THIRD / "fit/groups/members.parquet"
    strict = scan_counts(strict_path, size, meta)
    roster = {"raw": summarize(Draws(physical, {})), "legacy": summarize(Draws(legacy_counts, {})),
              "sealed_v3": summarize(Draws(strict, {})),
              "legacy_only": summarize(Draws(legacy_counts * (strict == 0), {})),
              "v3_only": summarize(Draws(strict * (legacy_counts == 0), {}))}
    inputs.extend((members, GROUPS / "cands.parquet", SEL / "s2.parquet", strict_path,
                   FIRST / "fit-v3/manifest.json"))

    legacy_edges = GROUPS / "edges.npz"
    kplan = build_plan(legacy_cfg, g, CostTables(store, spec, legacy_edges))
    expected = read(KIN / "plan.json")["nll"]["digest"]
    if kplan.nll.digest() != expected:
        raise ValueError(f"historical KTrain stream digest differs: {kplan.nll.digest()} vs {expected}")
    fit = {"kin2_mle": {"digest": expected, "phases": {
        name: summarize(Draws.stream(size, kplan.nll.spec, kplan.nll.spec_off, kplan.nll.ends, stop))
        for name, stop in (("A", legacy_cfg.boundary), ("overall", legacy_cfg.steps))
    }}}
    mle_counts = np.bincount(kplan.nll.spec, minlength=size)
    del kplan

    joint_cfg = config(OConfig, JOINT / "config.json")
    keys_by_list, _ = omni.list_keys(GROUPS, g)
    lists = omni.Lists.of_groups(g, keys_by_list)
    joint_edges = joint_cfg.edges_path()
    jplan = omni.build_plan(joint_cfg, g, CostTables(store, spec, joint_edges), lists)
    old = read(JOINT / "plan.json")
    actual = (jplan.nll.digest(), jplan.info["units"]["digest"])
    expected = (old["nll"]["digest"], old["units"]["digest"])
    if actual != expected:
        raise ValueError(f"historical Omni stream digests differ: {actual} vs {expected}")
    n, r = jplan.nll, jplan.rank
    solo = Draws.stream(size, n.spec, n.spec_off, n.ends, joint_cfg.steps)
    donors = Draws.stream(size, r.spec, r.spec_off, r.ends, joint_cfg.steps, r.m_off)
    fit["omni_kin2"] = {"digests": actual, "solo": summarize(solo), "donor": summarize(donors),
                       "likelihood": summarize(Draws(solo.counts + donors.counts, {})),
                       "ancestry": summarize(Draws(mle_counts + solo.counts + donors.counts, {}))}
    negatives = r.col[lists.kind[r.col] != omni.TRUTH]
    neg = pl.DataFrame({"row": lists.row[negatives]}).join(list_keys(GROUPS), on="row", validate="m:1")
    if len(neg) != len(negatives):
        raise ValueError("a legacy negative drawing does not have a canonical-key row")
    fit["omni_kin2"]["panel_negative_slots"] = {
        name: neg.filter(pl.col("key").is_in(panel["metric_key"].implode())).group_by("key").len().sort("key").to_dicts()
        for name, panel in panels.items()
    }
    del jplan, g, lists, keys_by_list, store, spec
    inputs.extend((legacy_edges, joint_edges, KIN / "config.json", KIN / "plan.json",
                   JOINT / "config.json", JOINT / "plan.json"))

    for label, root, cache, run, steps in (
        ("v1", FIRST, "startup-v2", "sealed-v1", 3209),
        ("v2", SECOND, "clean-startup", "v2-clean", 9627),
        ("v3", THIRD, "startup-interleaved", "v3-matched", 9627),
    ):
        manifest_path, = (root / cache).glob("*/manifest.json")
        manifest = read(manifest_path)
        terminal = SEALED / run / "result.json"
        if label != "v1" and read(terminal)["archive"] != receipt.file_digest(manifest_path):
            raise ValueError(f"{label} final checkpoint addresses a different archive")
        plan = manifest_path.with_name("plan.npz")
        if receipt.file_digest(plan) != manifest["plan"]:
            raise ValueError(f"{label} archive changed")
        fit[label] = {kind: summarize(draws) for kind, draws in archive_draws(plan, size, steps).items()}
        inputs.extend((manifest_path, terminal, plan))
    return {"eligible": roster, "fit": fit,
            "inputs": {str(path): receipt.file_digest(path) for path in dict.fromkeys(inputs)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = report(Path("data"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, result | {"usage": scope.report()})


if __name__ == "__main__":
    main()
