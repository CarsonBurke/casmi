"""Listed W1 blocker controls, using Astra's donor selection and frozen f0 scorer."""

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.report import prior_score
from scripts.rerank.allocate import MANIFEST, fingerprint_bands, provenance

ASTRA = Path("data/tmp/toys_20261119/astra/challenge_f0_placement/displacement")
ASTRA_F = ASTRA / "placebo/scoring/f_results.parquet"
FKEY = ["sid", "spectrum_row"]
LIB_COLS = ("lib_sim_max", "lib_sim_mean", "lib_frag_max")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path.resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def endpoint_edges(parent):
    q = pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
    a = (pl.read_parquet(parent / "allocation_queries.parquet")
         .filter((pl.col("arm") == "w1") & (pl.col("truth_rank") > 1))
         .select("qid", "truth_rank", "loss", "tier", "winner_key", "winner_tanimoto"))
    useful = a.select("qid", "truth_rank").lazy()
    r = (pl.scan_parquet(MANIFEST / "rows.parquet")
         .filter((pl.col("source") == "listed") & pl.col("metric_key").is_not_null())
         .join(useful.select("qid"), how="semi", on="qid")
         .select("qid", "prow", "metric_key", "ik14", "formula", "drawing_id", "issued_sid",
                 "w1_raw_rank", "w1_score", "is_true", "q_drawing_matches_key", "in_library",
                 "in_coconut", "in_lotus", "in_pubchem", "generated", "guided",
                 prior=prior_score(), origin=provenance())
         .sort("qid", "w1_raw_rank", "ik14")
         .unique(["qid", "metric_key"], keep="first", maintain_order=True)
         .with_columns(rank=pl.col("qid").cum_count().over("qid"))
         .join(useful, on="qid", validate="m:1")
         .filter(pl.col("rank") <= pl.col("truth_rank"))
         .collect(engine="streaming"))
    t = r.filter("is_true")
    if len(t) != len(a) or not t["rank"].equals(t["truth_rank"]):
        raise ValueError("Plain W1 ranks do not match the frozen allocation")
    draw = pl.scan_parquet(MANIFEST / "structures.parquet").select("drawing_id", scored_sid="sid")
    f = (pl.scan_parquet(MANIFEST / "f0_step4737/scores.parquet")
         .select("qid", "drawing_id", "n_views", "f0_sum"))
    r = (r.lazy().join(draw, on="drawing_id", how="left", validate="m:1")
         .join(f, on=["qid", "drawing_id"], how="left", validate="m:1")
         .with_columns(native_f=pl.when("q_drawing_matches_key").then(pl.col("f0_sum") / pl.col("n_views")))
         .drop("f0_sum", "n_views", "w1_raw_rank", "truth_rank").collect())
    r = r.with_columns(
        pl.when(pl.col("q_drawing_matches_key") & pl.col("native_f").is_finite())
        .then(pl.col("scored_sid")).alias("scored_sid")
    )
    riv = r.filter(~pl.col("is_true"))
    rivals_nonwinners = riv.filter(pl.col("rank") != 1).select("qid", "metric_key", "issued_sid")
    sim = fingerprint_bands(rivals_nonwinners, q).select("qid", "metric_key", "tanimoto")
    riv = (riv.join(sim, on=["qid", "metric_key"], how="left", validate="1:1")
           .join(a.select("qid", "winner_tanimoto"), on="qid", validate="m:1")
           .with_columns(tanimoto=pl.when(pl.col("rank") == 1).then("winner_tanimoto").otherwise("tanimoto"))
           .drop("winner_tanimoto"))

    def prefixed(frame, name):
        return frame.rename({c: f"{name}_{c}" for c in frame.columns if c != "qid"})

    edge = (prefixed(riv, "rival").join(prefixed(r.filter("is_true"), "truth"), on="qid", validate="m:1")
            .join(a.drop("winner_key", "winner_tanimoto"), on="qid", validate="m:1")
            .join(q.select("qid", "mol_id", "key", "pool", "cls", "formula", "spectra", "judge_weight"),
                  on="qid", validate="m:1")
            .sort("qid", "rival_rank").with_row_index("edge_id"))
    if not edge["truth_metric_key"].equals(edge["key"]):
        raise ValueError("Unexpected truth identity in W1 blocker edges")
    edge = edge.with_columns(
        judge_loss=pl.col("judge_weight").fill_null(0) * pl.col("loss") / (pl.col("truth_rank") - 1),
        same_formula=(pl.col("rival_formula") == pl.col("truth_formula")) & (pl.col("truth_formula") == pl.col("formula")),
        band=pl.when(pl.col("rival_tanimoto").is_null()).then(pl.lit("unknown"))
        .when(pl.col("rival_tanimoto") < .5).then(pl.lit("<.5"))
        .when(pl.col("rival_tanimoto") < .7).then(pl.lit(".5–.7")).otherwise(pl.lit(">=.7")),
    )
    if not np.isclose(edge["judge_loss"].sum(), .32384763727534527, atol=1e-12, rtol=0):
        raise ValueError("The listed blocker debit differs from the frozen attribution")
    return edge


def assignments(edges):
    matcher = module("astra_listed_inventory", ASTRA / "placebo/inventory.py")
    cat = matcher.catalog()
    key2mol = {key: i for i, key in enumerate(cat["key"])}
    bags, measures = [], []
    for key, group in edges.filter("same_formula").group_by("qid", maintain_order=True):
        first = group.row(0, named=True)
        qid, = key
        native = np.asarray(first["spectra"], dtype=np.int64)
        opts, scans = matcher.donor_options(native, first["formula"], first["mol_id"], cat)
        templates = [{m: matcher.assignments(z) for m, z in tier.items()} for tier in opts]
        reused = {}
        for eid, rkey in group.select("edge_id", "rival_metric_key").iter_rows():
            excluded = key2mol.get(rkey, -1)
            if excluded not in reused:
                reused[excluded] = matcher.select(native, opts, scans, excluded, cat, templates)
            views, _, _, _, count, controls, _ = reused[excluded]
            measures.append((eid, count, views[0], len(controls), sum(z[0] == 0 for z in controls)))
            seen = set()
            for slot, (fallback, donor, spec, copies) in enumerate(controls):
                if cat["key"][donor] in (rkey, first["key"]) or seen.intersection(copies):
                    raise ValueError("Donor identity or copy-group separation failed")
                seen.update(copies)
                s = np.array(spec)
                exact = not fallback
                if exact and (np.any(cat["add"][s] != cat["add"][native])
                              or np.any(cat["pos"][s] != cat["pos"][native])
                              or np.any(np.abs(cat["pmz"][s] / cat["pmz"][native] - 1) > 10.0001e-6)):
                    raise ValueError("Exact donor failing adduct, polarity, or precursor match")
                lib, dom, inst, units = cat["meta"]
                ce = cat["ce"]
                bags.append((eid, qid, slot, "exact" if exact else "fallback", donor,
                             cat["key"][donor], list(spec), list(copies), bool(np.any(lib[s] != lib[native])),
                             bool(np.any(inst[s] != inst[native])), bool(np.any(dom[s] != dom[native])),
                             bool(np.array_equal(ce[s], ce[native], equal_nan=True) and (units[s] == units[native]).all())))
    stats = pl.DataFrame(measures, schema=["edge_id", "donor_molecules_any", "exact_view_min", "all_bags",
                                          "exact_bags"], orient="row").cast({"edge_id": pl.UInt32})
    control = pl.DataFrame(bags, schema=["edge_id", "qid", "slot", "tier", "donor_mol_id", "donor_key",
                                         "spectra", "mirror_groups", "changed_lib", "changed_instrument",
                                         "changed_domain", "equal_annotated_ce"], orient="row").cast(
                                             {"edge_id": pl.UInt32, "qid": pl.UInt32})
    return edges.join(stats, on="edge_id", how="left", validate="1:1"), control


def score_requests(edges, bags):
    endpoint = pl.concat([edges.select("edge_id", sid=f"{s}_scored_sid") for s in ("truth", "rival")])
    pairs = (bags.select("edge_id", "spectra").explode("spectra", empty_as_null=True)
             .join(endpoint.drop_nulls("sid"), on="edge_id").select("sid", spectrum_row="spectra")
             .unique().sort(FKEY))
    archive = (pl.scan_parquet(MANIFEST / "f0_step4737/view_ll.parquet")
               .select(*FKEY, "f0_ll").cast({"spectrum_row": pl.Int64, "sid": pl.Int64}))
    avail = archive.join(pairs.lazy(), on=FKEY, how="semi").collect()
    if ASTRA_F.is_file():
        astra = (pl.scan_parquet(ASTRA_F).select(*FKEY, f0_ll="new_f")
                 .cast({"spectrum_row": pl.Int64, "sid": pl.Int64})
                 .join(pairs.lazy(), on=FKEY, how="semi").collect())
        avail = pl.concat([avail, astra]).unique(FKEY, keep="first", maintain_order=True)
    return pairs.join(avail, on=FKEY, how="left", validate="1:1")


def make_ledger(out):
    edges, bags = assignments(endpoint_edges(out.parent))
    req = score_requests(edges, bags)
    control = out / "fragment_native_controls.parquet"
    if control.is_file():
        req = with_controls(req, pl.read_parquet(control))
    edges.write_parquet(out / "edges.parquet")
    bags.write_parquet(out / "bags.parquet")
    req.write_parquet(out / "f_requests.parquet")
    return {
        "edges": len(edges), "bags": len(bags), "requests": len(req), "new": req["f0_ll"].null_count(),
        "graphs": req["sid"].n_unique(), "scans": req["spectrum_row"].n_unique(),
        "raw_views": 2 * int(bags["spectra"].list.len().sum()),
        "tiers": dict(Counter(bags["tier"])),
    }


def library_pairs(out, edges, bags):
    from casmi.data.library import reference_store
    from casmi.data.mirrors import Mirrors
    from casmi.eval.library import eval_library, library_features
    from casmi.rank import read_rows

    endpoints = pl.concat([
        edges.select("edge_id", "qid", side=pl.lit(side), prow=f"{side}_prow", ik14=f"{side}_ik14",
                     has_reference=f"{side}_in_library")
        for side in ("truth", "rival")
    ])
    # Retain exact original W1 reference mapping by pool occurrence rather than assigning a library by graph label.
    lookup = endpoints.filter("has_reference").select("prow", "qid", "ik14").unique().sort("prow")
    pool = read_rows(Path("data/eval_v2g/pool.parquet"), ["qid", "ik14", "lib_mol_id"], lookup["prow"].to_numpy())
    if not pool.select("qid", "ik14").equals(lookup.select("qid", "ik14")):
        raise ValueError("W1 source rows differ from the registered pool order")
    refs = lookup.with_columns(pool["lib_mol_id"])
    ids = (pl.concat([
        bags.select("edge_id", "qid", "slot", "spectra"),
        edges.select("edge_id", "qid", pl.lit(-1, pl.Int64).alias("slot"), pl.col("spectra").cast(pl.List(pl.Int64))),
    ]).join(endpoints, on=["edge_id", "qid"], validate="m:m"))
    ids = ids.join(refs, on=["qid", "prow", "ik14"], how="left", validate="m:1")
    qset = ids.filter(pl.col("lib_mol_id").is_not_null()).select("qid", "spectra").unique().with_row_index("bag")
    valid = ids.join(qset, on=["qid", "spectra"], how="left", validate="m:1")
    cands = valid.drop_nulls(["bag", "lib_mol_id"]).select("bag", "ik14", "lib_mol_id").unique().rename({"bag": "qid"})
    queries = pl.read_parquet(MANIFEST / "queries.parquet")
    store = reference_store()
    usable = eval_library(store, queries, np.load("data/splits/train_excluded_spectra.npy"),
                          np.load("data/splits/train_excluded_mols.npy"))
    mirrors = Mirrors.open()
    # Only references of participating endpoints can enter the score. Index their copy components once.
    refrows = np.flatnonzero(usable & np.isin(store.mol_id, refs["lib_mol_id"].drop_nulls().to_numpy()))
    refrows = refrows[np.argsort(mirrors.group[refrows])]
    by_copy = mirrors.group[refrows]
    omit = []
    for b, spectra in qset.select("bag", "spectra").iter_rows():
        groups = np.unique(mirrors.group[spectra])
        lo, hi = np.searchsorted(by_copy, groups, "left"), np.searchsorted(by_copy, groups, "right")
        for a, z in zip(lo, hi, strict=True):
            omit.extend((b, int(s)) for s in refrows[a:z])
    excluded = pl.DataFrame(omit, schema=["qid", "spectrum"], orient="row")
    processed = (pl.read_parquet("data/tmp/mirror_20261120/c1_rows.parquet")
                 .filter((pl.col("kind") == "processed") & ~pl.col("removed"))
                 .select(pl.col("qid").cast(pl.UInt32), spectrum=pl.col("row").cast(pl.Int64)))
    excluded = pl.concat([
        excluded,
        qset.select("qid", "bag").join(processed, on="qid").select(pl.col("bag").cast(pl.Int64).alias("qid"), "spectrum"),
    ]).unique()
    scored = library_features(cands, qset.select("bag", "spectra").rename({"bag": "qid"}),
                              store, store, usable, excluded).rename({"qid": "bag"})
    joined = valid.join(scored, on=["bag", "ik14"], how="left", validate="m:1")
    cols = [*LIB_COLS, "lib_n"]
    ledger = joined.select("edge_id", "slot", "side", *cols)
    ledger.write_parquet(out / "library_views.parquet")
    return {"bag_reference_inputs": len(cands), "bags_with_reference_candidates": len(qset),
            "endpoint_bags": len(ledger), "available": scored["lib_sim_max"].is_not_null().sum()}


def prepared(out):
    return (pl.read_parquet(out / "edges.parquet"), pl.read_parquet(out / "bags.parquet"))


def library_run(out):
    return library_pairs(out, *prepared(out))


def with_controls(req, control):
    known = req.join(control.select(*FKEY), on=FKEY, how="anti")
    return pl.concat([known, control.select(*FKEY, pl.lit(None, dtype=req.schema["f0_ll"]).alias("f0_ll"))]).sort(FKEY)


def recover_fragments(out):
    from casmi.molstore import mol_cache

    u = pl.read_parquet(out / "scoring/f/unbound.parquet")
    if u.is_empty():
        return {"graphs": 0, "views": 0, "store_already_bound": True}
    ids = u["sid"].unique()
    structs = (pl.scan_parquet(MANIFEST / "structures.parquet").filter(pl.col("sid").is_in(ids.implode()))
               .select("sid", "smiles").unique().sort("sid").collect())
    if not structs["sid"].is_unique().all() or len(structs) != len(ids):
        raise ValueError("Unbound graph SIDs lack a unique registered spelling")
    cache = mol_cache()
    if cache.root.name != "molstore_k3_f8192_b370d7adc364":
        raise ValueError("Frozen scoring uses a different fragment store")
    # A concurrent shared-cache builder can satisfy these rows first; rows() appends only still-absent records.
    before = len(cache)
    rows = cache.rows(structs["smiles"], workers=4, chunk=128)
    structs.select("sid").with_columns(pl.Series("mrow", rows)).write_parquet(out / "fragment_recovery.parquet")

    # Force one native archive score from each of 12 evenly spaced recovered graphs to check its exact layout.
    take = structs["sid"].gather(np.linspace(0, len(structs) - 1, min(len(structs), 12), dtype=np.int64))
    control = (pl.scan_parquet(MANIFEST / "f0_step4737/view_ll.parquet")
               .filter(pl.col("sid").is_in(take.implode()))
               .cast({"sid": pl.Int64, "spectrum_row": pl.Int64}).select(*FKEY, ref_f="f0_ll")
               .sort(FKEY).unique("sid", keep="first", maintain_order=True).collect())
    if len(control) != len(take):
        raise ValueError("Recovered graph lacks a native f0 archive witness")
    req = pl.read_parquet(out / "f_requests.parquet")
    with_controls(req, control).write_parquet(out / "f_requests.parquet")
    control.write_parquet(out / "fragment_native_controls.parquet")
    return {"graphs": len(structs), "views": len(u), "max_new_cache_records": len(cache) - before,
            "native_controls": len(control), "store": str(cache.root.resolve())}


def donor_f(out, edges, bags):
    req = pl.read_parquet(out / "f_requests.parquet")
    gpu = pl.read_parquet(out / "scoring/f_results.parquet").cast({"spectrum_row": pl.Int64, "sid": pl.Int64})
    scores = req.join(gpu, on=FKEY, how="left", validate="1:1")
    parity = scores.drop_nulls(["f0_ll", "new_f"]).select((pl.col("f0_ll") - pl.col("new_f")).abs()).to_series()
    if len(parity) and (parity.max() >= .01 or parity.median() >= .001):
        raise ValueError(f"Frozen f0 numerics disagree: max {parity.max()}, median {parity.median()}")
    recovery = out / "fragment_native_controls.parquet"
    extra = pl.Series([], dtype=pl.Float64)
    if recovery.is_file():
        checks = pl.read_parquet(recovery).join(gpu, on=FKEY, how="left", validate="1:1")
        extra = checks.select((pl.col("new_f") - pl.col("ref_f")).abs()).to_series()
        if extra.null_count() or not extra.is_finite().all():
            raise ValueError("Recovered fragment controls were not scored")
    fragment_pass = not len(extra) or (extra.max() < .01 and extra.median() < .001)
    scores = scores.with_columns(ll=pl.coalesce("f0_ll", "new_f"))
    if scores["ll"].null_count() or not scores["ll"].is_finite().all():
        raise ValueError("Incomplete frozen f0 results")
    scores = scores.select(*FKEY, pl.col("ll").cast(pl.Float64))
    armed = (bags.select("edge_id", "slot", "spectra").explode("spectra", empty_as_null=True)
             .rename({"spectra": "spectrum_row"})
             .join(edges.select("edge_id", "rival_scored_sid", "truth_scored_sid"), on="edge_id"))
    for side in ("rival", "truth"):
        armed = armed.join(scores.rename({"sid": f"{side}_scored_sid", "ll": f"{side}_ll"}),
                           on=[f"{side}_scored_sid", "spectrum_row"], how="left", validate="m:1")
    donor = (armed.with_columns(diff=pl.col("rival_ll") - pl.col("truth_ll"))
             .group_by("edge_id", "slot").agg(pl.when(pl.col("diff").null_count() == 0)
                                               .then(pl.col("diff").mean()).alias("donor")))
    native = edges.select("edge_id", native=pl.col("rival_native_f") - pl.col("truth_native_f"))
    tested = native
    if not fragment_pass:
        recovered = pl.read_parquet(out / "fragment_recovery.parquet")["sid"].implode()
        clean = edges.filter(
            ~pl.col("truth_scored_sid").is_in(recovered) & ~pl.col("rival_scored_sid").is_in(recovered)
        )
        tested = native.join(clean.select("edge_id"), how="semi", on="edge_id")
    return tested, native, donor, {
        "controls": len(parity), "median": parity.median(), "max": parity.max(),
        "fragment_checks": len(extra), "fragment_max": extra.max(), "fragment_median": extra.median(),
        "fragment_pass": fragment_pass, "excluded_edge_rows": len(native) - len(tested),
    }


def lib_margins(out, feature):
    lib = pl.read_parquet(out / "library_views.parquet", columns=["edge_id", "slot", "side", feature])
    r = lib.filter(pl.col("side") == "rival").drop("side").rename({feature: "rival"})
    t = lib.filter(pl.col("side") == "truth").drop("side").rename({feature: "truth"})
    paired = (r.join(t, on=["edge_id", "slot"], validate="1:1")
              .with_columns(diff=pl.when(pl.col("rival").is_not_null() | pl.col("truth").is_not_null())
                            .then(pl.col("rival").fill_null(0) - pl.col("truth").fill_null(0))))
    return (paired.filter(pl.col("slot") == -1).select("edge_id", native="diff"),
            paired.filter(pl.col("slot") >= 0).select("edge_id", "slot", donor="diff"))


def paired_read(edges, bags, native, donor, name):
    vals = (bags.select("edge_id", "slot", "tier", "donor_mol_id", "changed_lib", "changed_domain",
                        "changed_instrument", "equal_annotated_ce")
            .join(donor, on=["edge_id", "slot"], validate="1:1", how="left")
            .filter(pl.col("donor").is_finite()))
    exact = vals.filter(pl.col("tier") == "exact")
    strict = exact.filter(~pl.col("changed_lib") & ~pl.col("changed_domain") & ~pl.col("changed_instrument")
                          & pl.col("equal_annotated_ce"))
    reads = []
    for tier, vs in (("exact", exact), ("eight_exact", exact), ("any", vals), ("strict_metadata", strict)):
        if tier == "eight_exact":
            vs = vs.filter(pl.len().over("edge_id") == 8)
        mean = (vs.group_by("edge_id", "donor_mol_id").agg(pl.col("donor").mean())
                .group_by("edge_id").agg(placebo=pl.col("donor").mean(), n_donors=pl.len()))
        n = vs.group_by("edge_id").len().rename({"len": "n_bags"})
        reads.append(mean.join(n, on="edge_id").with_columns(assay=pl.lit(tier)))
    return (pl.concat(reads).join(native, on="edge_id", validate="m:1")
            .filter(pl.col("native").is_finite())
            .join(edges.select("edge_id", "qid", "formula", "pool", "cls", "band", "tier",
                               "judge_loss", "query_credit"), on="edge_id", validate="m:1")
            .with_columns(feature=pl.lit(name), residual=pl.col("native") - pl.col("placebo")))


def read_summary(frame):
    dims = ("feature", "assay", "band")
    panels = []
    for label, by in (("all", ()), ("source_class", ("pool", "cls")), ("rank_tier", ("tier",))):
        for weight in ("judge_loss", "query_credit"):
            w = pl.col(weight)
            rows = (frame.group_by(*dims, *by).agg(
                n=pl.len(), queries=pl.col("qid").n_unique(), formulas=pl.col("formula").n_unique(),
                credit=w.sum(),
                native_margin=(w * pl.col("native")).sum() / w.sum(),
                donor_margin=(w * pl.col("placebo")).sum() / w.sum(),
                real_minus_donor=(w * pl.col("residual")).sum() / w.sum(),
                positive_native=w.filter(pl.col("native") > 0).sum(),
                positive_native_above_002=w.filter(pl.col("native") > .02).sum(),
                retained_above_002=w.filter((pl.col("native") > .02) & (pl.col("placebo") > .02)).sum(),
                offset_only=w.filter((pl.col("native") > 0) & (pl.col("placebo") > 0)
                                     & (pl.col("residual") <= 0)).sum(),
                specific_only=w.filter((pl.col("native") > 0) & (pl.col("placebo") <= 0)).sum(),
                offset_dominant=w.filter((pl.col("native") > 0) & (pl.col("placebo") > 0)
                                          & (pl.col("placebo") >= pl.col("residual"))).sum(),
                both=w.filter((pl.col("native") > 0) & (pl.col("placebo") > 0)
                              & (pl.col("residual") > 0)).sum(),
            ).with_columns(panel=pl.lit(label), weight=pl.lit(weight)))
            panels.append(rows)
    return pl.concat(panels, how="diagonal_relaxed")


def uncertainty(frame):
    """Paired formula-cluster intervals on the measured far-rival support."""
    far = frame.filter((pl.col("band") == "<.5") & (pl.col("judge_loss") > 0))
    rng = np.random.default_rng(0)
    intervals = []
    for label, sub in [("all", far), *[(f"{p}/{c}", x) for (p, c), x in far.group_by("pool", "cls")]]:
        for (feature, assay), edge in sub.group_by("feature", "assay"):
            cluster = edge.group_by("formula").agg(
                pl.col("judge_loss").sum(),
                offset=(pl.col("judge_loss") * pl.col("placebo")).sum(),
                residual=(pl.col("judge_loss") * pl.col("residual")).sum(),
                positive=pl.col("judge_loss").filter(pl.col("native") > 0).sum(),
                retained=pl.col("judge_loss").filter((pl.col("native") > 0) & (pl.col("placebo") > 0)).sum(),
            ).sort("formula")
            n = len(cluster)
            counts = rng.multinomial(n, np.full(n, 1. / n), size=4096).astype(np.float32)
            a = counts @ cluster.select("judge_loss", "offset", "residual", "positive", "retained").to_numpy()
            means = a[:, 1:3] / a[:, :1]
            ratio = a[a[:, 3] > 0, 4] / a[a[:, 3] > 0, 3]
            lo, hi = np.quantile(means, [.025, .975], axis=0)
            keep = np.quantile(ratio, [.025, .975]).tolist() if len(ratio) else [None, None]
            intervals.append((label, feature, assay, n, lo[0], hi[0], lo[1], hi[1], *keep))
    return pl.DataFrame(intervals, schema=["cell", "feature", "assay", "clusters", "offset_lo",
                                          "offset_hi", "residual_lo", "residual_hi", "retain_lo",
                                          "retain_hi"], orient="row")


def structure_controls(edges, out):
    terms = ("prior", "in_library", "in_coconut", "in_lotus", "in_pubchem", "generated", "guided")
    e = edges.with_columns([
        (pl.col(f"rival_{col}").cast(pl.Float64) - pl.col(f"truth_{col}").cast(pl.Float64)).alias(col)
        for col in terms
    ])
    arms = []
    for assay, selector in (
        ("all", pl.lit(True)), ("same_formula", pl.col("same_formula")),
        ("exact", pl.col("exact_bags") > 0), ("eight_exact", pl.col("exact_bags") == 8),
    ):
        long = (e.filter(selector).select("edge_id", "band", "pool", "cls", "tier", "judge_loss", *terms)
                .unpivot(on=list(terms), index=["edge_id", "band", "pool", "cls", "tier", "judge_loss"],
                         variable_name="feature", value_name="margin"))
        arms.append(long.with_columns(assay=pl.lit(assay)))
    cols = ["feature", "assay", "band"]
    x = pl.concat(arms)
    c = pl.col("judge_loss")
    y = pl.col("margin")
    x.group_by(*cols, "pool", "cls", "tier").agg(
        edges=pl.len(), credit=c.sum(), weighted_margin=(c * y).sum(),
        rival_larger=c.filter(y > 0).sum(), truth_larger=c.filter(y < 0).sum(),
        tied=c.filter(y == 0).sum(),
    ).sort(*cols, "pool", "cls", "tier").write_csv(out / "structure_controls.csv")


def report(out):
    edges, bags = prepared(out)
    edges = edges.with_columns(query_credit=pl.col("loss") / ((pl.col("truth_rank") - 1) * 2750))
    structure_controls(edges, out)
    results = [paired_read(edges, bags, *lib_margins(out, name), name) for name in LIB_COLS]
    parity = None
    if (out / "scoring/f_results.parquet").is_file():
        clean, native, donor, parity = donor_f(out, edges, bags)
        results.append(paired_read(edges, bags, clean, donor, "f0"))
        if not parity["fragment_pass"]:
            results.append(paired_read(edges, bags, native, donor, "f0_all_fragments_sensitivity"))
    paired = pl.concat(results)
    paired.sort("feature", "assay", "edge_id").write_parquet(out / "paired_margins.parquet")
    read_summary(paired).sort("feature", "assay", "band", "panel", "weight").write_csv(out / "summary.csv")
    uncertainty(paired).sort("cell", "feature", "assay").write_csv(out / "uncertainty.csv")
    return {"spectrum_features": sorted(paired["feature"].unique().to_list()), "read_rows": len(paired),
            "f0_parity": parity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("ledger", "library", "report", "recover-fragments"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        fn = {"ledger": make_ledger, "library": library_run, "report": report,
              "recover-fragments": recover_fragments}[args.stage]
        result = fn(args.out)
    result.update(scope=scope.report(), process=usage.process())
    (args.out / f"{args.stage}_usage.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
