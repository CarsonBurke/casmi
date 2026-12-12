"""Independent development-only audit of raw 845 reach and native order.

Only reads predictions after the proposal receipt has been pinned. The global
mask is used solely to bound possible historical acquisition exposure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery.prepare_blind import BUNDLE, OUT, RAW, RAW_SHA, REF, REF_PINS, REF_SHA, ROOT, read
from scripts.discovery.resolve_blind import COLUMNS, DECODER, MANIFEST, OUTPUT, TARGET, composition
from scripts.discovery.writer_complement import REACH, SOURCES
from scripts.discovery.writer_offers import DATA, ORIGIN, W1, Inputs, WriterOffers, _signed
from scripts.discovery.writer_order import RELEASE, rank, scores
from scripts.v33.masked_policy import opaque


def fit_matches(inputs, queries):
    """Revisit the five rejected V4 donors in their original matching precision."""
    from casmi.retrieval.reflib_v2 import COPY_PREC, Reflib, is_query_copy_mask, prepare
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    base = ORIGIN + "roles-fit/pack/"
    spectra = pl.read_parquet(
        inputs.bind(
            base + "spectra.parquet", _signed(inputs.roles["inputs"], "wpack2_p128_guarded/spectra.parquet")
        ),
        columns=["spec_id", "mol"],
    )
    fit = np.load(inputs.bind(base + "s_role.npy", inputs.guard["overlays"]["s_role.npy"])) & 1
    excluded = read(BUNDLE / "guard/analog", "clean_lib") & ~read(OUT / "analog", "clean_lib")
    rows = spectra["spec_id"].to_numpy()[excluded[spectra["mol"].to_numpy()] & (fit != 0)]
    orig = np.load(checked(REF / "spec_orig_row.npy", REF_PINS["spec_orig_row"]))
    global_rows = json.loads(checked(RAW / "references.json", REF_SHA).read_bytes())["global_rows"]
    lib_ids = np.intersect1d(np.flatnonzero(np.isin(orig, rows)), global_rows)
    extra_ids = np.setdiff1d(rows, orig)
    library = SimpleNamespace(
        **{k: read(REF, k) for k in ("precursor_mz", "is_neg", "peak_off", "peak_mz", "peak_in")}
    )
    corpus = DATA / "corpus/spectra_store"
    meta = pl.read_parquet(corpus / "meta.parquet", columns=["precursor_mz", "mode"])
    ext = SimpleNamespace(
        precursor_mz=meta["precursor_mz"].to_numpy(),
        is_neg=(meta["mode"] == "negative").to_numpy(),
        peak_off=read(corpus, "peak_off"),
        peak_mz=read(corpus, "mz"),
        peak_in=read(corpus, "intensity"),
    )
    raw = load_test_bags(checked(RAW / "test.parquet", RAW_SHA))
    require(list(queries) == [q.molecule_id for q in raw], "raw ordering mismatch")
    acquisitions = [bag_to_reflib_scans(q) for q in raw]
    q = prepare([scan for group in acquisitions for scan in group])
    parents = np.repeat(np.arange(len(raw)), [len(g) for g in acquisitions])
    affected = np.zeros(len(raw), bool)
    details = {}
    for name, bank, ids, expected in (("global", library, lib_ids, 5), ("outside", ext, extra_ids, 3)):
        bank._sims = Reflib._sims.__get__(bank)
        matched, pair, direct = set(), [], []
        for i in range(len(q.pmz)):
            hits = ids[is_query_copy_mask(bank, q, ids, scan_idx=i)]
            if len(hits):
                affected[parents[i]] = True
                matched.update(hits.tolist())
                pair.extend((i, j) for j in hits)
                direct.extend((np.abs(bank.precursor_mz[hits] - q.pmz[i]) <= COPY_PREC).tolist())
        require(len(matched) == expected, f"inconsistent exposure audit {name}")
        left, right = np.asarray(pair, dtype=np.int64).T
        full, frag, nm = bank._sims(q, left, right)
        details[name] = dict(
            matched_rows=len(matched),
            pairs=len(pair),
            direct=int(sum(direct)),
            shifted=len(pair) - int(sum(direct)),
            full_99=int((full >= 0.99).sum()),
            frag_99=int((frag >= 0.99).sum()),
            matched_peaks=np.sort(nm).astype(int).tolist(),
        )
    details["n_queries"] = int(affected.sum())
    return affected, details


def input_order():
    panel, cells = roster(DATA)
    panel = panel.with_columns(pl.Series("id", [opaque(u) for u in panel["uid"]]))
    selected = np.flatnonzero(cells["c3"] | cells["v13_C1C2"])
    indices = selected[np.argsort(panel["id"].to_numpy()[selected])]
    q = panel[indices]
    masks = {name: mask[indices] for name, mask in cells.items() if name != "v13_C3"}
    w1 = pl.read_parquet(checked(DATA / W1, SOURCES[W1]), columns=["mol_id", "formula", "spectra", "pool"])
    q = q.with_columns(pl.col("uid").str.extract(r"^w1:(\d+)(?::c3)?$", 1).cast(pl.Int64).alias("mol_id"))
    q = q.join(w1, on="mol_id", how="left", validate="1:1", maintain_order="left")
    require(len(q) == 845 and q["spectra"].null_count() == 0, "unbound physical response")
    return q, masks


def bind(digest, panel):
    record = json.loads(checked(TARGET / "receipt.json", digest).read_bytes())
    manifest = json.loads(checked(OUT / "manifest.json", MANIFEST).read_bytes())
    decode = record["decode"]
    require(
        decode["manifest"] == MANIFEST
        and decode["inputs"]["sha256"] == DECODER
        and manifest["raw"] == RAW_SHA
        and manifest["references"] == REF_SHA,
        "wrong writer release",
    )

    def response(name):
        return pl.read_parquet(checked(TARGET / name, record["outputs"][name]["sha256"]))

    offers, counts = response("offers.parquet"), response("counts.parquet")
    require(
        dict(offers.schema) == COLUMNS and counts.columns == ["molecule_id", "count"], "extraneous inputs"
    )
    require(counts["molecule_id"].equals(panel["id"]), "changed roster")
    n = counts["count"].to_numpy().astype(np.int64)
    require(
        n.max() <= 16
        and n.sum() == len(offers)
        and not offers.select("molecule_id", "metric_key").is_duplicated().any(),
        "bad counts",
    )
    require(
        np.array_equal(np.repeat(panel["id"], n), offers["molecule_id"].to_numpy())
        and np.array_equal(
            offers["rank"].to_numpy(), np.arange(1, len(offers) + 1) - np.repeat(n.cumsum() - n, n)
        ),
        "native order mismatch",
    )
    routes = pl.read_parquet(checked(OUTPUT / "routes.parquet", decode["files"]["routes.parquet"]["sha256"]))
    require(routes["qid"].min() >= 0 and routes["qid"].max() < len(panel), "unbound route")
    return offers, n, routes


def bootstrap(families, views, arms):
    """One paired family resample for every method and fixed stratum."""
    _, group = np.unique(families, return_inverse=True)
    size = group.max() + 1
    rng = np.random.default_rng(20261211)
    counts = rng.multinomial(size, np.full(size, 1 / size), size=8192).astype(float)
    x = np.column_stack(list(arms.values()))
    distribution = {}
    for name, mask in views.items():
        data = np.zeros((size, x.shape[1] + 1))
        np.add.at(data, group[mask], np.c_[x[mask], np.ones(mask.sum())])
        total = np.vstack([data.sum(axis=0), counts @ data])
        valid = total[:, -1] > 0
        if not valid[0]:
            continue
        # Sparse diagnostic cells get point estimates only.
        distribution[name] = total[:, :-1] / np.maximum(1, total[:, -1:])
        if not valid.all():
            distribution[name] = distribution[name][:1]
    distribution["exact"] = 0.85 * distribution["v13_C1C2"] + 0.15 * distribution["c3"]
    distribution["without_fit_matches"] = (
        0.85 * distribution["members_clean"] + 0.15 * distribution["masked_clean"]
    )
    return {
        name: {
            arm: dict(
                delta=float(v[0]), ci95=np.quantile(v[1:], [0.025, 0.975]).tolist() if len(v) > 1 else None
            )
            for arm, v in zip(arms, mat.T, strict=True)
        }
        for name, mat in distribution.items()
    }


def evaluate(panel, views, offers, n, routes, touched):
    y = panel["truth_key"].to_numpy()
    menu = [[] for _ in y]
    for i, text in routes.select("qid", "formula").iter_rows():
        menu[i].append(composition(text))
    compatible, known, first = np.zeros((3, len(y)), bool)
    for i, text in enumerate(panel["formula"]):
        if text and composition(text):
            known[i] = True
            compatible[i] = composition(text) in menu[i]
            first[i] = composition(text) in menu[i][:1]
    incumbent = (
        pl.scan_parquet(checked(DATA / (REACH + "v32_rows.parquet"), SOURCES[REACH + "v32_rows.parquet"]))
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .select("uid", "mk", "score")
        .join(panel.select("uid").lazy(), on="uid")
        .group_by("uid", "mk")
        .agg(pl.col("score").max())
        .collect()
    )
    require(incumbent["score"].is_finite().all(), "missing incumbent response")
    v5 = (
        offers.rename({"molecule_id": "id", "metric_key": "mk", "rank": "writer_rank"})
        .join(panel.select("id", "uid"), on="id", validate="m:1")
        .select("uid", "mk", "writer_rank")
    )
    both = incumbent.join(v5, on=["uid", "mk"], how="full", coalesce=True, validate="1:1")
    both = scores(
        both.join(panel.select("uid").with_row_index("pos"), on="uid", validate="m:1").sort("pos", "mk")
    )
    rr = rank(both, panel)
    hit = (both["mk"] == pl.Series(y[both["pos"].to_numpy()])).to_numpy()
    require(both["pos"].n_unique() == len(panel), "incomplete rubric")
    b = both.with_columns(
        pl.Series("hit", hit), tail=pl.col("score").rank(method="ordinal", descending=True).over("pos")
    )
    agg = b.group_by("pos", maintain_order=True).agg(
        old=pl.col("score").count(),
        novel=(pl.col("score").is_null()).sum(),
        true_rank=pl.col("writer_rank").filter(pl.col("hit")).first().fill_null(999),
        base_rank=pl.col("tail").filter(pl.col("hit")).first().fill_null(999999),
    )
    novel = agg["novel"].to_numpy().astype(int)
    base = agg["base_rank"].to_numpy() <= agg["old"].to_numpy()
    native = agg["true_rank"].to_numpy().astype(int)
    fixed = (agg["base_rank"].to_numpy() <= agg["old"].to_numpy().astype(int) - novel) | (native <= 16)
    require(
        np.all(base | (rr["score"] == 0.0)) and np.array_equal(native <= 16, rr["native"] > 0),
        "reach/order mismatch",
    )
    archive = WriterOffers.load(expected_sha256=RELEASE)
    historical = np.array([bool(archive.lookup(seq)) for seq in panel["spectra"]])
    edits = pl.read_parquet(
        checked(DATA / (REACH + "edit_reach.parquet"), SOURCES[REACH + "edit_reach.parquet"])
    )
    excl = panel["uid"].is_in(edits.filter(pl.col("w_excl"))["uid"].implode()).to_numpy()
    c3 = views["c3"]
    require(
        base[c3].sum() == 193 and historical.sum() == 531 and (excl & ~base).sum() == 17,
        "changed historical support",
    )
    views.update(
        members_clean=views["v13_C1C2"] & ~touched,
        masked_clean=c3 & ~touched,
        fit_matches=touched,
        covered=historical,
        formerly_missing=~historical,
        c3_covered=c3 & historical,
        c3_missing=c3 & ~historical,
        writer_exclusive=excl,
        writer_missed=excl & ~base,
        c3_e180=c3 & (panel["pool"].to_numpy() == "e180"),
        c3_other=c3 & (panel["pool"].to_numpy() != "e180"),
    )
    gain = ~base & (native <= 16)
    result = {}
    for name, mask in views.items():
        if not mask.any():
            result[name] = {"n": 0}
            continue

        def count(condition, m=mask):
            return int((m & condition).sum())

        result[name] = dict(
            n=int(mask.sum()),
            nonempty=count(n > 0),
            unsupported=count(n == 0),
            formula_unknown=count(~known),
            formula_first=count(first),
            formula_reach=count(compatible),
            incumbent=count(base),
            offered=int(n[mask].sum()),
            distinct_new=int(novel[mask].sum()),
            displaced_truth=count(base & ~fixed),
            writer_by_k={k: count(native <= k) for k in (1, 4, 8, 16)},
            gains_by_k={k: count((native <= k) & ~base) for k in (1, 4, 8, 16)},
            union=count(base | gain),
            fixed=count(fixed),
            matched_exposure=count(touched),
            rr={key: float(vals[mask].mean()) for key, vals in rr.items()},
        )
    result["exact_rr"] = {
        arm: 0.85 * result["v13_C1C2"]["rr"][arm] + 0.15 * result["c3"]["rr"][arm] for arm in rr
    }
    ci = bootstrap(
        panel["family"].to_numpy(),
        views,
        {
            "additional_reach": gain.astype(float),
            "vote_vs_v32": rr["fused"] - rr["score"],
            "native_vs_v32": rr["native"] - rr["score"],
        },
    )
    return result, ci


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-sha256", required=True)
    args = parser.parse_args()
    panel, views = input_order()
    offers, n, routes = bind(args.release_sha256, panel)
    touched, exposures = fit_matches(Inputs(), panel["id"])
    result, ci = evaluate(panel, views, offers, n, routes, touched)
    output = dict(
        scope="845 development only",
        allow_promotion=False,
        release=args.release_sha256,
        script=file_digest(Path(__file__)),
        exposure=exposures,
        result=result,
        family_ci=ci,
        usage=process(),
    )
    path = ROOT / "raw-v5-grade.json"
    with path.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(output["exposure"], result["c3"], result["v13_C1C2"], ci["exact"], process())


if __name__ == "__main__":
    main()
