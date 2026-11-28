"""Fit disjoint V4 source offsets on top of a frozen spectrum posterior."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi import receipt
from casmi.data.curated import SOURCES, TABLE
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.iso_rag.held_donors import attach_donors
from scripts.neuralms.fitdata import V4_CORPUS
from scripts.specworld.analog_stage1 import AnalogSpectra
from scripts.specworld.evaluate_stage1 import (
    ACQUISITIONS,
    FormulaCatalogue,
    compare_recall,
    rank_slice,
    result_row,
)
from scripts.specworld.evaluate_substructure_families import candidate_scale, catalogue_extra, encode
from scripts.specworld.evaluate_substructure_v2 import (
    DENSE_NAMES,
    FIT_PACK,
    lookup_queries,
    packed_score,
    query_rows,
)
from scripts.specworld.pack_substructure_v2 import ANALOG_PEAKS
from scripts.specworld.substructure_data import STRUCTURES, cached_fingerprints
from scripts.specworld.substructure_families import (
    CATALOGUE_SHA,
    EXTRA_BITS,
    ExtraCatalogue,
    expanded_fingerprints,
    pack_presence,
    packed_nnz,
)

RAG = Path("data/tmp/iso_rag_20261124")
NATIVE_SHA = "b792e8ddc079ad5c877b2c7fc2d7d2c6fc4ad2d86c59d15dd5eb31e5b809b369"
REFERENCE_SHA = "cf7eea7ef8593f2bef359bd9a843cb3d22637a01e069103a4f06d48360476ef8"
FEATURES = ("is_db", "is_np_db", "log1p_curated_count")
RIDGE = .005
DIRECT_SCALE = 16.
FOLDED_FORMULA_FORMAT = "casmi-v7-formula-calibration-nominees-v1"


class SourceFeatures:
    def __init__(self, inputs):
        tbl = pl.read_parquet(inputs.bind(TABLE), columns=["ik14", *SOURCES]).sort("ik14")
        self.keys = np.asarray(tbl["ik14"].to_list(), dtype="S14")
        self.count = tbl.select(pl.sum_horizontal(*(pl.col(s).cast(pl.UInt8) for s in SOURCES))).to_series().to_numpy()
        if tbl["ik14"].n_unique() != len(tbl):
            raise ValueError("curated source flags duplicate identity keys")

    def __call__(self, store, rows):
        rep = store.ident[rows]
        flags = store.flags[rep]
        key = store.ik14[rep]
        at = np.searchsorted(self.keys, key).clip(max=len(self.keys) - 1)
        curated = np.where(self.keys[at] == key, self.count[at], 0).astype(np.int16)
        coconut, lotus = (flags & COCONUT) != 0, (flags & LOTUS) != 0
        return np.column_stack((np.ones(len(rows)), coconut | lotus,
                                np.log1p(curated + coconut + lotus)))


class CalibrationDonors:
    def __init__(self, store, ledger):
        self.spectra = AnalogSpectra(store, ANALOG_PEAKS)
        groups = {int(q): p.head(8) for (q,), p in ledger.sort("qid", "rank").group_by("qid", maintain_order=True)}
        self.by_qid = {q: p["lib_row"].to_numpy() for q, p in groups.items()}
        self.similarities = {q: p["sim"].to_numpy() for q, p in groups.items()}

    def batch(self, contexts, vocab):
        rows = np.full((len(contexts), 8), -1, np.int64)
        for i, (_, qid) in enumerate(contexts):
            part = self.by_qid.get(int(qid), ())
            rows[i, :len(part)] = part
        return rows, self.spectra.batch(rows, vocab)


def extra_phys(store, rows):
    cache = ExtraCatalogue(store)
    db = store.db_row[rows]
    if int(db.max()) >= cache.ends[-1]:
        raise ValueError("signed source slates address rows outside the inverse cache")
    which = np.searchsorted(cache.ends, db, side="right")
    result = np.empty((len(rows), EXTRA_BITS // 8), np.uint8)
    for shard in np.unique(which):
        dest = np.flatnonzero(which == shard)
        column = cache.columns(shard)
        base = cache.ends[shard - 1] if shard else 0
        local = db[dest].astype(np.int64) - base
        if (column["off"][local] == column["off"][local + 1]).any():
            raise ValueError("missing cached inverse features for signed source candidates")
        result[dest] = pack_presence(column["idx"], column["off"], local)
    return result


def read_bound(inputs, folder, manifest, name):
    return inputs.bind(folder / name, manifest["outputs"][name])


def fold_guard(inputs, folder, routes_path, held, legacy):
    """Bind the fold scope and the label-free nomination used on the calibration reserve."""
    from scripts.specworld.substructure_fold_roles import FORMAT, family_folds, family_routes
    from scripts.specworld.union_family_routes import SCAFFOLDS

    manifest = inputs.bind(folder / "manifest.json")
    proof = json.loads(manifest.read_text())
    route, routes = family_routes(routes_path, inputs)
    if (proof["format"] != FORMAT or str(held) not in proof["folds"]
            or route["outputs"]["keys.parquet"] not in proof["inputs"].values()):
        raise ValueError("source calibration route is outside the trained complement")
    scope = {"manifest": inputs.digests[str(manifest)], "excluded_fold": held,
             "fit_owners": proof["folds"][str(held)]["fit"]}
    scaffold = inputs.bind(Path("data") / SCAFFOLDS, route["inputs"]["scaffolds"])
    owner_scaffold = pl.read_parquet(scaffold, columns=["mol_id", "scaffold"])
    key_folds, scaffold_folds = family_folds(routes)
    nominee = json.loads(inputs.bind(legacy.parent / "manifest.json").read_text())
    if nominee["format"] != FOLDED_FORMULA_FORMAT or legacy.name != f"fold{held}.parquet":
        raise ValueError("source calibration needs the matching blind folded formula nominations")
    offer_file = inputs.bind(legacy, nominee["outputs"][legacy.name]["output"])
    offers = pl.read_parquet(offer_file, columns=["qid", "bag_id", "rank", "ok", "formula"])
    return SimpleNamespace(scope=scope, routes=routes, scaffold=owner_scaffold,
                           key_folds=key_folds, scaffold_folds=scaffold_folds, offers=offers)


def reserve_nodes(bags, folded):
    from scripts.specworld.substructure_nominate import first_formula

    tagged = bags.select("bag_id", "qid", "mol_id", "truth_key", "truth_formula").with_columns(
        panel=pl.lit("calibration"),
    )
    fold = folded.scope["excluded_fold"]
    chosen = first_formula(tagged, folded.offers.with_columns(panel=pl.lit("calibration")))
    eligible = (tagged.join(chosen, on=["panel", "qid", "bag_id"], validate="1:1")
                .join(folded.scaffold, on="mol_id", how="left", validate="m:1")
                .join(folded.key_folds, left_on="truth_key", right_on="metric_key", how="left", validate="m:1")
                .join(folded.scaffold_folds, on="scaffold", how="left", validate="m:1")
                .filter((pl.col("formula") == pl.col("truth_formula")) & pl.col("scaffold").is_not_null()
                        & pl.col("key_fold").ne(fold).fill_null(True)
                        & pl.col("family_fold").ne(fold).fill_null(True)))
    if eligible.height < 2:
        raise ValueError("no competitive source reserve after held-family and first-formula restrictions")
    return bags.join(eligible.select("bag_id", "qid"), on=["bag_id", "qid"], how="semi", maintain_order="left")


def reserve_candidates(rows, store, canonical, folded):
    from scripts.specworld.substructure_fold_roles import attach_scaffolds

    physical = rows.select("isomer_row", "key").unique()
    if physical["isomer_row"].n_unique() != len(physical):
        raise ValueError("a calibration drawing carries two exact metric keys")
    known = canonical.join(folded.scaffold, on="mol_id", validate="1:1").select("smiles", "scaffold").unique()
    physical = physical.with_columns(smiles=pl.Series(store.smiles(physical["isomer_row"].to_numpy())))
    # This bounded reserve shares one process's Torch imports and chemical caches.
    physical = attach_scaffolds(physical, known, workers=1)
    fold = folded.scope["excluded_fold"]
    valid = (physical.join(folded.key_folds, left_on="key", right_on="metric_key", how="left", validate="m:1")
             .join(folded.scaffold_folds, on="scaffold", how="left", validate="m:1")
             .filter(pl.col("scaffold").is_not_null() & pl.col("key_fold").ne(fold).fill_null(True)
                     & pl.col("family_fold").ne(fold).fill_null(True)))
    return rows.join(valid.select("isomer_row"), on="isomer_row", how="semi", maintain_order="left")


def allowed_reserve_donors(references, reference_owner, withheld):
    same_owner = np.isin(reference_owner[references["lib_row"].to_numpy()], withheld["qid"].to_numpy())
    return references.filter(pl.Series(~same_owner), ~pl.col("key").is_in(withheld["metric_key"].implode()))


def prepare(out, *, with_direct=False, fold_roles=None, hold_fold=None, routes_path=None, legacy=None):
    inputs = Inputs()
    folded = None if fold_roles is None else fold_guard(inputs, fold_roles, routes_path, hold_fold, legacy)
    if folded is not None and with_direct:
        raise ValueError("fold source calibration uses the V7 posterior and source offsets")
    pack = json.loads(inputs.bind(FIT_PACK).read_text())
    vp = inputs.bind(V4_CORPUS / "manifest.json", pack["binding"]["corpus"])
    v4 = json.loads(vp.read_text())
    selection, native, refs = (RAG / name for name in ("selection", "held-roster", "held-reference"))
    selection_path = selection / "manifest.json"
    chosen = json.loads(inputs.bind(selection_path, v4["inputs"][str(selection_path)]).read_text())
    base = json.loads(inputs.bind(native / "manifest.json", NATIVE_SHA).read_text())
    rel = json.loads(inputs.bind(refs / "manifest.json", REFERENCE_SHA).read_text())
    for m in (base, rel):
        if m["inputs"]["selection"] != receipt.file_digest(selection_path):
            raise ValueError("calibration artifacts disagree with the V4 embargo scope")
    reserved = pl.read_parquet(read_bound(inputs, selection, chosen, "roster.parquet")).filter(lane="calibration")
    if len(reserved) != 358:
        raise ValueError("signed calibration roster denominator changed")
    fit_members = pl.read_parquet(inputs.bind(V4_CORPUS / "members.parquet", v4["outputs"]["members.parquet"]),
                                  columns=["mol_id", "spectra"])
    if reserved.join(fit_members, on="mol_id", how="semi").height:
        raise ValueError("source calibration owner entered the spectrum fit")
    # The reserve includes the copy-closure veto for the same physical corpus.
    veto = np.load(read_bound(inputs, selection, chosen, "reserved-copy-rows.npy"), allow_pickle=False)
    donor_ids = pl.read_parquet(
        inputs.bind(V4_CORPUS / "donor-members.parquet", v4["outputs"]["donor-members.parquet"]),
        columns=["spectra"],
    )["spectra"].explode(empty_as_null=False).to_numpy()

    both = pl.read_parquet(read_bound(inputs, native, base, "bags.parquet"))
    queries = pl.read_parquet(read_bound(inputs, refs, rel, "queries.parquet"))
    donor_ledger = pl.read_parquet(read_bound(inputs, refs, rel, "donors.parquet"))
    attached = attach_donors(both, queries, donor_ledger)
    bags = both.filter((pl.col("variant") == "primary") & (pl.col("lane") == "calibration")).sort("qid")
    joined = bags.join(reserved.select("qid", "mol_id", "metric_key", "formula"),
                       on=["qid", "mol_id"], validate="1:1")
    if len(joined) != len(reserved) or joined.filter(
        (pl.col("truth_key") != pl.col("metric_key")) | (pl.col("truth_formula") != pl.col("formula"))
    ).height:
        raise ValueError("signed physical calibration queries differ from the embargo roster")
    if folded is not None:
        bags = reserve_nodes(bags, folded)

    catalogue = FormulaCatalogue(inputs)
    store = catalogue.store
    inputs.bind(store.path / "meta.json", base["inputs"]["isomer_store"])
    anchor = json.loads(inputs.bind(store.path / "anchors/manifest.json").read_text())
    inputs.bind(STRUCTURES, anchor["corpus"])
    truths = store.anchors.own[bags["mol_id"].to_numpy()]
    bags = bags.with_columns(pl.Series("truth_row", truths.astype(np.int64))).filter(pl.col("truth_row") >= 0)
    if ((folded is None and len(bags) != 353)
            or np.any(store.ident[bags["truth_row"].to_numpy()] != bags["truth_row"].to_numpy())):
        raise ValueError("signed catalogue truth projection changed")

    rows = pl.read_parquet(read_bound(inputs, native, base, "lists_s3.parquet"))
    rivals = (rows.filter((pl.col("origin") == "catalogue") & ~pl.col("is_true") & pl.col("ok"))
              .join(bags.select("bag_id", "qid"), on=["bag_id", "qid"], how="semi"))
    truth_rows = bags.select("bag_id", "qid", pl.col("truth_row").alias("isomer_row")).with_columns(is_true=pl.lit(True))
    if folded is not None:
        truth_rows = truth_rows.join(bags.select("bag_id", pl.col("truth_key").alias("key")), on="bag_id", validate="1:1")
    part = rivals.select(*truth_rows.columns)
    rows = pl.concat((truth_rows, part)).sort("qid", "is_true", descending=[False, True])
    qid = rows["qid"].to_numpy()
    phys = rows["isomer_row"].to_numpy()
    if (phys < 0).any() or rows.select("qid", "isomer_row").is_duplicated().any():
        raise ValueError("source calibration choices must be distinct signed catalogue drawings")

    rpath = check_unsealed(Path(rel["stores"]["reference_store"]["path"]))
    qpath = check_unsealed(Path(rel["stores"]["query_store"]["path"]))
    qraw, rraw = SpectrumStore(qpath), SpectrumStore(rpath)
    references = (attached.join(bags.select("bag_id", "qid", "truth_key"), on="bag_id", validate="m:1")
                  .sort("qid", "rank"))
    if folded is not None:
        withheld = folded.routes.filter(pl.col("fold") == hold_fold)
        references = allowed_reserve_donors(references, rraw.mol_id, withheld)
    lib = references["lib_row"].to_numpy()
    qscan = references["query_row"].to_numpy()
    # Verify the reference's physical prefix on every used donor, and never widen its admitted population.
    corpus_meta = pl.read_parquet(inputs.bind(qpath / "meta.parquet", rel["stores"]["query_store"]["files"]["meta.parquet"]),
                                  columns=["spec_id", "mol_id"])
    ref_meta = pl.read_parquet(inputs.bind(rpath / "meta.parquet", rel["stores"]["reference_store"]["files"]["meta.parquet"]),
                                columns=["spec_id", "mol_id"])
    if not np.isin(lib, donor_ids).all() or np.isin(lib, veto).any() or not corpus_meta[lib].equals(ref_meta[lib]):
        raise ValueError("source calibration donor is outside the signed V4 and reserve-copy policy")
    protected_keys = pl.read_parquet(read_bound(inputs, selection, chosen, "reserved-keys.parquet"))["metric_key"]
    if references["key"].is_in(protected_keys.implode()).any():
        raise ValueError("source calibration donor shares a reserved metric identity")
    qname = np.asarray(qraw.adducts.names)[qraw.adduct_id[qscan].clip(min=0)]
    rname = np.asarray(rraw.adducts.names)[rraw.adduct_id[lib].clip(min=0)]
    eligible = (qraw.adduct_id[qscan] >= 0) & (rraw.adduct_id[lib] >= 0) & (qname == rname)
    references = references.filter(eligible)
    lib = np.unique(references["lib_row"].to_numpy())
    canonical = pl.read_parquet(inputs.bind(STRUCTURES), columns=["mol_id", "smiles"])
    if folded is not None:
        rows = reserve_candidates(rows, store, canonical, folded)
        eligible = rows.group_by("bag_id", "qid").agg(pl.col("is_true").sum().alias("truth"), pl.len()).filter(
            (pl.col("truth") == 1) & (pl.col("len") > 1),
        ).select("bag_id", "qid")
        rows = rows.join(eligible, on=["bag_id", "qid"], how="semi", maintain_order="left").drop("key")
        bags = bags.join(eligible, on=["bag_id", "qid"], how="semi", maintain_order="left")
        if len(bags) < 2:
            raise ValueError("fewer than two guarded catalogue lists for V7 source calibration")
        qid = rows["qid"].to_numpy()
        phys = rows["isomer_row"].to_numpy()
        references = references.join(eligible, on=["bag_id", "qid"], how="semi", maintain_order="left")
        lib = np.unique(references["lib_row"].to_numpy())
    donor_table = (pl.DataFrame({"lib_row": lib, "mol_id": rraw.mol_id[lib]}).cast({"mol_id": canonical.schema["mol_id"]})
                   .join(canonical, on="mol_id", validate="m:1", maintain_order="left"))
    if len(donor_table) != len(lib) or donor_table["smiles"].null_count():
        raise ValueError("calibration donor does not address a cached corpus fingerprint")
    donor_bits = expanded_fingerprints(donor_table["smiles"], cached_fingerprints)
    roles = bags.with_columns(pl.lit("calibration").alias("panel")).to_dicts()
    ref = CalibrationDonors(rraw, references)
    batches = query_rows(qraw, roles, ref, lib, donor_bits, pack["vocab"])

    feature = SourceFeatures(inputs)(store, phys)
    candidate_bits = np.concatenate((store.fp[phys].view(np.uint8), extra_phys(store, phys)), axis=-1)
    # Position mapping also seals choice order for the fixed spectrum score.
    loc = np.searchsorted(bags["qid"].to_numpy(), qid)
    if not np.array_equal(bags["qid"].to_numpy()[loc], qid):
        raise ValueError("candidate rows lost their signed calibration queries")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "spectral-inputs.npz", **dict(zip(DENSE_NAMES, batches, strict=True)))
    np.savez(out / "candidates.npz", qpos=loc, truth=rows["is_true"].to_numpy(), feature=feature, bits=candidate_bits)
    artifacts = ["spectral-inputs.npz", "candidates.npz"]
    if with_direct:
        from scripts.specworld.substructure_direct import analog_score, cosine_weights

        boundaries = np.r_[0, np.flatnonzero(np.diff(loc)) + 1, len(loc)]
        score = np.empty(len(loc), np.float32)
        for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
            i, q = loc[a], int(qid[a])
            sim = ref.similarities.get(q, np.empty(0, dtype=np.float32))
            live = batches[-2][i, :len(sim)]
            donor = batches[1][i, :len(sim), :256].view(np.uint64)
            fp = candidate_bits[a:b, :256].view(np.uint64)
            score[a:b] = analog_score(fp, donor[live], cosine_weights(sim[live]))[:, 0]
        np.save(out / "direct.npy", score, allow_pickle=False)
        artifacts.append("direct.npy")
    report = {"query_count": len(bags), "drawings": len(rows), "donor_slots": len(references),
              "qids_with_donors": references["qid"].n_unique(), "inputs": inputs.digests,
              "outputs": {name: receipt.file_digest(out / name) for name in artifacts},
              "candidate_feature_mean": feature.mean(0).tolist()}
    if folded is not None:
        report["fold_scope"] = folded.scope
    (out / "prep.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}), flush=True)


def estimate(logits, qpos, source, truth):
    starts = np.r_[0, np.flatnonzero(np.diff(qpos)) + 1]
    lengths = np.diff(np.r_[starts, len(qpos)])
    if not np.all(np.add.reduceat(truth.astype(np.int64), starts) == 1):
        raise ValueError("conditional source calibration requires one signed truth per query")
    if not np.all(source[:, 0] == 1):
        raise ValueError("the source is_db gauge assumes a catalogue-only fit")
    use = np.repeat(lengths > 1, lengths)
    logits, qpos, source, truth = (x[use] for x in (logits, qpos, source, truth))
    source = source[:, 1:]
    starts = np.r_[0, np.flatnonzero(np.diff(qpos)) + 1]
    lengths = np.diff(np.r_[starts, len(qpos)])

    def objective(beta):
        value = logits + source @ beta
        shift = np.maximum.reduceat(value, starts)
        weight = np.exp(value - np.repeat(shift, lengths))
        normalizer = np.add.reduceat(weight, starts)
        p = weight / np.repeat(normalizer, lengths)
        loss = (shift + np.log(normalizer) - value[truth]).mean()
        grad = (source.T @ (p - truth)) / len(starts)
        return loss + RIDGE * (beta @ beta), grad + (2 * RIDGE) * beta

    opt = minimize(objective, np.zeros(source.shape[1]), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise ValueError(f"source optimizer failed: {opt.message}")
    return np.r_[0., opt.x], {"competitive_queries": len(starts), "fit_nll_with_ridge": float(opt.fun),
                             "frozen_nll": float(objective(np.zeros(source.shape[1]))[0])}


def scoring_rows(catalogue, tape, index, weights, feature, beta, *, direct=None, candidate_l2=False):
    roster = tape.filter(~pl.col("panel").is_in(ACQUISITIONS))
    plan, missing = [], []
    for (formula,), group_bags in roster.group_by("truth_formula", maintain_order=True):
        bags = group_bags.to_dicts()
        try:
            plan.append((catalogue.store.group(formula), bags))
        except KeyError:
            missing.extend(bags)
    slopes = [weights[[index[b["panel"], b["qid"]] for b in many]] for _, many in plan]
    store = catalogue.store
    extra, row_off, score_off, *counts = catalogue_extra(
        store, ExtraCatalogue(store), plan, slopes, count_extra=candidate_l2,
    )
    if row_off[-1] != 8261601:
        raise ValueError("whole-slice drawing denominator changed")
    output = []

    def row(b, count, prior, pure, extra_ranks=None):
        record = result_row(b, count, *prior)
        base = result_row(b, count, *pure)
        record.update({f"pure_{k}": base[k] for k in ("r48", "r128", "rr")})
        if direct is not None:
            ranks = extra_ranks or [(None, 0, 0.), (None, 0, 0.)]
            for name, rank in zip(("plus_direct", "plus_source_direct"), ranks, strict=True):
                control = result_row(b, count, *rank)
                record.update({f"{name}_{k}": control[k] for k in ("r48", "r128", "rr")})
        return record

    output.extend(row(b, 0, (None, 0, 0.), (None, 0, 0.)) for b in missing)
    for i, ((g, bags), coefficient) in enumerate(zip(plan, slopes, strict=True)):
        size = g.stop - g.start
        fp = store.fp[g.start:g.stop]
        pure = packed_score(fp, coefficient[:, :2048])
        pure += extra[score_off[i]:score_off[i + 1]].reshape(size, len(bags))
        if candidate_l2:
            pure *= candidate_scale(packed_nnz(fp) + counts[0][row_off[i]:row_off[i + 1]])[:, None]
        source = feature(store, np.arange(g.start, g.stop))
        add = source @ beta
        ids = catalogue.identities(g)
        for j, b in enumerate(bags):
            own = b["truth_row"]
            truth = int(ids[own - g.start]) if own is not None and own >= g.start else -1
            rank = rank_slice(pure[:, j] + add, ids, g.reps, truth)
            baseline = rank_slice(pure[:, j], ids, g.reps, truth)
            extra_ranks = None
            if direct is not None:
                model, analog_coef, combined_coef = direct
                tan = model.rank(store.fp[g.start:g.stop], b["panel"], b["qid"])[:, 0] * DIRECT_SCALE
                only = pure[:, j] + analog_coef * tan
                both = pure[:, j] + source @ combined_coef[:3] + combined_coef[-1] * tan
                extra_ranks = [rank_slice(s, ids, g.reps, truth) for s in (only, both)]
            output.append(row(b, size, rank, baseline, extra_ranks))
    if len(output) != 3390:
        raise ValueError("whole-slice query denominator changed")
    return pl.DataFrame(output)


def source_law(calibration, laws, inputs):
    manifest = json.loads(inputs.bind(calibration / "prep.json").read_text())
    outputs = manifest.get("outputs")
    fit_meta = json.loads(inputs.bind(laws / "encode.json").read_text())
    if manifest.get("fold_scope") != fit_meta.get("fold_scope"):
        raise ValueError("source fit and posterior disagree on excluded families")
    candidate_l2 = fit_meta.get("candidate_l2", False)
    if outputs is not None and fit_meta.get("spectra") != outputs["spectral-inputs.npz"]:
        raise ValueError("source query logits do not bind the declared calibration spectra")
    fit_path = inputs.bind(laws / "query-weights.npy", fit_meta.get("weights"))
    candidates = inputs.bind(calibration / "candidates.npz", None if outputs is None else outputs["candidates.npz"])
    fit = np.load(fit_path, mmap_mode="r", allow_pickle=False)
    with np.load(candidates, allow_pickle=False) as data:
        q, truth, source = (data[k] for k in ("qpos", "truth", "feature"))
        packed = data["bits"].view(np.uint64)
        indices = np.r_[0, np.flatnonzero(np.diff(q)) + 1, len(q)]
        raw = np.concatenate([packed_score(packed[a:b], fit[q[a]][None])[:, 0]
                              for a, b in zip(indices[:-1], indices[1:], strict=True)])
        if candidate_l2:
            raw *= candidate_scale(packed_nnz(packed))
    beta, audit = estimate(raw, q, source, truth)
    if manifest.get("fold_scope") is None and audit["competitive_queries"] != 352:
        raise ValueError("signed calibration lost competitive roles")
    return fit_meta, outputs, beta, audit, (raw, q, source, truth)


def fit_fold_source(calibration, laws, out):
    inputs = Inputs()
    info, _, beta, audit, _ = source_law(calibration, laws, inputs)
    if not info.get("fold_scope") or not info.get("candidate_l2"):
        raise ValueError("fold source coefficients require a signed complement V7 checkpoint")
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "format": "casmi.specworld.substructure-fold-source-v1", "fit": audit, "features": list(FEATURES),
        "coef": beta.tolist(), "fold_scope": info["fold_scope"], "checkpoint": info["checkpoint"],
        "inputs": inputs.digests,
    }
    receipt.write(out / "source.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}), flush=True)


def evaluate(calibration, laws, held, encoded, out, *, include_direct=True):
    started = time.perf_counter()
    inputs = Inputs()
    fit_meta, outputs, beta, audit, (raw, q, source, truth) = source_law(calibration, laws, inputs)
    held_meta = json.loads(inputs.bind(encoded / "encode.json").read_text())
    if fit_meta["checkpoint"] != held_meta["checkpoint"]:
        raise ValueError("source fit and outer query logits use different checkpoint weights")
    candidate_l2 = held_meta.get("candidate_l2", False)
    if fit_meta.get("candidate_l2", False) != candidate_l2:
        raise ValueError("source fit and outer scoring use different candidate laws")
    catalogue = FormulaCatalogue(inputs)
    stamp = receipt.file_identity(catalogue.store.path / "fp.npy")
    if stamp != json.loads((held / "prep.json").read_text())["whole_fp_stamp"]:
        raise ValueError("held catalogue fingerprint store changed")
    tape, index, weights = lookup_queries(held, encoded)
    analog_path = calibration / "direct.npy"
    direct = None
    if include_direct and outputs is not None and "direct.npy" in outputs:
        from scripts.neuralms.evaluate import open_panel
        from scripts.specworld.analog_stage1 import HeldAnalogs
        from scripts.specworld.evaluate_stage1 import DATA, load_roster
        from scripts.specworld.substructure_direct import Direct

        analog = np.load(inputs.bind(analog_path, outputs["direct.npy"]), allow_pickle=False) * DIRECT_SCALE
        if analog.shape != raw.shape:
            raise ValueError("direct calibration lacks one value per signed candidate")
        data = np.column_stack((source[:, 0], analog))
        pure_analog_coef, _ = estimate(raw, q, data, truth)
        joint_coef, _ = estimate(raw, q, np.column_stack((source, analog)), truth)
        panels = {}
        _, signed = load_roster(inputs, panels)
        panels.update({p: open_panel(DATA, p, inputs) for p in ACQUISITIONS})
        keys = {b["truth_key"] for bags in signed.values() for b in bags}
        direct = (Direct(HeldAnalogs(DATA, keys, panels, inputs), inputs), pure_analog_coef[-1], joint_coef)
    rows = scoring_rows(catalogue, tape, index, weights, SourceFeatures(inputs), beta, direct=direct,
                        candidate_l2=candidate_l2)
    rel = compare_recall(rows)
    pure_rows = rows.with_columns(*[pl.col("pure_" + k).alias(k) for k in ("r48", "r128", "rr")])
    pure = compare_recall(pure_rows)
    out.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(out / "queries.parquet")
    report = {"features": list(FEATURES), "coef": beta.tolist(), "fit": audit, "drawings": 8261601,
              "pure": pure, "source_adjusted": rel, "inverse_sha": CATALOGUE_SHA,
              "wall_s": time.perf_counter() - started, "inputs": inputs.digests}
    if candidate_l2:
        report["candidate_l2"] = True
    if direct is not None:
        report["direct_coef"] = float(direct[1] * DIRECT_SCALE)
        report["source_direct_coef"] = direct[2].tolist()
        report["direct_scale_for_fit"] = DIRECT_SCALE
        for name in ("plus_direct", "plus_source_direct"):
            report[name] = compare_recall(rows.with_columns(*[
                pl.col(f"{name}_{k}").alias(k) for k in ("r48", "r128", "rr")
            ]))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "encode", "evaluate", "fit-fold-source"))
    parser.add_argument("--direct", action="store_true", help="also prepare exact analog calibration scores")
    for key in ("calibration", "laws", "held", "encoded", "checkpoint", "out"):
        parser.add_argument("--" + key, required=key == "out", type=lambda s: check_unsealed(Path(s)))
    for key in ("fold-roles", "routes-path", "legacy"):
        parser.add_argument("--" + key, type=lambda s: check_unsealed(Path(s)))
    parser.add_argument("--hold-fold", type=int, choices=range(4))
    args = parser.parse_args()
    if args.stage == "prepare":
        fold = (args.fold_roles, args.routes_path, args.legacy, args.hold_fold)
        if any(field is not None for field in fold) and any(field is None for field in fold):
            parser.error("fold calibration needs --fold-roles, --hold-fold, --routes-path and --legacy")
        prepare(args.out, with_direct=args.direct, fold_roles=args.fold_roles, routes_path=args.routes_path,
                legacy=args.legacy, hold_fold=args.hold_fold)
    elif args.stage == "encode":
        import os

        import torch

        from casmi.cuda_graph import use_blocking_sync, use_expandable_segments

        use_expandable_segments()
        use_blocking_sync()
        if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("requires native BF16 GPU admission")
        encode(args.calibration, args.checkpoint, args.out)
    elif args.stage == "fit-fold-source":
        fit_fold_source(args.calibration, args.laws, args.out)
    else:
        evaluate(args.calibration, args.laws, args.held, args.encoded, args.out)
