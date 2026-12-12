"""Bind live V5 Writer, measured and upstream supervision on public development queries.

This is a judge-side measurement. The exclusion maps contain answer-derived decisions
and belong in training custody. Never send them or this module to blind inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.chem import morgan_cache, pack_morgan
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery.lineage_core import MANIFEST, ROOT, THRESHOLD, WRITER, check, nearest
from scripts.discovery.prepare_blind import OUT, RAW, REF, REF_PINS, REF_SHA, outside_copies
from scripts.discovery.writer_complement import REACH, SOURCES
from scripts.discovery.writer_offers import DATA, ORIGIN, Inputs, _signed
from scripts.discovery.writer_uniform import bind, input_order
from scripts.v33.masked_policy import alias_keys, population

ROLES = ORIGIN + "roles-fit/"
PACK = ROLES + "pack/"
MEMBERS = "tmp/omni_np_v4_20261125/corpus/members.parquet"
CORPUS = "tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet"
SCAFFOLDS = "tmp/e2s_20261109/scaffolds_487733202f37cf89.parquet"
SCAFFOLDS_SHA = "1521021fc04fdef8c20865cb998fcafa117b2c80eaf84dec76f3b09317ac13ad"


def population_views():
    q, cells = input_order()
    physical = population(DATA)
    check(physical["id"].equals(q["id"]) and physical["truth_key"].equals(q["truth_key"]), "owner order")
    check(len(alias_keys(physical)) == len(q), "unresolved panel alias")
    offers, _, _ = bind(WRITER, q)
    targets = q.select(pl.col("id").alias("molecule_id"), pl.col("truth_key").alias("metric_key"))
    issued = targets.join(
        offers, on=["molecule_id", "metric_key"], how="left", maintain_order="left", validate="1:1"
    )
    writer = issued["rank"].is_not_null().to_numpy()
    name = REACH + "edit_reach.parquet"
    edits = pl.read_parquet(checked(DATA / name, SOURCES[name]))
    merged = q.join(edits, on="uid", how="left", maintain_order="left", validate="1:1")
    c3 = cells["c3"]
    check(np.array_equal(merged["v32_post"].is_not_null().to_numpy(), c3), "incumbent support")
    miss = ~merged["v32_post"].fill_null(True).to_numpy()
    gains = miss & writer
    wb = merged["w_excl"].fill_null(False).to_numpy()
    e180 = (q["pool"] == "e180").to_numpy()
    check(
        (miss.sum(), gains.sum(), (gains & wb).sum(), (writer & c3).sum()) == (45, 32, 17, 204), "reach drift"
    )
    views = {
        "all": np.ones(len(q), bool),
        "members": ~c3,
        "masked": c3,
        "v32_reached": c3 & ~miss,
        "misses": miss,
        "gains": gains,
        "gains_v13_exclusive": gains & wb,
        "gains_other": gains & ~wb,
        "misses_e180": miss & e180,
        "misses_np": miss & ~e180,
        "gains_e180": gains & e180,
        "gains_np": gains & ~e180,
        "unrecovered": miss & ~writer,
    }
    return q, views


def summarize(views, metrics):
    return {
        name: {
            "n": int(view.sum()),
            **{
                metric: (
                    int(values[view].sum())
                    if values.dtype == bool
                    else round(float(np.median(values[view])), 5)
                )
                for metric, values in metrics.items()
            },
        }
        for name, view in views.items()
    }


def cached_bits(smiles):
    store = morgan_cache()
    resolved = smiles.to_frame().join(
        store.found(smiles), on="smiles", how="left", validate="m:1", maintain_order="left"
    )
    check(not resolved["row"].null_count(), "missing Morgan cache row")
    idx, _, off = store.arrays()
    rows = resolved["row"].to_numpy()
    output = np.empty((len(rows), 32), np.uint64)
    for lo in range(0, len(rows), 8192):
        output[lo : lo + 8192] = pack_morgan(idx, off, rows[lo : lo + 8192])
    return output


def base_inputs():
    inputs = Inputs()
    fit = inputs.record(ORIGIN + "fit/fit.json")
    spec = fit["inputs"]
    synth = inputs.record(ORIGIN + "synth/build.json", spec["synthetic_peaks"])
    analog = inputs.record(ORIGIN + "synth-analog/meta.json", spec["synthetic_analogs"])
    live = json.loads(checked(OUT / "manifest.json", MANIFEST).read_bytes())
    check(live["files"]["fit/best.pt"] == inputs.issue["checkpoint"], "Writer checkpoint")
    check(
        synth["pack_cohort_sha256"] == inputs.roles["cohort_sha256"] == analog["pack_cohort_sha256"],
        "synthetic binding",
    )
    recipe = spec["recipe"]
    check(
        recipe["init"] == recipe["parent_initializer"] == ""
        and recipe["heavy_synth_buckets"]
        and not recipe["lists"],
        "fit recipe",
    )
    return inputs, fit, synth, analog, live


def measured_copy_owners(inputs, teacher, molecules, removed):
    """The raw release already certified all writer training scans.

    Check the extra teacher-only rows independently in the global raw guard and
    on raw corpus peaks outside that library. Block whole owners for any hit.
    """
    signed = inputs.roles["inputs"]
    scans = pl.read_parquet(
        inputs.bind(PACK + "spectra.parquet", _signed(signed, "wpack2_p128_guarded/spectra.parquet")),
        columns=["spec_id"],
    )
    fit = np.load(inputs.bind(PACK + "s_role.npy", inputs.guard["overlays"]["s_role.npy"])) & 1
    original = scans["spec_id"].to_numpy()[fit != 0]
    teacher_rows = teacher.explode("spectra", empty_as_null=False)
    ids = teacher_rows["spectra"].to_numpy()
    check(
        len(original) == 1540203 and len(ids) == 1601698 and np.isin(original, ids).all(), "teacher coverage"
    )
    delta = ~np.isin(ids, original)
    rows = ids[delta]
    owner = teacher_rows["mol_id"].to_numpy()[delta]
    orig = np.load(checked(REF / "spec_orig_row.npy", REF_PINS["spec_orig_row"]))
    blocked = json.loads(checked(RAW / "references.json", REF_SHA).read_bytes())["global_rows"]
    outside = np.setdiff1d(rows, orig)
    matching = outside_copies(outside, rows, owner)
    extra = np.isin(rows, np.r_[orig[blocked], matching])
    removed_ids = molecules["mol_id"].to_numpy()[removed]
    return np.union1d(owner[extra], removed_ids), {
        "writer_copy_owners": int(removed.sum()),
        "teacher_additional_scans": len(rows),
        "outside_library": len(outside),
        "teacher_additional_copy_scans": int(extra.sum()),
        "teacher_additional_copy_owners": len(np.unique(owner[extra])),
    }


def touched(index, index_ok, n):
    check(index.shape[0] == len(index_ok) and index.max() < n and index.min() >= -1, "analog pointer")
    used = np.zeros(n + 1, bool)
    used[index[index_ok]] = True
    return used[:n]


def role_metrics(maxima, families):
    out = {}
    for name, values in maxima.items():
        out[name + "_median"] = values
        for t in (0.5, THRESHOLD, 0.7, 0.85, 1.0):
            out[f"{name}_ge{int(100 * t)}"] = values >= t
        out[name + "_murcko"] = families[name]
        out[name + "_series"] = (values >= THRESHOLD) | families[name]
    return out


def measured():
    check(not (ROOT / "measured.json").exists(), "set CASMI_LINEAGE_OUTPUT to a new output directory")
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    q, views = population_views()
    i, fit, synth, aug, live = base_inputs()
    signed = i.roles["inputs"]
    audit = i.record("tmp/path_ion_full_20261126/audit.json", synth["teacher"]["audit"])
    check(audit["fit_binding"]["members"] == _signed(signed, MEMBERS), "teacher role binding")
    all_t = pl.read_parquet(i.bind(MEMBERS, _signed(signed, MEMBERS)), columns=["mol_id", "spectra"])
    t_mask = all_t["spectra"].list.len().to_numpy() > 0
    teacher = all_t.filter(pl.Series(t_mask))
    check(len(teacher) == audit["fit_binding"]["inventory_owners"] == 240400, "teacher inventory")
    m = pl.read_parquet(i.bind(PACK + "molecules.parquet", i.guard["overlays"]["molecules.parquet"]))
    train = m["train"].to_numpy()
    check(train.sum() == fit["training_owner_count"] == 236189 and fit["best_step"] == 23000, "fit inventory")

    def source(name, parent, meta):
        return np.load(i.bind(parent + name, meta["outputs"][name]), mmap_mode="r")

    old = i.record(ROLES + "analog/meta.json", fit["inputs"]["analog"])
    prev = source("clean_lib.npy", ROLES + "analog/", old)
    clean = np.load(checked(OUT / "analog/clean_lib.npy", live["files"]["analog/clean_lib.npy"]["sha256"]))
    check((~clean | prev).all() and (~prev | train).all() and clean.sum() == 236182, "live donor custody")
    copy_owners, copy_audit = measured_copy_owners(i, teacher, m, prev & ~clean)
    synth_ok = source("ok.npy", ORIGIN + "synth/", synth)
    used = touched(source("train_nb.npy", ROLES + "analog/", old), train, len(m))
    lib = touched(source("lib_nb.npy", ORIGIN + "synth-analog/", aug), synth_ok, len(m))
    check((~(used | lib) | prev).all(), "unlicensed context")

    # Project by corpus mol_id. The teacher includes owners without a Writer row.
    corpus = pl.read_parquet(
        i.bind(CORPUS, _signed(signed, CORPUS)), columns=["mol_id", "key", "metric_key", "smiles"]
    )
    scaffolds = pl.read_parquet(checked(DATA / SCAFFOLDS, SCAFFOLDS_SHA))
    full = corpus.join(scaffolds, on=["mol_id", "key"], how="left", maintain_order="left", validate="1:1")
    check(
        np.array_equal(full["mol_id"].to_numpy(), np.arange(len(full))) and not full["scaffold"].null_count(),
        "missing measured scaffold",
    )
    mx, tx, qx = [a["mol_id"].to_numpy() for a in (m, teacher, q)]
    check(
        full[mx]["metric_key"].equals(m["key"]) and full[qx]["metric_key"].equals(q["truth_key"]),
        "owner alias",
    )
    own = np.zeros(len(full), bool)
    own[tx] = True
    check(own[mx[train]].all(), "measured owners outside teacher")
    target_keys = q["truth_key"].implode()
    aliases = (full["metric_key"].is_in(target_keys) | full["key"].is_in(target_keys)).to_numpy()
    check(not aliases[tx].any(), "upstream identity exposure")
    features = full[tx]
    bits = cached_bits(features["smiles"])
    qb = cached_bits(full[qx]["smiles"])
    t_pos = np.full(len(full), -1, np.int32)
    t_pos[tx] = np.arange(len(tx))
    roles = {"teacher": np.ones(len(tx), bool)}
    for name, mask in (("fit", train), ("fit_analog", used), ("sim_library", lib), ("live_bank", clean)):
        role = np.zeros(len(tx), bool)
        role[t_pos[mx[mask]]] = True
        roles[name] = role
    roles["teacher_extra"] = ~roles["fit"]
    check(all(r.any() for r in roles.values()), "missing role")
    maxima, near = nearest(qb, bits, np.array(list(roles.values())))
    qsc = full[qx]["scaffold"]
    tsc = features["scaffold"]
    family = {
        name: ((qsc != "") & qsc.is_in(tsc.filter(r).implode())).to_numpy() for name, r in roles.items()
    }
    same = ((tsc != "") & tsc.is_in(qsc.implode())).to_numpy()
    copies = np.isin(tx, copy_owners)
    strict = near | same | copies

    def to_writer(deny):
        return own[mx] & ~deny[t_pos[mx]]

    allowed_t = np.zeros(len(all_t), bool)
    allowed_t[t_mask] = ~strict
    masks = {
        "train": train & to_writer(strict),
        "teacher": allowed_t,
        "donor_near": clean & to_writer(near | copies),
        "donor_strict": clean & to_writer(strict),
    }
    check(
        not (masks["donor_strict"] & ~masks["train"]).any() and not aliases[mx[masks["train"]]].any(),
        "bad role map",
    )
    check(not np.isin(mx[masks["train"]], tx[strict]).any(), "retained blocked owner")
    path = ROOT / "measured.npz"
    # Keep only small ordered arrays and masks. Reuse the shared fingerprint
    # index for donor chemistry rather than saving a second chemistry store.
    np.savez_compressed(
        path,
        **masks,
        **{"t_" + k: v for k, v in zip(roles, maxima, strict=True)},
        **{"s_" + k: v for k, v in family.items()},
    )
    columns = role_metrics(dict(zip(roles, maxima, strict=True)), family)
    columns["acyclic"] = (qsc == "").to_numpy()
    report = {
        "writer": WRITER,
        "bundle": MANIFEST,
        "inputs": i.hashes,
        "scaffold": SCAFFOLDS_SHA,
        "source": receipt.file_digest(Path(__file__)),
        "arrays": receipt.file_digest(path),
        "copies": copy_audit,
        "input_count": {k: int(v.sum()) for k, v in roles.items()},
        "allowed": {k: int(v.sum()) for k, v in masks.items()},
        "teacher_veto": {"near": int(near.sum()), "scaffold": int(same.sum()), "copy": int(copies.sum())},
        "views": summarize(views, columns),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(ROOT / "measured.json", report)
    print(
        {key: report[key] for key in ("copies", "input_count", "allowed", "teacher_veto", "process")},
        flush=True,
    )
    print(report["views"]["gains"], flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    measured()
