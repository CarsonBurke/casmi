"""External, retrospective training-exposure audit of the fixed v13/v32 tapes.

This code can see the answers. Its rows are inadmissible as model features,
test-time masks, or per-owner routing signals.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.aligned.pack import key_ids
from casmi.eval.deltas import exact_roster
from casmi.eval.replay import require, roster
from casmi.eval.screen import anchors
from casmi.eval.transfer import checked
from casmi.oof_folds import resolve_ik14_to_skel
from casmi.usage import process
from scripts.posterior.domains import _design

DATA = Path("data")
OUT = DATA / "tmp/historical_exposure_20261211"
REACH = "data/tmp/reach_vs_order_20261211/"
WPACK = "data/aligned/wpack2/"
TRAIN = "data/tmp/toys_20261119/astra/challenge_f0_placement/cross_writer/scoring/"
V32 = "data/tmp/v32_full_run_20261211/"
BINDING = "data/eval_lists/v1/q_aprime_step15000/binding.json"
GRID = "data/tmp/v32_e_grid_20261211/arm_64L2_100pct_d16_nofrag/"
PINS = {
    "data/e2s/isomers/key.npy": "d204ca11b00ae1a9c3cc28bc83a15c5fffaa2189909c7d75df723ce31465fbab",
    "data/e2s/isomers/key_rows.npy": "cd28c334c66aaee5fda2f214fc7b3b32fee6853fecd2b747e1bf54a097952685",
    "data/e2s/isomers/ik14.npy": "d9d07a5bb8f6f3d26c253647f7ab7405618e12509df278008e81fbf2d8568741",
    "data/e2s/isomers/skel.npy": "286f135579d97c9acee6f7735cc25bbc9d5138616d467bd4bdb77b7bef0b9c02",
    "data/aligned/wpack2/prior_np.npy": "6610e4dc1a9392f7ddc590cd2560d216d2e6a5b608ade7678278083a44b972e0",
    "data/aligned/wpack2/prior_off.npy": "2c770066bf0ccaca931a37db1932d70035f0efdd295cae6e296f9b1e659e0297",
    "data/aligned/wpack2/prior_added.parquet": "a9bf308f99e6b454b5d27a36be8634e880ad5db20ba68c576d93ff35c8f1bfde",
    "data/tmp/writer_v5_v4_20261128/roles-fit/normalized_prior.npy": "39b008b186a2a44e062a4c1fe554ae9bdb778203b8d993c6a7fb44da936ad757",
    "data/tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet": "9e194dab95839da17b5dd011f35d22fc2cf996489b19d719cf7b31c77e0a5ca5",
    "data/eval_lists/v1/q_aprime_step15000/binding.json": "6489d1a0324f8ae07a56ccd216a94c5dcf3fd09e1b022516dfef7b0080a938f0",
    "data/tmp/pretrain_slates_20261211/owners_selected.parquet": "8436b1957b4d7c4dae7ef445e1841942d6b594fd4db44867cbb1456281683205",
    "data/tmp/v32_e_grid_20261211/arm_64L2_100pct_d16_nofrag/pretrain_report.json": "447ee39ccac3694406bcda01ad8efc0a9510e3de76533f090ad7d4ae294c826a",
    "data/tmp/v32_full_run_20261211/part5_v32_zeroshot_dropalt_export/v32_factorised_params_f010.json": "559f7d9160a07d771af5a833d1dd674e4e4c82f330369947f314b238a2d05ae4",
    "data/e2s/kgroups/members.parquet": "38898c656ccc5d1393f48a129c52beb09f94e606336e40bbf5bce540608a0d12",
    "data/library_open_v2/structures.parquet": "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc",
    "data/cache/forward_v6_libopen2_epoch_v2/scan_meta.parquet": "0bcdc3adac2a56300980ddc63fda84879ffccad49ed9ad7886603acba775b652",
    "data/tmp/dup_scan_audit_20261209/contradictory_train_ids.parquet": "a63beaee855fa943e7fefc223ac8ecb63a98a2227f8a2fd82401bb0da5e6adde",
    "data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet": "00a458e6b5dd45370370a02ee004f348113b92c6343782ad0bee2da7ab85ea49",
    "data/tmp/serving_matched_v29_20261210/panel_meta.json": "d1a5cdda0f3b83b916f07be5ee331d6ce3d8e358b6f04472f3ca9171a5d6f454",
    "runs/forward_v8/v8_heavy3cut_clean/config.json": "ce633a5d90433d3307957547da60bc1869b6fc1995de569bf24f8737bcd7c170",
    "data/tmp/v32_full_run_20261211/slates/extra_2148/panel_meta.json": "e0754f2353592130e537c710bf64d06b779296d26edb7a6c6359511d5e8d3243",
    "data/tmp/v32_full_run_20261211/slates/extra_2148/assembled_candidates.parquet": "c7aa5a08825b1ba23e06083ab625764965d9352aed707a8e2abee6616eca0da7",
    "data/tmp/toys_20261119/astra/challenge_f0_placement/cross_writer/scoring/training_draws.json": "56abc0c4627c12f4bbb6bd4ad101bce2a266847d4050d42e6a670e25346b6eea",
    "data/tmp/toys_20261119/astra/challenge_f0_placement/cross_writer/scoring/sampled_truths.parquet": "ed76a8b371b93a50a66cf6aa14c8d36ff2354e36d3491c4d2c1722d290fadd5b",
    "data/tmp/reach_vs_order_20261211/v13_rr.parquet": "997382adb689807d206d5c6a971bd63f16040c40977cdf5e4d167bac3aa645b5",
    "data/corpus/structures.parquet": "487733202f37cf89ad7abd87a7c412099667f231774ea04e5d59abd653775aab",
    "data/tmp/reach_vs_order_20261211/v13_slates.parquet": "d32a5a1b8f1f7f44a57e4150acd731ecda9466af4cacfbe96b42c920abb7a40f",
    "data/tmp/reach_vs_order_20261211/panel.parquet": "6acb7db99139e5f9200b355815ad34049c2a2025f18db1eb78febda11d14e6c6",
    "data/tmp/reach_vs_order_20261211/v32_rows.parquet": "d0e66bc4848222c3cf2f223e33f5c4597ed65a9316f49940b39351830d3ec8ee",
    "data/tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json": "6195be3350d09e12755e8d7b317d111873b0a8e9a69a6e4825752beb9e5d228b",
}


class Archive:
    """Hash only the inputs used, accepting extra references from one pinned manifest."""

    def __init__(self):
        self.read = {}
        self.binding = json.loads(checked(Path(BINDING), PINS[BINDING]).read_bytes())
        self.pins = self.binding["lineage"]["sha256"] | PINS
        self.read[BINDING] = self.pins[BINDING]

    def path(self, name):
        sha = self.pins[name]
        self.read[name] = sha
        return checked(Path(name), sha)

    def table(self, name, *cols):
        return pl.read_parquet(self.path(name), columns=list(cols))

    def array(self, name):
        return np.load(self.path(name), mmap_mode="r", allow_pickle=False)

    def metadata(self, name):
        return json.loads(self.path(name).read_bytes())


def align(panel, other, key, *columns):
    """Join with complete coverage and a unique right-hand side."""
    part = panel.select(key).join(
        other.select(key, *columns), on=key, how="left", maintain_order="left", validate="m:1"
    )
    require(part.height == len(panel) and not any(part.null_count().row(0)), f"missing {key}")
    return part.drop(key)


def alias_groups(panel, links, sparse=None):
    """Closure across raw, normalized and training scan keys. Keep every claimant of a shared alias."""
    groups = [{row[k] for k in ("key", "truth_key", "truth_ik14")} for row in panel.iter_rows(named=True)]
    edges = (
        pl.concat(links)
        .filter(
            pl.col("a").is_not_null()
            & pl.col("b").is_not_null()
            & (pl.col("a") != pl.col("b"))
            & (pl.col("a") != "")
            & (pl.col("b") != "")
        )
        .unique()
    )
    adjacency = defaultdict(set)
    for a, b in edges.iter_rows():
        adjacency[a].add(b)
        adjacency[b].add(a)
    if sparse is not None:
        # Query the sparse catalogue index only for the reachable component.
        # Alternate raw and normalized edges until closure on both sources.
        frontier = set().union(*groups)
        visited = set()
        a, b = sparse
        require(a.shape == b.shape, "catalogue alias order")
        while frontier:
            wanted = {k.encode() for k in frontier}
            for src, dst in ((a, b), (b, a)):
                for j, code in sparse_hits(src, wanted):
                    lhs, rhs = code.decode(), dst[j].decode()
                    if rhs:
                        adjacency[lhs].add(rhs)
                        adjacency[rhs].add(lhs)
            visited.update(frontier)
            frontier = set().union(*(adjacency[k] for k in frontier)) - visited
    owners = defaultdict(list)
    for i, group in enumerate(groups):
        queue = list(group)
        while queue:
            for b in adjacency.get(queue.pop(), ()):
                if b not in group:
                    group.add(b)
                    queue.append(b)
        for k in group:
            require(
                k and len(k) == 14 and k.isascii() and k.isalpha() and k.isupper(), "invalid molecule key"
            )
            owners[k].append(i)
    return owners


def pool_hits(owners, keys, n):
    counts = np.zeros(n, dtype=np.int64)
    for key in keys:
        for i in owners.get(key, ()):
            counts[i] += 1
    return counts


def sparse_hits(src, wanted):
    """Locations of the requested keys, with bounded auxiliary memory."""
    query = np.array(sorted(wanted), dtype=src.dtype)
    require(len(query) and len(np.unique(query)) == len(query), "key collision")
    for start in range(0, len(src), 1 << 19):
        block = src[start : start + (1 << 19)]
        idx = np.searchsorted(query, block).clip(max=len(query) - 1)
        for j in np.flatnonzero(block == query[idx]):
            yield start + int(j), block[j].item()


def prior_locations(owners, raw, norm):
    """Combine every prior row per answer, once per row even if several keys agree."""
    ids = key_ids(pl.Series(list(owners)))
    require(len(np.unique(ids)) == len(owners), "prior key collision")
    encoded = dict(zip(ids.tolist(), owners, strict=True))
    pairs = set()
    for row, code in sparse_hits(raw, encoded):
        pairs.update((i, row) for i in owners[encoded[code]])
    for row, value in sparse_hits(norm, {k.encode() for k in owners}):
        pairs.update((i, row) for i in owners[value.decode()])
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2).T


def expected_draws(total, natural, buckets, flags, probabilities, share):
    """Marginal expected visits per answer row under one 3k-step continuation.

    Only an expectation. Both historical worker streams may be correlated.
    The closed-form row probability uses the original mixture sampler.
    """
    require((total > 0).all() and (natural > 0).all(), "missing bucket")
    batch = np.array([192, 120, 64])
    p = (1 - share) / total[buckets] + share * flags / natural[buckets]
    return 3000 * (probabilities * batch)[buckets] * p


def writer(archive, panel, owners, out):
    """Auxiliary supervised targets. C2 counts are modelled. A′ counts are replayed."""
    keys = archive.array(WPACK + "prior_key.npy")
    norm = archive.array("data/tmp/writer_v5_v4_20261128/roles-fit/normalized_prior.npy")
    extra = archive.table(WPACK + "prior_added.parquet", "key", "set")
    require(
        len(norm) == 8378423
        and len(keys) == len(norm) + len(extra) == 8380876
        and np.array_equal(keys[len(norm) :], key_ids(extra["key"])),
        "wrong prior order",
    )
    is_eval = (extra["set"] == "eval").to_numpy()
    require(is_eval.sum() == 1599, "wrong appended pool")
    source = np.r_[np.zeros(len(norm), np.uint8), np.where(is_eval, 1, 2).astype(np.uint8)]
    i, rows = prior_locations(owners, keys, norm)
    n = len(panel)

    def count(w):
        return np.bincount(i, weights=w, minlength=n).astype(np.int64)

    out["c2_prior_rows"] = count(np.ones_like(rows))
    for code, name in enumerate(("corpus", "appended_eval", "appended_s1")):
        out[f"c2_{name}"] = count(source[rows] == code)
    old = archive.table(
        TRAIN + "sampled_truths.parquet",
        "qid",
        "key",
        "c2_scan",
        "c2_mirror",
        "c2_measured_member",
        "prior_added",
        "trunk_prior_draws",
        "trunk_synth_draws",
        "branch_prior_draws",
        "branch_synth_draws",
    )
    require(old.height == old["qid"].n_unique() == 2750, "legacy owner census")
    baseline = align(panel, old, "qid", *old.columns[1:])
    require(baseline["key"].equals(panel["truth_key"]), "raw checkpoint audit truth mismatch")
    for col in ("c2_scan", "c2_mirror", "c2_measured_member", "prior_added"):
        out[col] = baseline[col].to_numpy().astype(np.int64)
    schedule = archive.metadata(TRAIN + "training_draws.json")["steps"]
    require(
        [(s["start"], s["end"]) for s in schedule] == [(0, 12000), (12000, 15000)], "wrong A-prime cursor"
    )
    phase = archive.array("data/tmp/basin_20261119/a1/focus.npy")
    with np.load(archive.path(TRAIN + "training_draws.npz"), allow_pickle=False) as draws:
        eligible = draws["aprime_prior_eligible"]
        synth = draws["aprime_synth_eligible"]
        present = draws["c2_synth_eligible"]
        require(
            eligible.shape == synth.shape == present.shape == keys.shape
            and np.array_equal(archive.array("data/aligned/synth2/present.npy").any(1), present),
            "misaligned writer eligibility",
        )
        out["c2_synth_rows"] = count(present[rows])
        out["aprime_prior_rows"] = count(eligible[rows])
        out["aprime_synth_rows"] = count(eligible[rows] & synth[rows])
        for s in schedule:
            total = np.dot(s["bucket_draws"], [192, 120, 64])
            for route in ("prior", "synth"):
                col = f"{s['phase']}_{route}_draws"
                arr = draws[col]
                require(
                    arr.shape == keys.shape
                    and arr.sum() == total
                    and np.count_nonzero(arr)
                    == s[("synthetic" if route == "synth" else "prior") + "_distinct"],
                    f"wrong {col} history",
                )
                out[col] = count(arr[rows])
                out[col + "_raw"] = baseline[col].to_numpy()
                require(np.all(out[col] >= out[col + "_raw"]), f"lost direct hits in {col}")
                if col == "branch_synth_draws":
                    out["aprime_focus_draws"] = count(arr[rows] * np.isin(rows, phase))
                if route == "synth":
                    require(not np.any(arr[~synth]), "synthetic draw outside eligibility")
                require(not np.any(arr[~eligible]), "prior draw outside eligibility")
        # Dense equality flags prevent inferring an exclusion from the absence
        # of normalized keys. Remaining aliases are explicitly unknown.
        coverage = int(np.count_nonzero(norm))
    lengths = np.diff(archive.array(WPACK + "prior_off.npy"))
    b = np.searchsorted([56, 88, 162], lengths).astype(np.int8)
    np_flags = archive.array(WPACK + "prior_np.npy")
    require(len(b) == len(keys) == len(np_flags) and b.max() == 2, "bad c2 buckets")
    for route, valid in (("prior", np.ones_like(present)), ("synth", present)):
        total, natural = np.bincount(b[valid]), np.bincount(b[valid & np_flags])
        for stage, share in (("c0", 0.50), ("c2", 0.85)):
            p = expected_draws(
                total, natural, b[rows], np_flags[rows], np.array(schedule[0]["bucket_probability"]), share
            )
            out[f"{stage}_{route}_expected"] = np.bincount(i, weights=p * valid[rows], minlength=n)
    return {
        "normalized_prior_rows": coverage,
        "original_rows": len(norm),
        "unresolved_prior_rows": len(norm) - coverage,
        "appended": len(extra),
        "appended_eval": int(is_eval.sum()),
        "schedules": schedule,
    }


def crossfold(panel, owners, exposures, folds):
    """A positive crosses a held fold only if its training fold differs.

    The unfiltered count includes unavailable training answers. They can
    affect the channel classifier even if the rank loss skipped them.
    """
    context = np.zeros(len(panel), dtype=np.int64)
    positive = np.zeros_like(context)
    for keys, train_fold, present in exposures:
        for i in {i for k in keys for i in owners.get(k, ())}:
            if folds[i] != train_fold:
                context[i] += 1
                positive[i] += int(present)
    return context, positive


def part5(archive, panel, owners, v32, out):
    meta = archive.metadata(V32 + "slates/eval_1012_v13cond/panel_meta.json")
    extra = archive.metadata(V32 + "slates/extra_2148/panel_meta.json")
    receipt = archive.metadata(V32 + "part5_v32_zeroshot_dropalt_export/v32_factorised_params_f010.json")
    require(
        receipt["metadata"]["drop_alt_hyps"]
        and receipt["metadata"]["fit_splits"] == ["eval_1012_v13cond", "extra_2148"],
        "wrong OOF history",
    )
    ex = archive.table(
        V32 + "slates/extra_2148/assembled_candidates.parquet", "query_id", "is_true", "is_alt_precursor_hyp"
    ).rename({"query_id": "uid"})
    folds = np.array([meta["uid_to_fold"][u] for u in panel["uid"]], dtype=int)
    out["v32_panel_fold"] = folds
    require(set(folds) == set(range(5)), "v32 fold domain")
    held_families = set(meta["uid_to_family"].values())
    result = {}
    for group, tape, m in (("panel", v32, meta), ("extra", ex, extra)):
        hits = (
            tape.filter(pl.col("is_alt_precursor_hyp") == 0)
            .group_by("uid")
            .agg(present=(pl.col("is_true") == 1).any())
        )
        sources = []
        for uid, present in hits.iter_rows():
            family = m["uid_to_family"][uid]
            if group == "panel":
                fold = m["uid_to_fold"][uid]
            elif family in held_families:
                continue
            else:
                digest = hashlib.blake2b(str(family).encode(), digest_size=8).digest()
                fold = int.from_bytes(digest, "little") % 5
            keys = (m["truth_ik14_by_uid"][uid], m["truth_key_by_uid"][uid])
            sources.append((keys, fold, present))
        require(len(sources) == 1012 if group == "panel" else len(sources) > 0, "incomplete fit population")
        out[f"v32_{group}_crossfold"], out[f"v32_{group}_positive"] = crossfold(panel, owners, sources, folds)
        result[group] = {
            "meta": len(m["truth_key_by_uid"]),
            "after_drop_alt": len(hits),
            "after_family": len(sources),
            "positive": sum(bool(s[2]) for s in sources),
        }
    return result


def forward(archive, panel, owners, corpus, lib, out):
    """Covering sets only. An exact key filter can be applied before any skeleton filter."""
    members = archive.table("data/e2s/kgroups/members.parquet", "mol_id")
    kg = align(members, corpus, "mol_id", "key")
    out["v13_f0_pool"] = pool_hits(owners, kg["key"], len(panel))
    config = archive.metadata("runs/forward_v8/v8_heavy3cut_clean/config.json")
    summary = config["data_summary"]
    exclusion = summary["real_pool"]["oof_exclusion"]
    name = "data/tmp/serving_matched_v29_20261210/panel_meta.json"
    require(
        exclusion["exclude_eval_panel"].endswith(name) and exclusion["ik14_overlap"] == 0,
        "wrong Forward-v8 exclusion recipe",
    )
    block = set(archive.metadata(name)["truth_ik14_by_uid"].values())
    scans = archive.table("data/cache/forward_v6_libopen2_epoch_v2/scan_meta.parquet", "scan_id", "mol_id")
    bad = archive.table("data/tmp/dup_scan_audit_20261209/contradictory_train_ids.parquet", "scan_id")
    train = scans.join(bad, on="scan_id", how="anti").select("mol_id").unique()
    real = align(train, lib, "mol_id", "key")
    require(len(real) == config["fit_owners"] == 242552, "wrong Forward-v8 measured input pool")
    distill = archive.table("data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet", "ik14")
    block_keys = np.array(sorted(block), dtype="S14")
    alias_keys = np.array(sorted(owners), dtype="S14")
    dir_ = archive.path("data/e2s/isomers/skel.npy").parent
    ev, sk_real, sk_alias = resolve_ik14_to_skel(
        [block_keys, real["key"].to_numpy().astype("S14"), alias_keys], isomers_dir=dir_
    )
    nonzero = np.unique(ev[ev != 0])
    keep = ~real["key"].is_in(list(block)).to_numpy() & ~np.isin(sk_real, nonzero)
    require(int(keep.sum()) == exclusion["kept_owners"], "wrong Forward-v8 retained owner identities")
    blocked = block | {x.decode() for x in alias_keys[np.isin(sk_alias, nonzero)]}
    for k, keys in (("real", real["key"]), ("distill", distill["ik14"])):
        out[f"v32_{k}_before"] = pool_hits(owners, keys, len(panel))
        out[f"v32_{k}_upper"] = pool_hits(owners, keys.filter(~keys.is_in(list(block))), len(panel))
        out[f"v32_{k}_pool"] = pool_hits(owners, keys.filter(~keys.is_in(list(blocked))), len(panel))
    report = archive.metadata(GRID + "pretrain_report.json")
    pre = archive.table(
        "data/tmp/pretrain_slates_20261211/owners_selected.parquet", "mol_id", "key", "train_ik14s"
    )
    require(
        pre["mol_id"].n_unique() == pre.height == 27460
        and report["pretrain_filter"] == "all"
        and report["n_train_bags"] == 20176
        and "v8oof" in report["pretrain_pack"],
        "wrong E history",
    )
    out["v32_e_pool"] = pool_hits(owners, pre["key"], len(panel))
    out["v32_e_alias_pool"] = pool_hits(owners, pre["train_ik14s"].explode(empty_as_null=False), len(panel))
    return {
        "f0_superset": len(kg),
        "v8_real_superset": len(real),
        "v8_real_kept": exclusion["kept_owners"],
        "v8_distill_superset": len(distill),
        "v8_distill_kept": summary["distill_pool"]["n_distill_eligible_mols"],
        "v32_e_selected": len(pre),
        "v32_e_fit": report["n_train_bags"],
        "v32_e_val": report["n_val_bags"],
    }


def candidate_roles(archive, panel, v32, out):
    # Never classify a candidate as a supervised training example from this join.
    ids = panel.select("uid", "qid", "truth_key", "truth_ik14").with_row_index("i")
    proposed = v32.filter(pl.col("is_alt_precursor_hyp") == 0).join(ids, on="uid", validate="m:1")
    direct = pl.col("mk") == pl.col("truth_key")
    for k, predicate in (("db", pl.col("is_c3") == 0), ("hyp", pl.col("is_c3") == 1)):
        subset = proposed.filter(direct & predicate)
        out[f"v32_{k}_candidate"] = np.bincount(subset["i"].to_numpy(), minlength=len(panel))
    out["v32_db_alias"] = np.bincount(
        proposed.filter(direct & (pl.col("is_c3") == 0) & (pl.col("metric_key") != pl.col("truth_key")))[
            "i"
        ].to_numpy(),
        minlength=len(panel),
    )
    path = archive.path(REACH + "v13_slates.parquet")
    rows = (
        pl.scan_parquet(path)
        .filter(pl.col("variant") == "ship_raw")
        .select("qid", "mk", "ik14", "member", "written")
        .collect()
        .join(ids, on="qid", validate="m:1")
    )
    for k, predicate in (
        ("db", pl.col("member") & ~pl.col("written")),
        ("write", pl.col("written")),
        ("other", ~pl.col("written")),
    ):
        subset = rows.filter(direct & predicate)
        out[f"v13_{k}_candidate"] = np.bincount(subset["i"].to_numpy(), minlength=len(panel))
    out["v13_writer_only"] = (out["v13_write_candidate"] > 0) & (out["v13_other_candidate"] == 0)


def ledger(archive):
    original, cells = roster(DATA)
    q, _, keep = exact_roster(original, cells)
    frame, qids = _design(DATA, original, cells)
    src = archive.table(REACH + "panel.parquet", "uid", "qid", "key", "truth_key", "truth_ik14", "pool")
    panel = q.hstack(align(q, src, "uid", "qid", "key", "truth_ik14", "pool")).with_columns(
        merged_family=frame[qids]["family"]
    )
    require(
        np.array_equal(panel["qid"].to_numpy(), qids)
        and panel["qid"].n_unique() == 845
        and panel["merged_family"].n_unique() == 581,
        "W1 identities changed",
    )
    corpus = archive.table("data/corpus/structures.parquet", "mol_id", "key", "train_ik14s")
    lib = archive.table("data/library_open_v2/structures.parquet", "mol_id", "key", "train_ik14s")
    corrected = archive.table(
        "data/tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet",
        "key",
        "metric_key",
    )
    v32 = archive.table(
        REACH + "v32_rows.parquet", "uid", "mk", "metric_key", "is_alt_precursor_hyp", "is_c3", "is_true"
    )
    links = [
        rows.select(a="key", b="train_ik14s").explode("b", empty_as_null=False) for rows in (corpus, lib)
    ]
    sparse = archive.array("data/e2s/isomers/ik14.npy")[archive.array("data/e2s/isomers/key_rows.npy")]
    owners = alias_groups(
        panel,
        links + [corrected.select(a="key", b="metric_key"), v32.select(a="metric_key", b="mk")],
        (sparse, archive.array("data/e2s/isomers/key.npy")),
    )
    out = {"alias_count": pool_hits(owners, owners, len(panel))}
    info = {"alias_keys": len(owners), "shared_aliases": sum(len(x) > 1 for x in owners.values())}
    info["writer"] = writer(archive, panel, owners, out)
    measured = archive.table(WPACK + "molecules.parquet", "key", "train").filter("train")
    out["v13_measured_pool"] = pool_hits(owners, measured["key"], len(panel))
    info["upstream"] = forward(archive, panel, owners, corpus, lib, out)
    info["oof"] = part5(archive, panel, owners, v32, out)
    candidate_roles(archive, panel, v32, out)
    rr = {k: v[keep] for k, v in anchors(DATA, original).items()}
    extra = archive.table(REACH + "v13_rr.parquet", "qid", "rr_ship_oracle", "rr_ship_raw", "rr_nw_raw")
    audit = align(panel, extra, "qid", *extra.columns[1:])
    for k, reference in (("v13_oracle", "rr_ship_oracle"), ("v13_raw_window", "rr_ship_raw")):
        require(np.allclose(rr[k], audit[reference].to_numpy(), rtol=0, atol=1e-9), "v13 receipt differs")
    rr["v13_c2off_raw"] = audit["rr_nw_raw"].to_numpy()
    return panel.with_columns(**out, **rr), info


def main():
    archive = Archive()
    panel, inventory = ledger(archive)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "ledger.parquet"
    panel.write_parquet(path)
    report = {
        "inputs": archive.read,
        "inventory": inventory,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "usage": process(),
    }
    (OUT / "inventory.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "sha": report["sha256"],
                **report["usage"],
                "upstream": inventory["upstream"],
                "oof": inventory["oof"],
                "coverage": inventory["writer"]["normalized_prior_rows"],
            }
        )
    )


if __name__ == "__main__":
    main()
