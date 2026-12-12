"""Count eligible answers before any learned selection on registered raw v33 controls.

The two catalogues of eligible intervals are fixed before the answer roster
is opened. Outputs are aggregate counts. No checkpoint or score is computed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.retrieval.precursor_hypotheses import (
    DEFAULT_ALT_HYP_BUDGETS,
    OBSERVED_ION_POLICY,
    PRECURSOR_HYP_TYPES,
    PrecursorHypConfig,
    PrecursorHypothesis,
    _elem_filter_mask,
    generate_precursor_hypotheses,
)
from casmi.retrieval.spec2fp_window import compute_dynamic_stage1_k
from casmi.usage import process

BUILD = "a8aca4d06680d263ca3a6a9a546565c1c13a194e94e50ed34eb5eb54686734a4"
DIAGNOSTIC_PPM = (50, 100)
Spans = tuple[tuple[int, int], ...]


def merge(intervals) -> Spans:
    """Union in original DB row coordinates, preserving holes left by exclusions."""
    spans = []
    for start, stop in sorted(intervals):
        if start >= stop:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(stop, spans[-1][1]))
        else:
            spans.append((start, stop))
    return tuple(spans)


def size(spans: Spans) -> int:
    return sum(stop - start for start, stop in spans)


def contains_any(spans: Spans, rows) -> bool:
    return any(lo <= row < hi for lo, hi in spans for row in rows)


def db_spans(store, banned: np.ndarray, hyp: PrecursorHypothesis, ppm: float = 20.0) -> Spans:
    """The declared and alternate retrieval filters with zero pinned offset."""
    nm = hyp.neutral_mass
    radius = max(0.004, nm * ppm * 1e-6)
    lo = int(store.group_mass.searchsorted(nm - radius))
    hi = int(store.group_mass.searchsorted(nm + radius, side="right"))
    if hi <= lo:
        return ()
    if hyp.elem_filter:
        keep = _elem_filter_mask(store.group_formula[lo:hi], hyp.elem_filter)
        # Only visit edges of eligible formula runs, then split at deleted rows.
        bounds = np.flatnonzero(np.diff(keep, prepend=False, append=False))
        offsets = store.group_off[lo + bounds].reshape(-1, 2).tolist()
    else:
        offsets = [(int(store.group_off[lo]), int(store.group_off[hi]))]
    spans = []
    for start, stop in offsets:
        a, b = banned.searchsorted((start, stop))
        for row in banned[a:b].tolist():
            if row > start:
                spans.append((start, row))
            start = row + 1
        if start < stop:
            spans.append((start, stop))
    return tuple(spans)


@dataclass(frozen=True)
class Window:
    kind: str
    db: Spans
    missing: tuple[str, ...]
    refs: tuple[str, ...]

    @property
    def slots(self) -> int:
        n = size(self.db)
        k = compute_dynamic_stage1_k(n) if self.kind == "declared" else DEFAULT_ALT_HYP_BUDGETS[self.kind]
        return min(k, n)


@dataclass(frozen=True)
class Pair:
    uid: str
    multi_carrier: bool
    old: tuple[Window, ...]
    ion: tuple[Window, ...]
    wider_declared: tuple[tuple[Spans, ...], ...] = ()
    per_scan: Spans = ()
    other_carriers: Spans = ()


def carrier_windows(scans, store, banned, declared: PrecursorHypothesis) -> tuple[Spans, Spans]:
    """Physical diagnostic only. The observed carrier and alternate assignments stay separate."""
    from casmi.chem import TEST_ADDUCTS, parse_adduct

    own, other = [], []
    for name, mz in sorted({(s.adduct, s.precursor_mz) for s in scans if s.precursor_mz is not None}):
        observed = parse_adduct(name)
        require(observed is not None, "unrecognized observation")
        for label in sorted(set(TEST_ADDUCTS) | {name}):
            carrier = parse_adduct(label)
            if carrier.mode != observed.mode:
                continue
            mass = carrier.neutral_mass(mz)
            if mass > 1.0:
                slot = own if label == name else other
                slot.extend(db_spans(store, banned, replace(declared, neutral_mass=mass)))
    return merge(own), merge(other)


def windows(bag, store, banned, curated, lib, hidden) -> Pair:
    from casmi.v32.retrieval import bag_to_reflib_scans

    can_reference = bool(bag_to_reflib_scans(bag))
    shared = {}

    def query(h):
        if h not in shared:
            missing, refs = (), ()
            if h.hyp_type in ("declared", "na_h_swap", "radical_M"):
                missing = tuple(
                    r["smiles"] for r in curated.query_missing_by_mass(h.neutral_mass) if r["smiles"]
                )
            if can_reference:
                refs = tuple(
                    lib.smiles(int(lib.mk_mol[i]))
                    for i in lib.keys_near_mass(h.neutral_mass, ppm=10.0).tolist()
                    if i not in hidden
                )
            shared[h] = Window(h.hyp_type, db_spans(store, banned, h), missing, refs)
        return shared[h]

    def issue(policy):
        hyps = generate_precursor_hypotheses(
            neutral_mass=bag.neutral_mass,
            precursor_mz=bag.precursor_mz,
            adduct=bag.adduct,
            neutral_mass_clusters=bag.neutral_mass_clusters or (),
            cfg=PrecursorHypConfig(precursor_physics=policy),
        )
        require(bag.neutral_mass is not None and hyps and not hyps[0].is_alt, "missing declared mass")
        return tuple(map(query, hyps))

    old, ion = issue(None), issue(OBSERVED_ION_POLICY)

    def declared(arm):
        return tuple(w for w in arm if w.kind == "declared")

    require(declared(old) == declared(ion), "changed declared window")
    wider = tuple(
        tuple(db_spans(store, banned, h, ppm) for h in shared if not h.is_alt) for ppm in DIAGNOSTIC_PPM
    )
    per_scan, other = carrier_windows(bag.scans, store, banned, next(h for h in shared if not h.is_alt))
    return Pair(bag.molecule_id, len({s.adduct for s in bag.scans}) > 1, old, ion, wider, per_scan, other)


def issue_registered():
    from casmi.e2s.isomers import IsomerStore
    from casmi.retrieval.reflib_v2 import Reflib
    from casmi.v32.retrieval import CuratedCatalogue
    from scripts.kaggle import run_v33_serve as runner
    from scripts.v33.masked_policy import DATASET, ROOT, verify_representatives
    from scripts.v33.masked_replay import PINS, N, command

    cli, ids = command(DATASET / "joint_v33.pt", ROOT)
    args = runner.build_parser().parse_args(cli)
    runner._require_masked_assets(args)
    require(
        args.pin_ppm_cal
        and args.ppm_tol == 20
        and args.max_db_candidates == 256
        and args.max_candidates == 608,
        "unexpected serving geometry",
    )
    expected = runner.catalogue_input_hashes(
        args.test_parquet,
        args.reference_exclusions,
        args.isomers_index_dir,
        args.curated_prior,
        args.curated_missing,
        args.reflib_v2,
    )
    masks, dig = runner._read_catalogue_exclusions(args.catalogue_exclusions, expected)
    require(dig == PINS["catalogue_exclusions_sha256"], "unexpected catalogue")
    store = IsomerStore(args.isomers_index_dir, unmasked=True)
    require(store.meta["build"] == BUILD, "changed isomer index")
    banned = masks["isomer_rows"]
    verify_representatives(store.ident, store.key_rows, banned)
    curated = CuratedCatalogue.load(
        args.curated_prior,
        args.curated_missing,
        exclude_prior_rows=masks["curated_prior_rows"],
        exclude_missing_rows=masks["curated_missing_rows"],
    )
    bags = runner.load_test_bags(args.test_parquet)
    require(len(ids) == N and [b.molecule_id for b in bags] == ids, "wrong raw roster")
    lib = Reflib(args.reflib_v2)
    refs = runner._read_exclusions(
        args.reference_exclusions,
        ids,
        len(lib.spec_mol),
        expected_sha256=PINS["exclusions_sha256"],
        require_global=True,
    )
    require(all(refs[k] is refs[ids[0]] for k in ids), "different reference policies")
    hidden = set(lib.hidden_keys(refs[ids[0]]).tolist())
    return store, tuple(windows(bag, store, banned, curated, lib, hidden) for bag in bags), banned


def db_union(arm) -> Spans:
    return merge(span for w in arm for span in w.db)


def skeleton_candidates(skel, spans: Spans, wanted: int) -> list[int]:
    """Prefilter on the heavy-atom skeleton across *all* eligible formulae."""
    require(wanted != 0, "unresolved truth skeleton")
    return [lo + i for lo, hi in spans for i in np.flatnonzero(skel[lo:hi] == wanted).tolist()]


def count_pair(pair: Pair, rows: set[int], drawings: set[str]) -> dict[str, int]:
    """rows and drawings contain only exact key matches to this answer."""
    unions = [db_union(arm) for arm in (pair.old, pair.ion)]
    both = size(merge(unions[0] + unions[1]))
    out = dict(
        questions=1,
        unique_added=both - size(unions[0]),
        unique_removed=both - size(unions[1]),
    )
    for prefix, arm, spans in zip(("old", "ion"), (pair.old, pair.ion), unions, strict=True):
        origins = {"db": set(), "missing": set(), "refs": set()}
        for w in arm:
            if contains_any(w.db, rows):
                origins["db"].add(w.kind)
            if drawings.intersection(w.missing):
                origins["missing"].add(w.kind)
            if drawings.intersection(w.refs):
                origins["refs"].add(w.kind)
        channels = set.union(*origins.values())
        slots = sum(w.slots for w in arm)
        missing = sum(len(w.missing) for w in arm)
        refs = len({s for w in arm for s in w.refs})
        out.update(
            {
                f"{prefix}_eligible": int(bool(channels)),
                f"{prefix}_alt_only": int(bool(channels) and "declared" not in channels),
                f"{prefix}_visits": sum(size(w.db) for w in arm),
                f"{prefix}_unique": size(spans),
                f"{prefix}_slots": slots,
                f"{prefix}_alt_slots": sum(w.slots for w in arm if w.kind != "declared"),
                f"{prefix}_missing_visits": missing,
                f"{prefix}_refs_drawings": refs,
                f"{prefix}_over_cap_bound": int(slots + missing + refs > 608),
            }
        )
        for origin, kinds in origins.items():
            out[f"{prefix}_{origin}"] = int(bool(kinds))
        for kind in PRECURSOR_HYP_TYPES:
            out[f"{prefix}_{kind}"] = int(kind in channels)
            if kind != "declared":
                out[f"{prefix}_{kind}_without_declared"] = int(
                    kind in channels and "declared" not in channels
                )
            out[f"{prefix}_{kind}_visits"] = sum(size(w.db) for w in arm if w.kind == kind)
            out[f"{prefix}_{kind}_slots"] = sum(w.slots for w in arm if w.kind == kind)
    require(out["old_declared"] == out["ion_declared"], "declared support changed")
    out.update(
        gained=int(out["ion_eligible"] > out["old_eligible"]),
        lost=int(out["ion_eligible"] < out["old_eligible"]),
        more_unique=int(out["unique_added"] > 0),
        more_slots=int(out["ion_slots"] > out["old_slots"]),
    )
    return out


def residual(store, pairs, banned, wanted, panel, fields):
    """Separate out-of-window members from those absent from the visible isomer index."""
    from scripts.v33.masked_policy import skeleton_candidates as index_candidates

    missing_declared = (~panel["masked_c3"] & (fields["old_declared"] == 0)).to_numpy()
    answer_index = np.flatnonzero(missing_declared)
    candidates = index_candidates(store.skel, wanted[answer_index])
    candidates = candidates[~np.isin(candidates, banned)]
    keys = store.metric_keys(candidates, workers=grant())
    require((keys != b"").all(), "unresolved residual key")
    result = {"index_hits": 0, "misses_in_index": 0, "misses_not_in_index": 0}
    result.update(
        per_scan_added=0, other_carriers_added=0, per_scan_rescues=0, other_carriers_rescues=0, outside_100=0
    )
    for p in pairs:
        current = db_union(p.ion)
        observed = merge(current + p.per_scan)
        result["per_scan_added"] += size(observed) - size(current)
        result["other_carriers_added"] += size(merge(observed + p.other_carriers)) - size(observed)
    for j, ppm in enumerate(DIAGNOSTIC_PPM):
        result[f"visits_{ppm}"] = sum(size(s) for p in pairs for s in p.wider_declared[j])
        result[f"rescues_{ppm}"] = 0
    for i in answer_index.tolist():
        truth = panel["truth_key"][i].encode("ascii")
        rows = candidates[keys == truth]
        result["index_hits"] += int(bool(len(rows)))
        # Cross-check the in-window lookup independently by full-store skeleton.
        found = contains_any(db_union(pairs[i].old), rows)
        require(found == bool(fields["old_db"][i]), "different exact DB support under inverse lookup")
        if fields["old_eligible"][i]:
            continue
        result["misses_in_index" if len(rows) else "misses_not_in_index"] += 1
        for ppm, windows in zip(DIAGNOSTIC_PPM, pairs[i].wider_declared, strict=True):
            result[f"rescues_{ppm}"] += int(any(contains_any(w, rows) for w in windows))
        own = contains_any(pairs[i].per_scan, rows)
        other = contains_any(pairs[i].other_carriers, rows)
        result["per_scan_rescues"] += int(own)
        result["other_carriers_rescues"] += int(other and not own)
        result["outside_100"] += int(
            (own or other) and not any(contains_any(w, rows) for w in pairs[i].wider_declared[-1])
        )
    return result


def adjudicate(store, pairs, banned):
    from casmi.chem import metric_keys
    from casmi.eval.screen import ANCHOR_SHA
    from casmi.eval.transfer import checked
    from casmi.structure.digests import skeletons
    from scripts.v33.masked_policy import population

    data = Path("data")
    panel = population(data)
    # Join only previously published rank-one indicators for declared controls.
    keys = ["uid", "truth_key", "family"]
    history = pl.read_parquet(
        checked(data / "tmp/reach_vs_order_20261211/per_query.parquet", ANCHOR_SHA),
        columns=keys + ["rr_ship_raw", "v32_rr"],
    )
    panel = panel.join(history, on=keys, validate="1:1").sort("id")
    require([p.uid for p in pairs] == panel["id"].to_list(), "wrong judge roster")
    wanted = skeletons(panel["smiles"].to_list(), workers=grant())
    near = [
        skeleton_candidates(store.skel, db_union(p.old + p.ion), sk)
        for p, sk in zip(pairs, wanted, strict=True)
    ]
    indices = np.array(sorted({r for answer in near for r in answer}), dtype=np.int64)
    db_keys = store.metric_keys(indices, workers=grant())
    require((db_keys != b"").all(), "unkeyed DB skeleton match")
    by_row = dict(zip(indices.tolist(), db_keys.tolist(), strict=True))
    literals = sorted({s for p in pairs for w in p.old + p.ion for s in w.missing + w.refs})
    by_literal = dict(zip(literals, metric_keys(literals, workers=grant()).tolist(), strict=True))
    counts = []
    for p, key, candidates in zip(pairs, panel["truth_key"], near, strict=True):
        truth = key.encode("ascii")
        rows = {r for r in candidates if by_row[r] == truth}
        drawings = {s for w in p.old + p.ion for s in w.refs + w.missing if by_literal[s] == truth}
        counts.append(count_pair(p, rows, drawings))
    fields = pl.DataFrame(counts)
    c3 = panel["masked_c3"]
    require(
        fields.filter(c3)["ion_eligible"].sum() == fields.filter(c3)["old_eligible"].sum() == 0, "C3 leakage"
    )
    require(
        fields.filter(panel["v13_cls"] == "C2").select("old_refs", "ion_refs").to_numpy().sum() == 0,
        "C2 reference leakage",
    )
    declared = fields["old_declared"] == 1
    groups = {
        **{cls: panel["v13_cls"] == cls for cls in ("C1", "C2", "C3")},
        **{f"pool/{pool}": panel["pool"] == pool for pool in sorted(panel["pool"].unique())},
        **{f"members/{pool}": ~c3 & (panel["pool"] == pool) for pool in sorted(panel["pool"].unique())},
        "multi_carrier": pl.Series([p.multi_carrier for p in pairs]),
        "declared": declared,
        "declared_v13_raw_window_win": declared & (panel["rr_ship_raw"] == 1),
        "declared_v32_win": declared & (panel["v32_rr"] == 1),
        "declared_absent_members": ~c3 & ~declared,
    }
    core = [
        "questions",
        "old_declared",
        "old_eligible",
        "ion_eligible",
        "gained",
        "lost",
        "more_unique",
        "unique_added",
        "more_slots",
        "old_alt_slots",
        "ion_alt_slots",
        "old_db",
        "ion_db",
        "ion_missing",
        "ion_refs",
    ]
    return {
        "scope": "preselection only",
        "allow_promotion": False,
        "all": fields.sum().row(0, named=True),
        "declared_miss_audit": residual(store, pairs, banned, wanted, panel, fields),
        "core": core,
        "groups": {k: fields.filter(mask).select(core).sum().row(0) for k, mask in groups.items()},
        "checked_db_rows": len(indices),
        "checked_drawings": len(literals),
        "unresolved_drawings": sum(not key for key in by_literal.values()),
    }


if __name__ == "__main__":
    results = adjudicate(*issue_registered())
    print(json.dumps({**results, "usage": process()}))
