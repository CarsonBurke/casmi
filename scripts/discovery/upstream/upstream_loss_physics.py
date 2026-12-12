"""Observed precursor support in the v33 development policy, before any learned selection.

Exposure to labels is confined to the external judge. A catalogue window hit is
necessary for the corresponding retrieval route, insufficient for retaining a key.
"""

from __future__ import annotations

import json
import math
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import formula_mass, formula_vector, parse_formula
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval.precursor_hypotheses import (
    PrecursorHypothesis,
    _elem_filter_mask,
    generate_precursor_hypotheses,
)
from casmi.retrieval.spec2fp_window import compute_dynamic_stage1_k
from casmi.structure.digests import skeletons
from casmi.usage import process
from casmi.v32.input import (
    bag_to_serve_scans,
    group_rows_to_bags,
    neutral_mass_from_precursor,
)
from scripts.v33.masked_policy import DATASET, hits, opaque, skeleton_candidates
from scripts.v33.masked_replay import INPUTS, PINS


def matches(mass: float, center: float | None, ppm: int = 20, floor: float = 0.004) -> bool:
    if center is None or not (math.isfinite(center) and center > 1):
        return False
    dm = max(floor, center * ppm * 1e-6)
    return center - dm <= mass <= center + dm


@dataclass(frozen=True)
class Target:
    """All physical catalogue forms of this canonical key, including charged aliases."""

    db: list[tuple[float, np.ndarray]]
    curated: list[float]

    def eligible(self, h: PrecursorHypothesis, ppm: int = 20) -> bool:
        if any(
            matches(mass, h.neutral_mass, ppm) and _elem_filter_mask(vec[None, :], h.elem_filter)[0]
            for mass, vec in self.db
        ):
            return True
        # The charge-corrected curated fallback does not inject isotope hypotheses.
        return h.hyp_type in {"declared", "radical_M", "na_h_swap"} and any(
            matches(mass, h.neutral_mass, ppm, 0.005) for mass in self.curated
        )


def inventory(index, owners, mask):
    """Find exact matches across all formula groups using the store's skeleton invariant."""
    wanted = skeletons(owners["smiles"].to_list(), workers=grant(), extend=False)
    near = skeleton_candidates(index.skel, wanted)
    direct = hits(index.ik14, {x.encode() for x in owners["truth_key"]})
    rows = np.union1d(near, direct)
    keys = index.metric_keys(rows, workers=grant())
    require((keys != b"").all(), "unresolved catalogue identity")
    banned = np.asarray(mask["isomer_rows"], dtype=np.int64)
    eligible = ~np.isin(rows, banned)
    db = defaultdict(list)
    visible = set()
    for key, group, keep in zip(keys, index.group_of(rows), eligible, strict=True):
        k = key.decode()
        db[k].append((float(index.group_mass[group]), index.group_formula[group]))
        if keep:
            visible.add(k)
    path = checked(DATASET / "curated_missing_structures_v2.parquet", mask["sha256"]["curated_missing"])
    missing = (
        pl.scan_parquet(path)
        .with_row_index("ordinal")
        .select("ordinal", "metric_key", "exact_mass", "charge", "charge_adj_mass")
        .filter(pl.col("metric_key").is_in(owners["truth_key"].implode()))
        .collect()
    )
    curated = defaultdict(list)
    for row, key, m, ch, adj in missing.iter_rows():
        curated[key].append(m)
        if ch:
            require(adj is not None and adj > 0, "missing charge adjustment")
            curated[key].append(adj)
        if row not in mask["curated_missing_rows"]:
            visible.add(key)
    print("Catalogue candidates", len(rows), process(), flush=True)
    return {k: Target(db[k], curated[k]) for k in owners["truth_key"]}, visible


def window(index, centers, ppm: int, banned: np.ndarray) -> tuple[int, int]:
    """Count physical rows in the union after numeric deletions, before any top-K."""
    groups = set()
    budget = 0
    for h in centers:
        m = h.neutral_mass
        dm = max(0.004, m * ppm * 1e-6)
        start, stop = np.searchsorted(index.group_mass, [m - dm, np.nextafter(m + dm, np.inf)])
        gl = np.flatnonzero(_elem_filter_mask(index.group_formula[start:stop], h.elem_filter)) + start
        if not gl.size:
            continue
        sizes = np.diff(index.group_off[start : stop + 1]).astype(np.int64)
        sizes -= np.diff(np.searchsorted(banned, index.group_off[start : stop + 1]))
        n = int(sizes[gl - start].sum())
        groups.update(gl.tolist())
        budget += min(n, h.max_candidates if h.is_alt else compute_dynamic_stage1_k(n))
    if not groups:
        return 0, 0
    g = np.array(sorted(groups))
    left, right = index.group_off[g], index.group_off[g + 1]
    removed = np.searchsorted(banned, right) - np.searchsorted(banned, left)
    return int((right - left - removed).sum()), budget


def raw_owners(panel, data, scratch):
    """Use exactly the signed 845. Reconstruct spectra only for the 109 additional owners."""
    core = panel.filter(pl.col("cell") != "extra")
    more = panel.filter((pl.col("cell") == "extra") & ~pl.col("repeated"))
    raw = pl.read_parquet(checked(INPUTS / "test.parquet", PINS["test_sha256"]))
    uid = {opaque(u): q for u, q in core.select("uid", "qid").iter_rows()}
    require(set(raw["molecule_id"]) == set(uid), "wrong raw roster")
    from scripts.kaggle.run_v33_gate2_replay import _write_raw_test_parquet

    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "extra.parquet"
        _write_raw_test_parquet([(u, "extra") for u in more["uid"]], data.parent, path)
        extra = pl.read_parquet(path)
    uid.update(more.select("uid", "qid").iter_rows())
    by_q = defaultdict(list)
    for frame in (raw, extra):
        for row in frame.iter_rows(named=True):
            by_q[uid[row["molecule_id"]]].append(row)
    require(len(by_q) == 954, "missing unique raw acquisitions")
    return by_q


def hypotheses(bag):
    return generate_precursor_hypotheses(
        neutral_mass=bag.neutral_mass,
        precursor_mz=bag.precursor_mz,
        adduct=bag.adduct,
        neutral_mass_clusters=bag.neutral_mass_clusters,
    )


def packed_evidence(bag, mass: float, packer):
    """Selection in the actual packer. This acts *after* retrieval."""
    from casmi.v33.scan_fusion import scan_evidence, select_scans

    scans = bag_to_serve_scans(bag)
    spectra, (ids,), _, _ = packer.pack_chunk([scans], max_scans_per_bag=max(1, len(scans)))
    first = ids[:4]
    chosen = ids[select_scans(scan_evidence(spectra, ids), 4, primary=0)] if len(ids) > 4 else first

    def channels(indices):
        ad = set()
        ok = False
        for i in indices:
            a = packer.adduct_vocab[spectra.adduct_id[i]]
            ad.add(a)
            ok |= matches(mass, neutral_mass_from_precursor(float(spectra.precursor_mz[i]), a))
        return ad, ok

    full_ad, full_ok = channels(ids)
    first_ad, first_ok = channels(first)
    cover_ad, cover_ok = channels(chosen)
    return {
        "packed_scans": len(ids),
        "over_four": len(ids) > 4,
        "coverage_changes": not np.array_equal(first, chosen),
        "first_lost_channel": bool(full_ad - first_ad),
        "coverage_lost_channel": bool(full_ad - cover_ad),
        "first_lost_support": full_ok and not first_ok,
        "coverage_lost_support": full_ok and not cover_ok,
    }


def audit_owner(owner, rows, target, index, banned, packer):
    (bag,) = group_rows_to_bags(rows)
    hyps = hypotheses(bag)
    declared = [h for h in hyps if not h.is_alt]
    alts = [h for h in hyps if h.is_alt]
    counts = parse_formula(owner["formula"])
    mass = formula_mass(counts)
    vec = formula_vector(counts)
    f = Target([(mass, vec)], [])
    dec = any(f.eligible(h) for h in declared)
    alt = [h.hyp_type for h in alts if f.eligible(h)]
    any_scan = any(matches(mass, neutral_mass_from_precursor(s.precursor_mz, s.adduct)) for s in bag.scans)
    primary = matches(mass, neutral_mass_from_precursor(bag.precursor_mz, bag.adduct))
    rounded = [{**r, "precursor_mz": round(r["precursor_mz"], 4)} for r in rows]
    h4 = hypotheses(group_rows_to_bags(rounded)[0]) if rounded != rows else hyps
    dec4 = any(f.eligible(h) for h in h4 if not h.is_alt)
    key = any(target.eligible(h) for h in declared)
    alt_keys = [h.hyp_type for h in alts if target.eligible(h)]
    n20, budget = window(index, declared, 20, banned)
    n_alt, _ = window(index, alts, 20, banned)
    return {
        "qid": owner["qid"],
        "instrument": bag.instrument,
        "primary_adduct": bag.adduct,
        "n_raw": len(rows),
        "n_clean": len(bag.scans),
        "multiscan": len(bag.scans) > 1,
        "multiadduct": len({s.adduct for s in bag.scans}) > 1,
        "multicluster": len(declared) > 1,
        "mass_delta_ppm": min((abs(h.neutral_mass / mass - 1) * 1e6 for h in declared), default=None),
        "charged": "+" in owner["formula"] or "-" in owner["formula"],
        "db_inventory": bool(target.db),
        "curated_inventory": bool(target.curated),
        "catalogue": bool(target.db or target.curated),
        "db_formula_inventory": bool(index.groups_of(vec)[0] >= 0),
        "declared_formula": dec,
        "alt_formula": bool(alt),
        "alt_types": ",".join(alt),
        "primary_only_formula": primary,
        "all_scan_formula": any_scan,
        "cluster_rescue": dec and not primary,
        "cluster_loss": any_scan and not dec,
        "round4_changes": dec4 != dec,
        "round4_rescue": dec4 and not dec,
        "plain10_formula": any(matches(mass, h.neutral_mass, 10, 0.0) for h in declared),
        "plain20_formula": any(matches(mass, h.neutral_mass, 20, 0.0) for h in declared),
        "broad50_formula": any(f.eligible(h, 50) for h in declared),
        "broad100_formula": any(f.eligible(h, 100) for h in declared),
        "declared_key": key,
        "alt_key": bool(alt_keys),
        "alt_key_types": ",".join(alt_keys),
        "broad50_key": any(target.eligible(h, 50) for h in declared),
        "broad100_key": any(target.eligible(h, 100) for h in declared),
        "rows20": n20,
        "rows50": window(index, declared, 50, banned)[0],
        "rows100": window(index, declared, 100, banned)[0],
        "rows_alt": n_alt,
        "budget": budget,
        "cap_active": n20 > budget,
        **packed_evidence(bag, mass, packer),
    }


def physical_support(panel: pl.DataFrame, data: Path, scratch: Path) -> pl.DataFrame:
    from casmi.v33.serve_pipeline import ServeSpectraPacker

    owners = panel.sort("repeated", "cell").unique("qid", keep="first").sort("qid")
    mask = json.loads(checked(INPUTS / "catalogue.json", PINS["catalogue_exclusions_sha256"]).read_bytes())
    index_dir = data / "e2s/isomers"
    for name in ("ik14", "group_mass", "group_off", "key_rows", "key"):
        path = index_dir / (name + ".npy")
        checked(path, mask["sha256"]["isomers/" + path.name])
    index = IsomerStore(index_dir, unmasked=True)
    banned = np.asarray(mask["isomer_rows"], dtype=np.int64)
    require((np.diff(banned) > 0).all(), "unsorted isomer mask")
    targets, visible = inventory(index, owners, mask)
    acquired = raw_owners(panel, data, scratch)
    packer = ServeSpectraPacker()
    rows = []
    for o in owners.iter_rows(named=True):
        k = o["truth_key"]
        result = audit_owner(o, acquired[o["qid"]], targets[k], index, banned, packer)
        rows.append({**result, "visible_catalogue": k in visible})
    return pl.DataFrame(rows, infer_schema_length=None)
