"""Training-only, single-scan physical coverage for precursor diagnostics.

All owner eligibility is fixed before issuing. Windows use acquisition fields
only. The external exact-key join runs after all intervals have been sealed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.retrieval.precursor_hypotheses import (
    OBSERVED_ION_POLICY,
    PrecursorHypConfig,
    generate_precursor_hypotheses,
)
from casmi.structure.digests import skeletons
from casmi.usage import process
from scripts.v33.precursor_misses import half_grid
from scripts.v33.precursor_support import BUILD, contains_any, db_spans, merge, size

POLICY = PrecursorHypConfig(precursor_physics=OBSERVED_ION_POLICY)
HCL = formula_mass(parse_formula("HCl"))
H2 = formula_mass(parse_formula("H2"))


def source():
    from casmi.e2s.isomers import IsomerStore
    from scripts.kaggle.run_v33_serve import _read_catalogue_exclusions, catalogue_input_hashes
    from scripts.v33 import augment_acquisitions as acq
    from scripts.v33 import augment_acquisitions_plan as plan
    from scripts.v33 import training_slates as train
    from scripts.v33.masked_policy import DATASET, alias_keys, population

    _, panel, _ = acq._original()
    blocked = plan.excluded(panel)
    census = acq.ROOT / "census.json"
    train._check_hash(census, plan.CENSUS)
    receipt = json.loads(census.read_bytes())
    for path, digest in receipt["hashes"].items():
        train._check_hash(Path(path), digest)
    all_rows, _, stats = acq._eligible(panel)
    require(stats == receipt["availability"] and len(all_rows) == 62850, "different training epoch")
    dev = population(Path("data"))
    aliases = {k.decode() for k in alias_keys(dev)}
    families = set(skeletons(dev["smiles"].to_list(), workers=grant(), extend=False).tolist())
    # The signed split already binds indexed skeleton digests. The few
    # fallback families use the one-off read-only skeleton path. Extending
    # through arbitrary global graph IDs would digest unrelated rows.
    wanted = np.array(
        [int(f[5:]) if f.startswith("skel:") else 0 for f in panel["family_id"]], dtype=np.uint64
    )
    fallback = wanted == 0
    if fallback.any():
        wanted[fallback] = skeletons(
            panel.filter(fallback)["truth_smiles"].to_list(), workers=grant(), extend=False
        )
    keep = []
    for sk, (owner, key, source_key, all_keys, other) in zip(
        wanted.tolist(),
        panel.select("owner_id", "truth_key", "truth_ik14", "train_ik14s", "truth_aliases").iter_rows(),
        strict=True,
    ):
        keep.append(
            str(owner) not in blocked
            and bool(sk)
            and sk not in families
            and aliases.isdisjoint((key, source_key, *all_keys, *other))
        )
    accepted = panel.with_columns(pl.Series("skeleton", wanted)).filter(pl.Series(keep))
    ids = accepted["owner_id"].to_list()
    original = set(accepted["scan_ids"].explode(empty_as_null=False).to_list())
    rows = all_rows.filter(pl.col("mol_id").is_in(ids))
    source_modes = (
        pl.scan_parquet(acq.META)
        .with_row_index("scan_id")
        .filter(pl.col("scan_id").is_in(rows["scan_id"].implode()))
        .select("scan_id", "mode")
        .collect()
    )
    scans = rows.join(source_modes, on="scan_id", validate="1:1")
    require(len(scans) == len(rows) and original.issubset(set(scans["scan_id"])), "lost approved acquisition")
    root = train.ROOT / "inputs"
    index = Path("data/e2s/isomers")
    hashes = catalogue_input_hashes(
        root / "test.parquet",
        root / "references.json",
        index,
        DATASET / "curated_prior_v2.parquet",
        DATASET / "curated_missing_structures_v2.parquet",
        DATASET / "reflib_v2",
    )
    masks, _ = _read_catalogue_exclusions(root / "catalogue.json", hashes)
    store = IsomerStore(index, unmasked=True)
    require(store.meta["build"] == BUILD, "different index")
    counts = dict(
        owners=len(panel),
        quarantined=len(blocked),
        accepted=len(accepted),
        epoch=len(scans),
        original=len(original),
        dropped=len(panel) - len(blocked) - len(accepted),
    )
    return accepted, scans, original, store, masks["isomer_rows"], counts


def interval(store, banned, mass, guard=0.0):
    """Unrestricted DB window in the same original row space as the production mask."""
    if mass <= 1:
        return ()
    radius = max(0.004, mass * 20.0 * 1e-6) + guard
    a = store.group_mass.searchsorted(mass - radius)
    b = store.group_mass.searchsorted(mass + radius, side="right")
    if a == b:
        return ()
    start, stop = int(store.group_off[a]), int(store.group_off[b])
    left, right = banned.searchsorted((start, stop))
    spans = []
    for r in banned[left:right].tolist():
        if r > start:
            spans.append((start, r))
        start = r + 1
    if stop > start:
        spans.append((start, stop))
    return tuple(spans)


def variants(adduct, mz, mode, placebo_width, peaks, lookup):
    ad = parse_adduct(adduct)
    nm = ad.neutral_mass(mz)
    width = half_grid(mz)
    result = {
        "grid": lookup(nm, width) if width else (),
        "placebo_grid": lookup(nm, placebo_width) if placebo_width else (),
        "half_Da": lookup(nm, 0.5),
    }
    near = width + max(0.004, nm * 20e-6)
    result["observed"] = (
        merge(span for peak in peaks if abs(mz - peak) <= near for span in lookup(ad.neutral_mass(peak)))
        if width
        else ()
    )
    for kind, shift in (("HCl", HCL), ("minus_H2", -H2)):
        for prefix, sign in (("", 1), ("mirror_", -1)):
            result[prefix + kind] = lookup(nm - shift * sign) if ad.charge == 1 else ()
    flip = {"[M+H]+": "[M-H]-", "[M-H]-": "[M+H]+"}
    result["mode"] = ()
    if adduct in flip and ad.mode != mode:
        result["mode"] = lookup(parse_adduct(flip[adduct]).neutral_mass(mz))
    return result


def issue(scans, store, banned):
    from scripts.v33.augment_acquisitions import STORE

    raw = scans.select("scan_id", "adduct", "precursor_mz", "mode").sort("precursor_mz", "scan_id")
    width = [half_grid(mz) for mz in raw["precursor_mz"]]
    offsets = np.load(STORE / "peak_off.npy", mmap_mode="r")
    peaks = np.load(STORE / "mz.npy", mmap_mode="r")

    @lru_cache(maxsize=32768)
    def lookup(nm, guard=0.0):
        return interval(store, banned, nm, guard)

    @lru_cache(maxsize=2048)
    def baseline(adduct, mz):
        neutral = parse_adduct(adduct).neutral_mass(mz)
        hyps = generate_precursor_hypotheses(
            neutral_mass=neutral,
            precursor_mz=mz,
            adduct=adduct,
            cfg=POLICY,
        )
        return merge(span for h in hyps for span in db_spans(store, banned, h))

    proposals = {}
    for j, (sid, name, mz, sign) in enumerate(raw.iter_rows()):
        ad = parse_adduct(name)
        if ad is None or abs(ad.charge) != 1 or ad.n_mol != 1 or not np.isfinite(mz) or mz <= 0:
            continue
        mode = sign.lower()
        require(mode in ("positive", "negative"), "unknown recorded mode")
        obs = peaks[offsets[sid] : offsets[sid + 1]] if width[j] else ()
        proposals[sid] = (
            baseline(name, mz),
            variants(name, mz, mode, width[(j - 127) % len(width)], obs, lookup),
        )
    return proposals


def judge(panel, scans, original, store, banned, proposals):
    from scripts.v33.masked_policy import skeleton_candidates

    rows = skeleton_candidates(store.skel, panel["skeleton"].to_numpy())
    rows = rows[~np.isin(rows, banned)]
    keys = store.metric_keys(rows, workers=grant())
    require((keys != b"").all(), "unresolved exact key")
    by_key = defaultdict(list)
    for r, k in zip(rows.tolist(), keys.tolist(), strict=True):
        by_key[k].append(r)
    matches = {}
    for owner, key, regime in panel.select("owner_id", "truth_key", "regime").iter_rows():
        matches[owner] = by_key[key.encode()]
        require(regime != "C3" or not matches[owner], "C3 leak")
    evidence = []
    for sid, owner, domain, adduct, mode in scans.select(
        "scan_id", "mol_id", "domain", "adduct", "mode"
    ).iter_rows():
        if sid not in proposals:
            continue
        visible = matches[owner]
        base, proposed = proposals[sid]
        seen = contains_any(base, visible)
        n = size(base)
        row = dict(
            owner=owner,
            selected=sid in original,
            timstof=domain == "timstof",
            indexed=bool(visible),
            conflict=mode.lower() != parse_adduct(adduct).mode,
            supported=seen,
            work=n,
        )
        for k, windows in proposed.items():
            row[f"{k}_rows"] = size(merge(base + windows)) - n if windows else 0
            row[f"{k}_hits"] = not seen and contains_any(windows, visible)
        evidence.append(row)
    data = pl.DataFrame(evidence)
    arms = list(next(iter(proposals.values()))[1])

    def report(frame):
        owner_totals = frame.group_by("owner").agg(
            pl.col("supported").any(), *[pl.col(k + "_hits").any() for k in arms]
        )
        return {
            "scans": len(frame),
            "indexed": frame["indexed"].sum(),
            "covered": frame["supported"].sum(),
            "owners": len(owner_totals),
            "owners_supported": owner_totals["supported"].sum(),
            "work": frame["work"].sum(),
            "conflicts": frame["conflict"].sum(),
            "arms": {
                k: [
                    frame[k + "_rows"].sum(),
                    frame[k + "_hits"].sum(),
                    owner_totals[k + "_hits"].sum(),
                    (owner_totals[k + "_hits"] & ~owner_totals["supported"]).sum(),
                ]
                for k in arms
            },
        }

    return dict(
        epoch=report(data),
        signed=report(data.filter(pl.col("selected"))),
        timstof=report(data.filter(pl.col("timstof"))),
        exact_keys=len(rows),
    )


if __name__ == "__main__":
    panel, scans, selected, store, banned, counts = source()
    print("Verified source", counts, process(), flush=True)
    tape = issue(scans, store, banned)
    print("Issued", len(tape), process(), flush=True)
    results = judge(panel, scans, selected, store, banned, tape)
    print(
        json.dumps({"allow_promotion": False, "population": counts, "results": results, "usage": process()})
    )
