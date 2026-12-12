"""Custody-only chemistry closure on the full open library.

Every entry receives its existing opaque sanctions before saturation. All
fixed blockers are absorbing. Only live/live pairs need a union operation.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import (
    external_prior as base,
)
from scripts.discovery import (
    external_prior_skeleton as skeleton,
)
from scripts.discovery import (
    panel_capacity_cohort as cohort,
)
from scripts.discovery import (
    panel_feasibility_ancestry as ancestry,
)
from scripts.discovery import (
    prospective_families as families,
)
from scripts.discovery.prospective_frame import require, sha

ROOT = base.ROOT / "family"
POLICY = Path("data/tmp/discovery_prospective_all_nonfit_cover_20261212.npy")
B4 = Path("data/cache/forward_v6_libopen2_epoch_v3_clean_b4")
EXTRA = {
    POLICY: "c178ddb30ad8257d2976f4a72e7082f2fdd07821fd1ec6f8aa48f12e7844c271",
    B4 / "build_report.json": "07b7b05de94d4bab2759313c48c6108c960bb3b689eb7c0f951f924c836f753a",
    B4 / "scan_meta.parquet": "80be29fb381c724a76a1762654f82224b2784e51d162e5a5aee10f5f719841ce",
}


def sources():
    return dict(
        metadata={str(path): pin for path, pin in (base.PINS | EXTRA).items()},
        code={m.__name__: sha(m.__file__) for m in (base, skeleton, cohort, ancestry, families)},
        producer=sha(__file__),
        role="independent_measurements",
        allow_evaluation=False,
        allow_promotion=False,
    )


def verify():
    base.verify()
    for path, pin in EXTRA.items():
        require(path.resolve() == path.absolute() and sha(path) == pin, "wrong open-library veto")
    report = json.loads((B4 / "build_report.json").read_text())
    require(
        all(
            report[k] == 0
            for k in (
                "v4_leak_check",
                "h2_mask_leak_check",
                "h2_alias_closure_leak_check",
                "contradictory_scan_leak_check",
            )
        ),
        "unclean B4 scan inventory",
    )


def clean(v4):
    subset = (
        pl.scan_parquet(B4 / "scan_meta.parquet")
        .filter(pl.col("scan_id") >= base.ROW, pl.col("mol_id") >= base.PREFIX)
        .select("scan_id", "mol_id", "lib", "domain", "adduct")
        .collect()
    )
    current = v4.join(subset, on=subset.columns, how="inner", maintain_order="left", validate="1:1")
    require(len(current) == len(subset) == subset["scan_id"].n_unique(), "changed B4 cohort")
    return current


def static(table, canonical, cert, scaffold):
    n = len(table)
    require(np.array_equal(table["mol_id"].to_numpy(), np.arange(n)), "wrong library axis")
    require(
        len(cert) == len(canonical) == len(scaffold) == n
        and (cert > 0).all()
        and (canonical != b"").all()
        and not scaffold.null_count(),
        "unresolved chemistry",
    )
    aliases = pl.concat(
        [
            table.select("mol_id", alias="key"),
            table.select("mol_id", alias="train_ik14s").explode("alias", empty_as_null=False),
            table.select("mol_id", alias=pl.Series(canonical, dtype=pl.Binary).cast(pl.String)),
        ]
    ).drop_nulls()
    known = aliases["alias"].cast(pl.Categorical).to_physical().to_numpy()
    structured = scaffold.to_numpy() != ""
    codes = scaffold.cast(pl.Categorical).to_physical().to_numpy()
    return families.closure(
        n,
        [
            families.links(aliases["mol_id"].to_numpy(), known),
            families.links(np.arange(n), cert),
            families.links(np.flatnonzero(structured), codes[structured]),
        ],
    )


def hits(left, right):
    """Profile actual rows once and reuse their decisions in the result."""
    if not len(left) or not len(right):
        return np.zeros(len(left), bool), {}
    a, b = [np.bitwise_count(x).sum(axis=1, dtype=np.int64) for x in (left, right)]
    require(a.min() > 0 and b.min() > 0, "unresolved fingerprint")
    order = np.argsort(b)
    right, b = right[order], b[order]
    lo = np.searchsorted(b, (13 * a + 19) // 20)
    hi = np.searchsorted(b, (20 * a) // 13, side="right")
    p, q = [np.bitwise_xor.reduce(x.reshape(-1, 8, 4), axis=1) for x in (left, right)]

    def read(rows):
        return ancestry._hit(left[rows], right, p[rows], q, a[rows], b, lo[rows], hi[rows])

    order = np.r_[np.arange(0, len(a), 32), np.flatnonzero(np.arange(len(a)) % 32)]
    k = (len(a) + 31) // 32
    found = np.empty(len(a), bool)
    read(order[:0])
    start = process_time()
    found[order[:k]] = read(order[:k])
    estimate = process_time() - start
    print("First band", k, estimate, flush=True)
    found[order[k:]] = read(order[k:])
    return found, dict(
        pairs=int(len(left) * len(right)),
        band=int((hi - lo).sum()),
        sample_s=estimate,
        elapsed_s=process_time() - start,
        linked=int(found.sum()),
    )


def close(initial, denied, cert, bits, prefix):
    """Only the components disjoint from all known denials survive."""
    veto = families.touches(initial, denied)
    live = np.flatnonzero(~veto)
    require(len(live) > 0, "no eligible component")
    group, audit = cohort.connected(initial[live], cert[live], bits[live])
    mask, work = hits(bits[live], bits[veto])
    contact = families.touches(group, live < prefix)
    valid = ~families.touches(group, mask)
    state = np.full(len(initial), -1, dtype=np.int32)
    permit = live[valid]
    _, remap = np.unique(group[valid], return_inverse=True)
    state[permit] = remap.astype(np.int32)
    shared = np.zeros(len(initial), bool)
    shared[permit] = contact[valid]
    return state, shared, dict(static=int(veto.sum()), live=len(live), inside=audit, outside=work)


def describe(table, measurements, admitted, group, scores):
    selected = measurements["mol_id"].to_numpy()
    unique = np.unique(selected[admitted[selected]])
    formula = table["formula"].to_numpy()[unique]
    _, ix, count = np.unique(formula, return_inverse=True, return_counts=True)
    composition = [chem.parse_formula(x) for x in formula]
    return dict(
        no_n=sum("N" not in x for x in composition),
        no_n_ge4o=sum("N" not in x and x.get("O", 0) >= 4 for x in composition),
        scans=int(admitted[selected].sum()),
        owners=len(unique),
        families=len(np.unique(group[unique])) if not (group[unique] < 0).any() else None,
        formulas=len(count),
        same_composition=int((count[ix] > 1).sum()),
        heavy=int((table["mass"].to_numpy()[unique] >= 550).sum()),
        np_positive=int((scores[unique] > 0).sum()),
        np_unknown=int((~np.isfinite(scores[unique])).sum()),
        libraries=dict(
            measurements.filter(pl.Series(admitted[selected])).group_by("lib").len().sort("lib").iter_rows()
        ),
    )


def publish(scope):
    require(not ROOT.exists(), "already released")
    start = perf_counter()
    verify()
    proof = sources()
    table = base.owners()
    names = table["smiles"]
    denied = base.blocked()
    prefix = np.load(POLICY, allow_pickle=False)
    require(
        prefix.dtype == bool and prefix.shape == (base.PREFIX,) and prefix.sum() == 249899,
        "wrong strict cover",
    )
    denied[: base.PREFIX] |= prefix
    v4 = base.roster()
    b4 = clean(v4)
    canonical = chem._held_keys(names)
    core = base.scaffolds(names)
    cert, missing = skeleton.certificates(names)
    require(not len(missing), "unresolved heavy certificate")
    initial = static(table, canonical, cert, core)
    print(
        "Static",
        len(np.unique(initial)),
        int((~families.touches(initial, denied)).sum()),
        "B4",
        len(b4),
        b4["mol_id"].n_unique(),
        usage.process(),
        flush=True,
    )
    bits = cohort._bits(names)
    require(bits.any(1).all(), "empty fingerprint")
    state, fit_contact, audit = close(initial, denied, cert, bits, base.PREFIX)
    require((state[denied] < 0).all(), "embargo violation")
    eligible = state >= 0
    strict = eligible & ~fit_contact
    require(not strict[: base.PREFIX].any(), "contact in strict release")
    prior = base.ValueStore(base.CACHE / "np_score_rdkit", {"np_score": pl.Float64}).get(names[base.PREFIX :])
    scores = np.full(len(table), np.nan)
    scores[base.PREFIX :] = (
        names[base.PREFIX :]
        .to_frame()
        .join(prior, on="smiles", maintain_order="left", how="left", validate="m:1")["np_score"]
        .to_numpy()
    )
    slices = dict(
        mask_only=~denied,
        unsigned_v2=strict,
        with_fit=eligible,
        strict=strict,
    )
    counts = {
        k: describe(table, v4 if k == "unsigned_v2" else b4, v, state, scores) for k, v in slices.items()
    }
    output = dict(family=state[base.PREFIX :], fit=fit_contact[base.PREFIX :])
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    require(sources() == proof, "changed source")
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp) / "partial"
        stage.mkdir()
        np.savez(stage / "components.npz", **output)
        doc = dict(
            schema="casmi.external.family.v1",
            inputs=proof,
            counts=counts,
            work=audit,
            components=sha(stage / "components.npz"),
            process=usage.process(),
            scope=scope.report(),
            elapsed=perf_counter() - start,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(json.dumps(counts), flush=True)
    print("Frozen", sha(ROOT / "receipt.json"), usage.process())


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(scope.report())
