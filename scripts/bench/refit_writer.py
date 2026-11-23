"""Count and stage the input stream for a fresh, jointly guarded c2 writer."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, key_ids
from casmi.aligned.wdata import STREAMS, SYNTH_BUCKETS, bucket_of, draw_rows, query_buckets
from casmi.inverse.annotate import formula_counts
from scripts.bench.refit_inverse import (
    AUDIT,
    CORPUS_KEYS_SHA,
    bound,
    normalized_formula,
    protected_population,
)

SOURCE = Path("denovo/corpus/corpus.parquet")
SOURCE_SHA = "5d85231e82859be88a2c398ee18ef3d56709c083029688b4437c5673b6bab2db"
NORMALIZED = Path("tmp/v13/execution_root_v4/arrays/keys.npy")
NORMALIZED_SHA = "922013dfab43244ee496981ccf9b7ff488ae5416b7b8d5bbe5276db9aae628cc"
SYNTH1_SIZE = 2_358_885
PREFETCH = 8
SEED = 0
IONS = 64


@dataclass(frozen=True)
class Phase:
    name: str
    pack: str
    updates: int
    np_share: float
    workers: int


PHASES = (Phase("ws0", "wpack", 12_000, 0.0, 2), Phase("c0", "wpack2", 3000, 0.5, 2),
          Phase("c2", "wpack2", 3000, 0.85, 2))


@dataclass(frozen=True)
class Protection:
    keys: pl.Series
    formula_vectors: set
    identity_formulas: pl.Series
    owners: np.ndarray
    scans: np.ndarray
    scan_owners: np.ndarray
    descriptor: dict


def protection(data: Path) -> Protection:
    """Combine the explicit external whole-source, legacy series, and Zenodo exclusions."""
    from casmi.data import held_panels

    if getattr(held_panels, "WHOLE_SOURCE", None) != "wfsr-tuebingen-v2":
        raise ValueError("the signed WFSR/Tübingen whole-source embargo is not published")
    keys, _, zenodo, owners, scans, scan_owners = protected_population(data)
    held = held_panels.exclusion(held_panels.CLEAN_SERIES, corpus=data / "corpus", bench=data / "bench")
    whole = held_panels.PANELS[held_panels.WHOLE_SOURCE]
    if not whole.manifest:
        raise ValueError("the canonical clean guard lacks the whole-source receipt")
    paths = (*whole.keys, *whole.scans, whole.manifest)
    descriptor = {}
    for path, sha in paths:
        name = str(path.relative_to(held_panels.BENCH))
        descriptor[name] = receipt.file_digest(bound(data / "bench" / name, sha))
    owners = np.union1d(owners, held.mols)
    archived = pl.read_parquet(bound(data / AUDIT / "corrected_corpus_metric_keys.parquet", CORPUS_KEYS_SHA),
                               columns=["mol_id", "key", "metric_key", "formula"])
    aliases = archived.filter(pl.col("mol_id").is_in(pl.Series(owners).implode()))
    keys = pl.concat([keys, held.keys, aliases["key"], aliases["metric_key"].drop_nulls()]).unique()
    from scripts.bench.refit_rank_data import formulas

    valid = pl.concat([aliases["formula"], held.identity_formulas]).unique().alias("formula")
    identity_formulas = formulas(valid.to_frame())["hill"].drop_nulls()
    if None in zenodo or not all(normalized_formula(f) for f in identity_formulas):
        raise ValueError("an external confirmation formula was not interpretable")
    return Protection(keys, zenodo, identity_formulas, owners, scans | held.spectra, scan_owners, descriptor)


def guarded_scans(pack: WriterPack, held_owners: np.ndarray, held_scans: np.ndarray,
                  scan_owners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map the public corpus veto onto each pack's physical acquisitions."""
    scans = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id", "mol", "role"])
    ids = scans["spec_id"].to_numpy()
    owner = pack.molecules["mol_id"].to_numpy()
    mols = scans["mol"].to_numpy()
    if (ids[0] < 0 or ids[-1] >= len(scan_owners) or (np.diff(ids) <= 0).any()
            or not np.array_equal(mols, pack.s_mol) or not np.array_equal(scans["role"].to_numpy(), pack.s_role)
            or not np.array_equal(scan_owners[ids], owner[mols])):
        raise ValueError("writer acquisitions do not address the signed physical corpus")
    blocked_owner = np.isin(owner, held_owners)
    blocked = held_scans[ids] | blocked_owner[mols]
    role = np.where(blocked, np.uint8(0), pack.s_role)
    return ids, blocked_owner, role


def guarded_queries(pack: WriterPack, blocked_owner: np.ndarray, role: np.ndarray) -> pl.DataFrame:
    """Keep native development and bag-count rows only when their owner and all acquisitions pass."""
    keep = []
    for mol, scans in pack.queries.select("mol", "spectra").iter_rows():
        if mol < 0 or not scans or blocked_owner[mol]:
            keep.append(False)
            continue
        if (pack.s_mol[scans] != mol).any():
            raise ValueError("writer selection query contains an acquisition of another owner")
        keep.append(bool((role[scans] != 0).all()))
    return pack.queries.filter(pl.Series(keep))


def prior_base(data: Path, normalized: Path, source: Path, packs: dict[str, WriterPack], keys: pl.Series,
               formula_veto: set) -> tuple[np.ndarray, int]:
    """Apply the signed normalized identities and external formulas in native prior row order."""
    included = ~pl.read_parquet(source, columns=["excluded"])["excluded"].to_numpy()
    raw = np.load(normalized, mmap_mode="r", allow_pickle=False)
    if raw.dtype != np.dtype("S14") or raw.shape != included.shape:
        raise ValueError("the normalized identity audit does not align to the raw prior")
    first = len(packs["wpack"].prior_formula)
    second = len(packs["wpack2"].prior_formula)
    added = pl.read_parquet(data / "aligned/wpack2/prior_added.parquet", columns=["key"])["key"]
    if first != int(included.sum()) or first + len(added) != second:
        raise ValueError("the signed prior populations disagree with the physical writer packs")
    base, newer = packs["wpack"], packs["wpack2"]
    for field in ("prior_off", "prior_tok", "prior_np"):
        x, y = getattr(base, field), getattr(newer, field)
        for a in range(0, len(x), 1 << 20):
            b = min(a + (1 << 20), len(x))
            if not np.array_equal(x[a:b], y[a:b]):
                raise ValueError(f"wpack2 repacked original prior {field} rows")
    a, b = (np.load(pack.path / "prior_key.npy", mmap_mode="r", allow_pickle=False) for pack in (base, newer))
    if not np.array_equal(a, b[:first]) or not np.array_equal(b[first:], key_ids(added)):
        raise ValueError("wpack2 repacked original prior identity rows")
    all_keys = np.r_[raw[included], np.asarray(added.to_list(), dtype="S14")]
    if any(len(k) != 14 for k in keys) or any(len(k) != 14 for k in added):
        raise ValueError("an invalid metric key was published in the writer input guard")
    blocked = (all_keys == b"") | np.isin(all_keys, np.asarray(keys.to_list(), dtype="S14"))
    counts = formula_counts(["".join(f"{e}{n}" for e, n in pairs) for pairs in formula_veto])
    if (counts.sum(1) == 0).any():
        raise ValueError("an external embargo formula did not parse into the writer vocabulary")
    formula = packs["wpack2"].prior_formula
    vectors = np.ascontiguousarray(counts).view(f"V{formula.dtype.itemsize * formula.shape[1]}").ravel()
    for a in range(0, second, 1 << 18):
        b = min(a + (1 << 18), second)
        if a < first:
            supported = min(b, first)
            if not np.array_equal(formula[a:supported], packs["wpack"].prior_formula[a:supported]):
                raise ValueError("wpack2 repacked the original prior formula rows")
        blocked[a:b] |= np.isin(formula[a:b].view(vectors.dtype).ravel(), vectors)
    return blocked, first


def full_support(path: Path, n: int) -> np.ndarray:
    """A recorded structural graph census. The stored F outputs and present bits are irrelevant."""
    from casmi.aligned.synth import FORMULA, NO_ROW, OK, TRUNCATED

    status = np.load(path, mmap_mode="r", allow_pickle=False)
    if (status.shape != (n,) or status.dtype != np.uint8 or not np.isin(status, [OK, TRUNCATED, NO_ROW, FORMULA]).all()
            or (int((status == NO_ROW).sum()), int((status == FORMULA).sum())) != (269, 2)):
        raise ValueError("structural failures no longer match the complete archived graph inventory")
    return (status == OK) | (status == TRUNCATED)


def bucket_shares(pack: WriterPack) -> np.ndarray:
    """The same measured spelling distribution that the native batch sampler uses."""
    mol, _ = pack.train_spectra()
    e180 = pack.molecules["e180"].to_numpy()[mol]
    groups = [np.flatnonzero(e180), np.flatnonzero(~e180)]
    share = query_buckets(pack.m_sp, pack.sp_off, pack.molecules["canonical"].to_numpy(), mol, groups, SYNTH_BUCKETS)
    share /= np.asarray([b.queries for b in SYNTH_BUCKETS])
    if not np.all(share > 0):
        raise ValueError("a writer graph cannot warm from this guarded measured population")
    return share / share.sum()


def warm_horizon(phase: Phase, share: np.ndarray) -> int:
    """Cover native graph warmup after any possible resume and worker lookahead."""
    natural = set()
    n = phase.updates - 1
    while len(natural) < len(SYNTH_BUCKETS):
        rng = np.random.default_rng([SEED, 0, n, STREAMS.index("bucket")])
        natural.add(int(rng.choice(len(SYNTH_BUCKETS), p=share)))
        n += 1
    return n + PREFETCH * phase.workers + 1


def phase_work(phase: Phase, pack: WriterPack, eligible: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, dict]:
    """Count actual structure requests and reserve the extra native warm-up draws deterministically."""
    prior_bucket = bucket_of(np.diff(pack.prior_off), SYNTH_BUCKETS)
    rows = [np.flatnonzero((prior_bucket == b) & eligible) for b in range(len(SYNTH_BUCKETS))]
    natural = [r[pack.prior_np[r]] for r in rows]
    if not all(len(r) for r in rows) or (phase.np_share and not all(len(r) for r in natural)):
        raise ValueError("a writer bucket has no eligible synthetic training population")
    requested = np.zeros(len(eligible), dtype=bool)
    batches = np.zeros(len(SYNTH_BUCKETS), np.int64)
    horizon = warm_horizon(phase, share)
    fitted = 0
    for n in range(horizon):
        if n == phase.updates:
            fitted = int(requested.sum())
        b = int(np.random.default_rng([SEED, 0, n, STREAMS.index("bucket")]).choice(len(SYNTH_BUCKETS), p=share))
        rng = np.random.default_rng([SEED, 0, n, STREAMS.index("synth")])
        requested[draw_rows(rng, rows[b], natural[b], SYNTH_BUCKETS[b].synth, phase.np_share)] = True
        if n < phase.updates:
            batches[b] += 1
    return requested, {"draws": int(batches @ [b.synth for b in SYNTH_BUCKETS]), "batches": batches.tolist(),
                       "eligible": int(eligible.sum()), "unique_updates": fitted,
                       "unique_including_reserve": int(requested.sum()), "exclusive_horizon": horizon}


def first_support_of(support: np.ndarray, first: int) -> np.ndarray:
    population = np.flatnonzero(support[:first])
    if len(population) < SYNTH1_SIZE:
        raise ValueError("the first writer phase cannot draw its registered uniform support size")
    selected = np.zeros(first, dtype=bool)
    selected[np.random.default_rng(SEED).choice(population, SYNTH1_SIZE, replace=False)] = True
    return selected


def census(data: Path) -> dict:
    """Price the native stream using exact key/formula vetoes before candidate scaffold classification."""
    packs = {name: WriterPack(data / "aligned" / name) for name in ("wpack", "wpack2")}
    guard = protection(data)
    all_bad, first = prior_base(data, bound(data / NORMALIZED, NORMALIZED_SHA), bound(data / SOURCE, SOURCE_SHA),
                                packs, guard.keys, guard.formula_vectors)
    support = full_support(data / "aligned/synth2/state.npy", len(all_bad)) & ~all_bad
    first_support = first_support_of(support, first)
    union = np.zeros(len(all_bad), dtype=bool)
    result = {}
    for name, pack in packs.items():
        _, owners, role = guarded_scans(pack, guard.owners, guard.scans, guard.scan_owners)
        queries = guarded_queries(pack, owners, role)
        result[name] = {"measured_fit": int(np.count_nonzero(role & ROLE_TRAIN)), "s1_queries": queries.filter(set="s1").height,
                        "count_queries": queries.filter(set="eval").height, "prior_veto": int(all_bad[:len(pack.prior_np)].sum())}
        pack.s_role = role
    shares = {name: bucket_shares(pack) for name, pack in packs.items()}
    for phase in PHASES:
        eligible = first_support if phase.pack == "wpack" else support
        requested, phase_report = phase_work(phase, packs[phase.pack], eligible, shares[phase.pack])
        union[:len(requested)] |= requested
        result[phase.name] = phase_report | {"bucket_share": shares[phase.pack].tolist()}
    return {"scope_note": "Key/formula/physical scan guard. Scaffold rejections can change draws.", "stages": result,
            "unique_prior_rows": int(union.sum()), "upper_requested_conditions": 2 * int(union.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = census(args.data.resolve())
    report["scope"] = scope.report()
    receipt.write(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
