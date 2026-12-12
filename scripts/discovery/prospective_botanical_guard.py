"""Independent contact diagnostics, with a deny-only receipt for candidate public deposits."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import botanical_release as proposal
from scripts.discovery import precursor_rescue as grade
from scripts.discovery import prospective_physical_guard as observations
from scripts.discovery import prospective_public_controls as public
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_botanical_guard_20261212")
INPUT = "333ad6d28e882d976ef3070c7215ca84578dd9b5f769f034be7cd2fdcc7eb5bd"


def provenance():
    return dict(
        **public.provenance(),
        admission=INPUT,
        excised=False,
        evidence=observations.provenance(),
        formula=grade.OWNER_SHA,
        producer=sha(__file__),
        admission_code=sha(proposal.__file__),
        role="external contact diagnostic only",
        external_coverage_certified=False,
    )


def pending():
    path = proposal.ROOT
    doc = json.loads(public.custody.bound(path / "receipt.json", INPUT))
    src = doc["contacts"]["Rypar"]
    require(
        doc["contacts"]["Li"] is None
        and src["role"] == "pending_contact"
        and all(not src[k] and not doc[k] for k in public.DENY),
        "wrong eligibility",
    )

    def read(name):
        file = path / "Rypar" / (name + ".parquet")
        require(file.resolve() == file.absolute() and sha(file) == src[name]["sha256"], "unbound source")
        x = pl.read_parquet(file)
        require(len(x) == src[name]["count"], "wrong source size")
        return x

    table, scans = read("structures"), read("spectra")
    require(
        np.array_equal(table["mol_id"].to_numpy(), np.arange(7))
        and np.array_equal(scans["scan_id"].to_numpy(), np.arange(308))
        and np.array_equal(np.unique(scans["mol_id"].to_numpy()), np.arange(7))
        and scans["mode_evidence"].eq("declared").all(),
        "wrong source layout",
    )
    return table, scans


def recording_views(scans):
    pmz = scans["pmz"].to_numpy()
    mode = observations.ext.match.modes(scans["polarity"])
    off, mz, power = observations.peaks_of(scans["mz"], scans["intensity"])
    clean = observations.corpus.clean_peaks(off, mz, power, pmz)
    native = observations.corpus._clean_peaks(off, mz, power, pmz, int(np.diff(off).max()), np.inf)
    return tuple(observations.verify(observations.Peaks(pmz, mode, *z)) for z in (native, clean))


def chemistry(table):
    prior, canonical, old_cert = public.public()
    old = public.aliases(prior, canonical)
    core, bits = public.public_features(prior["smiles"])
    cert, current, fp = proposal.codes(table["smiles"])
    require((cert > 0).all() and not current.null_count() and fp.any(1).all(), "unresolved source chemistry")
    hit = (
        table.select(
            (
                pl.col("key").is_in(old.implode())
                | pl.col("metric_key").is_in(old.implode())
                | pl.col("train_ik14s").list.eval(pl.element().is_in(old.implode())).list.any()
            ).alias("match")
        )["match"]
        .fill_null(True)
        .to_numpy()
    )
    direct = hit | np.isin(cert, old_cert) | ((current != "") & current.is_in(core.implode())).to_numpy()
    match, work = public.relation.hits(fp, bits)
    roots = public.relation.static(table, table["metric_key"].to_numpy().astype("S14"), cert, current)
    closure, _ = public.relation.cohort.connected(roots, cert, fp)
    full = pl.read_parquet(public.BASE.panel_spectra.STRUCTURES, columns=["formula"])["formula"]
    hist = pl.read_parquet(grade.checked(grade.OWNERS, grade.OWNER_SHA), columns=["cell", "formula"]).filter(
        pl.col("cell") != "extra"
    )
    require(len(hist) == 845 and not hist["formula"].null_count(), "wrong historic formula scope")
    formula = pl.concat([full, hist["formula"]]).str.replace(r"[+-]\d*$", "").unique()
    require(not formula.null_count(), "unknown formula")
    banned = table["formula"].str.replace(r"[+-]\d*$", "").is_in(formula.implode()).to_numpy()
    return closure, direct | match, banned, work


def recording_checks(scans):
    q = recording_views(scans)
    clean, _ = observations.physical()
    index = observations.index(clean)
    lib = np.zeros(len(scans), np.uint8)
    pairs = 0
    for side in q:
        hits, count = observations.compare(side, clean, index, profile=True)
        lib |= hits
        pairs += count
    del index, clean
    print("Physical", pairs, int((lib != 0).sum()), usage.process(), flush=True)
    pmz, mode = observations.raw_axis()
    valid = np.isfinite(pmz) & (pmz > 0)
    keep = observations.support(q[0], pmz, mode) & valid
    raw = np.zeros_like(lib)
    calls = 0
    for _, block in observations.views(keep, pmz, mode, cleaned=False):
        index = observations.index(block)
        for side in q:
            hits, count = observations.compare(side, block, index)
            raw |= hits
            calls += count
    return (lib | raw) != 0, dict(
        library_pairs=pairs,
        library_hits=int((lib != 0).sum()),
        raw_pairs=calls,
        raw_in_window=int(keep.sum()),
        raw_hits=int((raw != 0).sum()),
        raw_total=len(pmz),
        raw_invalid_precursor=int((~valid).sum()),
        unknown_mode=int((mode == 0).sum()),
    )


def veto(roots, direct, formula, scan_owner, scan_hit):
    size = len(roots)
    require(
        len(direct) == len(formula) == size
        and len(scan_owner) == len(scan_hit)
        and np.array_equal(np.unique(scan_owner), np.arange(size)),
        "unverified pending rows",
    )
    contacts = np.bincount(scan_owner[scan_hit], minlength=size) > 0
    support = ~proposal.groups.touches(roots, direct | formula | contacts)
    # The published H2 projection has no domain beyond the old library. All
    # seven new rows must remain ineligible regardless of the contact counts.
    return np.ones(size, bool), dict(
        identities=size,
        contact_owners=int(contacts.sum()),
        known_formula=int(formula.sum()),
        known_chemistry=int(direct.sum()),
        potential=int(support.sum()),
        potential_scans=int(support[scan_owner].sum()),
        approved=0,
    )


def run(scope):
    require(not ROOT.exists(), "already issued")
    binding = provenance()
    table, scans = pending()
    roots, blocked, formula, work = chemistry(table)
    hits, measure = recording_checks(scans)
    denied, summary = veto(roots, blocked, formula, scans["mol_id"].to_numpy(), hits)
    require(binding == provenance() and sha(proposal.ROOT / "receipt.json") == INPUT, "changed source")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        out = Path(tmp) / "receipt"
        out.mkdir()
        np.save(out / "veto.npy", denied, allow_pickle=False)
        doc = dict(
            binding=binding,
            veto=sha(out / "veto.npy"),
            summary=summary,
            recordings=measure,
            morgan=work,
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
        out.rename(ROOT)
    print(sha(ROOT / "receipt.json"), summary, measure, doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
