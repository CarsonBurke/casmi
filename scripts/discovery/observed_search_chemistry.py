"""Recover physically interpretable acquisitions outside the signed reader vocabulary.

The comparison adds measurements only to the formula likelihood. A [2M+Na]+
measurement remains a dimer at its recorded m/z. It is never disguised as the
monomer input the structural reader was trained to accept.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.inverse import observed_search as search
from scripts.discovery import observed_search as base
from scripts.discovery import observed_search_prospective as upstream
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_composition_evidence_20261212")
PINS = {
    "history": "3ca1f9a7650adac7c2c380bac85f925109bd1294b58ac05fbd026f04a10268f5",
    "test": "cc9de80c4bc9669809bc78fcf26cdaf419cd21133ef37f9c58a91c882f4bbc1a",
    "prospective": "3e51283e8f606f6dc8baf60985143c05769a801b1e8ae73aeee6fdc580efa708",
}
ARMS = ("monomer", "dimer", "all")
FIELDS = [f.name for f in fields(search.Routes)]


def admits(name, arm, known):
    if name in known:
        return True
    ion = chem.parse_adduct(name) if isinstance(name, str) else None
    return bool(
        ion and ion.n_mol > 0 and ion.charge and (arm == "all" or (arm == "dimer" and ion.n_mol == 2))
    )


@dataclass(frozen=True, eq=False, slots=True)
class Evidence:
    """Values in raw owner order. Empty rows remain in the denominator."""

    ids: np.ndarray
    counts: np.ndarray
    precursors: np.ndarray
    total: np.ndarray
    routes: search.Routes

    def summary(self):
        return dict(
            owners=len(self.ids),
            total=int(self.total.sum()),
            scans=int(self.counts.sum()),
            none=int((self.counts == 0).sum()),
            empty=int(self.routes.unknown.sum()),
            multi=int((self.precursors > 1).sum()),
            branches=len(self.routes.owner),
            slots=int(self.routes.visible.sum()),
        )


def acquisitions(raw, ids, vocab):
    parts = raw.filter(
        pl.col("adduct").is_in(vocab) & pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)
    ).partition_by("molecule_id", as_dict=True)
    groups = [parts[(k,)].to_dicts() for k in ids if (k,) in parts]
    return base.inverse_live.acquisitions(groups, vocab) if groups else None


def on_full_axis(batch, selected, n, catalogue, banned):
    local = search.enumerate_routes(batch, catalogue, banned)
    unknown = np.ones(n, dtype=bool)
    unknown[selected] = local.unknown
    return replace(local, owner=selected[local.owner].astype(np.int32), unknown=unknown)


def restore(old, expanded, changed):
    """Scatter complete replacement rows. Preserve every unaffected route bitwise."""
    require(changed[expanded.owner].all(), "inconsistent mask")
    a = np.flatnonzero(~changed[old.owner])
    owners = np.r_[old.owner[a], expanded.owner]
    order = np.argsort(owners, kind="stable")
    unknown = np.where(changed, expanded.unknown, old.unknown)
    result = search.Routes(
        **{
            name: unknown
            if name == "unknown"
            else np.concatenate((getattr(old, name)[a], getattr(expanded, name)))[order]
            for name in FIELDS
        }
    )
    result.check(len(changed))
    return result


def metadata(raw, ids, vocab):
    rows = raw.filter(
        pl.col("adduct").is_in(vocab) & pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)
    )
    sparse = rows.group_by("molecule_id").agg(
        count=pl.len(), precursors=pl.struct(["precursor_mz", "adduct"]).n_unique()
    )
    frame = (
        pl.DataFrame({"molecule_id": ids})
        .join(sparse, on="molecule_id", how="left", maintain_order="left", validate="1:1")
        .fill_null(0)
    )
    return tuple(frame[c].to_numpy().astype(np.int32) for c in ("count", "precursors"))


def vocabularies(raw):
    known = base.inverse_live.adducts()
    extra = sorted(x for x in raw["adduct"].unique() if isinstance(x, str) and x not in known)
    return {a: known + tuple(x for x in extra if admits(x, a, known)) for a in ARMS}


def raw_query(role):
    panel = base.load(role, PINS[role])
    if role == "prospective":
        require(upstream.prospective.load(upstream.PANEL) == panel.raw, "wrong prospective source")
    require(data.digest(panel.raw) == panel.binding["raw"], "changed observations")
    raw = pl.read_parquet(panel.raw, columns=sorted(base.live_writer._RAW))
    ids = np.asarray(raw["molecule_id"].unique(maintain_order=True).to_list())
    require(np.array_equal(ids, panel.ids), "roster order changed")
    return raw, panel


def issue(role, catalogue, stage):
    raw, panel = raw_query(role)
    vocabs = vocabularies(raw)
    total = panel.observed + panel.unsupported
    result = {}
    columns = {}
    previous = panel.observed
    routes = panel.routes
    for arm, vocab in vocabs.items():
        counts, precursors = metadata(raw, panel.ids, vocab)
        columns[arm + "_counts"] = counts
        columns[arm + "_precursors"] = precursors
        if arm == "monomer":
            require(np.array_equal(counts, panel.observed), "wrong original scope")
        else:
            require((counts >= previous).all(), "lost measurements")
            changed = counts > previous
            keep = np.flatnonzero(changed)
            if len(keep):
                batch = acquisitions(raw, panel.ids[keep], vocab)
                require(np.array_equal(np.diff(batch.owner_offsets), counts[keep]), "lost measurements")
                delta = on_full_axis(batch, keep, len(panel), catalogue, panel.banned)
                columns.update({arm + "_" + name: getattr(delta, name) for name in FIELDS})
                routes = restore(routes, delta, changed)
        previous = counts
        result[arm] = Evidence(panel.ids, counts, precursors, total, routes).summary()
    blob = stage / (role + ".npz")
    np.savez(blob, **columns)
    return dict(vocab=vocabs, summary=result, sha256=data.digest(blob))


def provenance():
    return dict(
        schema="casmi.discovery.chemical-acquisition.v1",
        inputs=PINS,
        producer=data.digest(__file__),
        prospective=upstream.PANEL,
        allow_promotion=False,
    )


def load(role, arm, pin, *, batch=False):
    require(role in PINS and arm in ARMS, "unsupported role or scope")
    root = ROOT / "expanded"
    receipt = root / "receipt.json"
    require(data.digest(receipt) == pin, "changed acquisition receipt")
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == provenance(), "inconsistent release")
    report = doc["roles"][role]
    source = root / (role + ".npz")
    require(data.digest(source) == report["sha256"], "different projection")
    if batch:
        raw, panel = raw_query(role)
    else:
        panel = base.load(role, PINS[role])
    routes = panel.routes
    counts = panel.observed
    with np.load(source, allow_pickle=False) as f:
        for a in ARMS[: ARMS.index(arm) + 1]:
            next_counts = f[a + "_counts"]
            if not np.array_equal(next_counts, counts):
                delta = search.Routes(**{name: f[a + "_" + name] for name in FIELDS})
                routes = restore(routes, delta, next_counts > counts)
            counts = next_counts
        precursors = f[arm + "_precursors"]
    x = Evidence(panel.ids, counts, precursors, panel.observed + panel.unsupported, routes)
    require(x.summary() == report["summary"][arm], "mismatched release")
    if not batch:
        return x
    measured = acquisitions(raw, panel.ids, tuple(report["vocab"][arm]))
    require(np.array_equal(np.diff(measured.owner_offsets), counts[counts > 0]), "changed physical rows")
    return x, measured


def main():
    root = ROOT / "expanded"
    require(not root.exists(), "already issued")
    ROOT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        catalogue = base.catalogue()
        stage = Path(tmp) / "expanded"
        stage.mkdir()
        proof = provenance()
        rows = {role: issue(role, catalogue, stage) for role in PINS}
        require(proof == provenance(), "producer changed during issue")
        doc = dict(binding=proof, roles=rows, usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
        pin = data.digest(root / "receipt.json")
        check = load("prospective", "all", pin)
        print(pin, check.summary(), rows["prospective"]["summary"], usage.process(), scope.report())


if __name__ == "__main__":
    main()
