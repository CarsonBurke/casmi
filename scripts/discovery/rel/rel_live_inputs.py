"""Attach each historical ion and atom to its signed acquisition or drawing.

The approved retained offers fix the candidate set. Neither their original order
nor their source enters the network. Only the Structure energy chooses an order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure import graph
from scripts.discovery import (
    challenge_live_adaptive as structure,
)
from scripts.discovery import (
    challenge_live_measure,
    choice_observations,
    common_e,
    inverse_live,
    inverse_live_issue,
    rel_ions,
    rel_ions_encode,
)
from scripts.discovery import (
    inverse_live_inputs as source,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_live_20261212")
INPUTS = ROOT / "inputs"
REFERENCE = "b8b13dea96ae705c13f32496367d743547ee12cba5fb832396c726118750ee0f"
N = 845
SCANS = 2053
CONTROL = "structure"


def binding():
    from scripts.discovery import rel_sites

    return dict(
        issuer=common_e.sha(__file__),
        slots=common_e.SLOTS,
        features=inverse_live_issue.FEATURES,
        raw=source.RAW_SHA,
        scans=structure.SUPPLEMENT,
        reference=REFERENCE,
        fit=structure.FIT,
        graph=graph.store_digest(),
        sources={
            m.__name__: common_e.sha(m.__file__)
            for m in (
                inverse_live,
                inverse_live_issue,
                source,
                structure,
                rel_ions,
                rel_ions_encode,
                rel_sites,
            )
        },
        allow_promotion=False,
    )


def components():
    root = structure.ROOT / "issue"
    doc = json.loads(checked(root / "receipt.json", REFERENCE).read_bytes())
    h = doc["binding"]
    require(
        h == structure.binding() and h["modes"][CONTROL] == "original" and h["axes"][0] == "native",
        "changed historical projection",
    )
    with np.load(checked(root / "energies.npz", doc["sha256"]), allow_pickle=False) as z:
        native, explicit, learned = z["prices"][h["arms"].index(CONTROL), :3, : common_e.N].copy()
    require(
        native.dtype == np.float32
        and native.shape == (common_e.N,)
        and np.isfinite(native).all()
        and np.allclose(native, explicit + learned, atol=2e-5, rtol=1e-6),
        "inconsistent native projection",
    )
    return native, explicit, learned


def baseline():
    return components()[0]


def observations(ids):
    raw = source.raw_inputs().partition_by("molecule_id", as_dict=True)
    batch = inverse_live.acquisitions(
        [raw[(source.base.opaque(k),)].to_dicts() for k in ids], inverse_live.adducts()
    )
    root = challenge_live_measure.SUPPLEMENT
    doc = json.loads(checked(root / "receipt.json", structure.SUPPLEMENT).read_bytes())
    with np.load(checked(root / "delta.npz", doc["sha256"]), allow_pickle=False) as z:
        require(
            doc["binding"]["features"] == inverse_live_issue.FEATURES
            and doc["binding"]["raw"] == source.RAW_SHA
            and np.array_equal(batch.owner_offsets, z["offsets"])
            and np.array_equal(batch.scan, np.arange(SCANS)),
            "changed acquisition order",
        )
    ions = rel_ions.encode(batch)
    lengths = np.diff(batch.owner_offsets)
    require(
        np.array_equal(ions.owners, np.arange(N))
        and np.array_equal(ions.values[:, 0, 9], lengths)
        and np.array_equal(
            np.unique((batch.owner_offsets[:-1, None] + ions.values[:, :, 5].astype(np.int64))[ions.valid]),
            batch.scan,
        ),
        "scan omitted from measurement",
    )
    return ions.values, dict(
        scans=len(batch),
        multi=int((lengths > 1).sum()),
        available=len(batch.mz),
        selected=int(ions.valid.sum()),
        retained_power=float(np.mean(ions.values[:, :, 3].sum(1) / lengths)),
    )


def drawing_names(smiles, drawing):
    """Cross-check the index by the exact literal sort used by inverse_live.structures."""
    names, order = np.unique(np.asarray(smiles), return_inverse=True)
    require(np.array_equal(order.ravel(), drawing), "graph and fingerprint rows disagree")
    return pl.Series("smiles", names)


def sites(names):
    from scripts.discovery import rel_sites

    cache = graph.graph_cache()
    mapping = names.to_frame().join(
        cache.found(names), on="smiles", how="left", validate="1:1", maintain_order="left"
    )
    known = mapping["row"].is_not_null().to_numpy()
    rows = mapping["row"].fill_null(-1).to_numpy()
    out = np.empty((len(names), 48, 8), np.uint8)
    sources = {"shared": {}}
    out[known] = rel_sites.read(rows[known], stats=sources["shared"])
    if not known.all():
        # Existing drawings stay read-only. Any open-ended products use a persistent overlay.
        overlay = graph.DrawnCache(ROOT / "overlay" / cache.root.name)
        missing = names.filter(pl.Series(~known))
        extra = overlay.rows(missing, workers=grant())
        sources["overlay"] = {}
        out[~known] = rel_sites.encode(overlay.columns(), extra, stats=sources["overlay"])
    require(out.any(axis=(1, 2)).all(), "empty graph among retained keys")
    return out, sources


@dataclass(frozen=True)
class History:
    values: np.ndarray
    sites: np.ndarray
    prices: np.ndarray
    owner: np.ndarray
    keys: np.ndarray

    @property
    def valid(self):
        return self.values[:, :, 0] > 0

    def selected(self):
        """Stable, label-free and complete. Return original physical position or -1 for padding."""
        return select(self.owner, self.keys, self.prices, len(self.values))


def select(owner, keys, prices, n):
    require(
        owner.ndim == 1
        and owner.dtype.kind == "i"
        and owner.shape == keys.shape == prices.shape
        and keys.dtype.kind == "U"
        and np.isfinite(prices).all()
        and n > 0
        and np.array_equal(np.unique(owner), np.arange(n)),
        "invalid historical slots",
    )
    identity = np.lexsort((keys, owner))
    require(
        ((np.diff(owner[identity]) != 0) | (keys[identity][1:] != keys[identity][:-1])).all(),
        "repeated key in historical menu",
    )
    length = np.bincount(owner)
    order = np.lexsort((keys, -prices, owner))
    out = np.full((n, length.max()), -1, np.int64)
    out[np.arange(out.shape[1]) < length[:, None]] = order
    return out


def load(pin):
    doc = json.loads(checked(INPUTS / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "different live input producer")
    physical = inverse_live_issue.load()["pooled"]
    with np.load(checked(INPUTS / "overlay.npz", doc["sha256"]), allow_pickle=False) as z:
        values, table, keys, ids = (z[k] for k in ("ions", "sites", "keys", "ids"))
    require(
        table.shape == (len(physical.bits), 48, 8)
        and table.dtype == np.uint8
        and table.any(axis=(1, 2)).all()
        and values.shape == (N, rel_ions_encode.PEAKS, rel_ions_encode.FEATURES)
        and values.dtype == np.float32
        and np.isfinite(values).all()
        and (values[:, 0, 0] > 0).all()
        and keys.dtype == np.dtype("U14")
        and ids.shape == (N,)
        and choice_observations.slot_hash(ids[physical.owner], keys) == common_e.SLOTS,
        "misaligned structure or ion observations",
    )
    history = History(values, table[physical.drawing], baseline(), physical.owner, keys)
    require(common_e.digest(history.selected()) == doc["selection"], "different physical order")
    return history


def main():
    require(not INPUTS.exists(), "existing observation release")
    with usage.Scope() as scope:
        proof = binding()
        physical = inverse_live_issue.load()["pooled"]
        ids, owner, tab = source.offers()
        require(
            np.array_equal(physical.owner, owner) and tab["mk"].str.len_chars().eq(14).all(),
            "changed owner or key",
        )
        keys = tab["mk"].to_numpy().astype("U14")
        selected = select(physical.owner, keys, baseline(), N)
        names = drawing_names(tab["smiles"].to_numpy(), physical.drawing)
        ions, stats = observations(ids)
        table, extra = sites(names)
        require(binding() == proof, "changed input code while projecting")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT, prefix=".inputs-") as tmp:
        stage = Path(tmp)
        output = stage / "overlay.npz"
        np.savez(output, ions=ions, sites=table, keys=keys, ids=ids.to_numpy().astype(str))
        report = dict(
            binding=proof,
            sha256=common_e.sha(output),
            selection=common_e.digest(selected),
            shape=list(selected.shape),
            drawings=len(names),
            graphs=extra,
            observations=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(INPUTS)
    print(common_e.sha(INPUTS / "receipt.json"), report)


if __name__ == "__main__":
    main()
