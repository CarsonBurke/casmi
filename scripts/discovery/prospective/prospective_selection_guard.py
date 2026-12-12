"""One direct chemistry veto over an immutable sample of public structures.

Only a diagnostic on this sample is admissible. No private roster participates.
"""

from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import CACHE, ValueStore, cached_values
from casmi.compile_cache import grant
from casmi.structure.skeleton import check_skeleton
from scripts.discovery import external_prior_scaffolds as scaffolds
from scripts.discovery import prospective_inventory as inventory
from scripts.discovery import prospective_public_controls as public
from scripts.discovery import refit_catalogue_build as cat
from scripts.discovery import selection_sample as sample
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_selection_guard_20261212")
INPUT = "340874e553aa1ab040e9f2c271b9085c351839cd1700eab780749189376be159"
SID = "69ba8c7a54fe4ab14a9e7d4692b280cf716851287305742abda963c7b9e79359"


def provenance():
    return dict(
        **public.provenance(),
        axis=INPUT,
        sid=SID,
        producer=sha(__file__),
        role="catalogue-chemistry diagnostic only, outside all protected comparisons",
        private_scope=False,
        direct_only=True,
        helpers_extra={m.__name__: sha(m.__file__) for m in (cat, sample, inventory, scaffolds)},
        catalogue=cat.META,
        skeleton=cat.PINS["skel"],
        stored_keys=inventory.PINS,
    )


def base_veto(raw, metric, cert, previous_keys, previous_cert):
    require(
        raw.ndim == metric.ndim == cert.ndim == 1
        and len(raw) == len(metric) == len(cert)
        and previous_keys.dtype == raw.dtype == metric.dtype == np.dtype("S14"),
        "unexpected public keys",
    )
    return (
        (np.char.str_len(raw) != 14)
        | (np.char.str_len(metric) != 14)
        | (cert == 0)
        | np.isin(raw, previous_keys)
        | np.isin(metric, previous_keys)
        | np.isin(cert, previous_cert)
    )


def scaffold_hits(core, previous):
    require(not previous.null_count(), "missing public core")
    # Acyclic structures have no scaffold and do not collapse into one component.
    return (
        core.is_null().to_numpy()
        | ((core.fill_null("") != "") & core.is_in(previous.implode()).fill_null(False)).to_numpy()
    )


def cores(names):
    unique = names.unique(maintain_order=True)
    store = ValueStore(
        CACHE / "murcko_stereo_free_v1", {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    )
    first = store.get(unique).select("smiles", scaffold="parsed_scaffold")
    missing = unique.to_frame().join(first, on="smiles", how="anti")
    second = cached_values(
        CACHE / "murcko_scaffolds_stereo_free",
        missing["smiles"].to_list(),
        scaffolds.murcko,
        {"scaffold": pl.String},
        workers=grant(),
        chunk=128,
    )
    return names.to_frame().join(
        pl.concat([first, second]), on="smiles", how="left", maintain_order="left", validate="m:1"
    )["scaffold"]


def selected(name, ids):
    # Sampling fewer than 0.15% of a 90.8M-row source, authenticate the selected bytes.
    array = np.load(cat.ISO / (name + ".npy"), allow_pickle=False, mmap_mode="r")
    require(len(array) == 90821723 and ids.min() >= 0 and ids.max() < len(array), "wrong catalogue axis")
    array._mmap.madvise(mmap.MADV_RANDOM)
    return np.ascontiguousarray(array[ids])


def catalogue(ids):
    require(sha(cat.ISO / "meta.json") == cat.META, "wrong catalogue")
    check_skeleton(json.loads((cat.ISO / "meta.json").read_bytes())["skeleton"], "isomers")
    for name in ("key", "key_rows"):
        require(sha(cat.ISO / (name + ".npy")) == inventory.PINS[name], "changed metric witnesses")
    raw = selected("ik14", ids)
    cert = cat._read("skel")[ids]
    metric = np.concatenate([cat._keys(block)[0] for block in np.array_split(ids, 8)])
    return raw, metric, cert


def names(ids):
    heap = cat._read("smiles_heap")
    off = cat._read("smiles_off")
    return pl.Series("smiles", [heap[off[r] : off[r + 1]].tobytes().decode() for r in ids], pl.String)


def run(scope):
    require(not ROOT.exists(), "already issued")
    binding = provenance()
    ids, _ = sample.load(INPUT)
    require(sha(sample.AXIS / "sid.npy") == SID, "wrong sample")
    raw, metric, cert = catalogue(ids)
    table, canonical, old_cert = public.public()
    old_keys = public.aliases(table, canonical).to_numpy().astype("S14")
    deny = base_veto(raw, metric, cert, old_keys, old_cert)
    active = np.flatnonzero(~deny)
    print("Measured base", len(active), usage.process(), flush=True)
    audit = dict(unresolved=int((metric == b"").sum()), after_base=len(active))

    def digest(a):
        return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

    selected_hashes = dict(raw=digest(raw), canonical=digest(metric), cert=digest(cert))
    if len(active):
        old_core, old_bits = public.public_features(table["smiles"])
        bits = selected("fp", ids[active])
        selected_hashes["bits"] = digest(bits)
        require(bits.shape == (len(active), 32) and bits.dtype == np.uint64, "wrong Morgan bits")
        ok = bits.any(1)
        deny[active[~ok]] = True
        hit, audit["morgan"] = public.relation.hits(bits[ok], old_bits)
        deny[active[ok]] = hit
        active = np.flatnonzero(~deny)
        audit["after_morgan"] = len(active)
        if len(active):
            words = names(ids[active])
            features = cores(words)
            selected_hashes["cores"] = digest(pl.DataFrame([words, features]).hash_rows().to_numpy())
            deny[active] = scaffold_hits(features, old_core)
    audit["survive"] = int((~deny).sum())
    require(binding == provenance() and sha(sample.AXIS / "sid.npy") == SID, "changed contract")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        out = Path(tmp) / "release"
        out.mkdir()
        np.save(out / "veto.npy", deny, allow_pickle=False)
        receipt = dict(
            binding=binding,
            counts=audit,
            selected_hashes=selected_hashes,
            veto=sha(out / "veto.npy"),
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
        out.rename(ROOT)
    print(sha(ROOT / "receipt.json"), audit, receipt["veto"], receipt["process"], receipt["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
