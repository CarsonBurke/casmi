"""Expose measured edit anchors in native drawing order. No generated products needed."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import chem, usage
from casmi.inverse import analog_memory as retrieval
from casmi.inverse import analog_memory_local
from casmi.inverse import analog_memory_sites as kernel
from scripts.discovery import (
    analog_memory_donors,
    analog_memory_issue,
    analog_memory_raw,
    analog_memory_raw_release,
    observed_issue_release,
    observed_search,
    rel_ions,
)
from scripts.discovery import (
    analog_memory_local as local,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_raw.ROOT / "sites"
CATALOGUE = 90821723


def contract(role):
    require(role in analog_memory_raw.ROLES, "unsupported projection")
    return dict(
        schema="casmi.discovery.analog-sites.v1",
        role=role,
        search=observed_issue_release.PINS[role][0],
        raw=analog_memory_raw_release.PINS[role],
        donor=local.DONORS,
        catalog=observed_search.PINS["formula"],
        elements=list(chem.ELEMENTS),
        ion=rel_ions.FIT,
        promotion=False,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                kernel,
                analog_memory_local,
                retrieval,
                analog_memory_donors,
                analog_memory_issue,
                analog_memory_raw,
                observed_search,
                rel_ions,
            )
        },
        producer=data.digest(__file__),
    )


def inventory():
    path = observed_search.CATALOGUE / "group_formula.npy"
    require(data.digest(path) == observed_search.PINS["formula"], "changed catalogue composition")
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True, slots=True, eq=False)
class Anchors:
    """sid is exact graph_cache row or -1. site has native atom order and zero pad.

    support sums reliable orientation-resolved pair affinities. ambiguous is
    excluded orientation-tied mass. site stores how much support survives
    a change on each raw atom. Contrast with mean for a uniform-site null.
    """

    ids: np.ndarray
    sid: np.ndarray
    na: np.ndarray
    formula: np.ndarray
    mass: np.ndarray
    direct: np.ndarray
    shifted: np.ndarray
    site: np.ndarray
    support: np.ndarray
    ambiguous: np.ndarray
    peaks: np.ndarray
    role: str
    sha256: str

    @property
    def contrast(self):
        return self.site.max(2) - self.site.sum(2) / np.maximum(self.na, 1)

    def proposals(self, owner, formula):
        """Use arbitrary prospective compositions, including formulae with no indexed molecule.

        group is -1. branch references the supplied formula row. Caller is
        responsible for supplying only pre-outcome physical proposals.
        """
        owner, formula = np.asarray(owner), np.asarray(formula)
        require(
            owner.ndim == 1
            and owner.dtype.kind in "iu"
            and formula.shape == (len(owner), len(chem.ELEMENTS))
            and formula.dtype.kind in "iu"
            and (owner >= 0).all()
            and (owner < len(self.sid)).all()
            and (formula >= 0).all()
            and (formula < 32767).all(),
            "invalid proposed formula",
        )
        branch, col = np.nonzero(self.sid[owner] >= 0)
        who = owner[branch]
        delta = formula[branch].astype(np.int16) - self.formula[who, col]
        sel = kernel.single_edit(delta)
        return kernel.Edges(who[sel], col[sel], np.full(sel.sum(), -1, np.int32), branch[sel], delta[sel])

    def edges(self, routes=None):
        signed = observed_search.load(self.role, contract(self.role)["search"])
        require(np.array_equal(self.ids, signed.ids), "unknown raw order")
        if routes is not None:
            for key in ("owner", "group", "active"):
                require(
                    np.array_equal(getattr(routes, key), getattr(signed.routes, key)),
                    "different formula support",
                )
        return kernel.edges(self.sid, self.formula, signed.routes, inventory())


def reference(role, library, search):
    root = analog_memory_raw.ROOT / role
    receipt = analog_memory_raw.load(role)
    require(np.array_equal(receipt.owners, search.ids), "owner axis changed")
    binding = json.loads((root / "receipt.json").read_bytes())
    require(
        data.digest(root / "receipt.json") == analog_memory_raw_release.PINS[role],
        "different evidence binding",
    )
    with (root / "inputs.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == binding["sha256"], "changed alignments")
        f.seek(0)
        with np.load(f, allow_pickle=False) as x:
            neighbors = retrieval.Neighbors(x["rows"], x["features"], x["assignments"], None)
    analog_memory_issue.validate(neighbors, search.ions, library, None, role)
    return neighbors


def compute(role, search, library, archive, neighbors):
    start = perf_counter()
    output = kernel.locate(search.ions.values, library.values, archive, neighbors)
    report = dict(cold_s=perf_counter() - start)
    if role == "history":
        begin = perf_counter()
        repeat = kernel.locate(search.ions.values, library.values, archive, neighbors)
        report["warm_s"] = perf_counter() - begin
        require(
            all(np.array_equal(x, y) for x, y in zip(output, repeat, strict=True)), "unstable site evidence"
        )
    rows = neighbors.rows
    active = rows >= 0
    require(np.array_equal(search.banned, observed_search.exclusions(role)), "changed catalogue mask")
    valid = active & ~np.isin(archive.rows[rows], search.banned)
    # Excluded rows cannot re-enter generation even as an indirect parent.
    donor = archive.whole[rows]
    valid &= (donor[:, :, 0] == 0) & (donor[:, :, 6] == 128)
    formula = np.where(valid[:, :, None], donor[:, :, 8:24], 0).astype(np.int16)
    out = dict(
        ids=search.ids,
        sid=np.where(valid, archive.rows[rows], -1),
        na=np.where(valid, donor[:, :, 5], 0),
        formula=formula,
        mass=formula @ chem.ELEMENT_MASSES,
        direct=neighbors.features[:, :, 0].copy(),
        shifted=neighbors.features[:, :, 1].copy(),
        **output._asdict(),
    )
    for name in ("direct", "shifted", *output._fields):
        out[name][~valid] = 0
    report.update(
        owners=len(search),
        matched=int(active.sum()),
        removed=int((active & ~valid).sum()),
        excluded=int(np.isin(archive.rows[rows[active]], search.banned).sum()),
        external=int((out["sid"] >= CATALOGUE).sum()),
        oriented=int((output.support > 0).sum()),
        ambiguous=int((output.ambiguous > 0).sum()),
    )
    return out, report


def validate(a):
    valid = a.sid >= 0
    require(
        a.sid.shape == (len(a.ids), retrieval.KEEP)
        and a.site.shape == (*a.sid.shape, kernel.ATOMS)
        and a.formula.shape == (*a.sid.shape, len(chem.ELEMENTS))
        and np.array_equal(valid, a.na > 0)
        and not a.site[np.arange(kernel.ATOMS) >= a.na[:, :, None]].any()
        and np.isfinite(a.site).all()
        and (a.site >= 0).all()
        and np.all(a.support + a.ambiguous <= a.direct + a.shifted + 1e-5)
        and np.all(a.site.max(2) <= a.support + 1e-5)
        and np.array_equal(a.peaks > 0, a.support > 0)
        and (a.na <= kernel.ATOMS).all()
        and not np.isin(a.sid[valid], observed_search.exclusions(a.role)).any(),
        "incorrect orientation, over-allocation or banned parent",
    )
    return a


def issue(scope):
    library = rel_ions.load_fit()
    archive = analog_memory_donors.load(local.DONORS)
    require(np.array_equal(archive.owners, library.owners), "different donor drawing")
    physical = inventory()
    ROOT.mkdir(parents=True, exist_ok=True)
    for role in ("history", "prospective"):
        header = contract(role)
        search = observed_search.load(role, header["search"])
        neighbors = reference(role, library, search)
        arrays, stats = compute(role, search, library, archive, neighbors)
        a = validate(Anchors(**arrays, role=role, sha256=""))
        result = kernel.edges(a.sid, a.formula, search.routes, physical)
        owner, column = result.owner, result.column
        resolved = a.contrast > 1e-6
        any_delta = np.any(result.delta != 0, axis=1)
        live = resolved[owner, column]
        stats.update(
            edges=len(owner),
            with_parent=len(np.unique(owner)),
            oriented_parent=len(np.unique(owner[live])),
            delta=len(np.unique(owner[any_delta])),
            delta_oriented=len(np.unique(owner[live & any_delta])),
            oriented_owner=int(resolved.any(1).sum()),
        )
        require(
            header == contract(role) and not (ROOT / role).exists(), "changed protocol or existing release"
        )
        with TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp) / "release"
            stage.mkdir()
            np.savez(stage / "inputs.npz", **arrays)
            doc = dict(
                header=header,
                sha256=data.digest(stage / "inputs.npz"),
                report=stats,
                scope=scope.report(),
                process=usage.process(),
            )
            (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            stage.rename(ROOT / role)
        print(role, data.digest(ROOT / role / "receipt.json"), stats, flush=True)


def load(role):
    from scripts.discovery import analog_memory_sites_release

    spec = contract(role)
    pin = analog_memory_sites_release.PINS[role]
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"receipt.json", "inputs.npz"}
        and all(p.is_file() and p.stat().st_nlink == 1 and not p.is_symlink() for p in root.iterdir()),
        "unsafe site projection",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "unknown site projection")
    doc = json.loads(raw)
    require(doc["header"] == spec, "different site protocol")
    with (root / "inputs.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "changed site payload")
        f.seek(0)
        with np.load(f, allow_pickle=False) as payload:
            arrays = dict(payload)
    for item in arrays.values():
        item.setflags(write=False)
    return validate(Anchors(**arrays, role=role, sha256=pin))


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
    print(usage.process(), scope.report())
