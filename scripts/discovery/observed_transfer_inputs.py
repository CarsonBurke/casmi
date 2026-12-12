"""Stage a bounded raw candidate projection, reading every distinct physical ID once."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release, observed_search, rel_issue, rel_sites
from scripts.discovery import refit_model_data as data
from scripts.discovery import transfer_prior_lookup as prior
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_transfer_20261212")
ROLES = tuple(observed_issue_release.PINS)
FIELDS = ("sid", "groups", "native", "scores")


def binding(role):
    require(role in ROLES, "bad observation role")
    search, tape, menu = observed_issue_release.PINS[role]
    return dict(
        schema="casmi.discovery.observed-transfer.inputs.v1",
        role=role,
        menu=menu,
        tape=tape,
        search=search,
        priors=prior.provenance(role == "history"),
        graph=rel_sites.DATABASE,
        generation=rel_sites.GENERATION,
        projection=data.digest(rel_sites.__file__),
        observed=data.digest(observed_search.__file__),
        rank=data.digest(rank.__file__),
        producer=data.digest(__file__),
        policies=list(rank.POLICIES),
        allow_promotion=False,
    )


def extract(role):
    bank, layout, z, menus = rank.open_all(role, *observed_issue_release.PINS[role])
    require(
        tuple(menus) == rank.POLICIES
        and np.array_equal(bank.ids, bank.search.ids)
        and bank.search.binding["role"] == role
        and np.array_equal(bank.search.banned, observed_search.exclusions(role)),
        "changed base axes or mask",
    )
    for m in menus.values():
        live = m.valid
        places = m.positions[live]
        require(
            np.array_equal(m.ids, bank.ids)
            and np.array_equal(np.minimum(rank.DEPTH, np.diff(layout.offsets)), live.sum(1))
            and np.array_equal(m.native[live], z[0, places])
            and np.isfinite(m.scores).all()
            and not np.isin(m.sid[live], bank.search.banned, kind="sort").any()
            and np.array_equal(m.groups >= 0, live),
            "changed physical support",
        )
    arrays = {k: np.stack([getattr(m, k) for m in menus.values()]) for k in FIELDS}
    return dict(ids=bank.ids, ions=bank.search.ions.values, **arrays)


def project(role, scope):
    root = ROOT / role / "input"
    proof = binding(role)
    require(not root.exists() and not root.is_symlink(), "projection exists")
    arrays = extract(role)
    ids = np.unique(arrays["sid"]).astype(np.int64)
    ids = ids[ids >= 0]
    stats = {}
    arrays["physical"] = ids
    arrays["sites"] = rel_sites.read(ids, stats=stats)
    arrays["public"] = prior.project(ids, masked=role == "history")
    require(
        stats["unique"] == len(ids)
        and arrays["sites"][..., 0].any(1).all()
        and arrays["public"].any(1).all()
        and proof == binding(role),
        "unsupported public lookup or changed producer",
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "input"
        stage.mkdir()
        path = stage / "inputs.npz"
        np.savez(path, **arrays)
        doc = dict(
            binding=proof,
            usage=usage.process(),
            scope=scope.report(),
            sha256=data.digest(path),
            owners=data.sha(arrays["ids"]),
            bytes=path.stat().st_size,
            retained=int((arrays["sid"] >= 0).sum()),
            stats=stats,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2))
        stage.rename(root)
    print(role, data.digest(root / "receipt.json"), doc, flush=True)


def load(role, pin):
    root = ROOT / role / "input"
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"receipt.json", "inputs.npz"},
        "wrong transfer inputs",
    )
    doc = json.loads(rel_issue._read(root / "receipt.json", pin, 32768))
    require(doc["binding"] == binding(role), "changed observation binding")
    path = root / "inputs.npz"
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and path.stat().st_size == doc["bytes"]
        and data.digest(path) == doc["sha256"],
        "changed input bytes",
    )
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    menus = {
        p: SimpleNamespace(**{name: arrays[name][i] for name in FIELDS}) for i, p in enumerate(rank.POLICIES)
    }
    require(data.sha(arrays["ids"]) == doc["owners"], "different input roster")
    return arrays, menus


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    args = parser.parse_args()
    with usage.Scope() as allocation:
        project(args.role, allocation)
