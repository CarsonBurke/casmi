"""Publish single-acquisition V34 features for fixed Direct finalist comparisons."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.discovery import ion_transfer as transfer
from scripts.discovery import ion_transfer_policy as policy
from scripts.discovery import ion_transfer_score as legacy
from scripts.discovery.ion_transfer_sources import checked_source
from scripts.v33 import ion_direction_score as scorer
from scripts.v33 import response_inputs as base
from scripts.v33.blind_split import _sha

ROOT = Path("data/tmp/v34_transfer_20261211")
TRAINING = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"
POLICIES = ("cross", "within", "leaders", "top2", "top3", "top4", "top5")


def nominate(starts, formula, generated, score, keys):
    """Make disjoint swaps within each policy and share identical votes across policies."""
    edges = {name: [] for name in POLICIES}
    for i, (a, b) in enumerate(zip(starts, np.r_[starts[1:], len(score)], strict=True)):
        order = a + np.lexsort((keys[a:b], -score[a:b]))
        groups, channels = {}, {}
        for rank, j in enumerate(order):
            if 0 < rank < 5:
                edges[f"top{rank + 1}"].append((i, order[0], j))
            channels.setdefault(generated[j], j)
            if not formula[j]:
                continue
            if rank < 25:
                groups.setdefault(formula[j], {})
            if formula[j] in groups:
                groups[formula[j]].setdefault(generated[j], j)
        if len(channels) == 2:
            edges["leaders"].append((i, *channels.values()))
        edges["cross"].extend((i, *group.values()) for group in groups.values() if len(group) == 2)
    edges["within"] = list(map(tuple, policy.offers(starts, formula, generated, score, keys)))
    union = sorted(set().union(*edges.values()))
    pairs = np.asarray(union, np.int64).reshape(-1, 3)
    masks = {}
    for name, offered in edges.items():
        selected = set(offered)
        mask = np.array([pair in selected for pair in union], bool)
        slots = pairs[mask, 1:].ravel()
        require(len(np.unique(slots)) == len(slots), "overlapping interventions")
        masks[name] = mask
    return pairs, masks


def schedule(query, index, valid):
    candidates = np.flatnonzero(valid)
    candidates = candidates[np.argsort(index[candidates], kind="stable")]
    left = np.searchsorted(index[candidates], query)
    length = np.searchsorted(index[candidates], query, "right") - left
    require((length > 0).all(), "empty challenge")
    off = np.r_[0, length.cumsum()]
    ids = candidates[np.arange(off[-1]) + np.repeat(left - off[:-1], length)]
    require(np.array_equal(index[ids], np.repeat(query, length)), "wrong scan mapping")
    return off, ids


def gates(d, pairs):
    all_gates = transfer.gates(d, pairs, np.ones(len(pairs), bool))
    idx = pairs[:, 0]
    query = np.logical_or.reduce([x["skeleton"] | x["oof_skeleton"] for x in d["query"].values()])
    owners = np.arange(len(d["family"]))
    exposure = np.zeros(len(owners), bool)
    for flags in d["query"].values():
        for k, v in flags.items():
            if k != "formula":
                exposure |= v
    require(np.all(~query | exposure), "missed skeleton")
    exclude = transfer.ancestry.closed_family(d["family"], exposure)
    endpoint = np.logical_or.reduce(
        [v for roles in d["candidate"].values() for k, v in roles.items() if k != "formula"]
    )
    strict = np.logical_and.reduce(list(all_gates.values()))
    skeleton = (
        ~exclude[idx] & ~endpoint & all_gates["historical"] & all_gates["cache"] & all_gates["condition"]
    )
    require((~strict | skeleton).all(), "invalid exposure ordering")
    return strict, skeleton


def project(*, legacy_zero_domain: bool = False):
    ancestor = json.loads(checked(transfer.AUDIT, legacy.AUDIT_SHA).read_bytes())
    for filename, digest in ancestor["sources"].items():
        checked_source(Path(policy.__file__).with_name(filename), digest)
    manifest = json.loads(checked(base.ROOT / "receipt.json", TRAINING).read_bytes())
    checked(Path(base.__file__), manifest["sources"]["projection"])
    checked(Path(scorer.__file__), legacy.ADAPTER_SHA)
    scorer.contracts()
    require(manifest["pairs"] == scorer.PAIR_SHA, "wrong ion pairs")
    panel, rows, issued, menu, direct, within, truth, weight, details = policy.direct()
    keys = rows["mk"].to_numpy()
    generated = rows["generated"].to_numpy()
    pairs, rules = nominate(menu.start, rows["formula"].to_numpy(), generated, direct, keys)
    require(set(map(tuple, pairs[rules["within"]])) == set(map(tuple, within)), "changed within comparisons")
    d = transfer.ancestry.measure(panel, rows, issued, pairs, legacy_zero_domain=legacy_zero_domain)
    strict, skeleton = gates(d, pairs)
    # Only technical availability determines which rows enter the inference files.
    eligible = policy.supported_pairs(direct, pairs) & d["graphs"] & (d["sizes"][pairs[:, 0]] > 0)
    incumbent = pairs[eligible]
    idx, first, second = incumbent.T
    reverse = keys[first] > keys[second]
    require((keys[first] != keys[second]).all(), "duplicate metric keys")
    mol = d["rows"][eligible].copy()
    mol[reverse] = mol[reverse, ::-1]
    duel_off, scan_ids = schedule(idx, d["query_index"], d["valid"])
    votes = np.repeat(mol, np.diff(duel_off), axis=0)
    judge = dict(
        pairs=incumbent,
        sign=np.where(reverse, -1, 1),
        strict=strict[eligible],
        skeleton=skeleton[eligible],
        family=d["family"],
        masked=panel["masked_c3"].to_numpy(),
        start=menu.start,
        generated=generated,
        truth=truth,
        score=direct,
        prior_rr=details["rr"],
        weight=weight,
        **{name: mask[eligible] for name, mask in rules.items()},
    )
    old = judge["strict"] & judge["within"]
    previous = ancestor["report"]["steps"]["cache"]
    require(
        old.sum() == previous["duels"] and np.diff(duel_off)[old].sum() == previous["scans"],
        "previous transfer support changed",
    )
    coverage = dict(
        all=len(pairs),
        graphs=int(d["graphs"].sum()),
        passed=len(incumbent),
        votes=len(scan_ids),
        available={k: int(judge[k].sum()) for k in POLICIES},
        strict={k: int((judge[k] & judge["strict"]).sum()) for k in POLICIES},
        skeleton={k: int((judge[k] & judge["skeleton"]).sum()) for k in POLICIES},
        exposure=d["train"],
    )
    return d["packed"], scan_ids, votes, duel_off, judge, coverage


def project_features(store, spectra, scan_ids, rows):
    """Exactly one scan per vote. The dummy offsets contribute no second observation."""
    require(rows.shape == (len(scan_ids), 2) and rows.dtype == np.int64, "wrong graph rows")
    obs = scorer.single_inputs(spectra, scan_ids)
    x = scorer.paths.pathways(store, rows.ravel(), spectra, np.repeat(scan_ids, 2), obs)
    q = obs.context
    off = obs.off[::2].copy()
    require(
        x.shape == (len(q), 2, 78) and q.shape == (off[-1], 8) and len(off) == len(scan_ids) + 1,
        "wrong observation shape",
    )
    with np.load(scorer.fit.PARAMETERS, allow_pickle=False) as weights:
        model = scorer.fit.load_model("local_query", weights)
    prior = scorer.base.infer(
        model, torch.from_numpy(x[:, :, : scorer.paths.LOCAL]), torch.from_numpy(q), np.arange(len(q))
    ).astype(np.float32)
    for a in (x, q, prior):
        require(a.dtype == np.float32 and np.isfinite(a).all(), "invalid transfer features")
    return dict(x=x, q=q, off=off, prior=prior, scan_ids=scan_ids, rows=rows)


def load(receipt_sha, root=ROOT):
    """Return inference-only arrays and the packed spectra used by all optional adapters."""
    meta = json.loads(checked(root / "receipt.json", receipt_sha).read_bytes())
    require(meta["training"] == TRAINING and meta["schema"] == "casmi.v34.transfer.v1", "wrong projection")
    for name, sha in meta["files"].items():
        checked(root / name, sha)
    inputs = {
        k: np.load(root / (k + ".npy"), mmap_mode="c", allow_pickle=False)
        for k in ("x", "q", "off", "prior", "scan_ids", "rows", "duel_off")
    }
    return inputs, PackedSpectra.load(root / "spectra")


def run(*, root=ROOT, legacy_zero_domain: bool = False):
    require(not root.exists(), "transfer already published")
    torch.set_num_threads(grant())
    spectra, ids, rows, duel_off, judge, coverage = project(legacy_zero_domain=legacy_zero_domain)
    print(coverage, process(), flush=True)
    store = MolStore(mol_cache())
    data = project_features(store, spectra, ids, rows)
    data["duel_off"] = duel_off
    with TemporaryDirectory(dir=root.parent) as scratch:
        target = Path(scratch)
        for name, a in data.items():
            np.save(target / (name + ".npy"), a, allow_pickle=False)
        spectra.save(target / "spectra")
        np.savez(target / "judge.npz", **judge)
        receipt = dict(
            schema="casmi.v34.transfer.v1",
            training=TRAINING,
            audit=legacy.AUDIT_SHA,
            projection=_sha(Path(__file__)),
            ancestry=_sha(Path(transfer.ancestry.__file__)),
            instrument_mode="legacy-zero" if legacy_zero_domain else "measured",
            store=store.root.name,
            coverage=coverage,
            scans=len(ids),
            peaks=len(data["x"]),
            shapes={k + ".npy": list(a.shape) for k, a in data.items()},
            dtypes={k + ".npy": str(a.dtype) for k, a in data.items()},
            files={str(p.relative_to(target)): _sha(p) for p in sorted(target.rglob("*.npy"))},
            judge=_sha(target / "judge.npz"),
            convention="Signed column 0 over column 1. Single-scan votes. No co-detection labels.",
            allow_promotion=False,
        )
        (target / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        os.rename(target, root)
    print(_sha(root / "receipt.json"), receipt["shapes"], process())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument(
        "--legacy-zero-domain",
        action="store_true",
        help="Reproduce historical all-timsTOF inputs in a separate export.",
    )
    args = parser.parse_args()
    with Scope() as usage:
        run(root=args.output_dir, legacy_zero_domain=args.legacy_zero_domain)
    print(usage.report())
