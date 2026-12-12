"""Apply the frozen analogue vote on the existing strict V34 finalist decisions."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from numba import config, set_num_threads

from casmi.compile_cache import grant
from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.ion_transfer_ancestry import query_data
from scripts.discovery.ion_transfer_policy import direct
from scripts.discovery.ion_transfer_score import readout
from scripts.discovery.member_structures_chem import load_drawings
from scripts.v33 import reference_ceiling as base
from scripts.v33 import reference_ceiling_fit as fit
from scripts.v33 import reference_ceiling_inventory as index
from scripts.v33 import reference_ceiling_transfer as model
from scripts.v33 import response_transfer as previous

COEF = "9830760c41963abdf076420f0d43057a05825e93d3c67dd74796e58208d82dc9"


def calibrated():
    prior = json.loads((index.ROOT / "fit.json").read_bytes())
    contents = {k: prior[k] for k in ("available", "fit", "coefficients")}
    signed = hashlib.sha256(json.dumps(contents, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(signed == COEF, "changed coefficient file")
    pairs, rows, _ = fit.signed.load()
    assigned = fit.source.roles(pairs)
    enrolled = (
        (pairs["similarity"].to_numpy() >= 0.50) & (pairs["domain"].to_numpy() == "timstof")
    ) | assigned.diagnose
    lib = index.library()
    allowed = fit.assay.inventory(lib, rows.filter(np.repeat(enrolled, 2)))
    require(
        int(allowed.sum()) == prior["available"] and list(prior["coefficients"]) == fit.NAMES, "fit mismatch"
    )
    return model.Inventory.make(lib, allowed), np.array(list(prior["coefficients"].values()))


def finalists():
    panel, rows, _, menu, score, _, truth, _, _ = direct()
    _, _, md, query, _ = query_data(panel)
    root = previous.ROOT
    meta = json.loads(checked(root / "receipt.json", previous.RECEIPT).read_bytes())
    with np.load(checked(root / "judge.npz", meta["judge"]), allow_pickle=False) as h:
        fixed = dict(h)
    for name, array in (("score", score), ("truth", truth), ("start", menu.start)):
        require(np.array_equal(array, fixed[name]), "changed score order")
    eligible = previous.eligibility(fixed, True)["strict"]
    keep = eligible & (fixed["cross"] | fixed["within"])
    require(
        (int((fixed["cross"] & keep).sum()), int((fixed["within"] & keep).sum())) == (190, 461), "eligibility"
    )
    off, ids = [np.load(checked(root / key, meta["files"][key])) for key in ("duel_off.npy", "scan_ids.npy")]
    pair = np.repeat(np.arange(len(keep)), np.diff(off))
    require(np.array_equal(query[ids], fixed["pairs"][pair, 0]), "scan order")
    select = keep[pair]
    # Only public-control measurements in signed scan order. Raw owner IDs are absent from the voter.
    observed = md[ids[select]].select("row", "mode", "domain")
    challenge = fixed["pairs"][keep, 1:]
    keys = rows["mk"].to_numpy()[challenge]
    inverted = keys[:, 0] > keys[:, 1]
    require(np.array_equal(inverted, fixed["sign"][keep] < 0), "orientation mismatch")
    challenge[inverted] = challenge[inverted, ::-1]
    names = rows["smiles"].to_numpy()[challenge]
    _, words = load_drawings(set(names.ravel()))
    bits = base.bits_for(words, names.ravel()).reshape(len(challenge), 2, 32)
    return (
        fixed,
        keep,
        observed,
        np.repeat(np.arange(keep.sum()), np.diff(off)[keep]),
        rows["mk"].to_numpy()[challenge],
        bits,
    )


def issue(inv, beta, observed, ids, keys, bits):
    modes = np.where(observed["mode"].to_numpy() == "negative", 2, 1)
    unique, lookup = np.unique(np.stack([ids, modes], axis=1), axis=0, return_inverse=True)
    pair, polarity = unique.T
    selected, _ = inv.nearest(
        bits[pair].reshape(-1, 32), np.repeat(polarity, 2), np.repeat(keys[pair], 2, axis=0)
    )
    present = bits.any(2).all(1)
    raw = index.physical_scans()
    features = np.zeros((len(ids), len(fit.NAMES)))
    has_response = np.zeros(len(ids), bool)
    unique = np.zeros(len(ids), bool)
    for v, (j, sid, p) in enumerate(zip(ids, observed["row"], lookup, strict=True)):
        if not present[j]:
            continue
        scan = index.as_scan(raw, sid, modes[v] == 2)
        mols, scores = inv.donors([scan], selected[2 * p : 2 * p + 2], keys[j])
        has_response[v] = (scores > 0).any()
        unique[v] = fit.supported(scores)
        features[v] = fit.registered_features(bits[j], inv.fp[mols], scores)
    margins = {}
    raw_vote = features @ beta
    for k, x in (
        ("calibrated", raw_vote),
        ("plain", features[:, fit.NAMES.index("morgan_transfer")]),
        ("guarded", np.where(unique, raw_vote, 0.0)),
    ):
        margins[k] = np.bincount(ids, weights=x) / np.bincount(ids)
    return margins, present, np.bincount(ids, weights=has_response) == 0


def main():
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    inv, beta = calibrated()
    fixed, keep, observed, ids, keys, bits = finalists()
    margins, present, silent = issue(inv, beta, observed, ids, keys, bits)
    tims = np.bincount(ids, weights=observed["domain"].to_numpy() != "timstof") == 0
    near = np.array([model.tanimoto(pair[:1], pair[1:])[0, 0] for pair in bits]) >= 0.50
    matched = present & tims & near
    outcome = dict(direct=fixed["prior_rr"])
    report = {}
    for name in ("cross", "within"):
        take = fixed[name][keep]
        pairs = fixed["pairs"][keep][take]
        for model_name, x in margins.items():
            label = name + "_" + model_name
            outcome[label], cells = readout(
                fixed["start"],
                fixed["score"],
                fixed["truth"],
                fixed["prior_rr"],
                pairs,
                (x * fixed["sign"][keep])[take],
                fixed["weight"],
                {"matched": matched[take]},
            )
            report[label] = dict(
                **cells["all"],
                missing_bits=int((take & ~present).sum()),
                no_positive_evidence=int((take & silent & present).sum()),
                silent_nonzero=int((take & silent & (x != 0)).sum()),
                near_tims=cells["matched"],
            )
    masked = fixed["masked"]
    summary = paired(
        fixed["family"],
        dict(v13_C1C2=~masked, c3=masked, v13_C3=masked),
        outcome,
        [(key, "direct") for key in report],
    )
    for label, item in report.items():
        item["ci95"] = summary["contrasts"][label + " - direct"]["exact"]["ci95"]
    result = dict(rows=len(ids), report=report, usage=process(), coefficients=COEF, eligible=previous.RECEIPT)
    old = index.ROOT / "decisions.json"
    if old.exists():
        historical = json.loads(old.read_bytes())
        for name, metrics in historical["report"].items():
            require(all(report[name][k] == v for k, v in metrics.items()), "failed exact replay")
    print(result)
    (index.ROOT / "decisions.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
