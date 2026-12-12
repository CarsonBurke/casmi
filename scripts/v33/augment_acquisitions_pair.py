"""Global reference exclusion union and matched raw training arms."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import process
from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import augment_acquisitions_materialize as material
from scripts.v33 import augment_acquisitions_plan as plan
from scripts.v33 import training_slates as train

MEASURED = "7923504440570a8b828110a022431a148917bbfdf912d56a1cd1b5ba1416a939"
PAIR = acq.ROOT / "pair"
ARMS = ("control", "augmented")
ORIGINAL = train.ROOT / "inputs"


def selection(source):
    measured = acq.ROOT / "measured_v2.json"
    train._check_hash(measured, MEASURED)
    report = json.loads(measured.read_bytes())
    require(
        report["selection_sha256"] == material.SELECTION_SHA and report["allow_promotion"] is False,
        "wrong acquisition selection",
    )
    train._check_hash(acq.ROOT / "test.parquet", report["test_sha256"])
    picked, summary = material._selection(source)
    plan.excluded(source)
    return picked, summary


def _additional(panel, picked, library, existing):
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    queries = load_test_bags(acq.ROOT / "test.parquet")
    hidden = np.zeros(library.n_spec, dtype=bool)
    hidden[existing] = True
    new_count = 0
    all_rows = []
    for q, chosen, (uid, orig) in zip(
        queries, picked, panel.select("id", "scan_ids").iter_rows(), strict=True
    ):
        require(
            q.molecule_id == uid and len(chosen) == len(q.scans) and set(orig) <= set(chosen),
            "different observation roster",
        )
        all_rows.extend(chosen)
        additions = [i for i, sid in enumerate(chosen) if sid not in orig]
        if not additions:
            continue
        scans = bag_to_reflib_scans(q)
        require(len(scans) == len(chosen), "invalid scan entering reference exclusions")
        new_count += len(additions)
        hide = library.eval_exclusions(
            [scans[i] for i in additions], (), own_rows=[chosen[i] for i in additions]
        )
        hidden[hide] = True
    require(not np.isin(library.spec_orig_row[~hidden], all_rows).any(), "visible original acquisition")
    remaining = set(library.mol_metric_key[np.unique(library.spec_mol[~hidden])].tolist())
    keys = panel.filter(panel["regime"] == "C1")["truth_key"]
    return np.flatnonzero(hidden).tolist(), dict(
        n_new=new_count, n_c1_remaining=sum(k.encode() in remaining for k in keys)
    )


def _write_arm(folder, test, refs, arm):
    inputs = folder / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "test.parquet").symlink_to(test.resolve())
    (inputs / "seed.pt").symlink_to((ORIGINAL / "seed.pt").resolve())
    (inputs / "references.json").symlink_to("../../references.json")
    mask = json.loads((ORIGINAL / "catalogue.json").read_bytes())
    mask["sha256"].update(test_pq=train._sha(test), reference_exclusions=train._sha(refs))
    train._write(inputs / "catalogue.json", mask)
    old = json.loads((train.ROOT / "plan.json").read_bytes())
    current = dict(
        version=1,
        arm=arm,
        allow_promotion=False,
        split_sha256=train.ARM_A_SHA256,
        n_queries=old["n_queries"],
        forward_sha256=old["forward_sha256"],
        spec2fp_sha256=old["spec2fp_sha256"],
        provenance=train._provenance(inputs),
        plan_sha256=acq.PLAN,
        measured_sha256=MEASURED,
        guard_sha256=plan.GUARD,
    )
    train._write(folder / "plan.json", current)
    return train._sha(folder / "plan.json")


def build():
    from numba import set_num_threads

    from casmi.retrieval.reflib_v2 import Reflib
    from scripts.kaggle.run_v33_serve import catalogue_input_hashes

    set_num_threads(1)
    require(not PAIR.exists(), "pair already published")
    _, panel, _ = acq._original()
    picked, summary = selection(panel)
    db = Path("data/e2s/isomers")
    dataset = train.DATASET
    hashes = catalogue_input_hashes(
        ORIGINAL / "test.parquet",
        ORIGINAL / "references.json",
        db,
        dataset / "curated_prior_v2.parquet",
        dataset / "curated_missing_structures_v2.parquet",
        dataset / "reflib_v2",
    )
    mask = json.loads((ORIGINAL / "catalogue.json").read_bytes())
    require(mask["sha256"] == hashes, "different catalogue or reference library")
    old = json.loads((ORIGINAL / "references.json").read_bytes())
    require(old["roster"] == panel["id"].to_list() and old["version"] == 1, "different reference roster")
    hidden, info = _additional(panel, picked, Reflib(dataset / "reflib_v2"), old["global_rows"])
    require(info["n_new"] == summary["n_added"] and set(hidden) >= set(old["global_rows"]), "lost exclusions")
    with tempfile.TemporaryDirectory(dir=acq.ROOT) as tmp:
        stage = Path(tmp) / "pair"
        stage.mkdir()
        refs = stage / "references.json"
        train._write(refs, dict(old, global_rows=hidden))
        arms = {
            arm: _write_arm(stage / arm, path, refs, arm)
            for arm, path in zip(ARMS, [ORIGINAL / "test.parquet", acq.ROOT / "test.parquet"], strict=True)
        }
        receipt = dict(
            version=1,
            allow_promotion=False,
            arms=arms,
            n_queries=len(panel),
            n_reference_rows=len(hidden),
            n_reference_added=len(hidden) - len(old["global_rows"]),
            reference_sha256=train._sha(refs),
            **info,
        )
        train._write(stage / "pair.json", receipt)
        stage.rename(PAIR)
    return dict(receipt, sha256=train._sha(PAIR / "pair.json"))


if __name__ == "__main__":
    print(json.dumps(dict(build(), usage=process()), indent=2, allow_nan=False))
