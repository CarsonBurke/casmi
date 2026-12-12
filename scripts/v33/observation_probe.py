# ruff: noqa: E402
"""Small CPU probe of the pinned raw producers. Never loads answer tables or ranks answers."""

import hashlib
import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path[:0] = [str(TREE), str(TREE / "src")]

import numpy as np
import torch

from casmi.eval.replay import require
from casmi.retrieval.reflib_v2 import Reflib
from casmi.retrieval.spec2fp_window import Spec2FPv4WindowScorer
from casmi.usage import process
from casmi.v32.input import load_test_bags
from casmi.v32.retrieval import bag_to_reflib_scans
from casmi.v33 import observations as obs
from casmi.v33 import serve_pipeline as serve
from scripts.kaggle.run_v33_serve import _read_exclusions
from scripts.v33.masked_policy import DATASET
from scripts.v33.profile_training_export import SPEC

PAIR = Path("data/tmp/v33_augment_acquisitions_20261211/pair")
MASK = Path("data/tmp/v33_masked_20261211/inputs")


def probe(inputs, scorer, reference, *, training):
    raw = inputs / "test.parquet"
    mask = inputs / "references.json"
    provenance = dict(
        test_sha256=obs.file_sha(raw),
        exclusions_sha256=obs.file_sha(mask),
        catalogue_exclusions_sha256=obs.file_sha(inputs / "catalogue.json"),
    )
    if training:
        provenance["checkpoint_sha256"] = obs.file_sha(inputs / "seed.pt")
    binding = obs.binding(provenance, training=training, disable_alt_hyps=False, scan_selection=None)
    roster = json.loads(mask.read_bytes())["roster"]
    blocked = _read_exclusions(
        mask, roster, reference.n_spec, expected_sha256=provenance["exclusions_sha256"], require_global=True
    )
    bags = load_test_bags(raw, max_queries=32)
    require([b.molecule_id for b in bags] == roster[:32], "probe roster changed")
    encoded = scorer.encode_clean_bags(bags)
    support = np.zeros(11, np.int64)
    checksum = hashlib.sha256()
    n_repaired = n_total = removed = 0
    max_err = 0.0
    for bag, enc in zip(bags, encoded, strict=True):
        scans = bag_to_reflib_scans(bag)
        exclude = blocked[bag.molecule_id]
        removed += sum(r["spec"] in exclude for r in reference.refs(scans))
        matches = reference.refs(scans, exclude=exclude)
        require(not any(r["spec"] in exclude for r in matches), "visible excluded spectrum")
        ids = np.unique([r["mol"] for r in matches]).astype(np.int64)
        if not len(ids):
            continue
        keys = reference.mol_metric_key[ids]
        features = reference.features(scans, keys, exclude=exclude)
        fps = reference.mol_fp_u8[ids]
        scores = scorer.score_fp_u8(enc, fps)
        probability = (1 / (1 + np.exp(-np.clip(enc.z_rank, -20, 20)))).astype(np.float32)
        cands = [{k: float(v[i]) for k, v in features.items()} for i in range(len(ids))]
        for i in range(0, len(ids), 2):
            cands[i]["s_ret"] = scores[i]
        n_repaired += obs.complete_retrieval(cands, scorer, enc, fps, probability)
        phys = serve.build_cand_phys_extra_12_from_cands(cands, s2fp_prob=probability, cand_fp_u8=fps)
        max_err = max(max_err, float(np.max(np.abs(scores - phys[:, 8]))))
        ctx = serve.build_ctx_feat_24_from_cands(cands)
        packed = serve.JointBagSpec(
            cand_mc_rows=ids,
            formula_ids=np.zeros(len(ids), np.int64),
            scan_ids=np.arange(len(scans)),
            ctx_feat=ctx,
            cand_phys_extra=phys,
            is_gen=np.zeros(len(ids), bool),
        )
        sealed = obs.seal(packed, binding)
        support += obs.support(sealed, obs.digest(binding))
        for field in obs.candidate_inputs(sealed):
            checksum.update(field.tobytes())
        n_total += len(ids)
    require(n_repaired and max_err < 1e-5 and support[0] == n_total, "measurement parity failed")
    return dict(
        rows=n_total,
        filled=n_repaired,
        nonzero=support.tolist(),
        masked_before=removed,
        max_err=max_err,
        sha256=checksum.hexdigest(),
    )


def main():
    torch.set_num_threads(1)
    d = DATASET / "reflib_v2"
    obs.check_assets(SPEC, d, training=True)
    reference = Reflib(d)
    train = Spec2FPv4WindowScorer.from_checkpoint(SPEC, device="cpu")
    for arm in ("control", "augmented"):
        print(arm, probe(PAIR / arm / "inputs", train, reference, training=True), flush=True)
    del train
    ck = DATASET / "spec2fp_v4_final.pt"
    require(obs.file_sha(ck) == obs.SERVE_SCORER, "wrong serving scorer")
    serve_scorer = Spec2FPv4WindowScorer.from_checkpoint(ck, device="cpu")
    print("masked", probe(MASK, serve_scorer, reference, training=False), process(), flush=True)


if __name__ == "__main__":
    main()
