"""Reproduce the held conditional design from a label-independent site representative."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import attachment_rank as train
from scripts.discovery import attachment_rank_build as build
from scripts.discovery import attachment_rank_graph as graph
from scripts.discovery import attachment_rank_score as adapter
from scripts.discovery import attachment_rank_split as split
from scripts.discovery.far_proposer import owner_index
from scripts.discovery.far_proposer_grammar import require, sha

FIT = "9cd0050f9d2710560728207fe5ea2082dc0e5408ff345207e0aacb7bcb54ef57"


def verify():
    held = json.loads(checked(train.REPORT, FIT).read_bytes())
    features = json.loads(checked(build.REPORT, held["tape"]).read_bytes())
    receipt = json.loads(checked(split.RECEIPT, features["split"]).read_bytes())
    with np.load(checked(split.INDEX, receipt["index"]), allow_pickle=False) as f:
        cuts, fold = f["cuts"], f["fold"]
    with np.load(checked(build.OUT, features["tape"]), allow_pickle=False) as f:
        test = fold[f["owner"]] == 0
        positions = np.repeat(test, f["counts"])
        counts = f["counts"][test]
        xt = f["x"][positions]
        zt = f["z"][positions, 0]
        equal = f["equal"][test]
    ranker = adapter.AttachmentScorer.load()
    full = train.fit.score(np.column_stack([xt, zt]), counts, ranker.full)
    prior = train.fit.score(xt, counts, ranker.prior)
    _, raw, table = split.load_fit()
    drawings = table["drawing"].to_list()
    groups, owner = owner_index(raw)
    offsets = np.r_[0, np.bincount(owner, minlength=len(groups)).cumsum()]
    idx = slot = 0
    previous = -1
    error = 0.0
    for i, a, b in cuts[fold[cuts[:, 0]] == 0]:
        signature = graph.unmark(drawings[a])
        if signature is None:
            continue
        keys = graph.sites(*signature)[0]
        if len(keys) < 2:
            continue
        if i != previous:
            obs = ranker.observations(raw[int(offsets[i]) : int(offsets[i + 1])])
            previous = i
        # The individual measured site index is never read from the tape.
        decision = ranker.predict(keys[0], drawings[b], obs)
        require(decision is not None and decision.keys == keys and len(keys) == counts[idx], "root drift")
        require(decision.equal_one_cut == equal[idx], "wrong group")
        end = slot + len(keys)
        error = max(
            error,
            np.abs(decision.logits - full[slot:end]).max(),
            np.abs(decision.structural - prior[slot:end]).max(),
        )
        idx += 1
        slot = end
    require(idx == len(counts) == 6981 and slot == len(full) == 46696 and error < 1e-9, "adapter mismatch")
    print("questions", idx, "sites", slot, "max_abs", error, "source", sha(Path(adapter.__file__)))


if __name__ == "__main__":
    with Scope() as usage:
        verify()
    print(process(), usage.report())
