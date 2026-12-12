"""External exposure audit against exactly Fold A stage 1 and the two issuer drawings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.oof_folds import oof_folds_for_skel_and_ik14, resolve_ik14_to_skel
from casmi.retrieval.reflib_v2 import Reflib, Scan, is_query_copy_mask, prepare
from casmi.usage import Scope, process
from scripts.discovery import ion_transfer_ancestry as audit
from scripts.discovery import ion_transfer_policy as policy
from scripts.v33 import blind_split as blind
from scripts.v33.response_transfer_inputs import POLICIES, ROOT

RECEIPT = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
FORWARD = "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"


class ExternalScans(Reflib):
    """Keep the competition copy rule on the extra scans' original mass grid."""

    def __init__(self, scans):
        self.precursor_mz = scans["precursor_mz"].to_numpy()
        self.is_neg = (scans["mode"] == "negative").to_numpy()
        self.peak_off = np.r_[0, scans["mz"].list.len().to_numpy().cumsum()].astype(np.int64)
        self.peak_mz = scans["mz"].explode(empty_as_null=False).to_numpy()
        self.peak_in = scans["intensity"].explode(empty_as_null=False).to_numpy()
        require(self.peak_off[-1] == len(self.peak_in) == len(self.peak_mz), "external peak loss")


def fitted_owners():
    meta = json.loads(checked(audit.ion_pairs.OUT / "pairs.json", audit.PAIR_META).read_bytes())
    pins = meta["input_hashes"]
    require(pins[str(blind.FORWARD)] == FORWARD, "wrong Forward")
    checked(blind.FORWARD, FORWARD)
    # An empty receiver avoids reading other splits, including any hidden owner roster.
    signed = {}
    _, aliases, formulas = blind._forward_population(
        pl.DataFrame(schema={"key": pl.String, "fold_id": pl.Int32}), signed
    )
    require(all(pins[k] == v for k, v in signed.items()), "unregistered Forward roster")
    cfg = json.loads(blind.FORWARD.with_name("config.json").read_bytes())
    extra = pl.read_parquet(cfg["extra_clean_spectra"]["path"])
    k = extra["ik14"].to_numpy().astype("S14")
    extra = extra.filter(oof_folds_for_skel_and_ik14(k, resolve_ik14_to_skel([k])[0], 4) >= 2)
    require(len(extra) == cfg["extra_clean_spectra"]["n_kept"], "wrong external scan count")
    library = pl.read_parquet(
        audit.LIB / "structures.parquet", columns=["mol_id", "key", "train_ik14s", "smiles"]
    )
    known = (blind.BAGS / "foldA_pretrain_truth_ik14.txt").read_text().splitlines()
    epoch = pl.read_parquet(blind.EPOCH / "scan_meta.parquet", columns=["mol_id", "scan_id"])
    source = library.filter(pl.col("key").is_in(known)).join(
        epoch.select("mol_id").unique(), on="mol_id", how="semi"
    )
    require(len(source) == cfg["oof_exclusion"]["kept_owners"], "wrong base owner count")
    selected = epoch.join(source.select("mol_id"), on="mol_id", how="semi").sort("scan_id")
    scans = pl.read_parquet(
        checked(audit.LIB / "spectra_store/meta.parquet", audit.META_SHA),
        columns=["mol_id", "precursor_mz", "spec_id", "mode"],
    ).with_row_index("row")[selected["scan_id"]]
    require(
        len(scans) == cfg["oof_exclusion"]["kept_scans"]
        and selected["mol_id"].equals(scans["mol_id"])
        and selected["scan_id"].equals(scans["row"]),
        "Forward acquisition mapping changed",
    )
    return aliases, formulas, library, source, scans, extra


def acquisitions(md, query, index, raw, scans, source, extra):
    physical = audit.Physical(raw)
    primary = audit.copies(physical, md, scans.with_columns(selection=pl.lit(False)))[0]
    bank = ExternalScans(extra)
    all_ids = np.arange(len(extra))
    prepared = prepare(
        [
            Scan(*physical.peaks(i), physical.precursor_mz[i], neg)
            for i, neg in enumerate(md["mode"] == "negative")
        ]
    )
    secondary = np.array(
        [is_query_copy_mask(bank, prepared, all_ids, scan_idx=j).any() for j in range(len(md))]
    )
    owner = np.arange(len(query))
    return dict(
        owner=np.isin(query["mol_id"], source["mol_id"]),
        row=np.isin(owner, index[np.isin(md["row"], scans["row"])]),
        spec_id=np.isin(owner, index[np.isin(md["spec_id"], scans["spec_id"])]),
        base_copy=np.isin(owner, index[primary]),
        extra_copy=np.isin(owner, index[secondary]),
    )


def chemistry(aliases, formulas, library, source, extra, panel, issued, query, ends):
    alias = library.select("key", "train_ik14s").explode("train_ik14s", empty_as_null=False)
    ref = [
        pl.Series(
            np.load(checked(audit.prepare_blind.REF / f"{key}.npy", audit.prepare_blind.REF_PINS[key])),
            dtype=pl.Binary,
        ).cast(pl.String)
        for key in ("mol_ik14", "mol_metric_key")
    ]
    graph = audit.alias_graph(
        (alias["key"], alias["train_ik14s"]),
        tuple(ref),
        (issued["mk"], issued["ik14"]),
        (issued["mk"], issued["metric_key"]),
        (panel["truth_key"], panel["truth_ik14"]),
        (panel["truth_key"], panel["key"]),
        (extra["key"], extra["ik14"]),
        (extra["key"], extra["metric_key"]),
    )
    names = pl.concat([source["smiles"], extra["smiles"], panel["smiles"], ends["smiles"]])
    digest, skeleton = audit.graph_ids(names)
    n = len(source) + len(extra)
    train_id, owner_id, end_id = np.split(digest, [n, n + len(panel)])
    train_sk, owner_sk, end_sk = np.split(skeleton, [n, n + len(panel)])
    keys = [pl.concat([source["key"], extra["ik14"]]), panel["key"], ends["mk"]]
    registered = resolve_ik14_to_skel([k.to_numpy().astype("S14") for k in keys])
    lookup = dict(
        ident=train_id,
        skel=np.union1d(train_sk, registered[0]),
        formula=np.array(sorted(formulas)),
        alias=audit.expand(graph, aliases),
    )
    owner = audit.exposure(owner_id, owner_sk, query["formula"].to_numpy(), panel["truth_key"], lookup)
    end = audit.exposure(end_id, end_sk, ends["formula"].to_numpy(), ends["mk"], lookup)
    for group, s in zip((owner, end), registered[1:], strict=True):
        group["registered_skeleton"] = (s > 0) & np.isin(s, lookup["skel"])
    counts = dict(
        unresolved_digest=int((train_id == 0).sum()),
        unresolved_skeleton=int(((train_sk == 0) & (registered[0] == 0)).sum()),
        conflict=int(((train_sk != registered[0]) & (train_sk > 0) & (registered[0] > 0)).sum()),
    )
    return owner, {k: v.reshape(-1, 2).any(1) for k, v in end.items()}, counts


def holdout(family, pairs, query, endpoints, *, formula=False):
    def exposed(flags):
        return np.logical_or.reduce([v for k, v in flags.items() if formula or k != "formula"])

    excluded = audit.closed_family(family, exposed(query))
    return ~excluded[pairs[:, 0]] & ~exposed(endpoints)


def run():
    target = ROOT / "forward.json"
    require(not target.exists(), "audit already exists")
    receipt = json.loads(checked(ROOT / "receipt.json", RECEIPT).read_bytes())
    with np.load(checked(ROOT / "judge.npz", receipt["judge"]), allow_pickle=False) as files:
        fixed = dict(files)
    panel, rows, issued, _, scores, *_ = policy.direct()
    query, raw, md, index, family = audit.query_data(panel)
    require(
        np.array_equal(scores, fixed["score"]) and np.array_equal(family, fixed["family"]),
        "Direct version drift",
    )
    pairs = fixed["pairs"]
    ends = rows[pairs[:, 1:].ravel()]
    aliases, formulas, library, source, scans, extra = fitted_owners()
    print("authenticated", len(scans), len(extra), process(), flush=True)
    owner, endpoint, chemistry_counts = chemistry(
        aliases, formulas, library, source, extra, panel, issued, query, ends
    )
    print("chemistry", chemistry_counts, process(), flush=True)
    owner.update(acquisitions(md, query, index, raw, scans, source, extra))
    valid = holdout(family, pairs, owner, endpoint)
    narrow = holdout(family, pairs, owner, endpoint, formula=True)
    require((~narrow | valid).all(), "forward exclusion drift")
    coverage = {
        k: {p: int((keep & fixed[p]).sum()) for p in POLICIES}
        for k, keep in (
            ("strict", fixed["strict"] & valid),
            ("skeleton", fixed["skeleton"] & valid),
            ("unseen_formula", fixed["strict"] & narrow),
        )
    }
    result = dict(
        source=RECEIPT,
        forward=FORWARD,
        code=blind._sha(Path(__file__)),
        base_owners=len(source),
        base_scans=len(scans),
        extra_scans=len(extra),
        fit=chemistry_counts,
        owner={k: int(v.sum()) for k, v in owner.items()},
        endpoints={k: int(v.sum()) for k, v in endpoint.items()},
        coverage=coverage,
        valid=np.flatnonzero(valid).tolist(),
        unseen_formula=np.flatnonzero(narrow).tolist(),
        usage=process(),
    )
    with target.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(blind._sha(target), result["owner"], result["endpoints"], coverage, process())


if __name__ == "__main__":
    with Scope() as usage:
        run()
    print(usage.report())
