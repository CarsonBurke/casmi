"""Fit and read a spectrum-to-sequence writer without retrieving any whole candidate structures."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from peptide_grammar import write_sequence
from peptide_model import GENERIC, N_FEATURES, PRIOR, features, fit, gate_features, metrics, paths
from question_data import HOLDOUT, digest, mapped
from relational import ALLOWED, stable, tanimoto
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from casmi.eval.candidates import metric_keys
from casmi.usage import Scope, process


def make_bags(data, out, transfer_from=None):
    pack = data / "aligned/wpack2"
    labels = pl.read_parquet(out / "labels.parquet")
    held_path = data / "aligned/holdouts/novel_z.parquet"
    assert digest(held_path) == HOLDOUT
    held = pl.read_parquet(held_path).filter(pl.col("kind").is_in(["structure", "twin"]))
    held_keys = set(held["key"])
    corpus = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "formula", "key"])
    p_mol = pl.read_parquet(pack / "molecules.parquet", columns=["mol_id", "train"]).with_row_index("mol")
    spec = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id", "mol", "role"]).with_row_index(
        "pack"
    )
    meta = pl.read_parquet(
        data / "corpus/spectra_store/meta.parquet", columns=["lib", "adduct", "mol_id", "high_res"]
    ).with_row_index("spec_id")
    meta = meta.filter(pl.col("lib").is_in(ALLOWED) & (pl.col("adduct") == "[M+H]+") & pl.col("high_res"))
    selected = (
        corpus.filter(pl.col("formula").is_in(labels["formula"].unique().implode()))
        .join(p_mol, on="mol_id")
        .join(meta, on="mol_id")
        .join(spec, on=["spec_id", "mol"])
        .sort("pack")
    )

    def eligible(sub, only_train):
        if only_train:
            return sub.filter(
                pl.col("train") & ((pl.col("role") & 1) != 0) & (pl.col("lib") != "enveda-np-examples")
            )
        return sub

    measured_peptides = selected.join(labels.select("mol_id"), on="mol_id", how="semi")
    rows_by_mol = {k[0]: v for k, v in measured_peptides.partition_by("mol_id", as_dict=True).items()}
    fp_root = data / "e2s/isomers/anchors"
    status, fp = mapped(fp_root, "status"), mapped(fp_root, "fp")
    eligible_ids = [m for m in labels["mol_id"] if m in rows_by_mol and status[m] == 0]
    positives = labels.filter(pl.col("mol_id").is_in(eligible_ids)).sort("mol_id")
    ids = positives["mol_id"].to_numpy()
    fps = fp[ids]
    same = np.concatenate(
        [tanimoto(block, fps) >= 0.90 for block in np.array_split(fps, max(1, len(fps) // 32))]
    )
    formula = positives["formula"].to_numpy()
    same |= formula[:, None] == formula[None, :]
    _, group = connected_components(csr_matrix(same), directed=False)
    protected = set()
    if transfer_from is not None:
        original = pl.read_parquet(transfer_from / "bags.parquet").filter(pl.col("split") == "test")
        own = mapped(fp_root, "own")
        protected.update(original["mol_id"])
        protected.update(
            m for m, seq in positives.select("mol_id", "sequence").iter_rows() if len(seq) > 2 or own[m] < 0
        )
    bags = []
    for g in np.unique(group):
        sub = positives[np.flatnonzero(group == g)]
        forced = any(k in held_keys for k in sub["key"]) or any(
            "enveda-np-examples" in rows_by_mol[mid]["lib"] or eligible(rows_by_mol[mid], True).is_empty()
            for mid in sub["mol_id"]
        )
        test = forced or bool(protected.intersection(sub["mol_id"])) or stable(min(sub["key"])) % 4 == 0
        for mid, key, f, seq in sub.iter_rows():
            rows = eligible(rows_by_mol[mid], not test)
            sources = sorted(
                rows.partition_by("lib"),
                key=lambda d: ("enveda-np-examples" not in d["lib"], -len(d), d["lib"][0]),
            )
            source = sources[0]
            chosen = source[np.linspace(0, len(source) - 1, min(4, len(source)), dtype=int)]
            bags.append(
                dict(
                    mol_id=mid,
                    formula=f,
                    sequence=seq,
                    key=key,
                    group=int(g),
                    split="test" if test else "train",
                    lib=source["lib"][0],
                    pack=chosen["pack"].to_list(),
                    spec_ids=chosen["spec_id"].to_list(),
                )
            )
    train_mids = [r["mol_id"] for r in bags if r["split"] == "train"]
    test_mids = [r["mol_id"] for r in bags if r["split"] == "test"]
    assert set(train_mids).isdisjoint(test_mids)

    # A fixed hash ordering among other same-source, same-formula molecules. Exclude all peptide truths.
    negative = selected.filter(
        ~pl.col("mol_id").is_in(labels["mol_id"].implode()) & ~pl.col("key").is_in(list(held_keys))
    )
    usable_graph = mapped(data / "molstore/corpus", "status") != 2
    negative = negative.filter(pl.Series(usable_graph[negative["mol_id"].to_numpy()]))
    forbidden = {split: fp[other] for split, other in [("train", test_mids), ("test", train_mids)]}
    used = set()
    neg_bags = []
    cells = {}
    for split in ["train", "test"]:
        grouped = (
            eligible(negative, split == "train")
            .group_by("formula", "lib", "mol_id")
            .agg(pl.col("pack").sort(), pl.col("spec_id").sort())
        )
        for (f, lib), cell in grouped.partition_by(["formula", "lib"], as_dict=True).items():
            cells[(split, f, lib)] = sorted(
                cell.select("mol_id", "pack", "spec_id").rows(), key=lambda x: stable(x[0])
            )
    for row in sorted(bags, key=lambda r: stable(r["key"])):
        n = len(row["pack"])
        taken = 0
        for mid, packrows, specrows in cells.get((row["split"], row["formula"], row["lib"]), []):
            if (
                mid in used
                or len(packrows) < n
                or status[mid]
                or np.any(tanimoto(fp[mid : mid + 1], forbidden[row["split"]]) >= 0.9)
            ):
                continue
            which = np.linspace(0, len(packrows) - 1, n, dtype=int)
            used.add(mid)
            neg_bags.append(
                dict(
                    mol_id=mid,
                    owner=row["mol_id"],
                    formula=row["formula"],
                    split=row["split"],
                    lib=row["lib"],
                    pack=[packrows[i] for i in which],
                    spec_ids=[specrows[i] for i in which],
                )
            )
            taken += 1
            if taken == 2:
                break
    # Purge remaining near-neighbours across the negative train and test partitions.
    test_control_ids = [r["mol_id"] for r in neg_bags if r["split"] == "test"]
    if test_control_ids:
        tfp = fp[test_control_ids]
        neg_bags = [
            r
            for r in neg_bags
            if r["split"] == "test" or not np.any(tanimoto(fp[r["mol_id"] : r["mol_id"] + 1], tfp) >= 0.9)
        ]
    pl.DataFrame(bags).with_columns(pl.col("mol_id").cast(pl.UInt32)).write_parquet(out / "bags.parquet")
    pl.DataFrame(neg_bags).write_parquet(out / "controls.parquet")
    return bags, neg_bags, labels


def run(data, out, transfer_from=None):
    bags, controls, labels = make_bags(data, out, transfer_from)
    pack = data / "aligned/wpack2"
    off, mz, weight = [mapped(pack, name) for name in ("peak_off", "p_mz", "p_w")]
    matrices, truth, gates, supported = {}, {}, {}, []
    for row in bags + controls:
        spectra = [(mz[off[i] : off[i + 1]], weight[off[i] : off[i + 1]]) for i in row["pack"]]
        x, complete = features(row["formula"], spectra)
        mid = row["mol_id"]
        gates[mid] = gate_features(x, spectra)
        name = paths(row["formula"]).names[complete.argmax()] if complete.sum() == 1 else None
        supported.append(
            dict(
                mol_id=mid,
                n_options=len(x),
                n_complete=int(complete.sum()),
                sole_sequence=name,
                split=row["split"],
                peptide="sequence" in row,
            )
        )
        if "sequence" in row:
            matrices[mid] = x
            truth[mid] = paths(row["formula"]).names.index(row["sequence"])
    pl.DataFrame(supported).write_parquet(out / "ladders.parquet")
    train = sorted(
        (r for r in bags if r["split"] == "train"), key=lambda r: (stable(r["group"]), stable(r["key"]))
    )
    test = [r for r in bags if r["split"] == "test"]
    if transfer_from is not None:
        assert all(len(r["sequence"]) == 2 for r in train)
    assert set(r["formula"] for r in train).isdisjoint(r["formula"] for r in test)
    formulas = defaultdict(list)
    for row in test:
        formulas[row["formula"]].append(row)

    diagnostics, weights, ranks, emitted, measured, conditional = [], {}, [], [], [], []
    arms = dict(
        ladder=np.arange(N_FEATURES), generic=np.arange(GENERIC), prior=np.arange(GENERIC, GENERIC + PRIOR)
    )
    known_keys = dict(labels.select("sequence", "key").iter_rows())
    assert len(known_keys) == len(labels)

    def add(row, f, arm, s, donor=None):
        mid = row["mol_id"]
        t, rr, reach = metrics(s, truth[mid])
        ranks.append(
            dict(mol_id=mid, fraction=f, arm=arm, top1=t, rr=rr, reach25=reach, n_options=len(s), donor=donor)
        )

    for fraction in (0.125, 0.25, 0.5, 1.0):
        subset = train[: max(1, int(len(train) * fraction))]
        for arm, cols in arms.items():
            w, check = fit(
                [matrices[r["mol_id"]] for r in subset], np.array([truth[r["mol_id"]] for r in subset]), cols
            )
            weights[f"{arm}_{fraction}"] = w
            diagnostics.append(dict(fraction=fraction, arm=arm, n=len(subset), **check))
            for row in test:
                mid, f = row["mol_id"], row["formula"]
                s = matrices[mid] @ w
                add(row, fraction, arm, s)
                if arm != "ladder" or fraction != 1:
                    continue
                names = paths(f).names
                target = row["sequence"]
                for given, matches in [
                    ("composition", [sorted(seq) == sorted(target) for seq in names]),
                    ("order_mod_IL", [seq.replace("I", "L") == target.replace("I", "L") for seq in names]),
                ]:
                    ids = np.flatnonzero(matches)
                    top, rr, reach = metrics(s[ids], int(np.searchsorted(ids, truth[mid])))
                    conditional.append(
                        dict(mol_id=mid, granted=given, n_options=len(ids), top1=top, rr=rr, reach25=reach)
                    )
                add(row, fraction, "uniform", np.zeros_like(s))
                peers = [
                    r
                    for r in formulas[f]
                    if r["mol_id"] != mid and r["lib"] == row["lib"] and len(r["pack"]) == len(row["pack"])
                ]
                if peers:
                    peer = min(peers, key=lambda r: stable((r["mol_id"], mid)))
                    add(row, fraction, "swapped", matrices[peer["mol_id"]] @ w, peer["mol_id"])
                # Deterministic, query-independent hash breaks literal output ties; expected-tie metrics above.
                order = sorted(range(len(s)), key=lambda j: (-round(s[j], 10), stable(names[j])))
                for rank, j in enumerate(order[:25], 1):
                    emitted.append(
                        dict(
                            mol_id=mid,
                            rank=rank,
                            sequence=names[j],
                            smiles=write_sequence(names[j]),
                            score=s[j],
                        )
                    )
                measured.extend(
                    dict(mol_id=mid, candidate_key=known_keys[seq], score=score)
                    for seq, score in zip(names, s, strict=True)
                    if seq in known_keys
                )

    ranks = pl.DataFrame(ranks, infer_schema_length=None).with_columns(pl.col("mol_id").cast(pl.UInt32))
    ranks.write_parquet(out / "ranks.parquet")
    pl.DataFrame(measured).with_columns(pl.col("mol_id").cast(pl.UInt32)).write_parquet(
        out / "measured_scores.parquet"
    )
    pl.DataFrame(conditional).write_parquet(out / "conditional.parquet")
    np.savez(out / "weights.npz", **weights)
    # Each generated spelling is canonicalized once via the shared persistent metric-key cache, after decoding.
    frame = pl.DataFrame(emitted).with_columns(pl.col("mol_id").cast(pl.UInt32))
    joined = metric_keys(
        sorted(set(frame["smiles"]) | {write_sequence(seq) for seq in known_keys}), workers=1
    )
    lookup = dict(joined.iter_rows())
    wrong = [s for s, k in known_keys.items() if lookup[write_sequence(s)] != k]
    if wrong:
        raise ValueError(f"recognized sequence disagrees with stored metric key: {wrong[:10]}")
    emitted = frame.join(joined, on="smiles", validate="m:1")
    assert emitted["key"].null_count() == 0 and emitted.unique(["mol_id", "key"]).height == emitted.height
    emitted.sort(["mol_id", "rank"]).write_parquet(out / "emitted.parquet")

    x, y, splits = [], [], []
    matched = {r["owner"] for r in controls}
    for rows, target in [(bags, 1), (controls, 0)]:
        for r in rows:
            if target and r["mol_id"] not in matched:
                continue
            x.append(gates[r["mol_id"]])
            y.append(target)
            splits.append(r)
    x, y = np.array(x), np.array(y)
    mask = np.array([r["split"] == "train" for r in splits])
    gate = LogisticRegression(C=1, class_weight="balanced", tol=1e-8, max_iter=500).fit(x[mask], y[mask])
    p = gate.predict_proba(x)[:, 1]
    gate_rows = [
        dict(
            mol_id=r["mol_id"],
            owner=r.get("owner", r["mol_id"]),
            split=r["split"],
            truth=int(label),
            prob=prob,
        )
        for r, label, prob in zip(splits, y, p, strict=True)
    ]
    pl.DataFrame(gate_rows).write_parquet(out / "gate.parquet")
    np.savez(out / "gate_weights.npz", coefficients=gate.coef_, intercept=gate.intercept_)
    return dict(
        diagnostics=diagnostics,
        n_train=len(train),
        n_test=len(test),
        cached_spelling_keys=len(lookup),
        gate_auc=roc_auc_score(y[~mask], p[~mask]),
        gate_iterations=int(gate.n_iter_[0]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transfer-from", type=Path)
    args = parser.parse_args()
    with Scope(whole=True) as scope:
        result = run(args.data, args.out, args.transfer_from)
    result.update(scope=scope.report(), process=process())
    print(result)
    (args.out / "fit.json").write_text(json.dumps(result, indent=2))
