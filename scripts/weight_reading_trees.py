"""Direct trained LightGBM text inspection, without model execution or source access.

Run from repository root. Only the Python standard library is used.
Split gains describe training construction, not causal feature importance.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DIRECTORIES = [
    "data/models/ranker_v3_frag_hn_nosid",
    "data/models/ranker_v3_frag_hn_nosid_g",
    "data/models/ranker_v3frag_g_s2",
]


def family(name):
    if name.startswith(("inv_", "xe_", "joint_")):
        return "inverse"
    if name.startswith("fwd_"):
        return "forward"
    if name.startswith("lib_"):
        return "library_similarity"
    if name.startswith("ana_"):
        return "analog"
    if name in ("ppm", "abs_ppm", "query_mass"):
        return "mass"
    if name in ("n_cands", "n_formulas", "formula_isomers", "formula_share"):
        return "candidate_context"
    if name.startswith(("log_", "prior_", "formula_")) or name in (
        "in_pubchem",
        "in_coconut",
        "in_lotus",
        "in_library",
        "np_likeness",
    ):
        return "database_prior"
    if name.startswith(("generated", "guided", "pathway_")) or name in ("n_routes", "seed_np_likeness"):
        return "generation_provenance"
    return "other"


def parse(path):
    raw = path.read_bytes()
    blocks = raw.decode().split("\nTree=")
    header = dict(line.split("=", 1) for line in blocks[0].splitlines() if "=" in line)
    names = header["feature_names"].split()
    assert len(names) == int(header["max_feature_idx"]) + 1
    records = []
    features = defaultdict(lambda: {"gain": 0.0, "splits": 0, "roots": 0})
    root_records = []
    leaf_values = []
    leaf_counts = []
    first_tree_raw = None
    trees = 0
    for block in blocks[1:]:
        tree_lines = block.splitlines()
        # Post-tree footer has different names. Only recognized fields below are used.
        fields = dict(line.split("=", 1) for line in tree_lines[1:] if "=" in line)
        if "num_leaves" not in fields:
            continue
        trees += 1
        tree_id = int(tree_lines[0])
        split_features = [int(x) for x in fields["split_feature"].split()]
        gains = [float(x) for x in fields["split_gain"].split()]
        thresholds = fields["threshold"].split()
        decisions = [int(x) for x in fields["decision_type"].split()]
        leaves = [float(x) for x in fields["leaf_value"].split()]
        counts = [int(x) for x in fields["leaf_count"].split()]
        assert len(leaves) == len(counts) == int(fields["num_leaves"])
        assert len(split_features) == len(gains) == len(thresholds) == len(decisions) == len(leaves) - 1
        if first_tree_raw is None:
            first_tree_raw = {
                "tree": tree_id,
                "split_feature": split_features,
                "split_feature_names": [names[index] for index in split_features],
                "split_gain": gains,
                "threshold": thresholds,
                "decision_type": decisions,
                "left_child": [int(x) for x in fields["left_child"].split()],
                "right_child": [int(x) for x in fields["right_child"].split()],
                "leaf_value": leaves,
                "leaf_count": counts,
            }
        leaf_values.extend(leaves)
        leaf_counts.extend(counts)
        for node_id, (index, gain, threshold, decision) in enumerate(
            zip(split_features, gains, thresholds, decisions, strict=True)
        ):
            name = names[index]
            feature = features[name]
            feature["gain"] += gain
            feature["splits"] += 1
            feature["roots"] += node_id == 0
            record = {
                "tree": tree_id,
                "node": node_id,
                "feature": name,
                "gain": gain,
                "threshold": threshold,
                "decision_type": decision,
            }
            records.append(record)
            if node_id == 0:
                root_records.append(record)
    total_gain = sum(feature["gain"] for feature in features.values())
    assert len(records) + trees == len(leaf_values)
    assert trees == len(header["tree_sizes"].split())
    families = defaultdict(lambda: {"gain": 0.0, "splits": 0, "roots": 0})
    for name, feature in features.items():
        feature["gain_share"] = feature["gain"] / total_gain
        feature["family"] = family(name)
        for key in ("gain", "splits", "roots"):
            families[feature["family"]][key] += feature[key]
    for feature in families.values():
        feature["gain_share"] = feature["gain"] / total_gain
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "trees": trees,
        "feature_count": len(names),
        "feature_names": names,
        "feature_infos": header["feature_infos"],
        "total_gain": total_gain,
        "split_count": len(records),
        "families": dict(families),
        "features": dict(sorted(features.items(), key=lambda x: -x[1]["gain"])),
        "strongest_splits": sorted(records, key=lambda x: -x["gain"])[:15],
        "first_roots": root_records[:10],
        "first_tree_raw": first_tree_raw,
        "root_feature_counts": dict(Counter(record["feature"] for record in root_records).most_common()),
        "leaf_summary": {
            "count": len(leaf_values),
            "minimum": min(leaf_values),
            "maximum": max(leaf_values),
            "mean_abs": sum(abs(x) for x in leaf_values) / len(leaf_values),
            "count_weighted_mean_abs": sum(abs(v) * n for v, n in zip(leaf_values, leaf_counts, strict=True))
            / sum(leaf_counts),
            "training_leaf_count_min": min(leaf_counts),
            "training_leaf_count_max": max(leaf_counts),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("data/tmp/weight_reading_20261107/tree_controls.json")
    )
    args = parser.parse_args()
    result = {
        "method": "Direct LightGBM text parsing, standard library only; no prediction, fitting or source access.",
        "limitations": [
            "Split gains summarize training construction, not functional or causal importance.",
            "Correlated feature aliases share attribution and may replace each other.",
            "Feature names supply only provisional semantics; preprocessing was not inspected.",
            "Leaf counts are stored training-row counts, not test-population support.",
            "Thresholds and leaves are conditional on tree path and cannot be read as global rules.",
        ],
        "family_rules": {
            "inverse": "prefix inv_,xe_,joint_",
            "forward": "prefix fwd_",
            "library_similarity": "prefix lib_",
            "analog": "prefix ana_",
            "mass": "ppm,abs_ppm,query_mass",
            "candidate_context": "n_cands,n_formulas,formula_isomers,formula_share",
            "database_prior": "prefix log_,prior_,formula_; in_pubchem,in_coconut,in_lotus,in_library,np_likeness",
            "generation_provenance": "prefix generated,guided,pathway_; n_routes,seed_np_likeness",
            "other": "unrecognized names; do not infer semantics",
        },
        "models": {},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for directory in DIRECTORIES:
        folds = [parse(path) for path in sorted(Path(directory).glob("fold*.txt"))]
        if len(folds) != 5:
            raise ValueError(f"Expected 5 frozen folds in {directory}, found {len(folds)}")
        gain = sum(fold["total_gain"] for fold in folds)
        combined = defaultdict(float)
        features = defaultdict(float)
        for fold in folds:
            for key, value in fold["families"].items():
                combined[key] += value["gain"]
            for key, value in fold["features"].items():
                features[key] += value["gain"]
        result["models"][directory] = {
            "folds": folds,
            "family_gain_share": dict(
                sorted(((k, v / gain) for k, v in combined.items()), key=lambda x: -x[1])
            ),
            "family_gain_share_range": {
                key: [
                    min(f["families"].get(key, {}).get("gain_share", 0) for f in folds),
                    max(f["families"].get(key, {}).get("gain_share", 0) for f in folds),
                ]
                for key in combined
            },
            "top_features": [
                {"name": k, "gain_share": v / gain}
                for k, v in sorted(features.items(), key=lambda x: -x[1])[:25]
            ],
            "readout_alias_gain_share": sum(v for k, v in features.items() if k.startswith("fwd_readout"))
            / gain,
            "cross_alias_gain_share": sum(v for k, v in features.items() if k.startswith("xe_")) / gain,
        }
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output)
    for name, model in result["models"].items():
        print(name, "family_gain_share", model["family_gain_share"])
        print("top_features", model["top_features"][:12])
        print("first_roots", [fold["first_roots"][0] for fold in model["folds"]])


if __name__ == "__main__":
    main()
