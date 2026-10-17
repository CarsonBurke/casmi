"""Audit existing source-bound C3 generation artifacts without models, banks or editpool scans.

All selected queries are reported. Structural similarity is a small CPU calculation on
saved relative tokens and generated candidates, separate from saved latent retrieval scores.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

ARMS = ("U", "A", "F")


BUDGET = {
    "beam_width": 32,
    "draws": 128,
    "max_len": 162,
    "relative_count": 4,
    "retained": 128,
    "sample_batch": 128,
    "temperature": 1.0,
}


def require_output_names(outputs: dict, names: set[str]) -> None:
    if set(outputs) != names:
        raise ValueError(f"consumed output names differ: expected {sorted(names)}")


def condition_bindings(root: Path, run: Path, outputs: dict) -> list[tuple[Path, str]]:
    """Bind the files actually consumed, rather than arbitrary receipt declarations."""
    require_output_names(outputs, {"contexts.json", "conditions.npz", "acquisitions.npz"})
    result = []
    for name, entry in outputs.items():
        actual = (root / entry["path"]).resolve()
        expected = (run / "conditions" / name).resolve()
        if actual != expected:
            raise ValueError(f"condition output path differs from this run: {name}")
        result.append((expected, entry["sha256"]))
    return result


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retained_products(products: pl.DataFrame, limit: int = BUDGET['retained']) -> pl.DataFrame:
    """Products contain every valid identity; only ranked rows enter the shortlist."""
    if type(limit) is not int or limit < 1:
        raise ValueError('positive integer retention limit required')
    if 'union_rank' not in products.columns or not products['union_rank'].dtype.is_integer():
        raise ValueError('integer union_rank required to establish retention')
    if (products['metric_key'].null_count() or products['metric_key'].n_unique() != products.height
            or products.filter(pl.col('union_rank') <= 0).height):
        raise ValueError('unique product identities and positive nonnull ranks required')
    ranks = products['union_rank'].drop_nulls()
    if ranks.n_unique() != len(ranks):
        raise ValueError('union ranks must identify distinct shortlist positions')
    return products.filter(pl.col('union_rank').is_not_null() & (pl.col('union_rank') <= limit))


def classify_truth(raw: pl.DataFrame, products: pl.DataFrame, truth_key: str,
                   retained_limit: int = BUDGET['retained']) -> str:
    """Locate a missing truth before or after the retained shortlist boundary."""
    matches = raw.filter(pl.col("metric_key") == truth_key)
    valid = matches.filter(pl.col("status") == "valid")
    retained = retained_products(products, retained_limit).filter(pl.col("metric_key") == truth_key)
    if retained.height and not valid.height:
        raise ValueError("retained truth has no valid raw source")
    if retained.height:
        return "retained"
    if valid.height:
        return "valid_truth_filtered_retention"
    if matches.height:
        return "truth_key_present_but_rejected"
    return "no_raw_truth_key"


def audit(root: Path, run: Path) -> dict:
    root = root.resolve()
    run = run.resolve()
    run.relative_to(root)
    bindings = {}

    # Source snapshots are checked again before a report may be published.
    def bound(p, expected=None):
        p = Path(p)
        if not p.is_absolute():
            p = root / p
        h = sha(p)
        if expected is not None and h != expected:
            raise ValueError(f"source hash differs: {p}")
        relative = str(p.relative_to(root))
        if relative in bindings and bindings[relative] != h:
            raise ValueError(f"source changed during analysis: {relative}")
        bindings[relative] = h
        return p

    bound(Path(__file__).resolve())
    protocol_path = bound(run / "protocol.json")
    protocol = json.loads(protocol_path.read_text())
    if protocol["config"]["budget"] != BUDGET:
        raise ValueError("diagnostic budget differs from declared128draw/beam32/retained128/max162")
    complete = json.loads(bound(run / "complete.json").read_text())
    if not (sha(protocol_path) == complete["protocol_sha256"]):
        raise ValueError('generation audit mismatch: sha(protocol_path) == complete["protocol_sha256"]')
    receipt = json.loads(bound(run / "conditions/receipt.json").read_text())
    if not (receipt["protocol_sha256"] == sha(protocol_path)):
        raise ValueError('generation audit mismatch: receipt["protocol_sha256"] == sha(protocol_path)')
    for path, expected_hash in condition_bindings(root, run, receipt["outputs"]):
        bound(path, expected_hash)
    for name in (
        "benchmark_queries",
        "benchmark_manifest",
        "evaluation_queries",
        "edit_metadata",
        "edit_reach",
        "runner",
        "retrieval_helper",
        "corpus_vocab",
        "inverse_config",
    ):
        b = protocol["inputs"][name]
        bound(b["path"], b["sha256"])
    rows = protocol["rows"]
    if not (len(rows) == 24 and sum(r["pool"] == "np" for r in rows) == 12):
        raise ValueError(
            'generation audit mismatch: len(rows) == 24 and sum(r["pool"] == "np" for r in rows) == 12'
        )
    b1 = pl.read_parquet(root / protocol["inputs"]["benchmark_queries"]["path"]).to_dicts()
    eval_rows = pl.read_parquet(root / protocol["inputs"]["evaluation_queries"]["path"]).to_dicts()
    edit = {r["qid"]: r for r in pl.read_parquet(root / protocol["inputs"]["edit_reach"]["path"]).to_dicts()}
    expected = []
    for pool in ("np", "pub"):
        candidates = [r for r in b1 if r["pool"] == pool and r["cls"] == "C3"]
        candidates.sort(
            key=lambda r: (
                hashlib.sha256((protocol["config"]["selection_salt"] + r["metric_key"]).encode()).hexdigest(),
                r["metric_key"],
            )
        )
        expected.extend(candidates[:12])
    if not ([r["metric_key"] for r in rows] == [r["metric_key"] for r in expected]):
        raise ValueError(
            'generation audit mismatch: [r["metric_key"] for r in rows] == [r["metric_key"] for r in expected]'
        )
    context = {r["qid"]: r for r in json.loads((run / "conditions/contexts.json").read_text())}
    with np.load(run / "conditions/conditions.npz") as z:
        conditions = dict(z)
    with np.load(run / "conditions/acquisitions.npz") as z:
        acquisitions = dict(z)
    acq_index = {int(v): i for i, v in enumerate(acquisitions["ids"])}
    condition_index = {int(v): i for i, v in enumerate(conditions["qid"])}
    if not (set(context) == set(range(24)) and len(acq_index) == 55):
        raise ValueError("generation audit mismatch: set(context) == set(range(24)) and len(acq_index) == 55")
    runtime = root / protocol["config"]["runtime_root"]
    token_path = bound(
        runtime / "src/casmi/denovo/tokens.py", protocol["runtime_sources"]["src/casmi/denovo/tokens.py"]
    )
    bound(runtime / "src/casmi/chem.py", protocol["runtime_sources"]["src/casmi/chem.py"])
    # Read the frozen token regex as data without importing runtime/model modules.
    pattern = None
    for node in ast.parse(token_path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TOKEN" for t in node.targets
        ):
            pattern = ast.literal_eval(node.value.args[0])
    if not (pattern is not None):
        raise ValueError("generation audit mismatch: pattern is not None")
    vocab = json.loads((root / protocol["inputs"]["corpus_vocab"]["path"]).read_text())["tokens"]
    token_re = re.compile(pattern)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fingerprint(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if not (mol is not None):
            raise ValueError("generation audit mismatch: mol is not None")
        return mol, fp.GetFingerprint(mol)

    def decode(ids):
        result = []
        for i in ids:
            token = vocab[int(i)]
            if token == "<eos>":
                break
            if token not in ("<pad>", "<bos>"):
                result.append(token)
        return "".join(result)

    outcomes = {}
    case_rows = []
    for row in rows:
        original = eval_rows[row["source_qid"]]
        source = b1[row["source_mask_row"]]
        if not (source["qid"] == row["source_qid"]):
            raise ValueError('generation audit mismatch: source["qid"] == row["source_qid"]')
        for key in (
            "metric_key",
            "mol_id",
            "formula",
            "spectra",
            "pool",
            "cls",
            "cap",
            "nearest_remaining",
            "canonical_smiles",
        ):
            if not (source[key] == row[key]):
                raise ValueError("generation audit mismatch: source[key] == row[key]")
        for key in ("key", "mol_id", "formula", "spectra", "pool", "cls"):
            if not (original[key] == row[key]):
                raise ValueError("generation audit mismatch: original[key] == row[key]")
        if not (row["edit_truth_present"] == edit[row["source_qid"]]["generated"]):
            raise ValueError(
                'generation audit mismatch: row["edit_truth_present"] == edit[row["source_qid"]]["generated"]'
            )
        if not (row["conditioning_acquisitions"] == row["eligible_acquisitions"][:3]):
            raise ValueError(
                'generation audit mismatch: row["conditioning_acquisitions"] == row["eligible_acquisitions"][:3]'
            )
        if not (row["all_listed_acquisitions"] == row["spectra"]):
            raise ValueError('generation audit mismatch: row["all_listed_acquisitions"] == row["spectra"]')
        if not (row["supported"] and row["eligible"]):
            raise ValueError('generation audit mismatch: row["supported"] and row["eligible"]')
        idx = condition_index[row["qid"]]
        for arm in ARMS:
            values = acquisitions[arm][[acq_index[i] for i in row["conditioning_acquisitions"]]].astype(
                np.float64
            )
            values /= np.linalg.norm(values, axis=1, keepdims=True)
            mean = values.mean(0)
            mean /= np.linalg.norm(mean)
            if not (np.allclose(mean, conditions[arm][idx], atol=1e-7, rtol=1e-7)):
                raise ValueError(
                    "generation audit mismatch: np.allclose(mean, conditions[arm][idx], atol=1e-7, rtol=1e-7)"
                )
        if not (np.allclose(context[row["qid"]]["unadapted"], conditions["U"][idx], atol=1e-7, rtol=1e-7)):
            raise ValueError(
                'generation audit mismatch: np.allclose(context[row["qid"]]["unadapted"], conditions["U"][idx], atol=1e-7, rtol=1e-7)'
            )
        arm_info = {}
        for arm in ARMS:
            folder = run / "shards" / f"{row['qid']:06d}" / arm
            seal = json.loads(bound(folder / "complete.json").read_text())
            if not (seal["binding_sha256"] == sha(protocol_path)):
                raise ValueError('generation audit mismatch: seal["binding_sha256"] == sha(protocol_path)')
            require_output_names(seal["outputs"], {"raw.parquet", "products.parquet", "readout.json"})
            for name, h in seal["outputs"].items():
                bound(folder / name, h)
            result = json.loads((folder / "readout.json").read_text())
            if not (
                (result["qid"], result["metric_key"], result["arm"])
                == (
                    row["qid"],
                    row["metric_key"],
                    arm,
                )
            ):
                raise ValueError(
                    'generation audit mismatch: (result["qid"], result["metric_key"], result["arm"]) == ( row["qid"], row["metric_key"], arm, )'
                )
            raw = pl.read_parquet(folder / "raw.parquet")
            products = pl.read_parquet(folder / "products.parquet")
            shortlist = retained_products(products)
            raw_truth = raw.filter(pl.col("metric_key") == row["metric_key"])
            retained_truth = shortlist.filter(pl.col("metric_key") == row["metric_key"])
            if not (bool(len(retained_truth)) == result["truth_reach128"]):
                raise ValueError(
                    'generation audit mismatch: bool(len(retained_truth)) == result["truth_reach128"]'
                )
            if not (
                bool(raw_truth.filter(pl.col("status") == "valid").height) == result["truth_valid_support"]
            ):
                raise ValueError(
                    'generation audit mismatch: bool(raw_truth.filter(pl.col("status") == "valid").height) == result["truth_valid_support"]'
                )
            outcomes[row["qid"], arm] = result
            arm_info[arm] = {
                "truth_generated_valid": result["truth_valid_support"],
                "truth_retained128": result["truth_reach128"],
                "truth_raw_key_rows": len(raw_truth),
                "truth_classification": classify_truth(raw, products, row["metric_key"]),
                "truth_sample_support": result["truth_sample_support"],
                "truth_beam_support": result["truth_beam_support"],
                "valid_identities": len(products),
                "retained_identities": len(shortlist),
                "status_counts": dict(raw.group_by("status").len().iter_rows()),
                "sample_attempts": result["raw_sample_draws"],
                "completed_beam_hypotheses": result["raw_completed_beam_hypotheses"],
            }
        # Analyze every selected query, including successes and E-covered cases.
        mol, truth_fp = fingerprint(row["canonical_smiles"])
        truth_tokens = token_re.findall(row["canonical_smiles"])
        if not ("".join(truth_tokens) == row["canonical_smiles"]):
            raise ValueError('generation audit mismatch: "".join(truth_tokens) == row["canonical_smiles"]')
        relatives = []
        for rank, (ids, key, score, corpus_row) in enumerate(
            zip(
                context[row["qid"]]["tokens"],
                context[row["qid"]]["metric_keys"],
                context[row["qid"]]["scores"],
                context[row["qid"]]["corpus_rows"],
                strict=True,
            ),
            1,
        ):
            smi = decode(ids)
            _, relative_fp = fingerprint(smi)
            relatives.append(
                {
                    "rank_by_U_latent": rank,
                    "metric_key": key,
                    "corpus_row": corpus_row,
                    "saved_U_latent_cosine": score,
                    "decoded_saved_tokens_smiles": smi,
                    "new_CPU_truth_Morgan2_2048_tanimoto": DataStructs.TanimotoSimilarity(
                        truth_fp, relative_fp
                    ),
                }
            )
        for arm in ARMS:
            folder = run / "shards" / f"{row['qid']:06d}" / arm
            products = pl.read_parquet(folder / "products.parquet")
            best = None
            for product in retained_products(products).iter_rows(named=True):
                _, candidate_fp = fingerprint(product["smiles"])
                similarity = DataStructs.TanimotoSimilarity(truth_fp, candidate_fp)
                if best is None or similarity > best["new_CPU_truth_Morgan2_2048_tanimoto"]:
                    best = {
                        "metric_key": product["metric_key"],
                        "smiles": product["smiles"],
                        "union_rank": product["union_rank"],
                        "new_CPU_truth_Morgan2_2048_tanimoto": similarity,
                    }
            arm_info[arm]["closest_retained_candidate"] = best
        case_rows.append(
            {
                "qid": row["qid"],
                "source_qid": row["source_qid"],
                "source_mask_row": row["source_mask_row"],
                "metric_key": row["metric_key"],
                "mol_id": row["mol_id"],
                "pool": row["pool"],
                "formula": row["formula"],
                "canonical_smiles": row["canonical_smiles"],
                "rdkit_formula": rdMolDescriptors.CalcMolFormula(mol),
                "truth_canonical_tokens_with_BOS_EOS": len(truth_tokens) + 2,
                "truth_canonical_unknown_tokens": sorted(set(truth_tokens) - set(vocab)),
                "decoder_max_len": 162,
                "listed_acquisitions": row["all_listed_acquisitions"],
                "eligible_acquisitions": row["eligible_acquisitions"],
                "conditioning_acquisitions": row["conditioning_acquisitions"],
                "omitted_eligible_acquisitions": row["omitted_eligible_acquisitions"],
                "supported": row["supported"],
                "edit_truth_present": row["edit_truth_present"],
                "edit_metric_identity_count": row["edit_metric_identity_count"],
                "cap": row["cap"],
                "historical_nearest_remaining": row["nearest_remaining"],
                "original_nn": row["original_nn"],
                "common_relatives": relatives,
                "arms": arm_info,
                "failure_localization": "No valid raw truth-key outcome in any arm; retained128 selection cannot rescue these draws."
                if not any(a["truth_generated_valid"] for a in arm_info.values())
                else "See per-arm raw-valid versus retained classification; presence does not establish ranking quality.",
            }
        )
    summary = {}
    for pool in ("all", "np", "pub"):
        group = [r for r in rows if pool == "all" or r["pool"] == pool]
        summary[pool] = {
            "n": len(group),
            "edit_hits": sum(r["edit_truth_present"] for r in group),
            "edit_miss_opportunities": sum(not r["edit_truth_present"] for r in group),
            "arms": {
                arm: {
                    "generated_hits": sum(outcomes[r["qid"], arm]["truth_reach128"] for r in group),
                    "union_hits": sum(
                        r["edit_truth_present"] or outcomes[r["qid"], arm]["truth_reach128"] for r in group
                    ),
                    "marginal_rescues": [
                        r["metric_key"]
                        for r in group
                        if not r["edit_truth_present"] and outcomes[r["qid"], arm]["truth_reach128"]
                    ],
                }
                for arm in ARMS
            },
        }
        for arm in ARMS:
            for key in ("generated_hits", "union_hits", "marginal_rescues"):
                if not (summary[pool]["arms"][arm][key] == complete["results"][pool]["arms"][arm][key]):
                    raise ValueError(
                        'generation audit mismatch: summary[pool]["arms"][arm][key] == complete["results"][pool]["arms"][arm][key]'
                    )
    if not (len(case_rows) == len(rows)):
        raise ValueError("generation audit mismatch: len(case_rows) == len(rows)")
    if not (
        all(
            c["rdkit_formula"] == c["formula"]
            and not c["truth_canonical_unknown_tokens"]
            and c["truth_canonical_tokens_with_BOS_EOS"] <= 162
            for c in case_rows
        )
    ):
        raise ValueError(
            'generation audit mismatch: all( c["rdkit_formula"] == c["formula"] and not c["truth_canonical_unknown_tokens"] and c["truth_canonical_tokens_with_BOS_EOS"] <= 162 for c in case_rows )'
        )
    gate_path = bound(root / "data/tmp/measured_alignment_quality_20261016/protocol.json")
    gate = json.loads(gate_path.read_text())
    if {r["metric_key"] for r in gate["population"]} & {r["metric_key"] for r in rows}:
        raise ValueError(
            'generation audit mismatch: not {r["metric_key"] for r in gate["population"]} & {r["metric_key"] for r in rows}'
        )
    report = {
        "scope": "Existing completed NEW24 deterministic hash-selected C3 diagnostic,12NP/12Pub,128draws+beam32 retained128; all24 included; no new model execution.",
        "summary": summary,
        "retrieval_binding": {
            "authoritative_new_run_rule": protocol["retrieval"],
            "inherited_development_rule_stale_for_this_run": protocol["production_contract"]["rule"],
            "interpretation": "Inherited development metadata says no B1 per-query caps; this NEW24 run overrides that with protocol.retrieval and its bound runner masked_shared/export implementation enforcing the exact B1 cap/truth-exclusion masks. No bank/mask was rescanned by this audit.",
        },
        "cases": case_rows,
        "missing_cases": [
            c["metric_key"]
            for c in case_rows
            if not c["edit_truth_present"] and not any(a["truth_retained128"] for a in c["arms"].values())
        ],
        "development436_identity_overlap": 0,
        "limitations": [
            "Small balanced C3 diagnostic, not all682, competition-weighted readout, ranked MRR or LB. Eight E-miss opportunities only.",
            "All arms share known true formula, first3 eligible acquisitions (50 used from55 listed), exact U-derived context and sampled-noise seed; no aggregate-before-adapt.",
            "Historical E truth presence was rechecked against small baseline_reach and sourceidentity; large edit products/banks were NOT rescanned or freshly hashed. Their recorded provenance remains inherited.",
            "Saved context similarity scores are latent U cosines, not structural Tanimoto. Structural similarities here are NEW tiny CPU Morgan radius2/2048 calculations on saved decoded tokens/candidates, without cache writes.",
            "Exact per-query retrieval exclusion/cap masks are source-bound in protocol/runner. This audit checks context identities and U aggregates but does not reopen the huge bank/mask or certify exhaustive cap validity.",
            "Inherited decoder tautomer-spelling cap contamination and inverse initializer exposure remain. This is not a clean independent outer holdout.",
            "Raw invalid/unmatched outcomes cannot be identified as hypothetical true-molecule paths; no valid raw truth observed does not prove neural representation impossibility.",
            "Warmup occurs in firstU timing; summed arm elapsed times are not a fair U/A/F speed comparison.",
        ],
        "next_decision": "Use paired union differences and individual missing-case classifications to choose the next discriminating mechanism. This audit does not authorize model execution, ranking or wider decoding.",
        "input_sha256": dict(bindings),
        "script_sha256": sha(Path(__file__).resolve()),
        "rdkit_version": rdBase.rdkitVersion,
    }
    for relative, expected in bindings.items():
        if sha(root / relative) != expected:
            raise ValueError(f"source changed during analysis: {relative}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New JSON file; existing output is refused."
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(args.root, args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "summary": report["summary"],
                "missing_cases": report["missing_cases"],
            }
        )
    )


if __name__ == "__main__":
    main()
