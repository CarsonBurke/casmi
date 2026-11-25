"""Bind exact no-pop slate-geometry interventions to the existing W1 refit plan."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.w1_autopsy.collect import _load_fit

GEOMETRY = {"ppm", "abs_ppm", "query_mass", "n_cands", "n_formulas", "formula_isomers", "formula_share"}
RETRIEVAL = {"in_library", "formula_library", "generated", "guided", "n_routes", "guided_sim",
             "guided_routes", "edit_kind", "guided_kind"}
ACQUISITION = {"spec_n"}


def split(config: dict) -> tuple[dict, dict]:
    names, archives = config["subsets"], config["archived"]
    nopop, noprov = (names[k] for k in ("nopop", "noprov"))
    residue = GEOMETRY | RETRIEVAL | ACQUISITION
    if (len(residue) != 17 or residue != set(config["feature_groups"]["structure_slate"])
            or noprov != [c for c in nopop if c not in residue]):
        raise ValueError("expected three disjoint partitions of the exact archived slate residue")
    subsets = {k: names[k] for k in archives}
    groups = {}
    for family, fields in (("geometry", GEOMETRY), ("retrieval", RETRIEVAL)):
        only, drop = f"only-{family}", f"nopop-without-{family}"
        subsets[only] = [c for c in nopop if c in fields]
        subsets[drop] = [c for c in nopop if c not in fields]
        groups[family] = {"standalone_full": only, "standalone_nopop": only,
                          "drop_full": None, "drop_nopop": drop}
    subsets["noprov-plus-spec-n"] = [c for c in nopop if c not in (GEOMETRY | RETRIEVAL)]
    return subsets, groups


def run(parent: Path, forward_fit: Path, out: Path,
        selectors: Callable[[dict], tuple[dict, dict]] = split) -> None:
    with usage.Scope() as scope:
        parent_doc = parent / "plan.json"
        seal = read_json(parent_doc)
        config, inputs = seal["config"], seal["inputs"]
        subsets, logical = selectors(config)
        archive_keys = [f"{name}_archive_fit" for name in config["archived"]]
        fit_doc, control = _load_fit(forward_fit, receipt.file_digest(parent_doc), inputs["candidates"],
                                     [inputs[k] for k in archive_keys], "only-forward",
                                     config["subsets"]["only-forward"])
        tables = {name: require_digest(parent / file, inputs[name]).resolve() for name, file in (
            ("candidates", "candidates.parquet"), ("queries", "queries.parquet"), ("baseline_ranks", "baselines.parquet"),
        )}
        out.mkdir(parents=True)
        for path in tables.values():
            (out / path.name).symlink_to(path)
        receipt.write(out / "plan.json", {
            **seal,
            "inputs": inputs | {"parent_plan": receipt.file_digest(parent_doc), "matrix_control": receipt.file_digest(fit_doc)},
            "config": config | {"logical": logical, "subsets": subsets,
                                "matrix_identities": control["matrix_identities"], "usage": scope.report()},
            "source": receipt.source_digests(),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--forward-fit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.parent, args.forward_fit, args.out)


if __name__ == "__main__":
    main()
