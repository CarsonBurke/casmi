"""RA2 reference-wiring controls using stored bags, without fitting or GPU work.

The historical packet's selftest incorrectly required unrelated calibration systems
to equal its reference. Only the declared predictions minus A3p are zero controls.
Keep the frozen runner and its failed outputs; use a fresh --work directory here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import polars as pl

from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "data/tmp/repair_top_20261025"
PAIRS = {"R-A3p", "PC-A3p", "PC-R", "R-A3", "A3p-A3"}
SUBSETS = ("all", "without_leakage_exceptions")
TIES = ("expected", "midrank")
PREDICTIONS = ("A3", "A3p", "R", "PC")
CONTROLS = ("A3", "R", "PC")
LINKS = ("repair_provenance.parquet", "new_rows.parquet", "gate/novelty_oof.parquet", "checks/stageA.json")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"RA2 selftest: {message}")


def finite(value: float, label: str) -> float:
    require(isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value),
            f"nonfinite or invalid {label}")
    return value


def validate(mode: str, out: dict, judge: dict, arms: pl.DataFrame, gates: pl.DataFrame,
             qids: pl.Series) -> dict:
    """Check the declared controls, not every historical system emitted by the judge."""
    require(mode in ("same", "swap"), f"unknown mode {mode}")
    require(judge["reference"] == "A3p", "judge reference is not A3p")
    config = judge["receipt"]["config"]
    require(config["predict"] == list(PREDICTIONS) and config["reference"] == "A3p"
            and config["boot"] == judge["boot"] == 2000, "judge recipe differs from RA2")
    require(set(out["measures"]) == PAIRS, "offline contrast set differs from RA2")
    require("reference" in out and "net_by_a3_draw" in out["stage_a"]
            and "compares" in out["prediction_check"], "missing reference metadata")
    require(set(CONTROLS) <= set(judge["paired"]), "missing required paired arm")
    means = {a: finite(judge["paired"][a]["mean"], f"judge {a} mean") for a in CONTROLS}

    def delta(pair: str, subset: str = "all", ties: str = "expected") -> float:
        return finite(out["measures"][pair][subset][ties]["headline_delta"], f"{pair}/{subset}/{ties}")

    for pair in PAIRS:
        for subset in SUBSETS:
            for ties in TIES:
                delta(pair, subset, ties)

    require(len(qids) > 0 and qids.dtype.is_integer() and not qids.null_count()
            and qids.n_unique() == len(qids), "invalid expected query identities")
    for label, frame in (("arms", arms), ("gate", gates)):
        require("qid" in frame.columns and frame["qid"].dtype.is_integer(), f"invalid {label} query identities")
        require(not frame["qid"].null_count() and frame["qid"].n_unique() == frame.height
                and sorted(frame["qid"].to_list()) == sorted(qids.to_list()), f"{label} query coverage differs")
    require(set(arms.columns) == {"qid", *(f"{a}{s}" for a in PREDICTIONS for s in ("", "_clr"))}
            and set(gates.columns) == {"qid", "open", "open_clr"}, "unexpected arm or gate columns")
    for arm in PREDICTIONS:
        for suffix in ("", "_clr"):
            column = f"{arm}{suffix}"
            require(column in arms.columns and arms[column].dtype.is_numeric(), f"missing or invalid {column}")
            require(not arms[column].null_count() and arms[column].is_finite().all(), f"nonfinite {column}")
    for column in ("open", "open_clr"):
        require(column in gates.columns and gates[column].dtype == pl.Boolean
                and not gates[column].null_count(), f"invalid gate {column}")
    table = arms.join(gates.select("qid", "open", "open_clr"), on="qid", validate="1:1")
    for suffix, gate in (("", "open"), ("_clr", "open_clr")):
        expected = table.select(pl.when(gate).then(f"R{suffix}").otherwise(f"A3p{suffix}")).to_series()
        require(table[f"PC{suffix}"].equals(expected, check_dtypes=False), f"PC{suffix} gate wiring differs")
        require((table[f"R{suffix}"] == table[f"A3{suffix}"]).all(), f"R{suffix} differs from A3{suffix}")
        if mode == "same":
            require((table[f"A3p{suffix}"] == table[f"A3{suffix}"]).all(), f"A3p{suffix} differs from A3{suffix}")
        else:
            require((table[f"A3p{suffix}"] != table[f"A3{suffix}"]).any(), f"A3p{suffix} never differs from A3{suffix}")

    if mode == "same":
        for pair in PAIRS:
            for subset in SUBSETS:
                for ties in TIES:
                    require(abs(delta(pair, subset, ties)) <= 1e-12, f"nonzero {pair}/{subset}/{ties}")
        for arm, mean in means.items():
            require(abs(mean) <= 1e-9, f"nonzero judge {arm} mean")
        require(out["decision"].startswith("no adoption"), "same mode must not adopt")
    else:
        for subset in SUBSETS:
            for ties in TIES:
                require(abs(delta("R-A3", subset, ties)) <= 1e-12, f"nonzero R-A3/{subset}/{ties}")
                require(abs(delta("A3p-A3", subset, ties) + delta("R-A3p", subset, ties)) <= 1e-9,
                        f"reference-swap identity differs for {subset}/{ties}")
        require(abs(delta("R-A3p")) > 1e-6, "final did not distinguish swapped reference")
        require(abs(means["A3"] - means["R"]) <= 1e-9, "judge A3 and R differ")
        require(abs(means["R"]) > 1e-6, "judge did not distinguish swapped reference")
    return {"mode": mode, "queries": len(qids), "judge_means": means, "R-A3p": delta("R-A3p"),
            "historical_paired_arms_outside_control": sorted(set(judge["paired"]) - set(CONTROLS)),
            "decision": out["decision"], "passed": True}


def check(work: Path, mode: str) -> dict:
    return validate(mode, json.loads((work / "checks/final.json").read_text()),
                    json.loads((work / "judge/judge.json").read_text()),
                    pl.read_parquet(work / "judge/arms.parquet"), pl.read_parquet(work / "judge/pc_gate.parquet"),
                    read_queries(ROOT / "data/splits/queries.parquet")["qid"])


def analysis(packet: Path, work: Path, mode: str, step: str):
    """Run the frozen producer with the original same/swap overrides, into isolated scratch only."""
    packet, work = packet.resolve(), work.resolve()
    require(not work.is_relative_to(packet) or work.is_relative_to(packet / "scratch"),
            "work must be isolated scratch")
    require(not work.is_relative_to(packet / "scratch/ra2_selftest"), "original selftest evidence is preserved")
    owner = {"format": "casmi.repair-selftest.v1", "packet": str(packet), "mode": mode,
             "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    marker = work / "selftest-owner.json"
    if step == "pc":
        work.mkdir(parents=True, exist_ok=False)
        for directory in ("checks", "gate", "judge"):
            (work / directory).mkdir()
        for relative in LINKS:
            (work / relative).symlink_to(packet / relative)
        marker.write_text(json.dumps(owner, sort_keys=True) + "\n")
    else:
        require(marker.is_file() and json.loads(marker.read_text()) == owner,
                "final requires a workspace created by this runner for the same packet/mode/source")
        for relative in LINKS:
            require((work / relative).is_symlink()
                    and (work / relative).resolve() == (packet / relative).resolve(), f"changed input link {relative}")
    sys.path.insert(0, str(packet / "scripts"))
    spec = importlib.util.spec_from_file_location("repair_ra2_analyze", packet / "scripts/analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.R = work
    module.R_BAG = module.A3_BAG
    module.A3P_BAG = module.A3_BAG if mode == "same" else ROOT / "data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet"
    if mode == "swap":
        module.check_a3p_rows = lambda: print("swap: A3p row-set check bypassed only for the declared C-bag control")
    getattr(module, step)()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mode", choices=("same", "swap"), required=True)
    parser.add_argument("--step", choices=("pc", "final", "check"), required=True)
    args = parser.parse_args()
    if args.step != "check":
        # The frozen producer has absolute dependency paths; this is the canonical RA2 packet only.
        analysis(PACKET, args.work, args.mode, args.step)
    if args.step in ("final", "check"):
        print(json.dumps(check(args.work, args.mode), sort_keys=True))


if __name__ == "__main__":
    main()
