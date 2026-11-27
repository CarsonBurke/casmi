"""Admit and compare the two released writers under the same blind formula policy."""

from argparse import ArgumentParser
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.writer_synth import ADMISSION, admit
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_formula_rank import _families
from scripts.editsearch.c3_neural_portfolio import C3
from scripts.editsearch.c3_neural_score import FORMAT
from scripts.editsearch.c3_neural_writer import FORMAT as TAPE_FORMAT
from scripts.iso_unified.evaluate import paired

PANELS = {"z_np": 204, "z_other": 534}
TAPE_FIELDS = ("format", "attempts", "blocks", "q_batch", "kernel", "length", "vocab", "width")
VERIFIER_SOURCES = ("casmi.isoformer.eval", "casmi.isoformer.model", "casmi.isoformer.backbone",
                    "casmi.omni.model", "casmi.e2s.ktrain")


def _open(root: Path, scores: Path, prompt: Path, released: dict,
          admission: Path | None = None) -> tuple[dict, dict, dict, pl.DataFrame, pl.DataFrame]:
    judge = read_json(scores / "read/read.json")
    native = read_json(require_digest(scores / "native/native.json", judge["inputs"]["native"]))
    geometry = require_digest(scores / "geometry/geometry.json", judge["inputs"]["geometry"])
    ledger = read_json(require_digest(root / "writer/ledger.json", judge["inputs"]["writer"]))
    tape = read_json(require_digest(root / "tape/draws.json", ledger["inputs"]["draws"]))
    tape_control = {name: tape["config"][name] for name in TAPE_FIELDS}
    if (judge["config"]["format"] != FORMAT or native["config"]["format"] != FORMAT
            or native["inputs"]["geometry"] != receipt.file_digest(geometry)
            or tape_control["format"] != TAPE_FORMAT or tape_control["attempts"] != 330_800
            or any(doc["inputs"]["prompts"] != receipt.file_digest(prompt) for doc in (tape, ledger))
            or tape["inputs"]["release"] != released or ledger["inputs"]["portfolio"] != judge["inputs"]["portfolio"]):
        raise ValueError("Writer comparison requires the exact scored shortlist, release and prompt geometry")
    if admission is not None:
        run = read_json(require_digest(root / "parts/run.json", tape["inputs"]["decode"]))
        if run["inputs"].get("synth_admission") != receipt.file_digest(admission):
            raise ValueError("Synthetic tape used different CPU ancestry admission")
        if read_json(admission).get("context_v2"):
            require_digest(root / "context-v2/features.json", run["inputs"]["context_projection"])
    ranks, raw = (pl.read_parquet(require_digest(scores / "read" / name, judge["outputs"][name]))
                  for name in ("per-query.parquet", "raw-writer-hits.parquet"))
    raw = raw.filter("outside_direct").select("qid", "lane").unique()
    return judge, native, tape_control, ranks, raw


def _summary(frame: pl.DataFrame, treatment: str) -> dict:
    v2, challenger = frame["top25_v2"], frame[f"top25_{treatment}"]
    return {"queries": len(frame),
            "mrr25": {arm: frame[f"rr_{arm}"].mean() for arm in ("v2", treatment)},
            "top25": {arm: frame[f"top25_{arm}"].sum() for arm in ("v2", treatment)},
            "raw_outside_direct": {arm: frame[f"raw_{arm}"].sum() for arm in ("v2", treatment)},
            "paired": paired((frame[f"rr_{treatment}"] - frame["rr_v2"]).to_numpy(), frame["family"].to_numpy()),
            "top25_gains": (challenger & ~v2).sum(), "top25_losses": (v2 & ~challenger).sum()}


def compare(data: Path, baseline: Path, treatment: Path, admission: Path, out: Path) -> None:
    stamp = read_json(admission)
    if stamp["format"] != ADMISSION:
        raise ValueError("Writer comparison requires the paired CPU ancestry admission")
    label = "v4" if stamp.get("context_v2") else "v3"
    prompt = baseline / "prompts/prompts.json"
    v2, native2, tape2, ranks2, raw2 = _open(baseline, baseline / "writer-verify", prompt, stamp["inputs"]["baseline"])
    v3, native3, tape3, ranks3, raw3 = _open(treatment, treatment, prompt, stamp["inputs"]["release"], admission)
    if (any(v2["inputs"][key] != v3["inputs"][key] for key in ("direct", "families", "portfolio", "truth"))
            or any(native2["inputs"][key] != native3["inputs"][key] for key in ("checkpoint", "gate", "backbone"))
            or any(native2["config"][key] != native3["config"][key] for key in ("max_candidates", "max_units"))
            or tape2 != tape3 or not ranks2.filter(arm="fitted_msg").equals(ranks3.filter(arm="fitted_msg"))):
        raise ValueError("Paired read requires the same draw geometry and fixed direct baseline and verifier")
    if stamp.get("context_v2") and any(native2["source"][name] != native3["source"][name] for name in VERIFIER_SOURCES):
        raise ValueError("The context-v2 read requires the original verifier runtime")
    population = ranks2.filter(arm="fitted_msg").select("qid", "pool").sort("qid")
    if dict(population.group_by("pool").len().iter_rows()) != PANELS or population["qid"].is_duplicated().any():
        raise ValueError("Paired read lost the complete clean-z roster")
    family_path, families = _families(data / C3 / "panels.json", population)
    require_digest(family_path, v2["inputs"]["families"])
    population = population.join(families.select("qid", family=pl.coalesce("scaffold", "key")), on="qid", validate="1:1")
    comparisons, rows = {}, []
    for lane in ("fitted", "precursor"):
        pair = population
        for arm, ranks, raw in (("v2", ranks2, raw2), (label, ranks3, raw3)):
            branch = ranks.filter(arm=f"{lane}_writer").select("qid", "pool", "rr", "issued25").sort("qid")
            if not branch.select("qid", "pool").equals(population.select("qid", "pool").sort("qid")):
                raise ValueError(f"Writer {arm} lost a held query")
            pair = pair.join(branch.rename({"rr": f"rr_{arm}", "issued25": f"top25_{arm}"}),
                             on=["qid", "pool"], validate="1:1").with_columns(
                                 pl.col("qid").is_in(raw.filter(lane=lane)["qid"].implode()).alias(f"raw_{arm}"))
        comparisons[lane] = {"all": _summary(pair, label),
                             **{pool: _summary(pair.filter(pool=pool), label) for pool in PANELS}}
        rows.append(pair.with_columns(lane=pl.lit(lane)))
    out.parent.mkdir(exist_ok=True, parents=True)
    with _sealed_directory(out) as dest:
        payload = dest / "per-query.parquet"
        pl.concat(rows).sort("lane", "qid").write_parquet(payload)
        meta = receipt.receipt({"admission": admission, "v2": baseline / "writer-verify/read/read.json",
                                label: treatment / "read/read.json", "families": family_path},
                               {"comparison": comparisons, "primary": "fitted", "treatment": label,
                                "input_identity_provenance": stamp["input_identity_provenance"]})
        receipt.write(dest / "read.json", meta | {"outputs": {payload.name: receipt.file_digest(payload)}})
    print(comparisons, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("admit")
    for field in ("path", "baseline", "root", "out"):
        first.add_argument(f"--{field}", type=Path, required=True)
    first.add_argument("--expected", required=True)
    second = commands.add_parser("compare")
    for field in ("data", "baseline", "treatment", "admission", "out"):
        second.add_argument(f"--{field}", type=Path, required=True)
    args = vars(parser.parse_args())
    {"admit": admit, "compare": compare}[args.pop("command")](**args)
