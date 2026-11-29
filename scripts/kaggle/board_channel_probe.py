"""Build a rank-preserving v7-fix probe for the generated-candidate channel."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

from scripts.kaggle.board_rank_probe import PARENT_METADATA_SHA256, PARENT_SHA256

WRITER_SHA256 = "c2b9a59fdba740aa3b13002e74438fba4f8a7921c7b7ffc939e9e9e8c2bc5a12"


def channel_rows(chosen, table, cands, written):
    """Classify the final issued drawing, with catalogue membership taking precedence."""
    member = pl.any_horizontal(pl.col("in_pubchem", "in_coconut", "in_lotus", "in_library").fill_null(False))
    generated = pl.any_horizontal(pl.col("generated", "guided").fill_null(False))
    origin = cands.select(*KEYS, member=member, generated=generated)
    writes = written.select(*KEYS).unique().with_columns(written=pl.lit(True))
    issued = identified(chosen, table).join(origin, on=KEYS, how="left", validate="m:1")
    issued = issued.join(writes, on=KEYS, how="left", validate="m:1")
    hyp = ~pl.col("member").fill_null(False) & (
        pl.col("generated").fill_null(False) | pl.col("written").fill_null(False)
    )
    return issued.with_columns(
        channel=pl.when(pl.col("member").fill_null(False)).then(pl.lit("member"))
        .when(hyp).then(pl.lit("hypothesis")).otherwise(pl.lit("other"))
    ).sort("qid", "pos")


def channel_mask(chosen, table, cands, args):
    written = pl.read_parquet(args.work / "written.parquet", columns=list(KEYS))
    issued = channel_rows(chosen, table, cands, written)
    if args.keep is not None:
        issued.write_parquet(args.keep / "channel-slots.parquet")
    print("channel split:", issued.group_by("channel").len().sort("channel").rows(), flush=True)
    dummies = [f"!PROBE{slot:08d}" for slot in range(25)]
    masked = issued.with_columns(
        smiles=pl.when(pl.col("channel") == "hypothesis").then("smiles")
        .otherwise(pl.col("pos").replace_strict(range(25), dummies))
    ).group_by("qid", maintain_order=True).agg("smiles")
    return chosen.select("qid").join(masked, on="qid", how="left", maintain_order="left").with_columns(
        pl.col("smiles").fill_null(pl.lit([], dtype=chosen.schema["smiles"]))
    )


def replace_once(source: str, needle: str, replacement: str) -> str:
    if source.count(needle) != 1:
        raise ValueError(f"Expected one source anchor {needle!r}")
    return source.replace(needle, replacement)


def stage(parent: Path, original_writer: Path, output: Path, runtime: str) -> None:
    metadata_bytes = (parent / "kernel-metadata.json").read_bytes()
    metadata = json.loads(metadata_bytes)
    original = (parent / metadata["code_file"]).read_bytes()
    writer = original_writer.read_bytes()
    if [hashlib.sha256(data).hexdigest() for data in (metadata_bytes, original, writer)] != [
        PARENT_METADATA_SHA256, PARENT_SHA256, WRITER_SHA256,
    ]:
        raise ValueError("The notebook, metadata or writer differs from frozen v7-fix")
    entry = 'if __name__ == "__main__":'
    writer_source = replace_once(
        writer.decode(), "return chosen if probe is None else probed", "return channel_mask(chosen, table, cands, args) if probe is None else probed"
    )
    writer_source = replace_once(
        writer_source, entry, inspect.getsource(channel_rows) + "\n\n" + inspect.getsource(channel_mask) + "\n\n" + entry
    )
    helper = f'''
def channel_writer(writer):
    source = writer / "w1.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != "{WRITER_SHA256}":
        raise ValueError("Mounted writer differs from scored v7-fix")
    target = TREE / "w1-channel.py"
    target.write_text({writer_source!r})
    return target


'''
    kernel = replace_once(original.decode(), 'run(writer / "w1.py",', 'run(channel_writer(writer),')
    kernel = replace_once(kernel, entry, helper + entry)
    kernel += '''
if __name__ == "__main__":
    ledger = events(TREE / "ledger.jsonl")
    reached = [row["stage"] for row in ledger if row.get("event") == "reached"]
    if reached != ["prior", "stage1", "guided", "stage2"] or any(
        row.get("event") in {"fell_back", "raised"} for row in ledger
    ):
        raise RuntimeError("The v7-fix parent did not complete its serving route")
'''
    sources = metadata["dataset_sources"]
    sources[sources.index("")] = runtime
    slug = "casmi-v7fix-channel-hyp"
    metadata.update(id=f"marvintmb/{slug}", title=slug, code_file=f"{slug}.py")
    metadata.pop("id_no")
    output.mkdir(parents=True, exist_ok=True)
    (output / metadata["code_file"]).write_text(kernel)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("writer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", default="marvintmb/casmi-torch-v7fix-frozen")
    args = parser.parse_args()
    stage(args.parent, args.writer, args.output, args.runtime)
