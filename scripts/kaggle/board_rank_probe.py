"""Stage v7-fix plus a final CSV-only head or tail rank probe."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

PARENT_SHA256 = "84cb3b32b77a67454d2513e9467d131e5b350fae46d1b60cf49909aba634c18b"
PARENT_METADATA_SHA256 = "7ba11b3d67965521b3bdf572922169e1ce755aa81200c8ff2fe17be5e5d3f1fd"
SEED = 20261129


def read_reach(head, shuffled, *, baseline=.518, cohort_sizes=range(120, 147), jitter=0.0):
    """Invert a conditional 95% permutation interval across feasible public counts."""
    import numpy as np

    reward = 1.0 / np.arange(2, 26)
    half_display = .0005
    counts = [
        (n, h)
        for n in sorted(set(cohort_sizes))
        for h in range(n + 1)
        if abs(h / n - head) <= half_display + jitter + 1e-12
    ]
    if not counts:
        raise ValueError("No cohort size is consistent with the rounded head score")

    generator = np.random.default_rng(SEED + 1)
    sums = np.zeros(200_000)
    accepted = []
    for tail_hits in range(max(n - h for n, h in counts) + 1):
        if tail_hits:
            sums += reward[generator.integers(len(reward), size=len(sums))]
        lo, hi = np.quantile(sums, [.025, .975])
        for n, h in counts:
            if h + tail_hits > n:
                continue
            tolerance = (half_display + jitter) * n
            center = baseline * n - h
            if center + tolerance < tail_hits / 25 or center - tolerance > tail_hits / 2:
                continue
            observed = shuffled * n - h
            if lo - tolerance <= observed <= hi + tolerance:
                accepted.append((n, h, tail_hits))
    if not accepted:
        raise ValueError("Probe scores are inconsistent with the registered rank experiment")
    values = [(h + tail_hits) / n for n, h, tail_hits in accepted]
    return {
        "reach": float(head + (shuffled - head) / reward.mean()),
        "ci95": [min(values), max(values)],
        "feasible_public_sizes": sorted({n for n, _, _ in accepted}),
    }


def transform(path, sample, mode, seed):
    """This function is embedded verbatim after the archived notebook."""
    import csv
    import hashlib
    from collections import Counter
    from pathlib import Path

    import numpy as np

    if mode not in {"head", "tail"}:
        raise ValueError(f"Unknown probe {mode!r}")
    path = Path(path)
    with Path(sample).open(newline="", encoding="utf-8") as stream:
        roster = [row["molecule_id"] for row in csv.DictReader(stream)]
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["molecule_id", "smiles"]:
            raise ValueError("Unexpected submission header")
        rows = list(reader)
    if [row["molecule_id"] for row in rows] != roster or len(set(roster)) != len(roster):
        raise ValueError("Submission rows must match the unique sample roster in order")

    out = []
    widths = Counter()
    for row in rows:
        molecule_id = row["molecule_id"]
        field = row["smiles"]
        guesses = field.split(";") if field else []
        if None in row or not 1 <= len(guesses) <= 25 or any(not guess.strip() for guess in guesses):
            raise ValueError("Expected 1–25 nonempty candidate tokens per submission row")
        widths[len(guesses)] += 1
        if mode == "head":
            selected = guesses[:1]
        else:
            if len(guesses) not in {1, 25}:
                raise ValueError("A nonempty tail must fill all 24 slots for a uniform rank probe")
            entropy = int.from_bytes(hashlib.sha256(molecule_id.encode("utf-8")).digest(), "big")
            generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, entropy])))
            order = generator.permutation(len(guesses) - 1)
            selected = [guesses[0], *(guesses[index + 1] for index in order)]
        out.append((molecule_id, ";".join(selected)))

    tmp = path.with_name(f".{path.name}.rank-probe")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_id", "smiles"])
        writer.writerows(out)
    tmp.replace(path)
    print(f"board rank probe {mode}: seed={seed}, NumPy={np.__version__}, parent widths={dict(widths)}", flush=True)


def stage(parent: Path, destination: Path, mode: str, runtime: str) -> None:
    raw_metadata = (parent / "kernel-metadata.json").read_bytes()
    if hashlib.sha256(raw_metadata).hexdigest() != PARENT_METADATA_SHA256:
        raise ValueError("Parent metadata differs from the archived v7-fix pull")
    metadata = json.loads(raw_metadata)
    original = (parent / metadata["code_file"]).read_bytes()
    if hashlib.sha256(original).hexdigest() != PARENT_SHA256:
        raise ValueError("Parent notebook differs from scored v7-fix v1")
    sources = metadata["dataset_sources"]
    if sources.count("") != 1:
        raise ValueError("Expected the deleted runtime's source placeholder")
    sources[sources.index("")] = runtime
    slug = f"casmi-v7fix-rank-{mode}"
    metadata.update(id=f"marvintmb/{slug}", title=slug, code_file=f"{slug}.py")
    metadata.pop("id_no")
    appendix = (
        "\n\n" + inspect.getsource(transform)
        + f'\n\nif __name__ == "__main__":\n'
        + '    ledger = events(TREE / "ledger.jsonl")\n'
        + '    reached = [entry["stage"] for entry in ledger if entry.get("event") == "reached"]\n'
        + '    if reached != ["prior", "stage1", "guided", "stage2"] or any(\n'
        + '        entry.get("event") in {"fell_back", "raised"} for entry in ledger\n'
        + '    ):\n'
        + '        raise RuntimeError("The v7-fix parent did not complete its serving route")\n'
        + f'    transform(WORK / "submission.csv", find("test.parquet").parent / "sample_submission.csv",'
        + f" {mode!r}, {SEED})\n"
    )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / metadata["code_file"]).write_bytes(original + appendix.encode("utf-8"))
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("mode", choices=("head", "tail"))
    parser.add_argument("--runtime", required=True, help="Kaggle dataset for the byte-identical frozen Torch runtime")
    args = parser.parse_args()
    stage(args.parent, args.destination, args.mode, args.runtime)


if __name__ == "__main__":
    main()
