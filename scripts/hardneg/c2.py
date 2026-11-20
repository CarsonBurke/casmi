"""Production C2 own writes under an externally selected measured TRAIN bag's true formula.

Prepare and finish use the current repo. Decode runs under the sealed Kaggle release's src/ alone.
The native decoder's closed-loop samples, sample log probabilities and completion flags are preserved.
Native place orders discoveries, without a second canonical teacher-forcing read or W1 insertion fit.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi.receipt import file_digest, write

ROOT = Path(__file__).resolve().parents[2]
DATA = (ROOT / "data").resolve()
RELEASE = DATA / "kaggle/casmi-writer-c2-insert"
STORE = DATA / "aligned/hardneg/v1"
OUTPUT = DATA / "aligned/hardneg/c2_own/v1/first128"
STUDY = DATA / "tmp/hardneg_20261120"
RELEASE_SHA = "d88ca82b72431d54fe7de5dedaac57dafc7ed66e1d60d4127f9c45e5bef8ed28"
DRAWS = 512
CHEMISTRY_BAGS = 128
PRODUCER = "c2:b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450/own-oracle-512"


def load_json(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"changed C2 producer input: {path}")
    return path


def release_files():
    manifest = RELEASE / "casmi-release.json"
    if file_digest(manifest)["sha256"] != RELEASE_SHA:
        raise ValueError("unrecognized C2 production runtime manifest")
    return load_json(manifest)["files"]


def driver_file(fingerprint, *, archive=False):
    """The original release adapter is executable from data/producer_code (its root still resolves to CASMI)."""
    source = Path(__file__).resolve()
    dest = DATA / "producer_code" / f"{fingerprint['sha256']}.py"
    if archive:
        from casmi.cache import locked

        dest.parent.mkdir(parents=True, exist_ok=True)
        with locked(dest.parent / ".lock"):
            if not dest.exists():
                part = dest.with_suffix(".tmp")
                part.write_bytes(checked(source, fingerprint).read_bytes())
                part.replace(dest)
    return checked(dest if dest.exists() else source, fingerprint)


def cohort(registered, selected):
    """Preserve the blinded selection's physical order. Only acquired rows and formula reach the writer."""
    if selected.is_empty() or selected["bag_id"].null_count() or selected["bag_id"].is_duplicated().any():
        raise ValueError("C2 attempted cohort needs distinct non-null registered bags")
    admitted = selected.select("bag_id").join(
        registered.select("bag_id", "spectra", "formula"),
        on="bag_id",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    if admitted["spectra"].null_count():
        raise ValueError("C2 cohort contains a bag outside the registered TRAIN snapshot")
    return admitted.with_row_index("qid")


def prepare(args):
    from casmi.cache import write_part
    from casmi.hardneg import with_bag_ids

    receipt = load_json(args.cohort_binding)
    role = args.internal_role
    # Match a table explicitly declared as an output by the blind split producer.
    expected = receipt["outputs"][args.cohort_role]
    selected = pl.read_parquet(checked(args.cohort, expected), columns=["bag_id", "external_split", "role"])
    if (
        receipt.get("external") != "TRAIN"
        or not selected.select(
            ((pl.col("external_split") == "TRAIN") & (pl.col("role") == role)).fill_null(False).all()
        ).item()
    ):
        raise ValueError("C2 sampled cohort must match the declared external TRAIN and internal role")
    split = load_json(args.split_binding)
    fold_path = args.split_binding.parent / "registry_folds.parquet"
    allowed = (
        pl.scan_parquet(checked(fold_path, split["outputs"]["registry_folds"]))
        .filter(pl.col("allowed") & (pl.col("role") == role))
        .select("bag_id")
    )
    if selected.lazy().join(allowed, on="bag_id", how="anti").limit(1).collect().height:
        raise ValueError("C2 generation request includes a bag outside its sealed eligible internal role")
    physical = load_json(args.bag_binding)["guards_and_bags"]["bags"]
    signed_bags = checked(args.bag_binding.parent / "bags.parquet", physical)
    bags = with_bag_ids(pl.read_parquet(signed_bags).join(selected.select("bag_id"), on="bag_id", how="semi"))
    attempted = cohort(bags, selected)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("prepare C2 generation into an empty output directory")
    write_part(attempted, args.out / "attempted.parquet")
    release = release_files()
    checked(RELEASE / "casmi-writer.json", release["casmi-writer.json"])
    if args.driver_from:
        template = load_json(args.driver_from)
        if template["release"] != RELEASE_SHA or template["checkpoint"] != release["run/best.pt"]:
            raise ValueError("shared GPU invocation requires the same signed release and checkpoint")
        driver = template["driver"]
        driver_file(driver)
    else:
        driver = file_digest(Path(__file__))
        driver_file(driver, archive=True)
    header = load_json(RELEASE / "casmi-writer.json")
    if header["checkpoint"] != release["run/best.pt"] or int(header["arguments"]["draws"]) != DRAWS:
        raise ValueError("C2 release checkpoint or sampling depth changed")
    write(
        args.out / "prepare.json",
        {
            "registry": str(args.store.resolve()),
            "based_on": args.based_on,
            "physical_registry": physical,
            "bag_binding": file_digest(args.bag_binding),
            "split_binding": file_digest(args.split_binding),
            "cohort_receipt": file_digest(args.cohort_binding),
            "cohort_role": args.cohort_role,
            "internal_role": role,
            "cohort": expected,
            "attempted": file_digest(args.out / "attempted.parquet"),
            "bags": len(attempted),
            "producer": PRODUCER,
            "draws": DRAWS,
            "checkpoint": header["checkpoint"],
            "release": RELEASE_SHA,
            "hypothesis": "true formula of the registered training bag",
            "driver": driver,
        },
    )


def native_decode(out):
    """Run only via the sealed release import path, on the queued GPU. One file per decoded bag."""
    import torch

    import casmi

    if Path(casmi.__file__).resolve().parent != (RELEASE / "src/casmi").resolve():
        raise ValueError("C2 decoder requires the sealed Kaggle release on PYTHONPATH")
    from casmi.aligned.reach import Decoder
    from casmi.aligned.serve import Served
    from casmi.aligned.wdata import hypothesis_rows
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    prep = load_json(out / "prepare.json")
    checked(Path(__file__), prep["driver"])
    files = release_files()
    checked(RELEASE / "run/best.pt", prep["checkpoint"])
    attempts = pl.read_parquet(checked(out / "attempted.parquet", prep["attempted"]))
    raw_store = SpectrumStore(DATA / "corpus/spectra_store")
    served = Served.load(RELEASE / "run", attempts, raw_store)
    spec = attempts["spectra"].to_list()
    counts = formula_counts(attempts["formula"].to_list())
    status = [
        "unsupported_formula"
        if not counts[i].any()
        else "different_native_views"
        if len(served.own[i]) != len(rows) or len(rows) > served.model.config.spectra
        else "decoded"
        for i, rows in enumerate(spec)
    ]
    todo = np.flatnonzero(np.array(status) == "decoded")
    decoder = Decoder(served.model, served.vocab)
    if decoder.width != DRAWS or served.step != 3000:
        raise ValueError("native production C2 shape or checkpoint step changed")
    physical = {}
    for name in ("peak_off", "p_mz", "p_w", "s_adduct", "s_ce", "s_pmz", "adduct_deltas"):
        x = np.ascontiguousarray(getattr(served.acquired, name))
        physical[name] = {"dtype": x.dtype.str, "shape": x.shape, "sha256": hashlib.sha256(x).hexdigest()}
    draws = out / "draws"
    draws.mkdir(exist_ok=True)
    # The binding is the commit marker. A failed GPU job can safely regenerate everything under the same seed.
    hashes = {}
    with torch.inference_mode():
        for i, ids, scores, done in decoder.read(
            counts,
            lambda chunk: hypothesis_rows(
                served.acquired, served.model.config, [served.own[int(i)] for i in chunk], counts[chunk]
            ),
            DRAWS,
            todo,
        ):
            if ids.shape[0] != DRAWS or scores.shape != (DRAWS,) or done.shape != (DRAWS,):
                raise ValueError("incomplete native decoder output")
            path = draws / f"{i}.npz"
            np.savez(path, ids=ids, scores=scores, done=done)
            hashes[str(i)] = file_digest(path)
    if set(hashes) != set(map(str, todo)):
        raise ValueError("C2 decoder failed to return every eligible bag")
    for name, module in list(sys.modules.items()):
        if name == "casmi" or name.startswith("casmi."):
            path = Path(module.__file__).resolve()
            checked(path, files[str(path.relative_to(RELEASE))])
    from casmi.usage import process

    return dict(
        prepare=file_digest(out / "prepare.json"),
        status=status,
        files=hashes,
        vocab=served.vocab.tokens,
        evidence=physical,
        native_decode_s=decoder.seconds,
        main=process(),
    )


def decode(args):
    # The release and development checkout both define casmi. Use a fresh interpreter for a faithful import.
    from casmi.cache import locked
    from casmi.receipt import require

    prep = load_json(args.out / "prepare.json")
    source = driver_file(prep["driver"])
    env = os.environ | {
        "PYTHONPATH": str(RELEASE / "src"),
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
        "PYTORCH_ALLOC_CONF": "expandable_segments:False",
    }
    with locked(args.out / ".decode.lock"):
        if (args.out / "native.json").exists():
            existing = load_json(args.out / "native.json")
            checked(args.out / "prepare.json", existing["prepare"])
            for qid, bound in existing["files"].items():
                checked(args.out / "draws" / f"{int(qid)}.npz", bound)
            return
        require(
            args.out / "launch.json",
            {
                "native_driver": prep["driver"],
                "prepare": file_digest(args.out / "prepare.json"),
                "release": RELEASE_SHA,
                "python": sys.version,
                "versions": {
                    k: importlib.metadata.version(k) for k in ("torch", "triton", "rdkit", "numpy", "polars")
                },
                "environment": {
                    k: env[k]
                    for k in (
                        "TORCHINDUCTOR_COMPILE_THREADS",
                        "PYTORCH_CUDA_ALLOC_CONF",
                        "PYTORCH_ALLOC_CONF",
                    )
                },
            },
        )
        subprocess.run([sys.executable, str(source), "native", "--out", str(args.out)], env=env, check=True)


@lru_cache(maxsize=2)
def release_chemistry(release):
    """Use released stereochemistry, canonicalization and token decoding independently of later repo changes."""
    files = release_files()
    modules = []
    for relative, name in (
        ("src/casmi/chem.py", "_casmi_c2_formula"),
        ("src/casmi/denovo/tokens.py", "_casmi_c2_tokens"),
        ("src/casmi/denovo/chemistry.py", "_casmi_c2_chemistry"),
    ):
        path = checked(release / relative, files[relative])
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    formula, tokens, chemistry = modules
    # Their original absolute imports target the checkout in this CPU process. Only our three private copies
    # are rebound; candidate identity still goes through the shared competition-key cache in the current repo.
    tokens.parse_formula = chemistry.parse_formula = formula.parse_formula
    chemistry.stereo_free = tokens.stereo_free
    return formula, tokens, chemistry


def chemistry_chunk(drawings):
    _, _, chemistry = release_chemistry(RELEASE)
    rows = []
    for raw in drawings:
        chem = chemistry._canonical_formula(raw)
        rows.append((chem[0], json.dumps(chem[1])) if chem else (None, None))
    return rows


def spellings(ids, scores, done, vocab):
    """Native reach.structures keeps the last score for each distinct ended token sequence."""
    spelled = {}
    for row, score, ok in zip(ids, scores.tolist(), done.tolist(), strict=True):
        if ok:
            eos = np.flatnonzero(row == vocab.eos)
            if not len(eos) or not np.isfinite(score):
                raise ValueError("ended C2 sequence missing EOS or finite sampled score")
            spelled[row[: eos[0] + 1].tobytes()] = score
    return [(vocab.decode(np.frombuffer(raw, np.uint8)), value) for raw, value in spelled.items()]


def native_places(raw, chemistry, formula):
    """Use the native order of paths when summing probabilities of distinct spellings of one drawing."""
    groups = {}
    for spelling, score in raw:
        canonical, composition = chemistry[spelling]
        if canonical is not None and composition == formula:
            groups.setdefault(canonical, []).append(score)
    return sorted(((float(np.logaddexp.reduce(values)), s) for s, values in groups.items()), reverse=True)


def emitted_rows(out, native, bags, start, stop, workers):
    from casmi.cache import CACHE, cached_values
    from casmi.eval.candidates import metric_keys
    from casmi.generate.pipeline import IDENTITY_CACHE, _identities

    formulas, tokens, chemistry = release_chemistry(RELEASE)
    vocab = tokens.Vocab(tuple(native["vocab"]))
    raw = {}
    for qid in range(start, stop):
        if native["status"][qid] == "decoded":
            path = checked(out / "draws" / f"{qid}.npz", native["files"][str(qid)])
            with np.load(path) as draw:
                raw[qid] = spellings(draw["ids"], draw["scores"], draw["done"], vocab)
    unique = sorted({s for rows in raw.values() for s, _ in rows})
    tag = file_digest(Path(chemistry.__file__))["sha256"][:12]
    chem = cached_values(
        CACHE / f"writer_canonical_formula_{tag}",
        unique,
        chemistry_chunk,
        {"canonical": pl.String, "composition": pl.String},
        workers,
    )
    lookup = {s: (c, f) for s, c, f in chem.select("smiles", "canonical", "composition").iter_rows()}
    emitted = []
    for qid, rows in raw.items():
        formula = bags["formula"][qid]
        counts = json.dumps(sorted(formulas.parse_formula(formula).items()))
        emitted.extend(
            (qid, place, s, p) for place, (p, s) in enumerate(native_places(rows, lookup, counts), 1)
        )
    t = pl.DataFrame(
        emitted,
        schema={"qid": pl.UInt32, "rank": pl.UInt32, "smiles": pl.String, "sampled": pl.Float64},
        orient="row",
    )
    drawn = t["smiles"].unique().to_list()
    ident = cached_values(
        IDENTITY_CACHE,
        drawn,
        _identities,
        {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
        workers,
    )
    # Release serve._keyed keeps the first standard InChIKey14 in native place order. Metric key is distinct.
    t = (
        t.join(ident.select("smiles", "ik14", candidate_formula="formula"), on="smiles", validate="m:1")
        .drop_nulls("ik14")
        .sort("qid", "rank")
        .unique(["qid", "ik14"], keep="first", maintain_order=True)
    )
    keys = metric_keys(t["smiles"].unique().to_list(), workers).rename({"key": "metric_key"})
    observed = (
        t.join(keys, on="smiles", validate="m:1")
        .join(bags.select("qid", "bag_id", "formula"), on="qid", validate="m:1")
        .sort("qid", "rank")
        .with_columns(
            source=pl.lit("own_write"),
            producer=pl.lit(PRODUCER),
            native_hypothesis_formula=pl.col("formula"),
        )
    )
    return observed


def generation_tables(out):
    native = load_json(out / "native.json")
    prep = load_json(checked(out / "prepare.json", native["prepare"]))
    driver_file(prep["driver"])
    bags = pl.read_parquet(checked(out / "attempted.parquet", prep["attempted"]))
    if len(native["status"]) != len(bags) or {
        str(i) for i, status in enumerate(native["status"]) if status == "decoded"
    } != set(native["files"]):
        raise ValueError("native C2 shard coverage disagrees with attempted bags")
    if "joint" in native:
        joint = native["joint"]
        parent = Path(joint["archive"])
        combined = load_json(checked(parent / "native.json", joint["shared_native"]))
        checked(parent / "launch.json", joint["shared_launch"])
        offset, count = joint["offset"], joint["rows"]
        original = pl.read_parquet(checked(parent / "attempted.parquet", joint["shared_registry"])).slice(
            offset, count
        )
        exact = {
            str(i): combined["files"][str(offset + i)]
            for i in range(count)
            if str(offset + i) in combined["files"]
        }
        if (
            not bags.drop("qid").equals(original.drop("qid"))
            or native["files"] != exact
            or native["status"] != combined["status"][offset : offset + count]
            or native["joint_evidence"] != combined["evidence"]
        ):
            raise ValueError(
                "C2 child archive differs from its actual measured acquisitions or shared GPU stream"
            )
    return native, prep, bags


def block_path(out, block):
    return out / "chemistry" / f"{block:05d}"


def block_receipt(out, block, n):
    from scripts.hardneg import c2_ordinals

    start = block * CHEMISTRY_BAGS
    if not 0 <= start < n:
        raise ValueError("chemical registration block outside the attempted C2 population")
    return {
        "native": file_digest(out / "native.json"),
        "chemistry_driver": file_digest(Path(__file__)),
        "ordinal_driver": file_digest(Path(c2_ordinals.__file__)),
        "start": start,
        "stop": min(start + CHEMISTRY_BAGS, n),
    }


def registered_block(out, block, binding):
    base = block_path(out, block)
    saved = load_json(base.with_suffix(".json"))
    if saved["inputs"] != binding:
        raise ValueError("chemical registration shard refers to different native drawings or code")
    return checked(base.with_suffix(".parquet"), saved["drawings"]), checked(
        base.with_suffix(".ordinals.parquet"), saved["ordinals"]
    )


def register(args):
    """Commit one independent 128-bag chemistry block before final assembly."""
    from casmi.cache import locked, write_part
    from casmi.usage import Scope
    from scripts.hardneg import c2_ordinals

    out, block = args.out, args.block
    native, _, bags = generation_tables(out)
    base = block_path(out, block)
    binding = block_receipt(out, block, len(bags))
    with locked(base.with_suffix(".lock")):
        if base.with_suffix(".json").exists():
            registered_block(out, block, binding)
            return
        with Scope() as scope:
            t = emitted_rows(out, native, bags, binding["start"], binding["stop"], args.workers)
            path = base.with_suffix(".parquet")
            write_part(t, path)
            ordinals = base.with_suffix(".ordinals.parquet")
            write_part(
                c2_ordinals.table(out, native, bags, binding["start"], binding["stop"], t, args.workers),
                ordinals,
            )
        if block_receipt(out, block, len(bags)) != binding:
            raise ValueError("C2 chemistry inputs changed while registering the raw trajectories")
        write(
            base.with_suffix(".json"),
            {
                "inputs": binding,
                "drawings": file_digest(path),
                "ordinals": file_digest(ordinals),
                "scope": scope.report(),
            },
        )


def finish(args):
    from casmi.cache import write_part
    from casmi.hardneg import training_bags
    from scripts.hardneg import c2_ordinals
    from scripts.hardneg.loop import proposal_binding

    out = args.out
    cpu_driver = file_digest(Path(__file__))
    ordinal_driver = file_digest(Path(c2_ordinals.__file__))
    native, prep, bags = generation_tables(out)
    registry, based_on = Path(prep["registry"]), prep["based_on"]
    current = training_bags(
        registry, iterations=list(range(based_on + 1)), bag_ids=bags["bag_id"].to_list()
    ).collect()
    if not cohort(current, bags).equals(bags):
        raise ValueError("published registry differs from the acquired C2 source cohort")
    if (out / "chemistry").exists():
        parts = [
            registered_block(out, i, block_receipt(out, i, len(bags)))
            for i in range(-(-len(bags) // CHEMISTRY_BAGS))
        ]
        observed = pl.read_parquet([p for p, _ in parts]).sort("qid", "rank")
        ordinals = pl.read_parquet([p for _, p in parts]).sort("qid", "draw")
    else:
        observed = emitted_rows(out, native, bags, 0, len(bags), args.workers)
        ordinals = c2_ordinals.table(out, native, bags, 0, len(bags), observed, args.workers)
    write_part(observed, out / "emitted.parquet")
    write_part(ordinals, out / "ordinals.parquet")
    # The registry strips discovered true/held aliases. Unkeyed draws remain in emitted.parquet.
    proposals = observed.drop_nulls("metric_key").select(
        "bag_id",
        "metric_key",
        "smiles",
        "rank",
        "source",
        "producer",
        "candidate_formula",
        "native_hypothesis_formula",
    )
    write_part(proposals, out / "observations.parquet")
    audit = (
        bags.select("qid", "bag_id")
        .with_columns(status=pl.Series(native["status"]))
        .join(
            observed.group_by("qid").agg(
                pl.len().alias("emitted"), pl.col("metric_key").count().alias("keyed")
            ),
            on="qid",
            how="left",
            maintain_order="left",
        )
        .with_columns(pl.col("emitted", "keyed").fill_null(0))
    )
    write_part(audit, out / "denominator.parquet")
    binding = proposal_binding(
        store=registry,
        based_on=based_on,
        producer=PRODUCER,
        model=RELEASE / "run/best.pt",
        proposals=out / "observations.parquet",
        source="own_write",
    )
    if prep.get("internal_role") == "control":
        binding |= {
            "format": "casmi.hardneg.reserved_c2_control.v1",
            "internal_role": "control",
            "cohort": prep["cohort"],
        }
    write(out / "binding.json", binding)
    checked(Path(__file__), cpu_driver)
    checked(Path(c2_ordinals.__file__), ordinal_driver)
    driver_file(cpu_driver, archive=True)
    return {
        "chemistry_driver": cpu_driver,
        "ordinal_driver": ordinal_driver,
        "ordinals": file_digest(out / "ordinals.parquet"),
        "binding": file_digest(out / "binding.json"),
        "native": file_digest(out / "native.json"),
        "emitted": file_digest(out / "emitted.parquet"),
        "denominator": file_digest(out / "denominator.parquet"),
        "attempted": len(bags),
        "decoded": len(native["files"]),
        "proposals": len(proposals),
    }


def main():
    from casmi.usage import Scope

    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="stage", required=True)
    pre = subs.add_parser("prepare")
    pre.add_argument("--cohort", type=Path, required=True)
    pre.add_argument("--cohort-binding", type=Path, required=True)
    pre.add_argument(
        "--cohort-role", required=True, help="this cohort's output role in the blind selection receipt"
    )
    pre.add_argument("--store", type=Path, default=STORE)
    pre.add_argument("--split-binding", type=Path, default=STUDY / "c2/draw_split/c2rank/split.json")
    pre.add_argument("--bag-binding", type=Path, default=STUDY / "own/registry_v2/bag_binding.json")
    pre.add_argument("--based-on", type=int, required=True)
    pre.add_argument("--internal-role", choices=("fit", "control"), default="fit")
    pre.add_argument(
        "--driver-from", type=Path, help="Reuse the sealed driver of a shared native GPU invocation"
    )
    batch = subs.add_parser("register")
    batch.add_argument("--block", required=True, type=int)
    batch.add_argument("--workers", type=int, default=4)
    for p in (
        pre,
        subs.add_parser("decode"),
        subs.add_parser("native"),
        batch,
        end := subs.add_parser("finish"),
    ):
        p.add_argument("--out", type=Path, default=OUTPUT)
    end.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "decode":
        decode(args)
    elif args.stage == "register":
        register(args)
    elif args.stage == "native":
        with Scope() as scope:
            result = native_decode(args.out)
        write(args.out / "native.json", result | {"scope": scope.report()})
    else:
        from casmi.cache import locked

        with locked(args.out / ".finish.lock"):
            if (args.out / "finish.json").exists():
                result = load_json(args.out / "finish.json")
                for k, name in (
                    ("native", "native.json"),
                    ("binding", "binding.json"),
                    ("denominator", "denominator.parquet"),
                    ("emitted", "emitted.parquet"),
                    ("ordinals", "ordinals.parquet"),
                ):
                    if k == "ordinals" and k not in result:
                        checked(args.out / name, load_json(args.out / "ordinal_binding.json")["ordinals"])
                    else:
                        checked(args.out / name, result[k])
                checked(
                    args.out / "observations.parquet", load_json(args.out / "binding.json")["observations"]
                )
                return
            with Scope() as scope:
                result = finish(args)
            write(args.out / "finish.json", result | {"scope": scope.report()})


if __name__ == "__main__":
    main()
