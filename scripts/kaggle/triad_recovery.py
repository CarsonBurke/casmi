import contextlib
import csv
import hashlib
import io
import json
import os
import signal
import subprocess
import traceback


def run_bounded(cmd, *, cwd, env, timeout):
    if timeout <= 0:
        raise TimeoutError("No inference time remaining")
    with subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True) as proc:
        try:
            status = proc.wait(timeout=timeout)
            if status:
                raise subprocess.CalledProcessError(status, cmd)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            raise


def publish_checkpoint(checkpoint, sample, out, publish):
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise ValueError("Missing writer checkpoint")
    raw = checkpoint.read_bytes()
    with sample.open(newline="", encoding="utf-8") as stream:
        ids = [row["molecule_id"] for row in csv.DictReader(stream, strict=True)]
    if not ids or len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("Invalid sample IDs")
    reader = csv.reader(io.StringIO(raw.decode(), newline=""), strict=True)
    if next(reader, None) != ["molecule_id", "smiles"]:
        raise ValueError("Invalid writer header")
    missing = {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
    predicted = False
    for expected, (owner, smiles) in zip(ids, reader, strict=True):
        if expected != owner or owner.strip() in missing:
            raise ValueError("Writer IDs differ from sample")
        guesses = [s.strip() for s in smiles.split(";")]
        if len(guesses) > 25 or missing.intersection(guesses):
            raise ValueError("Invalid writer guesses")
        predicted |= any(s != "CCO" for s in guesses)
    if not predicted:
        raise ValueError("Writer produced only placeholders")
    publish(checkpoint, out, hashlib.sha256(raw).hexdigest(), len(raw))


def writer_failures(ledger):
    with ledger.open() as stream:
        entries = [json.loads(line) for line in stream]
    return [e["stage"] for e in entries if e["event"] in ("fell_back", "raised")]


def score_stages(*, writer, release, checkpoint, sample, out, ledger, publish):
    out.unlink(missing_ok=True)
    checkpoint.unlink(missing_ok=True)
    ledger.unlink(missing_ok=True)
    try:
        writer()
        failures = writer_failures(ledger)
        if failures:
            print("Stage A fallback", failures, flush=True)
        if set(failures) - {"guided", "stage2"}:
            raise RuntimeError(f"Unsafe writer artifacts after {failures}")
    except Exception as error:
        print("Stage A failed, checking last completed ranking", flush=True)
        traceback.print_exc()
        try:
            publish_checkpoint(checkpoint, sample, out, publish)
        except Exception as invalid:
            raise RuntimeError(f"Stage A failed without a usable checkpoint: {invalid}") from error
        return "checkpoint"

    try:
        publish_checkpoint(checkpoint, sample, out, publish)
    except Exception:
        print("No usable Stage A checkpoint, requiring Stage B", flush=True)
        traceback.print_exc()
    try:
        release()
    except Exception as error:
        if not out.is_file():
            raise RuntimeError("Stage B failed without a verified submission") from error
        print("Stage B failed, retaining last atomic publication", flush=True)
        traceback.print_exc()
        return "retained"
    return "stage_b"
