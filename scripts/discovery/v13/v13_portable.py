"""Build a full v13 rehearsal from the pulled .529 launcher and the frozen Stage B sources."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

from scripts.kaggle import v13_no_fwd5 as parent

ROOT = Path("data/tmp/discovery_v13_portable_20261212").resolve()
PULLED = parent.WORK / "original"
REMOTE = "3a36f5e6b784265178452235fdab505fa9dee355249ce6df3957e9a7b6b86f01"
SERVE = "scripts/v8_release/serve_v8_on_v7fix.py"
PINS = {
    **parent.PINS,
    "src/casmi/pipeline/v8_unify/replay.py": "a606fa5db06f75483d8b7bbc16696a31f2e32875bbcc71fb5393586c934622c6",
    "src/casmi/pipeline/submit.py": "e3a3e281ec234551d5a5baa333544998a69f8316a1627b44b3a214206908dfd4",
    "slot_fill.json": "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7",
}
BRIDGE = Path(__file__).with_name("v13_portable_evidence.py")
INSTALL = """
        from casmi.discovery_evidence import apply
        from casmi.discovery_provider import evidence

        slots, final_scores, discovery = apply(
            slots, final_scores, evidence, queries_path=queries_path, query_store_dir=query_store_dir,
            raw_test=Path(os.environ["CASMI_DISCOVERY_TEST"]),
            input_root=Path(os.environ["CASMI_DISCOVERY_INPUT"]), workers=workers,
        )
        print("Discovery evidence", discovery, flush=True)
"""


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def patch(code, capture=None):
    if capture:
        return _once(
            code,
            "        issued, _ = issue_top25_from_scores(slots, final_scores, workers=workers)",
            capture,
        )
    return _once(
        code,
        "        n_nonfinite = int((~np.isfinite(final_scores)).sum())",
        INSTALL + "        n_nonfinite = int((~np.isfinite(final_scores)).sum())",
    )


def localize(folder, serve_pin, bridge_source, provider, capture=None, modules=None):
    sources = {name: _verified(folder / name, pin) for name, pin in PINS.items()}
    body = patch(sources[SERVE].decode(), capture).encode()
    if checksum(body) != serve_pin:
        raise ValueError("unexpected hook")
    files = {"src/casmi/discovery_evidence.py": bridge_source, "src/casmi/discovery_provider.py": provider}
    for name, raw in (modules or {}).items():
        files[f"src/casmi/discovery_{name}.py"] = raw
    for name, raw in files.items():
        compile(raw, name, "exec")
        with (folder / name).open("xb") as f:
            f.write(raw)
    compile(body, SERVE, "exec")
    (folder / SERVE).write_bytes(body)
    _verified(folder / SERVE, serve_pin)
    print("v13 evidence", serve_pin, checksum(provider), flush=True)


_once = parent._once
_verified = parent._verified


def original():
    meta = json.loads(_verified(parent.BASE / "kernel-metadata.json", parent.META))
    remote = json.loads(_verified(PULLED / "kernel-metadata.json", REMOTE))
    for k in (
        "id",
        "docker_image",
        "enable_gpu",
        "is_private",
        "enable_internet",
        "machine_shape",
        "language",
        "kernel_type",
        "competition_sources",
        "model_sources",
        "kernel_sources",
        "dataset_sources",
    ):
        x, y = meta[k], remote[k]
        if sorted(x) != sorted(y) if isinstance(x, list) else x != y:
            raise ValueError("changed " + k)
    if not meta["is_private"] or meta["enable_internet"] or not meta["enable_gpu"]:
        raise ValueError("not private offline GPU")
    raw = _verified(PULLED / remote["code_file"], parent.PARENT)
    _verified(parent.BASE / meta["code_file"], parent.PARENT)
    return raw.decode(), meta


def remove(source, start, end):
    a = source.index(start)
    b = source.index(end, a)
    return source[:a] + source[b:]


def arm_source(selected, plans, modules):
    if selected not in plans or plans.get("original") != {}:
        raise ValueError("missing selection or parent")
    sources = set()
    for label, terms in plans.items():
        if not label.isidentifier() or not isinstance(terms, dict):
            raise ValueError("invalid arm declaration")
        for name, weight in terms.items():
            if (
                not name.isidentifier()
                or name in ("provider", "evidence")
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or not weight
            ):
                raise ValueError("invalid evidence source")
            sources.add(name)
    if sources != set(modules):
        raise ValueError("incomplete or unused provider")
    for name, raw in modules.items():
        compile(raw, name, "exec")
    return f"""
        from casmi.discovery_evidence import apply
        from casmi.discovery_provider import issue
        slots, final_scores, issued = issue(
            slots, final_scores, apply=apply, issuer=issue_top25_from_scores,
            selected={selected!r}, plans={plans!r}, visible=os.environ["CASMI_DISCOVERY_VISIBLE"]=="1",
            queries_path=queries_path, query_store_dir=query_store_dir, workers=workers,
            raw_test=Path(os.environ["CASMI_DISCOVERY_TEST"]), input_root=Path(os.environ["CASMI_DISCOVERY_INPUT"]),
        )
"""


def render(provider, *, capture=None, modules=None):
    text, meta = original()
    sources = {name: _verified(parent.DATA / name, pin) for name, pin in PINS.items()}
    stage = patch(sources[SERVE].decode(), capture).encode()
    compile(stage, SERVE, "exec")
    bridge = BRIDGE.read_bytes()
    compile(bridge, str(BRIDGE), "exec")
    compile(provider, "discovery_provider.py", "exec")
    text = (
        '"""Full v13 execution for both visible verification and scoring."""\n\n'
        + text[text.index("from __future__ import annotations") :]
    )
    for start, end in [
        ("COMMIT_STUB_REQUIRED_ENV =", "START = time.monotonic()"),
        ("def _parse_commit_stub_required_flag(", "def _resolve_slot_fill_weights_path("),
        ("def _build_staged_stage_parser(", "def _read_csv_header_and_ids("),
        ("def run_commit_stub_preflight(", "def harden("),
        ("        isomers_marker = find(ISOMERS,", '        sample = test.parent / "sample_submission.csv"'),
        ("        if (\n            run_commit_stub_preflight(", '    verify(writer, "writer release")'),
    ]:
        text = remove(text, start, end)
    # Keep the exact hidden discovery and scoring path on visible input too.
    a = text.index("    stub_required = _parse_commit_stub_required_flag()")
    b = text.index('    verify(writer, "writer release")', a)
    discovery = dedent(text[text.index("        allow_fb = rerun", a) : b]).replace(
        "allow_fb = rerun", "allow_fb = True"
    )
    text = (
        text[:a]
        + "    rerun = _parse_rerun_flag()\n"
        + "".join("    " + line if line.strip() else line for line in discovery.splitlines(keepends=True))
        + text[b:]
    )
    text = _once(text, '        *([] if rerun else ["--keep", keep]),\n', "")
    text = _once(
        text, '    work, keep = TREE / "writer/work", WORK / "writer"', '    work = TREE / "writer/work"'
    )
    attrs = dict(
        PINS=PINS,
        SERVE=SERVE,
        SERVE_PIN=checksum(stage),
        INSTALL=INSTALL,
        BRIDGE_SOURCE=bridge,
        PROVIDER=provider,
    )
    if capture:
        attrs.update(CAPTURE=capture, MODULES=modules)
    helpers = "\n".join(f"{key} = {v!r}" for key, v in attrs.items()) + "\n\n"
    helpers += "\n\n".join(inspect.getsource(f) for f in (_once, _verified, checksum, patch, localize))
    text = _once(text, "def localize_v8_assets(", helpers + "\n\ndef localize_v8_assets(")
    text = _once(
        text,
        '    v8_work = TREE / "v8"',
        '    localize(v8_local, SERVE_PIN, BRIDGE_SOURCE, PROVIDER)\n    v8_work = TREE / "v8"',
    )
    text = _once(
        text,
        '        "CASMI_SRC": str(v8_src),',
        """        "CASMI_SRC": str(v8_src),
        "CASMI_DISCOVERY_TEST": str(sample.with_name("test.parquet").resolve()),
        "CASMI_DISCOVERY_INPUT": str(INPUT.resolve()),""",
    )
    if capture:
        text = _once(
            text,
            "localize(v8_local, SERVE_PIN, BRIDGE_SOURCE, PROVIDER)",
            "localize(v8_local, SERVE_PIN, BRIDGE_SOURCE, PROVIDER, CAPTURE, MODULES)",
        )
        text = _once(
            text,
            '        "CASMI_DISCOVERY_INPUT": str(INPUT.resolve()),',
            '        "CASMI_DISCOVERY_INPUT": str(INPUT.resolve()),\n        "CASMI_DISCOVERY_VISIBLE": "0" if rerun else "1",',
        )
    compile(text, "v13_discovery.py", "exec")
    return text, meta, checksum(stage)


def build(
    dest,
    slug,
    provider=b"evidence = None\n",
    *,
    models=(),
    datasets=(),
    selected=None,
    plans=None,
    modules=None,
):
    capture = None
    if selected is not None:
        if provider != b"evidence = None\n":
            raise ValueError("duplicate provider")
        provider = Path(__file__).with_name("v13_portable_counterfactual.py").read_bytes()
        capture = arm_source(selected, plans, modules)
    elif plans or modules:
        raise ValueError("missing selection")
    body, meta, stage = render(provider, capture=capture, modules=modules)
    meta.update(id="marvintmb/" + slug, title=slug, code_file="v13_discovery.py")
    meta["model_sources"].extend(models)
    meta["dataset_sources"].extend(datasets)
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        kernel = Path(tmp) / "kernel"
        kernel.mkdir()
        (kernel / meta["code_file"]).write_text(body)
        (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        proof = dict(
            parent=parent.PARENT,
            remote=REMOTE,
            stage=stage,
            bridge=checksum(BRIDGE.read_bytes()),
            provider=checksum(provider),
            files={f.name: checksum(f.read_bytes()) for f in kernel.iterdir()},
        )
        if capture:
            proof.update(
                selected=selected, plans=plans, modules={name: checksum(raw) for name, raw in modules.items()}
            )
        kernel.rename(dest)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=ROOT / "baseline/kernel")
    parser.add_argument("--slug", default="casmi-v13-discovery")
    parser.add_argument("--provider", type=Path)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--dataset", action="append", default=[])
    args = parser.parse_args()
    report = build(
        args.dest,
        args.slug,
        args.provider.read_bytes() if args.provider else b"evidence = None\n",
        models=args.model,
        datasets=args.dataset,
    )
    with (args.dest.parent / "release.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(report, checksum((args.dest.parent / "release.json").read_bytes()))
