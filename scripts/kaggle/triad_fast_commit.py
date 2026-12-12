import ast
import hashlib
import json
import textwrap
from pathlib import Path

ROOT = Path("data/tmp/discovery_triad_recovery_20261212")
SLUG = "casmi-v13-triad-recovery"
TRIAD = Path("data/tmp/discovery_triad_host_20261212/remote")
PARENT = Path("data/tmp/kaggle_v13_no_fwd5_20261211/original")
LIVE = "c761f7ff42fea4e2ad79e40886981f40f1e00e64f62b2004a2fbcc7baa92ec66"
BASE = "af5a0c74773828415666f8e3783644f756a18c6d2a521dc63e419f906ac107de"


def checked(folder, pin):
    (path,) = folder.glob("*.py")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(path)
    return raw.decode()


def scoring_source(live):
    def replace(start, end, replacement):
        nonlocal live
        i = live.index(start)
        j = live.index(end, i)
        live = live[:i] + replacement + live[j:]

    replace("    out = WORK /", "    stage_a_out = TREE /", "")
    replace("    ledger.unlink(missing_ok=True)", "    writer_env[LEDGER]", "")
    replace(
        "    rerun = _parse_rerun_flag()",
        "    allow_fb = True",
        """    rerun = _parse_rerun_flag()
    out = WORK / "submission.csv"
    out.unlink(missing_ok=True)
""",
    )
    runtime = Path(__file__).with_name("triad_recovery.py").read_text()
    replace("def events(ledger:", "def note(ledger:", runtime + "\n\n")
    replace('    """Run Stage B', "    v8_marker = find(V8_RELEASE)", "")
    replace(
        "    proc = subprocess.Popen(cmd,",
        "    return validate_and_publish_stage_b(",
        "    run_bounded(cmd, cwd=TREE, env=env, timeout=budget_s)\n",
    )
    replace(
        "        subprocess.run(\n            [sys.executable,",
        "            cwd=TREE,",
        """        run_bounded(
            [sys.executable, *(["-m"] if module else []), *map(str, args)],
            timeout=LIMIT_S - 20 * 60 - (time.monotonic() - START),
""",
    )
    start = live.index("    # Stage A writes")
    writer = live[live.index("    run(\n", start) : live.index('    stamp("Stage-A', start)]
    release = live[
        live.index("    run_v8_release_stage(\n", start) : live.index("    if isomers is not None", start)
    ]
    return (
        live[:start]
        + """    if probe is not None or token is not None or check is not None or mode != "ranker":
        raise ValueError("Expected an unprobed ranker release")

    def score_writer():
"""
        + textwrap.indent(writer, "    ")
        + "\n    def score_release():\n"
        + textwrap.indent(release, "    ")
        + """
    result = score_stages(
        writer=score_writer, release=score_release, checkpoint=stage_a_out,
        sample=sample, out=out, ledger=ledger, publish=atomic_publish,
    )
    print("Published", result, flush=True)


"""
    )


def render():
    old = checked(PARENT, BASE)
    live = checked(TRIAD, LIVE)

    def part(a, b):
        start = old.index(a)
        return old[start : old.index(b, start)]

    preflight = part("def main() -> None:", "    # Full scoring rerun path").replace(
        "def main()", "def visible_preflight()"
    )
    plugin = ast.parse(live)
    payload = next(
        ast.literal_eval(x.value)["ion"].decode()
        for x in plugin.body
        if isinstance(x, ast.Assign) and x.targets[0].id == "MODULES"
    )
    provider = next(
        ast.literal_eval(x.value)
        for x in plugin.body
        if isinstance(x, ast.Assign) and x.targets[0].id == "PROVIDER"
    )
    call = b"    final, values, issued, keys, audit = replay(selected, None)"
    assert provider.count(call) == live.count(repr(provider)) == 1
    guarded = provider.replace(
        call,
        b"""    def select_ranking():
        try:
            return replay(selected, None)
        except Exception:
            if visible:
                raise
            import traceback
            print("Triad failed, issuing original v13 scores", flush=True)
            traceback.print_exc()
        tape.clear()
        return replay("original", None)

    final, values, issued, keys, audit = select_ranking()""",
    )
    compile(guarded, "discovery_provider.py", "exec")
    live = live.replace(repr(provider), repr(guarded))
    check = payload[: payload.index("def install(")] + payload[
        payload.index("def install(") : payload.index("    # Materialize Python")
    ].replace("def install(", "def verify_triad(")
    check += """
    for filename, source in json.loads(zlib.decompress(base64.b64decode(PAYLOAD))).items():
        compile(source, filename, "exec")
    stamp("Triad preflight checked " + WEIGHTS)
"""
    preflight = preflight.replace(
        "        if (\n            run_commit_stub_preflight(",
        "        verify_triad(INPUT)\n        if (\n            run_commit_stub_preflight(",
    )
    preflight += '    raise RuntimeError("missing v13 preflight receipt")\n'
    entry = 'if __name__ == "__main__":\n    main()\n'
    assert live.endswith(entry)
    script = (
        scoring_source(live[: -len(entry)])
        + part("COMMIT_STUB_REQUIRED_ENV =", "START = time.monotonic()")
        + part("def _parse_commit_stub_required_flag(", "def _resolve_slot_fill_weights_path(")
        + part("def _build_staged_stage_parser(", "def _read_csv_header_and_ids(")
        + part("def run_commit_stub_preflight(", "def harden(")
        + check
        + "\n"
        + preflight
        + """
if __name__ == "__main__":
    if _parse_rerun_flag():
        main()
    else:
        visible_preflight()
"""
    )
    compile(script, SLUG, "exec")
    ns = {"__name__": "inspect_triad"}
    exec(script, ns)
    assert (
        ns["DEFAULT_COMMIT_STUB_ONLY"]
        and ns["WEIGHTS"] == "5c5738bc86fee77be868d4043935521a2bfa738b6840b7c06b05db66d1307384"
    )
    return script


def main():
    script = render()
    meta = json.loads((TRIAD / "kernel-metadata.json").read_text())
    assert meta.pop("id_no") == 151621801 and meta["is_private"] and not meta["enable_internet"]
    meta.update(id="marvintmb/" + SLUG, title=SLUG, code_file=SLUG + ".py")
    folder = ROOT / "kernel"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / meta["code_file"]).write_text(script)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(hashlib.sha256(script.encode()).hexdigest())


if __name__ == "__main__":
    main()
