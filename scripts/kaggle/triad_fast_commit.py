"""Keep Triad rerun intact and restore the v13 visible preflight."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path("data/tmp/discovery_triad_retry_20261212")
SLUG = "casmi-v13-triad-retry"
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
    # An optional reranker must not discard an otherwise valid v13 issue.
    provider = next(
        ast.literal_eval(x.value)
        for x in plugin.body
        if isinstance(x, ast.Assign) and x.targets[0].id == "PROVIDER"
    )
    call = b"            d, extra = loader(name)(slots.clone(), view, **context)"
    assert provider.count(call) == live.count(repr(provider)) == 1
    guarded = provider.replace(
        call,
        b"""            try:
                d, extra = loader(name)(slots.clone(), view, **context)
            except Exception as exc:
                if visible or name != "ion":
                    raise
                print("Triad abstained:", type(exc).__name__, flush=True)
                d, extra = None, None""",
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
        live[: -len(entry)]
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
