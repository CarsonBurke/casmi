#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright>=1.49"]
# ///
"""Submit to the CASMI26 Kaggle code competition through an interactive GPU session.

Backup path for when batch GPU runs (``kaggle kernels push`` / "Save & Run All")
sit in "Queued" for hours.  Interactive editor sessions start in about a minute,
so this script drives the Kaggle editor headlessly:

  1. export the kaggle.com web session cookies from Helium on the SSH host ``amd``
     (or take ``--cookies FILE``);
  2. open ``/code/<owner>/<slug>/edit``, check Session options
     (GPU T4 x2 / pinned environment / internet off);
  3. Run All, wait for ``commit-stub preflight PASS``, check
     ``/kaggle/working/submission.csv`` from the console;
  4. Save Version -> Quick Save with "Save output for this version";
  5. stop the session;
  6. confirm the new version's output has ``submission.csv`` via the Kaggle API;
  7. only with ``--submit``: create the code submission through the official API.

Cookie values are never printed.  Decrypted cookies live only in a mode-0600 file
inside a mode-0700 directory under /dev/shm and are deleted on exit.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
DEFAULT_OWNER = "marvintmb"
DEFAULT_SSH_HOST = "amd"
DEFAULT_KAGGLE_PYTHON = Path.home() / ".local/share/pipx/venvs/kaggle/bin/python"
SHM = Path("/dev/shm")

# Digits required so the f-string in the kernel source ("PASS in {...}s") can never match.
PASS_RE = re.compile(r"commit-stub preflight PASS in [0-9][0-9.]*s")
FAIL_RES = (
    re.compile(r"Traceback \(most recent call last\)"),
    # Any SystemExit, 0 included: Kaggle reruns the kernel as a notebook cell, where it is a cell error that voids the
    # scoring rerun after the pipeline has finished (v15.1-v15.3).
    re.compile(r"SystemExit\b"),
)
CHECK_MARK = "KQ_SUBMISSION_CHECK"


class Abort(RuntimeError):
    """A precondition or UI step failed; message is safe to print."""


# Set by SIGINT/SIGTERM/SIGHUP.  Raising from the signal handler itself would land at an arbitrary
# point inside Playwright's event loop and tear down the browser connection, making it impossible
# to stop the GPU session; instead every wait loop checks this flag and unwinds cleanly.
_signal_received: int | None = None


def check_signal() -> None:
    if _signal_received is not None:
        raise Abort(f"terminated by signal {_signal_received}")


def pause_s(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        check_signal()
        time.sleep(min(left, 1.0))
    check_signal()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Cookie export (Helium on the SSH host, Chromium v11 cookies, DB meta >= 24)  #
# --------------------------------------------------------------------------- #

# Runs on the remote host under a throwaway venv.  Writes the cookie JSON to
# stdout only; diagnostics (counts, never values) go to stderr.
_REMOTE_DECRYPT_PY = r'''
import hashlib, json, sqlite3, sys
import secretstorage
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

db = sqlite3.connect(sys.argv[1])
ver = int(db.execute("select value from meta where key='version'").fetchone()[0])

bus = secretstorage.dbus_init()
items = [
    it
    for col in secretstorage.get_all_collections(bus)
    if not col.is_locked()
    for it in col.get_all_items()
    if it.get_label() == "Chromium Safe Storage"
    and it.get_attributes().get("application") == "chromium"
]
if not items:
    sys.exit("no unlocked 'Chromium Safe Storage' (application=chromium) keyring item")
key = hashlib.pbkdf2_hmac("sha1", items[0].get_secret(), b"saltysalt", 1, 16)

def dec(ev, host):
    if ev[:3] != b"v11":
        return None
    d = Cipher(algorithms.AES(key), modes.CBC(b" " * 16)).decryptor()
    p = d.update(ev[3:]) + d.finalize()
    n = p[-1]
    if not 1 <= n <= 16 or p[-n:] != bytes([n]) * n:
        return None
    p = p[:-n]
    if ver >= 24:
        if p[:32] != hashlib.sha256(host.encode()).digest():
            return None
        p = p[32:]
    return p.decode()

samesite = {0: "None", 1: "Lax", 2: "Strict"}
out, skipped = [], 0
rows = db.execute(
    "select host_key, name, path, expires_utc, is_secure, is_httponly, samesite, encrypted_value "
    "from cookies where host_key like '%kaggle.com'"
)
for host, name, path, exp, sec, httponly, ss, ev in rows:
    v = dec(ev, host)
    if v is None:
        skipped += 1
        continue
    c = {"name": name, "value": v, "path": path, "secure": bool(sec), "httpOnly": bool(httponly)}
    if name.startswith("__Host-"):
        c["url"] = "https://www.kaggle.com/"
        c.pop("path")
    else:
        c["domain"] = host
    if exp:
        c["expires"] = exp / 1e6 - 11644473600
    if ss in samesite:
        c["sameSite"] = samesite[ss]
    out.append(c)
json.dump(out, sys.stdout)
print(f"exported {len(out)} kaggle.com cookies (skipped {skipped}, db meta v{ver})", file=sys.stderr)
'''

# Wrapped in { ...; exit; } so bash parses the whole script before running anything: with
# `bash -s` the script arrives on stdin, which child processes could otherwise consume.
_REMOTE_SH = r'''
{
set -euo pipefail
umask 077
work=$(mktemp -d /dev/shm/kq-cookie-export.XXXXXX)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT INT TERM HUP
src="$HOME/.config/net.imput.helium/Default/Cookies"
cp -- "$src" "$work/Cookies"
for ext in -journal -wal; do
  [ -f "$src$ext" ] && cp -- "$src$ext" "$work/Cookies$ext"
done
python3 -m venv "$work/venv" >&2 </dev/null
"$work/venv/bin/pip" install --quiet --no-input --disable-pip-version-check \
  secretstorage cryptography >&2 </dev/null
cat > "$work/dec.py" <<'KQ_PY_EOF'
__DECRYPT_PY__
KQ_PY_EOF
"$work/venv/bin/python" -I "$work/dec.py" "$work/Cookies" </dev/null
exit
}
'''


def export_cookies_via_ssh(ssh_host: str, dest: Path) -> None:
    """Stream decrypted kaggle.com cookies from ``ssh_host`` into ``dest`` (0600).

    ``ssh_host="local"`` reads this machine's own Helium profile instead of going over ssh.
    """
    script = _REMOTE_SH.replace("__DECRYPT_PY__", _REMOTE_DECRYPT_PY.strip())
    cmd = ["bash", "-s"] if ssh_host == "local" else ["ssh", "-o", "BatchMode=yes", ssh_host, "bash", "-s"]
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        proc = subprocess.run(
            cmd,
            input=script.encode(),
            stdout=fh,
            stderr=subprocess.PIPE,
            timeout=300,
        )
    err = proc.stderr.decode(errors="replace").strip()
    if proc.returncode != 0:
        raise Abort(f"remote cookie export on {ssh_host!r} failed (rc={proc.returncode}): {err[-2000:]}")
    if err:
        log(f"{ssh_host}: {err.splitlines()[-1]}")


def load_cookies(path: Path) -> list[dict]:
    try:
        cookies = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise Abort(f"could not read cookie JSON from {path}: {type(e).__name__}") from None
    if not isinstance(cookies, list) or not cookies:
        raise Abort(f"{path} holds no cookies")
    names = {c.get("name") for c in cookies}
    if "ka_sessionid" not in names:
        raise Abort("cookie set has no ka_sessionid; the Helium Kaggle session may be logged out")
    return cookies


@contextlib.contextmanager
def private_shm_dir(prefix: str) -> Iterator[Path]:
    """mode-0700 directory under /dev/shm, removed on exit no matter what."""
    base = SHM if SHM.is_dir() else None
    d = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
    os.chmod(d, 0o700)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Kaggle API helpers (run under the pipx kaggle venv, which has the SDK + auth) #
# --------------------------------------------------------------------------- #


def kaggle_py(kaggle_python: Path, code: str, *args: str, timeout: int = 180) -> dict:
    """Run ``code`` with the kaggle venv's interpreter; it must print one JSON object last.

    HTTP 429 means the request was rejected outright, so retrying is safe even for submissions.
    """
    for attempt in range(6):
        proc = subprocess.run(
            [str(kaggle_python), "-I", "-c", textwrap.dedent(code), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=tempfile.gettempdir(),
        )
        if proc.returncode == 0 or "429 Client Error" not in proc.stderr or attempt == 5:
            break
        wait = 15 * 2**attempt
        log(f"kaggle API rate-limited (429); retrying in {wait}s")
        pause_s(wait)
    if proc.returncode != 0:
        raise Abort(f"kaggle API call failed: {proc.stderr.strip()[-2000:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        raise Abort(f"kaggle API call returned no JSON: {proc.stdout[-500:]}")
    return json.loads(lines[-1])


_GET_KERNEL_PY = """
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
a = KaggleApi(); a.authenticate()
with a.build_kaggle_client() as k:
    r = ApiGetKernelRequest(); r.user_name = sys.argv[1]; r.kernel_slug = sys.argv[2]
    m = k.kernels.kernels_api_client.get_kernel(r).metadata
    print(json.dumps({"version": m.current_version_number, "ref": m.ref,
                      "competitions": list(m.competition_data_sources or [])}))
"""

_SUBMIT_PY = """
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiCreateCodeSubmissionRequest
comp, owner, slug, version, msg = sys.argv[1:6]
a = KaggleApi(); a.authenticate()
with a.build_kaggle_client() as k:
    r = ApiCreateCodeSubmissionRequest()
    r.competition_name = comp; r.kernel_owner = owner; r.kernel_slug = slug
    r.kernel_version = int(version); r.file_name = "submission.csv"; r.submission_description = msg
    print(json.dumps({"ref": k.competitions.competition_api_client.create_code_submission(r).ref}))
"""


def current_version(kaggle_python: Path, owner: str, slug: str) -> int | None:
    return kaggle_py(kaggle_python, _GET_KERNEL_PY, owner, slug)["version"]


def wait_for_new_version(kaggle_python: Path, owner: str, slug: str, before: int | None, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    while True:
        v = current_version(kaggle_python, owner, slug)
        if v is not None and (before is None or v > before):
            return v
        if time.monotonic() > deadline:
            raise Abort(f"API still reports version {v} (was {before}) {timeout:.0f}s after Save")
        pause_s(10)


_DOWNLOAD_OUTPUT_PY = """
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
owner, slug, version, dest = sys.argv[1:5]
a = KaggleApi(); a.authenticate()
with a.build_kaggle_client() as k:
    r = ApiDownloadKernelOutputRequest()
    r.owner_slug = owner; r.kernel_slug = slug; r.version_number = int(version); r.file_path = "submission.csv"
    try:
        resp = k.kernels.kernels_api_client.download_kernel_output(r)
    except Exception as e:  # 404 until the version's output has been uploaded
        print(json.dumps({"ok": False, "error": str(e)[:200]})); sys.exit(0)
    data = getattr(resp, "content", resp)
    with open(dest, "wb") as fh:
        fh.write(data)
    print(json.dumps({"ok": True, "bytes": len(data)}))
"""


def verify_version_output(kaggle_python: Path, owner: str, slug: str, version: int, timeout: float,
                          expected_bytes: int | None = None) -> int:
    """Poll until version ``version``'s saved output serves ``submission.csv``; return its row count.

    Uses the versioned DownloadKernelOutput API.  ``kaggle kernels output owner/slug[/N]`` is not
    used: it ignores N and lists the latest *session run*, which for a kernel whose batch run is
    still queued (or whose newest version is a Quick Save) comes back empty.
    """
    deadline = time.monotonic() + timeout
    with private_shm_dir("kq-output-") as d:
        target = d / "submission.csv"
        while True:
            res = kaggle_py(kaggle_python, _DOWNLOAD_OUTPUT_PY, owner, slug, str(version), str(target))
            if res["ok"] and res["bytes"] > 0:
                break
            if time.monotonic() > deadline:
                raise Abort(f"version {version} output has no submission.csv after {timeout:.0f}s "
                            f"({res.get('error') or 'empty file'})")
            pause_s(15)
        size = target.stat().st_size
        if expected_bytes is not None and size != expected_bytes:
            raise Abort(f"version {version} submission.csv is {size} B but the session wrote "
                        f"{expected_bytes} B: the saved output is not this run's")
        with target.open(newline="") as fh:
            rows = list(csv.reader(fh))
        if len(rows) < 2:
            raise Abort(f"version {version} submission.csv has no data rows")
        log(f"version {version} output: submission.csv, {target.stat().st_size} B, "
            f"{len(rows) - 1} rows, header={rows[0]}")
        return len(rows) - 1


# --------------------------------------------------------------------------- #
# Browser automation                                                           #
# --------------------------------------------------------------------------- #


class Editor:
    def __init__(self, page, args: argparse.Namespace):
        self.page = page
        self.args = args
        self.session_maybe_running = False
        self.preexisting_session = False

    # -- generic helpers --------------------------------------------------- #

    def pause(self, ms: int) -> None:
        check_signal()
        self.page.wait_for_timeout(ms)

    def body_text(self) -> str:
        try:
            return self.page.locator("body").inner_text(timeout=10_000)
        except Exception:
            return ""

    def wait_text(self, pattern: re.Pattern | str, timeout_s: float, fail: tuple[re.Pattern, ...] = ()) -> re.Match:
        pat = re.compile(re.escape(pattern)) if isinstance(pattern, str) else pattern
        deadline = time.monotonic() + timeout_s
        last_status = None
        while True:
            text = self.body_text()
            if m := pat.search(text):
                return m
            for f in fail:
                if fm := f.search(text):
                    ctx = text[max(0, fm.start() - 1500): fm.end() + 500]
                    raise Abort(f"kernel output matched failure pattern {f.pattern!r}:\n{ctx}")
            status = self.session_status(text)
            if status and status != last_status:
                log(f"status: {status}")
                last_status = status
            if time.monotonic() > deadline:
                raise Abort(f"timed out after {timeout_s:.0f}s waiting for {pat.pattern!r} (last status: {last_status})")
            self.pause(2000)

    @staticmethod
    def session_status(text: str) -> str | None:
        """Most recent session lifecycle line in the console log (it is a rolling window)."""
        pat = re.compile(r"Session is starting\.*|Waiting for the next available notebook\.[^\n]*"
                         r"|Waiting for Jupyter[^\n]*|Session started\.?|Session stopped\.?")
        hits = pat.findall(text)
        return hits[-1].strip() if hits else None

    def toolbar_status(self) -> str:
        """Toolbar status chip, e.g. 'Draft Session off (run a cell to start)', 'Draft Session Running',
        'Draft Session (3m)'.  The chip's innerText starts with the 'circle' icon ligature."""
        # has_text matches textContent, where the ligature runs straight into the label ("circleDraft").
        chip = self.page.locator("button").filter(has_text=re.compile(r"^\s*circle"))
        try:
            lines = chip.first.inner_text(timeout=2000).split("\n")[1:]
        except Exception:
            return ""
        meters = {"HDD", "CPU", "RAM", "GPU", "TPU"}  # resource sparkline labels inside the chip
        return " ".join(ln.strip() for ln in lines if ln.strip() and ln.strip() not in meters)

    def click_exact_text(self, text: str, timeout_ms: int = 15_000) -> None:
        loc = self.page.get_by_text(text, exact=True).first
        loc.wait_for(state="visible", timeout=timeout_ms)
        loc.click()

    def toolbar_button(self, text: str, exact: bool):
        """A button whose innerText contains (or equals) ``text``; Kaggle uses icon ligatures."""
        name = re.compile(rf"^\s*{re.escape(text)}\s*$") if exact else re.compile(re.escape(text))
        return self.page.locator("button").filter(has_text=name)

    def select_combobox(self, label: str, option: str) -> None:
        """Pick ``option`` in the MUI select labelled 'Select <label>. ... currently selected.'.

        Option text carries Material icon ligatures (e.g. "done\n\nQuick Save"), so options are
        matched on their trailing text rather than an exact accessible name.
        """
        box = self.page.get_by_role("combobox", name=re.compile(rf"^Select {re.escape(label)}\b"))
        box.first.wait_for(state="visible", timeout=15_000)
        if self.combobox_value(label) == option:
            return
        box.first.click()
        # textContent glues the icon ligature to the label ("doneQuick Save"): allow a lowercase
        # ligature prefix but otherwise require the whole label, since several Save Output
        # options share the suffix "... Quick Save".
        opt = self.page.get_by_role("option").filter(has_text=re.compile(rf"^\s*[a-z_]*\s*{re.escape(option)}\s*$"))
        opt.first.click(timeout=10_000)
        self.pause(300)
        if (shown := self.combobox_value(label)) != option:
            raise Abort(f"{label!r} shows {shown!r} after picking {option!r}")

    # -- flow steps -------------------------------------------------------- #

    def open(self, owner: str, slug: str) -> None:
        url = f"https://www.kaggle.com/code/{owner}/{slug}/edit"
        log(f"opening {url}")
        self.page.goto(url, wait_until="domcontentloaded", timeout=90_000)
        if "/account/login" in self.page.url:
            raise Abort("redirected to login: the exported Kaggle session is not valid")
        # The editor toolbar is the readiness signal.
        try:
            self.toolbar_button("Run All", exact=False).first.wait_for(state="visible", timeout=90_000)
        except Exception:
            raise Abort(f"editor did not load (url={self.page.url}); not logged in or no edit access?") from None
        deadline = time.monotonic() + 120
        # The toolbar status reads "Editor Loading..." until the editor is ready, then e.g.
        # "Draft Session off (run a cell to start)" or a live session status.
        while not (chip := self.toolbar_status()) or re.search(r"\bLoading\b", chip):
            if time.monotonic() > deadline:
                raise Abort(f"editor did not become ready within 120s (toolbar: {chip!r})")
            self.pause(1000)
        self.preexisting_session = bool(chip) and not re.search(r"\boff\b", chip)
        if self.preexisting_session:
            # Left over from an earlier run or started by hand.  It may have been started with
            # other settings and its console/working dir hold stale results, so a real run
            # restarts it (see run_browser); --check-only leaves it alone.
            log(f"note: a session is already running ({chip})")

    def combobox_value(self, label: str) -> str | None:
        """Session-option comboboxes are labelled 'Select <label>. <value> currently selected.'."""
        box = self.page.get_by_role("combobox", name=re.compile(rf"^Select {re.escape(label)}\b"))
        if box.count() == 0:
            return None
        aria = box.first.get_attribute("aria-label") or ""
        if m := re.match(rf"Select {re.escape(label)}\. (.*) currently selected\.?$", aria):
            return m.group(1).strip()
        return box.first.inner_text().strip()

    def check_session_options(self) -> None:
        accel = self.page.get_by_role("combobox", name=re.compile(r"^Select Accelerator\b"))
        if not (accel.count() and accel.first.is_visible()):
            self.click_exact_text("Session options")  # it is a collapse toggle; only click when collapsed
            accel.first.wait_for(state="visible", timeout=15_000)
        # "Loading environment..." precedes the Environment combobox.
        env_box = self.page.get_by_role("combobox", name=re.compile(r"^Select Environment\b"))
        env_box.first.wait_for(state="visible", timeout=90_000)
        accelerator = self.combobox_value("Accelerator")
        environment = self.combobox_value("Environment")
        panel = self.body_text()
        panel = panel[panel.find("Session options"):][:800]
        internet_off = re.search(r"\bInternet off\b", panel) is not None
        problems = []
        if accelerator != self.args.accelerator:
            problems.append(f"Accelerator is {accelerator!r}, want {self.args.accelerator!r}")
        if not (environment or "").startswith(self.args.environment_prefix):
            problems.append(f"Environment is {environment!r}, want {self.args.environment_prefix!r}...")
        if not internet_off:
            problems.append("Internet is not off")
        if problems:
            raise Abort("session options mismatch: " + "; ".join(problems))
        log(f"session options OK: {accelerator} / {environment} / Internet off")

    def start_session(self, deadline: float) -> None:
        """Start the session before Run All.

        When Run All itself boots the session, the cell's stdout is usually missing from the
        console (2/2 in testing) even though the cell ran; starting first avoids a re-run.
        """
        start = self.page.get_by_role("button", name="Start session")
        if not self.session_is_off() or start.count() == 0:
            return  # already running (or UI changed; Run All will start it)
        log("starting session")
        self.session_maybe_running = True
        start.first.click()
        last = None
        while True:
            chip = self.toolbar_status()
            if chip != last:
                log(f"toolbar: {chip or '-'}")
                last = chip
            if re.fullmatch(r"Draft Session \([^)]*\)", chip):
                return
            if time.monotonic() > deadline:
                raise Abort(f"session did not start in time (toolbar: {chip!r})")
            self.pause(2000)

    def run_all(self, timeout_s: float, idle_grace_s: float = 45, retries: int = 1) -> str:
        """Run All and wait for the PASS line.

        Completion is read from the console log in the page body.  Kaggle can drop the cell's
        stdout from the console (seen when Run All booted the session: the script ran, Output
        grew, but the console only ever showed "Session is starting...").  So the toolbar chip is watched too:
        once the session has been up and idle (not "Running") for ``idle_grace_s`` without a PASS
        or failure line, Run All is clicked again in the same live session, up to ``retries`` times.
        """
        deadline = time.monotonic() + timeout_s
        self.start_session(deadline)
        for attempt in range(retries + 1):
            log("clicking Run All" + (f" (retry {attempt})" if attempt else ""))
            self.session_maybe_running = True
            with contextlib.suppress(Exception):  # clear the console; counts below guard if this misses
                self.page.get_by_role("button", name=re.compile(r"Clear$")).first.click(timeout=3000)
            text = self.body_text()
            n_pass = len(PASS_RE.findall(text))
            n_fail = [len(f.findall(text)) for f in FAIL_RES]
            self.toolbar_button("Run All", exact=False).first.click()
            last, idle_since = None, None
            while True:
                text = self.body_text()
                if len(hits := list(PASS_RE.finditer(text))) > n_pass:
                    log(f"kernel: {hits[-1].group(0)}")
                    return hits[-1].group(0)
                for f, n in zip(FAIL_RES, n_fail, strict=True):
                    if len(fails := list(f.finditer(text))) > n:
                        fm = fails[-1]
                        ctx = text[max(0, fm.start() - 1500): fm.end() + 500]
                        raise Abort(f"kernel output matched failure pattern {f.pattern!r}:\n{ctx}")
                chip = self.toolbar_status()
                status = f"{self.session_status(text) or '-'} | toolbar: {chip or '-'}"
                if status != last:
                    log(f"status: {status}")
                    last = status
                is_running = self.toolbar_button("Cancel Run", exact=False).count() > 0
                idle = bool(re.fullmatch(r"Draft Session \([^)]*\)", chip)) and not is_running
                idle_since = (idle_since or time.monotonic()) if idle else None
                if idle_since and time.monotonic() - idle_since > idle_grace_s:
                    log(f"session idle for {idle_grace_s:.0f}s with no PASS/failure line in the console")
                    break
                if time.monotonic() > deadline:
                    raise Abort(f"timed out after {timeout_s:.0f}s waiting for {PASS_RE.pattern!r} "
                                f"(last status: {last})")
                self.pause(2000)
        raise Abort("kernel finished but its PASS line never appeared in the console")

    def check_working_submission(self, timeout_s: float = 120) -> int:
        console = self.page.get_by_placeholder("Enter console command here")
        if console.count() == 0:
            # The console pane may be collapsed; its toggle is labelled "Console".
            with contextlib.suppress(Exception):
                self.click_exact_text("Console", timeout_ms=5000)
        console.first.wait_for(state="visible", timeout=30_000)
        console.first.click()
        mark = f"{CHECK_MARK}_{os.getpid()}_{int(time.time())}"
        cmd = f"import os; print('{mark}', os.path.getsize('/kaggle/working/submission.csv'))"
        console.first.fill(cmd)
        console.first.press("Enter")
        m = self.wait_text(re.compile(rf"{mark}\s+(\d+)"), timeout_s,
                           fail=(re.compile(r"FileNotFoundError[^\n]*submission\.csv"),))
        size = int(m.group(1))
        if size <= 0:
            raise Abort("/kaggle/working/submission.csv is empty")
        log(f"/kaggle/working/submission.csv present ({size} B)")
        if om := re.search(r"Output\s*\(([^)]*)\)", self.body_text()):
            log(f"right panel Output: {om.group(1).strip()}")
        return size

    def quick_save(self, version_name: str | None) -> int | None:
        log("Save Version -> Quick Save, Save output for this version")
        before = set(re.findall(r"Version #(\d+)", self.body_text()))
        self.toolbar_button("Save Version", exact=False).first.click()
        # The dialog is not exposed as role=dialog; its title is "Save version".
        title = self.page.get_by_text("Save version", exact=True)
        title.first.wait_for(state="visible", timeout=30_000)
        if version_name:
            self.page.get_by_placeholder("Version Name").first.fill(version_name)
        self.select_combobox("Version Type", "Quick Save")
        if self.page.get_by_role("combobox", name=re.compile(r"^Select Save Output\b")).count() == 0:
            self.page.get_by_role("button", name="Advanced Settings").first.click()
        self.select_combobox("Save Output", "Save output for this version when creating a Quick Save")
        self.page.get_by_role("button", name="Save", exact=True).first.click()
        title.first.wait_for(state="hidden", timeout=60_000)
        # The page announces the new version; not authoritative (the API is), just a cross-check.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            seen = set(re.findall(r"Version #(\d+)", self.body_text())) - before
            if seen:
                return max(int(v) for v in seen)
            self.pause(1000)
        return None

    def close_overlays(self) -> None:
        """Dismiss an open Save-version dialog or MUI menu so toolbar clicks are not intercepted."""
        with contextlib.suppress(Exception):
            self.page.keyboard.press("Escape")
        with contextlib.suppress(Exception):
            if self.page.get_by_text("Save version", exact=True).first.is_visible():
                self.page.get_by_role("button", name="Cancel", exact=True).first.click(timeout=3000)

    def session_is_off(self) -> bool:
        # The power button is labelled "Start session" (but disabled) while a session boots,
        # so only an *enabled* Start button, or the chip's "off", means no session.
        if re.search(r"\boff\b", self.toolbar_status()):
            return True
        start = self.page.get_by_role("button", name="Start session")
        return start.count() > 0 and start.first.is_enabled()

    def stop_session(self, timeout_s: float = 180) -> bool:
        """Stop the session; True only once the UI confirms it is off."""
        if not self.session_maybe_running:
            return True
        log("stopping session")
        deadline = time.monotonic() + timeout_s
        try:
            self.close_overlays()
            while not self.session_is_off():
                btn = self.page.get_by_role("button", name="Stop session")
                if btn.count() == 0:
                    btn = self.toolbar_button("power_settings_new", exact=True)
                # The button is disabled while a session is still booting/queued: wait, don't assume.
                if btn.count() and btn.first.is_enabled():
                    btn.first.click(timeout=15_000)
                    with contextlib.suppress(Exception):  # in case a confirmation dialog appears
                        self.page.get_by_role("dialog").get_by_role(
                            "button", name=re.compile(r"^(Stop|Stop session|Yes)$", re.I)
                        ).first.click(timeout=3000)
                    while not self.session_is_off() and time.monotonic() < deadline:
                        self.page.wait_for_timeout(2000)
                if time.monotonic() > deadline:
                    raise Abort(f"session not off after {timeout_s:.0f}s (toolbar: {self.toolbar_status()!r})")
                self.page.wait_for_timeout(2000)
            self.session_maybe_running = False
            log("session stopped")
            return True
        except Exception as e:
            log(f"WARNING: could not confirm the session stopped ({type(e).__name__}: {str(e)[:200]})")
            return False

    def screenshot(self, tag: str) -> Path | None:
        path = SHM / f"kq-interactive-submit-{tag}-{time.strftime('%Y%m%d-%H%M%S')}.png"
        try:
            # The page shows notebook source and account details: keep the file private.
            path.touch(mode=0o600, exist_ok=False)
            self.page.screenshot(path=str(path), full_page=True)
            return path
        except Exception:
            return None


def launch_browser(p, executable: str | None):
    # Keep the browser alive when a terminal Ctrl-C / SIGTERM / SIGHUP hits the whole process
    # group: we still need it to stop the session.
    kw = {"headless": True, "handle_sigint": False, "handle_sigterm": False, "handle_sighup": False}
    if executable:
        kw["executable_path"] = executable
    try:
        return p.chromium.launch(**kw)
    except Exception as e:
        if executable or "Executable doesn't exist" not in str(e):
            raise
        log("Playwright Chromium missing; running `playwright install chromium-headless-shell`")
        subprocess.run([sys.executable, "-m", "playwright", "install", "chromium-headless-shell"], check=True)
        return p.chromium.launch(**kw)


def run_browser(args: argparse.Namespace, cookies: list[dict], before: int | None) -> tuple[int | None, bool]:
    """Drive the editor through Quick Save and output verification.

    Returns (verified version number or None for --check-only, session confirmed stopped).
    The session is kept alive until the API serves the new version's submission.csv: a Quick
    Save's output is uploaded from the live session, and stopping right after "Version #N"
    appears leaves the version stuck at "Starting..." with no output (seen in testing).
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = launch_browser(p, args.chromium)
        context = browser.new_context(viewport={"width": 1600, "height": 1000}, locale="en-US")
        editor, version = None, None
        try:
            context.add_cookies(cookies)
            page = context.new_page()
            page.set_default_timeout(30_000)
            editor = Editor(page, args)
            editor.open(args.owner, args.slug)
            editor.check_session_options()
            if args.check_only:
                return None, True  # never started anything; leave a hand-started session alone
            if editor.preexisting_session:
                log("restarting the already-running session so this run starts clean")
                editor.session_maybe_running = True
                if not editor.stop_session():
                    raise Abort("could not stop the already-running session")
            editor.run_all(args.run_timeout)
            written = editor.check_working_submission()
            page_version = editor.quick_save(args.version_name)
            log(f"page shows Version #{page_version}" if page_version else "page did not show a new Version #")
            version = wait_for_new_version(args.kaggle_python, args.owner, args.slug, before, timeout=180)
            if page_version is not None and page_version != version:
                log(f"WARNING: page showed Version #{page_version} but the API reports {version}; using the API value")
            log(f"Quick Save created version {version}; waiting for its output upload (session kept alive)")
            verify_version_output(args.kaggle_python, args.owner, args.slug, version,
                                  timeout=args.output_timeout, expected_bytes=written)
            editor.stop_session()
        except BaseException:
            if editor is not None:
                if shot := editor.screenshot("failure"):
                    log(f"failure screenshot: {shot}")
            raise
        finally:
            if editor is not None and editor.session_maybe_running:
                editor.stop_session()  # second attempt, or first on an error path
            stopped = editor is None or not editor.session_maybe_running
            context.close()
            browser.close()
        return version, stopped


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=textwrap.dedent(f"""\
            examples:
              # run, Quick Save with output, stop; print the version number (no submission)
              uv run scripts/kaggle/interactive_submit.py casmi-arm-v15-clean-5eng
              # same, then submit that version (5/day limit!)
              uv run scripts/kaggle/interactive_submit.py casmi-arm-v15-clean-5eng --submit -m "v15.1 ..."
              # only submit an already Quick-Saved version (no browser)
              uv run scripts/kaggle/interactive_submit.py casmi-arm-v15-clean-5eng --submit-version 7 -m "..."
            competition: {COMPETITION}"""),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("slug", help="kernel slug, e.g. casmi-arm-v15-clean-5eng")
    ap.add_argument("--owner", default=DEFAULT_OWNER, help="kernel owner (default: %(default)s)")
    ap.add_argument("--submit", action="store_true",
                    help="after Quick Save and output verification, create the competition submission")
    ap.add_argument("-m", "--message", help="submission description (required with --submit)")
    ap.add_argument("--submit-version", type=int, metavar="N",
                    help="skip the browser; verify version N's output and submit it (implies --submit)")
    ap.add_argument("--version-name", help="optional Version Name for the Quick Save")
    ap.add_argument("--cookies", type=Path, metavar="FILE",
                    help="Playwright cookie JSON for kaggle.com; skips the SSH/Helium export")
    ap.add_argument("--ssh-host", default=DEFAULT_SSH_HOST, help="host with the Helium session, or 'local' for this machine (default: %(default)s)")
    ap.add_argument("--run-timeout", type=float, default=600,
                    help="seconds to wait for session start + 'commit-stub preflight PASS' (default: %(default)s)")
    ap.add_argument("--output-timeout", type=float, default=600,
                    help="seconds to wait, session alive, for the saved version to serve submission.csv "
                         "(default: %(default)s)")
    ap.add_argument("--accelerator", default="GPU T4 x2", help="required accelerator text (default: %(default)s)")
    ap.add_argument("--environment-prefix", default="Pin to original environment",
                    help="required environment text (default: %(default)s)")
    ap.add_argument("--check-only", action="store_true",
                    help="log in, check Session options, exit without starting a session")
    ap.add_argument("--chromium", metavar="PATH", help="use this Chromium/Chrome binary instead of Playwright's")
    ap.add_argument("--kaggle-python", type=Path, default=DEFAULT_KAGGLE_PYTHON,
                    help="interpreter with the kaggle SDK + credentials (default: %(default)s)")
    args = ap.parse_args(argv)
    if args.submit_version is not None:
        if args.check_only:
            ap.error("--check-only and --submit-version are mutually exclusive")
        args.submit = True
    if args.submit and args.check_only:
        ap.error("--check-only and --submit are mutually exclusive")
    if args.submit and not args.message:
        ap.error("--submit needs -m/--message")
    return args


_LIST_SUBMISSIONS_PY = """
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
a = KaggleApi(); a.authenticate()
subs = a.competition_submissions(sys.argv[1], page_size=100) or []
print(json.dumps({"descriptions": [getattr(x, "description", "") or "" for x in subs]}))
"""


def submit(args: argparse.Namespace, version: int) -> None:
    # Guard against double submission (5/day) when a wrapper re-runs the script: the description
    # is the only caller-controlled field the listing returns, so require it to be new.
    existing = kaggle_py(args.kaggle_python, _LIST_SUBMISSIONS_PY, COMPETITION)["descriptions"]
    if args.message in existing:
        raise Abort("a submission with this exact description already exists; not submitting again "
                    "(use a different -m if a second submission is really intended)")
    log(f"SUBMITTING {args.owner}/{args.slug} version {version} to {COMPETITION}")
    try:
        ref = kaggle_py(args.kaggle_python, _SUBMIT_PY, COMPETITION, args.owner, args.slug,
                        str(version), args.message)["ref"]
    except (Abort, subprocess.TimeoutExpired) as e:
        raise Abort(f"submission state UNKNOWN ({type(e).__name__}): check "
                    f"`kaggle competitions submissions {COMPETITION}` before retrying\n{e}") from None
    log(f"submission created: ref={ref}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    meta = kaggle_py(args.kaggle_python, _GET_KERNEL_PY, args.owner, args.slug)
    if COMPETITION not in meta["competitions"]:
        log(f"WARNING: kernel competition sources {meta['competitions']} do not include {COMPETITION}")
    before = meta["version"]
    log(f"{meta['ref']}: current version {before}")

    if args.submit_version is not None:
        verify_version_output(args.kaggle_python, args.owner, args.slug, args.submit_version, timeout=0)
        submit(args, args.submit_version)
        return 0

    with private_shm_dir("kq-cookies-") as cdir:
        if args.cookies:
            cookies = load_cookies(args.cookies)
        else:
            cfile = cdir / "cookies.json"
            log(f"exporting kaggle.com cookies from Helium on {args.ssh_host}")
            export_cookies_via_ssh(args.ssh_host, cfile)
            cookies = load_cookies(cfile)
            cfile.unlink()  # the in-memory list is all we need from here on
        log(f"loaded {len(cookies)} cookies")
        version, stopped = run_browser(args, cookies, before)
        del cookies

    if args.check_only:
        return 0
    if not stopped:
        log("WARNING: session stop was not confirmed; check https://www.kaggle.com/code/"
            f"{args.owner}/{args.slug}/edit and stop it by hand")
    if args.submit:
        submit(args, version)
    else:
        log(f"not submitting (no --submit). To submit this version later:\n  uv run {shlex.quote(sys.argv[0])} "
            f"{args.slug} --submit-version {version} -m 'MESSAGE'")
    print(version)
    # 3 = done (and submitted if asked) but the session may still be running: do not blindly re-run.
    return 0 if stopped else 3


_first_signal_at = 0.0


def _on_signal(signum, _frame):
    global _signal_received, _first_signal_at
    if _signal_received is not None:
        # `uv run` forwards the terminal's SIGINT, so one Ctrl-C arrives twice: only a signal
        # sent well after the first one means "give up on cleanup".
        if time.monotonic() - _first_signal_at > 3:
            raise KeyboardInterrupt
        return
    _signal_received, _first_signal_at = signum, time.monotonic()
    log(f"received signal {signum}; stopping at the next checkpoint (repeat after 3s to force)")


if __name__ == "__main__":
    # Ctrl-C, timeout(1), a dropped ssh: unwind through the session-stopping finally.
    for _sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(_sig, _on_signal)
    try:
        sys.exit(main())
    except Abort as e:
        log(f"ABORT: {e}")
        sys.exit(2)
    except KeyboardInterrupt:
        log("interrupted")
        sys.exit(130)
