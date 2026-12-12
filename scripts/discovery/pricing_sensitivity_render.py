"""Create the offline scenario explorer from a pinned aggregate, then test its controls in Chromium."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked

ROOT = Path("data/tmp/discovery_pricing_sensitivity_20261211")
EXPECTED = "2094222111c1470e90267613e6edcd0729aaa29048530f251b5a5f05302fbab4"
TEMPLATE = Path(__file__).with_name("pricing_sensitivity_view.html")
DEST = ROOT / "explorer.html"


def render():
    doc = json.loads(checked(ROOT / "report.json", EXPECTED).read_bytes())
    embedded = {}
    for name, d in doc["results"].items():
        for split, x in d["splits"].items():
            pressure = x["pressure"]
            axis = x["scenario"]
            libs = {
                k: {**x["library_mix"]["cells"]["library/" + k], "masked": v["masked"]}
                for k, v in d["library_counts"].items()
            }
            supply = d["supply"]
            note = (
                f"Enveda-180 holdout supply in this roster was {supply['train_positives']}/{supply['train']} "
                f"writer-only positives in training and {supply['held_positives']}/{supply['held']} in the "
                "receiving library. Moving sliders changes mixture weights only."
            )
            embedded[f"{name}/{split}"] = dict(
                groups=[
                    x["members"],
                    *(pressure[k][role] for k in ("np", "e180") for role in ("rest", "exclusive")),
                ],
                shares=[axis["enveda"], axis["writer"], axis["joint"]],
                note=note,
                libs=libs,
                nominal=x["role_mix"]["point"]["rr_change"],
                unweighted=x["library_mix"]["point"]["rr_change"],
                bounds=axis["fixed_marginals"]["mixed_interval"],
            )
    text = TEMPLATE.read_text()
    require(text.count("/*AGGREGATES*/ null") == 1 and EXPECTED in text, "wrong sensitivity template")
    return text.replace(
        "/*AGGREGATES*/ null",
        json.dumps(embedded, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c"),
    )


TEST = """
<script>
function close(a,b){if(!(Math.abs(a-b)<1e-10))throw Error("Numerical verification failed")}
for(const key of Object.keys(data)){
 $("split").value=key
 change()
 const [,,a,b]=rule(...shares)
 close(Math.min(a,b),record.bounds[0])
 close(Math.max(a,b),record.bounds[1])
 if($("net").textContent!==signed(record.nominal))throw Error("Display mismatch")
 close(parseFloat($("libNet").textContent.split(" ").pop()),Number(record.unweighted.toFixed(6)))
 for(const m of [0,.15,1])for(const e of [0,.4,1])for(const w of [0,.3,1])for(const j of [0,1]){
   shares=[m,e,w,j]
   const y=draw()
   const p=weights(...shares)
   close(p.reduce((a,b)=>a+b),1)
   close(p[2]+p[4],m*w)
   close(p[3]+p[4],m*e)
   if(m===0)close(y,record.groups[0].delta)
 }
 $("reset").click()
 close(draw(),record.nominal)
 const libs=Object.values(record.libs)
 for(let i=0;i<libs.length;i++)$("w"+i).value=0
 libDraw()
 if(!$("libNet").textContent.startsWith("Enter"))throw Error("No zero-weight guard")
 $("w0").value=2
 close(libDraw(),libs[0].delta)
 $("libraryReset").click()
 close(libDraw(),record.unweighted)
}
document.body.dataset.validated="passed"
</script>
"""


def verify(html):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        here = Path(folder).resolve()
        page = here / "test.html"
        page.write_text(html.replace("</body>", TEST + "</body>"))
        task = subprocess.run(
            [
                "chromium",
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-default-apps",
                "--disable-sync",
                "--disable-component-update",
                "--no-first-run",
                "--host-resolver-rules=MAP * ~NOTFOUND",
                "--disable-extensions",
                f"--user-data-dir={here / 'profile'}",
                "--dump-dom",
                page.as_uri(),
            ],
            capture_output=True,
            env={
                **os.environ,
                "HOME": str(here),
                "XDG_CONFIG_HOME": str(here / "cfg"),
                "XDG_CACHE_HOME": str(here / "cache"),
            },
            text=True,
            timeout=19,
        )
        if task.returncode or 'data-validated="passed"' not in task.stdout:
            raise RuntimeError("Local Chromium fixture failed. " + task.stderr[-1000:])


if __name__ == "__main__":
    with usage.Scope(whole=True) as scope:
        text = render()
        verify(text)
        if DEST.exists():
            require(DEST.read_text() == text, "existing explorer differs")
        else:
            DEST.write_text(text)
    print(receipt.file_digest(DEST), scope.report(), usage.process())
