"""Keep catalogue training in a fresh process downstream of physical validation.

Plan.fit owns the exclusive output file and verifies all pairs in the parent.
The worker receives a code pin and the weights file descriptor. It reloads
only the fit projection. This separates data loading paths, not OS privileges.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

_MARKER = "CASMI_FIT_REPORT "


def publish(fd, weights, report):
    import torch

    from casmi import usage

    if fd <= 2:
        raise ValueError("expected the reserved weights descriptor")
    with os.fdopen(fd, "wb", closefd=True) as out:
        torch.save(weights, out)
        size = out.tell()
    print(
        _MARKER + json.dumps(dict(report, worker=usage.process(), weight_bytes=size), allow_nan=False),
        flush=True,
    )


def serializer(module, sources, stats):
    """Return a Plan.fit writer. A failed worker triggers normal producer rollback."""

    def write(stream):
        fd = stream.fileno()
        if stream.tell() != 0 or stats:
            raise ValueError("expected a fresh publication")
        result = subprocess.run(
            [sys.executable, "-u", "-m", module, "worker", "--sources", sources, "--out-fd", str(fd)],
            pass_fds=(fd,),
            stdout=subprocess.PIPE,
            check=True,
            text=True,
        )
        reports = []
        for line in result.stdout.splitlines():
            if line.startswith(_MARKER):
                reports.append(json.loads(line[len(_MARKER) :]))
            else:
                print(line, flush=True)
        if (
            len(reports) != 1
            or reports[0].get("weight_bytes") != os.fstat(fd).st_size
            or not os.fstat(fd).st_size
        ):
            raise ValueError("missing or inconsistent fit report")
        stats.update(reports[0])

    return write
