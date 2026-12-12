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
