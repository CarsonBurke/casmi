"""Set absolute host niceness before running a staged bench command."""

import os
import sys


if __name__ == "__main__":
    level, command, *args = sys.argv[1:]
    os.setpriority(os.PRIO_PROCESS, 0, int(level))
    os.execv(command, [command, *args])
