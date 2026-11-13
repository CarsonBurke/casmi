#!/usr/bin/env bash
# Sample the memory of the processes whose command line matches PATTERN: mem_watch.sh PATTERN OUT [SECONDS] [EVERY]
# One line per sample in OUT: the processes' count and, summed over them, PSS (shared pages divided among their
# sharers), USS (private pages: what a process alone holds) and swapped PSS, the largest USS, and per process
# "age:rss/pss/uss/swap_pss" in MiB. RSS counts a page shared by N processes N times; the sum of PSS does not.
# Stops after SECONDS (default 1800) or once no process has matched for a minute after one did.
set -euo pipefail
PATTERN=$1; OUT=$2; SECONDS_MAX=${3:-1800}; EVERY=${4:-15}
seen=0; idle=0; end=$((SECONDS + SECONDS_MAX))
while [ $SECONDS -lt $end ]; do
  n=0; pss=0; uss=0; swap=0; top=0; each=""
  for p in $(pgrep -u "$USER" -f "$PATTERN" || true); do
    [ "$p" = "$$" ] && continue
    set -- $(awk '/^Rss:/{r=$2}/^Pss:/{s=$2}/^Private_Clean:/{c=$2}/^Private_Dirty:/{d=$2}/^SwapPss:/{w=$2}END{if(NR)print int(r/1024),int(s/1024),int((c+d)/1024),int(w/1024)}' "/proc/$p/smaps_rollup" 2>/dev/null)
    [ $# -eq 4 ] || continue
    age=$(ps -o etimes= -p "$p" 2>/dev/null | tr -d ' ') || continue
    n=$((n + 1)); pss=$((pss + $2)); uss=$((uss + $3)); swap=$((swap + $4)); [ "$3" -gt "$top" ] && top=$3
    each+=" ${age}:$1/$2/$3/$4"
  done
  if [ $n -gt 0 ]; then
    seen=1; idle=0
    echo "$(date +%T) procs $n pss $pss uss $uss max_uss $top swap_pss $swap MiB |$each" >> "$OUT"
  elif [ $seen -eq 1 ]; then
    idle=$((idle + EVERY)); [ $idle -ge 60 ] && break
  fi
  sleep "$EVERY"
done
