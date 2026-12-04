#!/usr/bin/env bash
# Ready-to-launch SpecUni v29-CleanScratch GPU pipeline (execute once host NVML recovers).
#
# Submits 4 resumable, chained (`--after-success`) priority-2 mlq jobs wrapped in `scripts/host/gpuscope`
# (NO `--max-parallel-runs`, measured-peak x1.25 declarations from v28 receipts, ZERO V5_CKPT,
# ZERO sealed H2, ZERO NIST, ZERO pc_sids):
#   1. specuni-v29-fwd   : 12-ep 100%-scratch ForwardPhysicsV5 (seed=202629, absence_w=0.20, grass_tau=0.001)
#   2. specuni-v29-s1    : 5k 10xData + LatentCE + ABC + --clean-head1-math Stage-1 + Head-1 orthogonality check
#   3. specuni-v29-s2    : 8k 100%-S3 frozen scratch Head-1 + v26 physics + --clean-head1-math + 6-ep SEv2-406k PF3 Stage-2b
#   4. specuni-v29-eval  : Full 5-panel eager eval + TTA + RAG-SG + Zero-CE + blends vs v28 & v26
#
# Usage:
#   scripts/specuni/run_v29_clean_scratch.sh [--dry-run] [--stage all|fwd|s1|s2|eval] [--seed 202629]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="$(cd "${ROOT}" && git rev-parse --git-common-dir | xargs -I{} dirname "{}")/.venv/bin/python"
fi
RUNNER="${ROOT}/scripts/specuni/run_v29_clean_scratch.py"
GPUSCOPE="${ROOT}/scripts/host/gpuscope"
UID_NUM="$(id -u)"
XDG_RT="${XDG_RUNTIME_DIR:-/run/user/${UID_NUM}}"
DBUS_ADDR="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RT}/bus}"

DRY_RUN=0
STAGE="all"
SEED=202629

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --stage) STAGE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

submit_gpu() {
  local name="$1"
  local mem="$2"
  local vram_gib="$3"
  local cpus="$4"
  local tlim="$5"
  local stages_csv="$6"
  local dep_id="${7:-}"

  local cmd=(
    mlq submit
    --name "${name}"
    --priority 2
    --memory "${mem}"
    --vram "${vram_gib}G"
    --cpus "${cpus}"
    --time-limit "${tlim}"
    --cwd "${ROOT}"
    --env "XDG_RUNTIME_DIR=${XDG_RT}"
    --env "DBUS_SESSION_BUS_ADDRESS=${DBUS_ADDR}"
    --env "CASMI_SRC=${ROOT}/src"
  )
  if [[ -n "${CASMI_FILE_IDENTITY_REBIND:-}" ]]; then
    cmd+=(--env "CASMI_FILE_IDENTITY_REBIND=${CASMI_FILE_IDENTITY_REBIND}")
  fi
  if [[ -n "${dep_id}" ]]; then
    cmd+=(--after-success "${dep_id}")
  fi
  cmd+=(
    --json
    --
    "${GPUSCOPE}" --mem "${mem}" --vram "${vram_gib}" --time-limit "${tlim}" --
    "${PY}" "${RUNNER}"
    --stages "${stages_csv}"
    --seed "${SEED}"
  )
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run] ' >&2
    printf '%q ' "${cmd[@]}" >&2
    printf '\n' >&2
    echo "DRY_${name}"
  else
    local out_json jid
    out_json="$("${cmd[@]}")"
    jid="$(python3 -c 'import json, sys; d = json.loads(sys.stdin.read()); print(d.get("id") or d.get("job_id") or "")' <<<"${out_json}")"
    if [[ -z "${jid}" ]]; then
      echo "[v29] ERROR: failed to parse mlq job id from: ${out_json}" >&2
      exit 1
    fi
    echo "[v29] submitted ${name} -> mlq job ${jid}" >&2
    echo "${jid}"
  fi
}

case "${STAGE}" in
  all)
    J_FWD="$(submit_gpu "specuni-v29-fwd"  "8G"  "20" "4" "45m" "stage1_fwd")"
    J_S1="$(submit_gpu  "specuni-v29-s1"   "10G" "25" "4" "45m" "stage1_specuni,check_head1" "${J_FWD}")"
    J_S2="$(submit_gpu  "specuni-v29-s2"   "12G" "20" "4" "65m" "stage2a,stage2b"            "${J_S1}")"
    J_EV="$(submit_gpu  "specuni-v29-eval" "8G"  "18" "4" "55m" "eval"                       "${J_S2}")"
    echo "[v29] pipeline queued: fwd=${J_FWD} -> s1=${J_S1} -> s2=${J_S2} -> eval=${J_EV}"
    ;;
  fwd)
    submit_gpu "specuni-v29-fwd"  "8G"  "20" "4" "45m" "stage1_fwd" >/dev/null
    ;;
  s1)
    submit_gpu "specuni-v29-s1"   "10G" "25" "4" "45m" "stage1_specuni,check_head1" >/dev/null
    ;;
  s2)
    submit_gpu "specuni-v29-s2"   "12G" "20" "4" "65m" "stage2a,stage2b" >/dev/null
    ;;
  eval)
    submit_gpu "specuni-v29-eval" "8G"  "18" "4" "55m" "eval" >/dev/null
    ;;
  *)
    echo "Invalid --stage '${STAGE}' (expected: all, fwd, s1, s2, eval)" >&2
    exit 2
    ;;
esac
