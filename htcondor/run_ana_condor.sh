#!/usr/bin/env bash
set -euo pipefail

CLUSTER_ID="${1:-0}"
PROC_ID="${2:-0}"
RUN_DIR="${3:-$(pwd)}"
SEED="${4:-${CLUSTER_ID}$(printf '%03d' "${PROC_ID}")}"
OUT_NAME="${5:-ana_test}"
FILELIST_ARG="${6:-}"
DO_PLOT="${7:-0}"
shift $(( $# >= 7 ? 7 : $# ))
EXTRA_ARGS=("$@")

SCRATCH_DIR="${_CONDOR_SCRATCH_DIR:-$(pwd)}"
OUT_DIR="${SCRATCH_DIR}/job_output"

echo "[INFO] Start | $(date '+%Y-%m-%d %H:%M:%S %Z') | cluster=${CLUSTER_ID} proc=${PROC_ID} seed=${SEED}"

[ -n "${FILELIST_ARG}" ] || { echo "[ERROR] Empty filelist argument." >&2; exit 2; }
FILELIST_BASE="$(basename "${FILELIST_ARG}")"
if [ -s "${SCRATCH_DIR}/${FILELIST_BASE}" ]; then
    FILELIST="${SCRATCH_DIR}/${FILELIST_BASE}"
elif [[ "${FILELIST_ARG}" = /* ]]; then
    FILELIST="${FILELIST_ARG}"
else
    FILELIST="${RUN_DIR}/${FILELIST_ARG}"
fi
[ -f "${FILELIST}" ] || { echo "[ERROR] Filelist not found: ${FILELIST}" >&2; exit 1; }

if [ -x "${RUN_DIR}/.venv/bin/python" ]; then
    PYTHON="${RUN_DIR}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
else
    echo "[ERROR] No usable python3 interpreter found." >&2
    exit 1
fi

if [ -d "${SCRATCH_DIR}/src" ]; then
    SRC_DIR="${SCRATCH_DIR}/src"
else
    SRC_DIR="${RUN_DIR}/src"
fi
[ -f "${SRC_DIR}/run.py" ] || { echo "[ERROR] run.py not found under: ${SRC_DIR}" >&2; exit 1; }
export PYTHONPATH="${SRC_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${OUT_DIR}"
CMD=("${PYTHON}" "${SRC_DIR}/run.py" -f "${FILELIST}" -o "${OUT_DIR}" --output-name "${OUT_NAME}")
if [ "${DO_PLOT}" = "1" ]; then
    CMD+=(--plot)
fi
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[INFO] Python=${PYTHON} | Filelist=${FILELIST} | OutDir=${OUT_DIR} | DoPlot=${DO_PLOT}"
echo "[INFO] Cmd: ${CMD[*]}"
"${CMD[@]}"

echo "[INFO] Outputs:"
ls -lh "${OUT_DIR}"
if [ -d "${OUT_DIR}/plots" ]; then
    ls -lh "${OUT_DIR}/plots"
fi
echo "[INFO] Done | $(date '+%Y-%m-%d %H:%M:%S %Z')"
