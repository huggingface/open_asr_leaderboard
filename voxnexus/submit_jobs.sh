#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${VOXNEXUS_PACKAGE_DIR:-${SCRIPT_DIR}}"
WORK_DIR="${VOXNEXUS_RUN_DIR:-${PACKAGE_DIR}/results}"
# Public HF Space shared by the offline and streaming configurations.
export VOXNEXUS_IMAGE="${VOXNEXUS_IMAGE:-hf.co/spaces/voxnexusai/open-asr-leaderboard-voxnexus-en-eval:latest}"
ARGS=()
DRY_RUN=0
CHECK_ONLINE=0
IMAGE_SEEN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            [[ ${DRY_RUN} == 0 ]] || { echo 'Duplicate --dry-run' >&2; exit 2; }
            DRY_RUN=1; ARGS+=(--dry-run); shift ;;
        --check-online)
            [[ ${CHECK_ONLINE} == 0 ]] || { echo 'Duplicate --check-online' >&2; exit 2; }
            CHECK_ONLINE=1; ARGS+=(--check-online); shift ;;
        --image)
            [[ ${IMAGE_SEEN} == 0 && $# -ge 2 && "$2" != --* && -n "$2" ]] || { echo 'Pass one --image IMAGE' >&2; exit 2; }
            IMAGE_SEEN=1; ARGS+=(--image "$2"); shift 2 ;;
        *) echo 'Usage: submit_jobs.sh [--image IMAGE] [--dry-run [--check-online]]' >&2; exit 2 ;;
    esac
done
[[ ${CHECK_ONLINE} == 0 || ${DRY_RUN} == 1 ]] || { echo '--check-online requires --dry-run' >&2; exit 2; }
if [[ ${DRY_RUN} == 1 ]]; then
    exec python3 "${SCRIPT_DIR}/submit_hf.py" --package "${PACKAGE_DIR}" "${ARGS[@]}"
fi
: "${RESULTS_BUCKET:?Set RESULTS_BUCKET to an existing writable owner/bucket}"
[[ "${VCB_JUDGE:-bf16}" == bf16 ]] || { echo 'Use the official BF16 judge.' >&2; exit 2; }
[[ "${ALLOW_PARTIAL:-0}" == 0 ]] || { echo 'Partial runs cannot reproduce this submission.' >&2; exit 2; }
python3 "${SCRIPT_DIR}/check_environment.py"
python3 "${SCRIPT_DIR}/submit_hf.py" --package "${PACKAGE_DIR}" "${ARGS[@]}" --dry-run
mkdir -p "${WORK_DIR}"
python3 "${SCRIPT_DIR}/prepare_upstream.py" --package "${PACKAGE_DIR}" --output "${WORK_DIR}/upstream"
python3 "${SCRIPT_DIR}/check_environment.py" "${WORK_DIR}/upstream"
source "${WORK_DIR}/upstream/scripts/submit_utils.sh"
DATASET_CONFIGS=(
    "ami_cleaned test hf-audio/open-asr-leaderboard"
    "earnings22_cleaned_aa_chunked test ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
    "gigaspeech_cleaned test hf-audio/open-asr-leaderboard"
    "voxpopuli_cleaned_aa test hf-audio/open-asr-leaderboard"
    "spgispeech test hf-audio/open-asr-leaderboard"
    "urgent2024 test hf-audio/open-asr-leaderboard"
    "monsoon_en_in test VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN"
    "urgent2024_clean test hf-audio/open-asr-leaderboard"
    "voice_code_bench test besimple-ai/voice-code-bench"
)
vcb_init
python3 "${SCRIPT_DIR}/submit_hf.py" --package "${PACKAGE_DIR}" "${ARGS[@]}" --output-dir "${WORK_DIR}"
PYTHONPATH="${WORK_DIR}/upstream${PYTHONPATH:+:${PYTHONPATH}}" \
    python3 "${SCRIPT_DIR}/summarize_results.py" --run-summary "${WORK_DIR}/RUN-SUMMARY.json" \
    --receipt "${WORK_DIR}/asr-job.json" --output-dir "${WORK_DIR}/summary"
if [[ "${VCB_SCORING}" == 1 ]]; then
    MANIFEST_PATH="$(cat "${WORK_DIR}/vcb-manifest.txt")"
    export JOB_RECORD="${WORK_DIR}/ctem-job.json"
    RESUME_COMMAND="VOXNEXUS_RUN_DIR=$(printf '%q' "${WORK_DIR}") bash $(printf '%q' "${SCRIPT_DIR}/submit_jobs.sh")"
    RESUME_COMMAND="VOXNEXUS_PACKAGE_DIR=$(printf '%q' "${PACKAGE_DIR}") ${RESUME_COMMAND}"
    if [[ ${#ARGS[@]} -gt 0 ]]; then
        printf -v REPLAY_ARGS ' %q' "${ARGS[@]}"
        RESUME_COMMAND+="${REPLAY_ARGS}"
    fi
    if [[ -f "${JOB_RECORD}" ]]; then
        python3 "${SCRIPT_DIR}/job_status.py" --receipt "${JOB_RECORD}" --resume-command "${RESUME_COMMAND}"
    else
        [[ ! -f "${WORK_DIR}/ctem-submit-intent.txt" ]] || {
            echo "CTEM submission outcome uncertain; inspect hf jobs ls and ${WORK_DIR}/ctem-submit-intent.txt, then reconcile the receipt ${JOB_RECORD}. Do not resubmit automatically." >&2
            exit 1
        }
        # Noclobber makes simultaneous or interrupted launches fail closed.
        (set -C; printf '%s\n' "${MANIFEST_PATH}" > "${WORK_DIR}/ctem-submit-intent.txt")
        vcb_submit_grading "${MANIFEST_PATH}" || {
            echo "CTEM helper stopped; preserve ${JOB_RECORD} and inspect hf jobs ls before resuming with ${RESUME_COMMAND}." >&2
            exit 1
        }
    fi
    PYTHONPATH="${WORK_DIR}/upstream${PYTHONPATH:+:${PYTHONPATH}}" \
        python3 "${WORK_DIR}/upstream/scripts/summarize_voice_code_bench.py" \
        --bucket "${RESULTS_BUCKET}" --manifest-path "${MANIFEST_PATH}" \
        --model-id voxnexusai/VoxNexus-ASR-en-24M-v1 --output-dir "${WORK_DIR}/ctem-summary"
fi
