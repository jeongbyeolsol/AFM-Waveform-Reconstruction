#!/usr/bin/env bash
# Progressive v0.3: intermediate-state supervision suite (P0 / U-F / U-M [/ D-M]).
# Usage:
#   bash scripts/run_progressive_multistep.sh [--smoke] [--model P|A] [--nfe 2|4|all] [ARM ...]
#   ARM in: P0 U-F U-M D-M   (default: P0 U-F U-M; D-M is optional)
# Examples:
#   bash scripts/run_progressive_multistep.sh --smoke            # small real-NHF smoke (2 epochs x 15 batches)
#   bash scripts/run_progressive_multistep.sh                    # pilot: P model, 2-NFE, P0 U-F U-M
#   bash scripts/run_progressive_multistep.sh P0 U-F U-M D-M     # pilot incl. the optional D-M arm
#   bash scripts/run_progressive_multistep.sh --model A          # same protocol with the MLP (A)
# Each arm: train (best.pt by validation direct criterion, best_refresh2.pt by validation 2-NFE
# refresh criterion) + evaluation of best.pt; then a re-evaluation of best_refresh2.pt; finally a
# summary (experiments/summarize_progressive_multistep.py). Test data is never used for selection.
set -Eeuo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
ROOT="$(git -C "$(dirname "$SCRIPT_PATH")" rev-parse --show-toplevel)"
cd "$ROOT"

ENV_NAME="${MICROSCOPY_ENV:-microscopy}"
CONFIG="configs/progressive.yaml"
RUNNER="experiments/01_progressive_benchmark.py"
SUMMARIZER="experiments/summarize_progressive_multistep.py"
SMOKE=0
MODEL_ID=P
NFE=2
ARMS=()
while (( $# )); do
    case "$1" in
        --smoke) SMOKE=1 ;;
        --model) MODEL_ID="$2"; shift ;;
        --nfe) NFE="$2"; shift ;;
        P0|U-F|U-M|D-M) ARMS+=("$1") ;;
        *) echo "Unknown argument: $1 (arms: P0 U-F U-M D-M; options: --smoke --model P|A --nfe 2|4|all)" >&2; exit 2 ;;
    esac
    shift
done
if (( ${#ARMS[@]} == 0 )); then ARMS=(P0 U-F U-M); fi
case "$MODEL_ID" in
    P) MODEL_SET=(--set model.name=interpolation_residual
                  --set model.interpolation_residual.interpolation=linear
                  --set model.interpolation_residual.input_mode=xmp
                  --set model.interpolation_residual.zero_init=true) ;;
    A) MODEL_SET=(--set model.name=mlp) ;;
    *) echo "--model must be P or A" >&2; exit 2 ;;
esac
case "$NFE" in 2|3|4|all) ;; *) echo "--nfe must be 2, 3, 4 or all" >&2; exit 2 ;; esac
command -v conda >/dev/null || { echo 'conda not found; initialize your conda shell.' >&2; exit 1; }
SOURCE_PATHS=(src/progressive "$RUNNER" "$SUMMARIZER" "$CONFIG" tests/test_progressive.py
              tests/test_progressive_v02.py tests/test_progressive_v03.py)
for f in "${SOURCE_PATHS[@]}"; do [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 1; }; done

# Live output (incl. tqdm bars) goes to the terminal via fd 3; the saved logs are cleaned of bar redraws.
STRIP="experiments/strip_tqdm_log.sh"
[[ -f "$STRIP" ]] || { echo "Missing: $STRIP" >&2; exit 1; }
exec 3>&1

# conda run (not only an active env): activation hooks set HSA_OVERRIDE_GFX_VERSION (ROCm / Radeon 780M).
PY=(conda run --no-capture-output -n "$ENV_NAME" python)

MODE=$([[ $SMOKE == 1 ]] && echo smoke || echo pilot)
SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_${MODE}_${MODEL_ID}_nfe${NFE}_$$"
SUITE="$ROOT/runs/progressive_multistep/$SUITE_ID"
mkdir -p "$SUITE"
cp "$CONFIG" "$SUITE/progressive.yaml"
cp "$SCRIPT_PATH" "$SUITE/run_progressive_multistep.sh"
cp "$STRIP" "$SUITE/strip_tqdm_log.sh"
HEAD_SHA="$(git rev-parse HEAD)"

# Content hash of every source file (tracked AND untracked) -> guard + snapshot.
source_hash() {
    find "${SOURCE_PATHS[@]}" -type f \( -name '*.py' -o -name '*.yaml' \) -not -path '*/__pycache__/*' -print0 \
        | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
SOURCE_HASH="$(source_hash)"
tar --exclude='__pycache__' -czf "$SUITE/source_snapshot.tar.gz" "${SOURCE_PATHS[@]}"
git status --porcelain=v1 > "$SUITE/git_status_before.txt"
git diff --binary HEAD -- "${SOURCE_PATHS[@]}" > "$SUITE/source_changes.patch"
{
    printf 'suite_id=%s\nstarted_utc=%s\ngit_commit=%s\ngit_branch=%s\nconda_env=%s\n' \
        "$SUITE_ID" "$(date -u +%FT%TZ)" "$HEAD_SHA" "$(git branch --show-current)" "$ENV_NAME"
    printf 'mode=%s\nmodel=%s\nnfe=%s\narms=%s\nsource_content_sha256=%s\n' \
        "$MODE" "$MODEL_ID" "$NFE" "${ARMS[*]}" "$SOURCE_HASH"
} > "$SUITE/suite_info.txt"
if [[ -s "$SUITE/git_status_before.txt" ]]; then
    echo 'WARNING: worktree is dirty; source_snapshot.tar.gz records the exact files, but commit before the final run.' >&2
fi
(cd "$SUITE" && sha256sum progressive.yaml run_progressive_multistep.sh source_snapshot.tar.gz > sha256sums.txt)

CURRENT='setup'
finish() {
    local rc=$?
    printf 'finished_utc=%s\nexit_code=%s\nlast_stage=%s\n' "$(date -u +%FT%TZ)" "$rc" "$CURRENT" >> "$SUITE/suite_info.txt"
    git status --porcelain=v1 > "$SUITE/git_status_after.txt" || true
    if (( rc == 0 )); then echo "Completed. Suite records: $SUITE"; else echo "Failed at $CURRENT (exit $rc). Inspect $SUITE" >&2; fi
}
trap finish EXIT

check_source() {
    if [[ "$(git rev-parse HEAD)" != "$HEAD_SHA" || "$(source_hash)" != "$SOURCE_HASH" ]]; then
        echo 'Experiment source or HEAD changed during the suite; stop to avoid mixing versions.' >&2
        return 1
    fi
}
run_logged() {
    local label="$1"; shift
    CURRENT="$label"
    check_source
    { printf '# %s | %s\n' "$label" "$(date -u +%FT%TZ)"; printf '%q ' "$@"; printf '\n'; } >> "$SUITE/commands.sh"
    echo "=== $label ==="
    "$@" 2>&1 | tee >(cat >&3) | bash "$STRIP" > "$SUITE/$label.log"
    check_source
    printf '%s\t%s\n' "$label" "$(date -u +%FT%TZ)" >> "$SUITE/completed.tsv"
}
printf '#!/usr/bin/env bash\n# Run from the repository root (source: source_snapshot.tar.gz / git_commit).\nset -Eeuo pipefail\n' > "$SUITE/commands.sh"
printf 'stage\tcompleted_utc\n' > "$SUITE/completed.tsv"

# 0. Regression tests (fail -> stop).
run_logged test_v01 "${PY[@]}" tests/test_progressive.py
run_logged test_v02 "${PY[@]}" tests/test_progressive_v02.py
run_logged test_v03 "${PY[@]}" tests/test_progressive_v03.py

# 1. Shared protocol (identical for every arm; read from the config snapshot).
if [[ $SMOKE == 1 ]]; then
    COMMON=(--config "$SUITE/progressive.yaml" --smoke --set seed=42 --set data.source=nhf)
else
    COMMON=(--config "$SUITE/progressive.yaml" --no-smoke --set seed=42 --set data.source=nhf
            --set data.max_waveforms=8192 --set train.epochs=5 --set train.batch_size=64
            --set train.lr=0.001 --set train.grad_clip=1.0
            --set train.subset_seed=42 --set eval.subset_seed=42 --set eval.max_test_waveforms=null)
fi
COMMON+=(--set run.progress=log
         --set "train.extra_val_criteria=[refresh2]"
         --set "eval.nearest_path_nfe=[2]"
         --set eval.trajectory_metrics=true
         "${MODEL_SET[@]}")
# Unroll settings shared by U-F / U-M / D-M (only supervision / detach differ).
UNROLL=(--set train.state_mode=unrolled
        --set train.unroll.reverse_method=refresh --set "train.unroll.nfe=$NFE"
        --set train.unroll.prob=0.25 --set train.unroll.warmup_epochs=1
        --set train.unroll.weight=1.0 --set train.unroll.final_weight=0.5)

SUMMARY_ARGS=()
for arm in "${ARMS[@]}"; do
    case "$arm" in
        P0)  ARM_SET=(--set train.state_mode=teacher_forced) ;;
        U-F) ARM_SET=("${UNROLL[@]}" --set train.unroll.supervision=final --set train.unroll.detach_between_steps=false) ;;
        U-M) ARM_SET=("${UNROLL[@]}" --set train.unroll.supervision=multi --set train.unroll.detach_between_steps=false) ;;
        D-M) ARM_SET=("${UNROLL[@]}" --set train.unroll.supervision=multi --set train.unroll.detach_between_steps=true) ;;
    esac
    RID="${SUITE_ID}_${arm}"
    run_logged "train_${arm}" "${PY[@]}" "$RUNNER" "${COMMON[@]}" "${ARM_SET[@]}" \
        --set "run.tag=ms_${arm}" --run-id "$RID"
    run_logged "reeval_refresh2_${arm}" "${PY[@]}" "$RUNNER" "${COMMON[@]}" "${ARM_SET[@]}" \
        --set "run.tag=ms_${arm}_r2" --run-id "${RID}_best_refresh2" \
        --checkpoint "results/progressive/$RID/checkpoints/best_refresh2.pt"
    SUMMARY_ARGS+=(--run "$arm=results/progressive/$RID" --reeval "$arm=results/progressive/${RID}_best_refresh2")
done

run_logged summary "${PY[@]}" "$SUMMARIZER" --out "$SUITE/summary" "${SUMMARY_ARGS[@]}"
CURRENT='complete'
