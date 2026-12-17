#!/usr/bin/env bash
# Progressive AFM Benchmark v0.2: B/A/I/R/P pilot experiment suite.
# Run from the repository root.
# Usage: bash scripts/run_progressive_pilot.sh [A I R P]
# Without arguments: run tests, then A -> I -> R -> P sequentially.
# Each model run also evaluates the Linear/PCHIP baselines (B).
set -Eeuo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
ROOT="$(git -C "$(dirname "$SCRIPT_PATH")" rev-parse --show-toplevel)"
cd "$ROOT"

ENV_NAME="${MICROSCOPY_ENV:-microscopy}"
CONFIG="configs/progressive.yaml"
RUNNER="experiments/01_progressive_benchmark.py"
ARMS=("$@")
if (( ${#ARMS[@]} == 0 )); then ARMS=(A I R P); fi
for arm in "${ARMS[@]}"; do
    case "$arm" in A|I|R|P) ;; *) echo "Unknown experiment: $arm (use A I R P)" >&2; exit 2 ;; esac
done
command -v conda >/dev/null || { echo 'conda not found; initialize your conda shell.' >&2; exit 1; }
for f in "$CONFIG" "$RUNNER" tests/test_progressive.py tests/test_progressive_v02.py; do
    [[ -f "$f" ]] || { echo "Missing file: $f" >&2; exit 1; }
done

# Use conda run even if an environment is already active: activation hooks set
# HSA_OVERRIDE_GFX_VERSION on the user's ROCm / Radeon 780M environment.
PY=(conda run --no-capture-output -n "$ENV_NAME" python)

# Separate suite-level reproducibility records from the runner's per-run outputs.
# runs/ is already ignored in this repository; individual experiment results
# remain in results/progressive/<run_id>/ as defined by the Python runner.
SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_$$"
SUITE="$ROOT/runs/progressive_pilot/$SUITE_ID"
mkdir -p "$SUITE"
cp "$CONFIG" "$SUITE/progressive.yaml"
cp "$SCRIPT_PATH" "$SUITE/run_progressive_pilot.sh"
HEAD_SHA="$(git rev-parse HEAD)"
{
    printf 'suite_id=%s\n' "$SUITE_ID"
    printf 'started_utc=%s\n' "$(date -u +%FT%TZ)"
    printf 'git_commit=%s\n' "$HEAD_SHA"
    printf 'git_branch=%s\n' "$(git branch --show-current)"
    printf 'conda_env=%s\n' "$ENV_NAME"
    printf 'arms=%s\n' "${ARMS[*]}"
} > "$SUITE/suite_info.txt"
git status --porcelain=v1 > "$SUITE/git_status_before.txt"
if [[ -s "$SUITE/git_status_before.txt" ]]; then
    echo 'WARNING: Git worktree is dirty; commit intended source changes before the final reproducibility run.' >&2
fi
# Preserve tracked changes in the relevant source/config paths (if any).
SOURCE_PATHS=(src/progressive "$RUNNER" "$CONFIG" tests/test_progressive.py tests/test_progressive_v02.py)
git diff --binary HEAD -- "${SOURCE_PATHS[@]}" > "$SUITE/source_changes.patch"
SOURCE_HASH="$(sha256sum "$SUITE/source_changes.patch" | cut -d' ' -f1)"
(cd "$SUITE" && sha256sum progressive.yaml run_progressive_pilot.sh > sha256sums.txt)

CURRENT='setup'
finish() {
    local rc=$?
    printf 'finished_utc=%s\nexit_code=%s\nlast_stage=%s\n' \
        "$(date -u +%FT%TZ)" "$rc" "$CURRENT" >> "$SUITE/suite_info.txt"
    git status --porcelain=v1 > "$SUITE/git_status_after.txt" || true
    if (( rc == 0 )); then
        echo "Completed. Suite records: $SUITE"
    else
        echo "Failed at $CURRENT (exit $rc). Inspect $SUITE" >&2
    fi
}
trap finish EXIT

# Abort if a concurrent coding agent changes committed/tracked experiment source.
# Untracked source files are not covered by this guard; start from a clean commit.
check_source() {
    local now_hash
    now_hash="$(git diff --binary HEAD -- "${SOURCE_PATHS[@]}" | sha256sum | cut -d' ' -f1)"
    if [[ "$(git rev-parse HEAD)" != "$HEAD_SHA" || "$now_hash" != "$SOURCE_HASH" ]]; then
        echo 'Experiment source or HEAD changed during the suite; stop to avoid mixing versions.' >&2
        return 1
    fi
}

# Log exact shell-escaped commands and both stdout/stderr. pipefail propagates
# failures from Python through tee so later arms cannot run after a failed test.
run_logged() {
    local label="$1"; shift
    CURRENT="$label"
    check_source
    {
        printf '# %s | %s\n' "$label" "$(date -u +%FT%TZ)"
        printf '%q ' "$@"; printf '\n'
    } >> "$SUITE/commands.sh"
    echo "=== $label ==="
    "$@" 2>&1 | tee "$SUITE/$label.log"
    check_source
    printf '%s\t%s\n' "$label" "$(date -u +%FT%TZ)" >> "$SUITE/completed.tsv"
}
printf '#!/usr/bin/env bash\n# Run from the original repository root. Uses the saved config path.\nset -Eeuo pipefail\n' > "$SUITE/commands.sh"
printf 'stage\tcompleted_utc\n' > "$SUITE/completed.tsv"

# 0. Regression tests. Fail immediately if either test fails.
run_logged test_v01 "${PY[@]}" tests/test_progressive.py
run_logged test_v02 "${PY[@]}" tests/test_progressive_v02.py

# 1. Identical pilot protocol across arms. All other settings are read from
# the exact config snapshot above, not a mutable copy in the working tree.
COMMON=(
    --config "$SUITE/progressive.yaml"
    --no-smoke
    --set seed=42
    --set data.source=nhf
    --set data.max_waveforms=8192
    --set train.epochs=5
    --set train.batch_size=64
    --set train.subset_seed=42
    --set eval.subset_seed=42
    --set eval.max_test_waveforms=null
)

# 2. Independent ablations; only the intended factor differs from A.
for arm in "${ARMS[@]}"; do
    MODEL=mlp
    LOSS=full_mse
    STATE=teacher_forced
    EXTRA=()
    case "$arm" in
        A) ;;                         # shared MLP, full MSE, teacher forcing
        I) LOSS=incremental ;;        # Dirac-inspired incremental objective
        R) STATE=rollout ;;           # rollout-aware training, full MSE
        P) MODEL=interpolation_residual
           EXTRA=(--set model.interpolation_residual.interpolation=linear
                  --set model.interpolation_residual.zero_init=true) ;;
    esac
    run_logged "pilot_${arm}" "${PY[@]}" "$RUNNER" "${COMMON[@]}" \
        --set "run.tag=pilot_${arm}_${SUITE_ID}" \
        --set "model.name=$MODEL" \
        --set "train.loss=$LOSS" \
        --set "train.state_mode=$STATE" \
        "${EXTRA[@]}"
done
CURRENT='complete'
