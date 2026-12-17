#!/usr/bin/env bash
# Progressive v0.4: Sign-separated Progressive Degradation (SPD) suite (P0 / S0 / S1 / S2 / S3).
# Usage:
#   bash scripts/run_progressive_spd.sh [--smoke | --pilot] [--direct-only] [--no-preflight] [ARM ...]
#   ARM in: P0 S0 S1 S2 S3   (default: all five)
#   --pilot (DEFAULT)  5-epoch pilot protocol of instruction.md v0.4 §7 (full split / all test groups);
#                      a real-NHF smoke of the same arms runs first (preflight) unless --no-preflight
#   --smoke            small real-NHF smoke only (train.smoke block: 2 epochs x 15 batches)
#   --direct-only      evaluate linear / pchip / direct only (no cold / refresh, no exposure diagnostic)
# Arms (identical P backbone, teacher forcing, full MSE, nested uniform, same seed / batches / K draws):
#   P0 legacy first channel z*m | S0 u(v), fill 0 | S1 u(v), fill -t | S2 u(v), fill -t*eps | S3 u(v), fill -t^alpha*eps
# Every stage: tests (v0.1-v0.4, fail fast) -> per-arm train + eval -> summary + invariant checks
# (experiments/summarize_progressive_spd.py; a failed check fails the suite). Test data is never
# used for selection. Nothing is committed or pushed.
set -Eeuo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
ROOT="$(git -C "$(dirname "$SCRIPT_PATH")" rev-parse --show-toplevel)"
cd "$ROOT"

ENV_NAME="${MICROSCOPY_ENV:-microscopy}"
CONFIG="configs/progressive.yaml"
RUNNER="experiments/01_progressive_benchmark.py"
SUMMARIZER="experiments/summarize_progressive_spd.py"
MODE=pilot
DIRECT_ONLY=0
PREFLIGHT=1
ARMS=()
while (( $# )); do
    case "$1" in
        --smoke) MODE=smoke ;;
        --pilot|--no-smoke) MODE=pilot ;;
        --direct-only) DIRECT_ONLY=1 ;;
        --no-preflight) PREFLIGHT=0 ;;
        P0|S0|S1|S2|S3) ARMS+=("$1") ;;
        -h|--help) sed -n '2,17p' "$SCRIPT_PATH"; exit 0 ;;
        *) echo "Unknown argument: $1 (arms: P0 S0 S1 S2 S3; options: --smoke --pilot --direct-only --no-preflight)" >&2
           exit 2 ;;
    esac
    shift
done
if (( ${#ARMS[@]} == 0 )); then ARMS=(P0 S0 S1 S2 S3); fi
command -v conda >/dev/null || { echo 'conda not found; initialize your conda shell.' >&2; exit 1; }
SOURCE_PATHS=(src/progressive "$RUNNER" "$SUMMARIZER" "$CONFIG" "scripts/run_progressive_spd.sh"
              tests/test_progressive.py tests/test_progressive_v02.py tests/test_progressive_v03.py
              tests/test_progressive_v04.py)
for f in "${SOURCE_PATHS[@]}"; do [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 1; }; done

# conda run (not only an active env): activation hooks set HSA_OVERRIDE_GFX_VERSION (ROCm / Radeon 780M).
PY=(conda run --no-capture-output -n "$ENV_NAME" python)

TAG="$MODE$([[ $DIRECT_ONLY == 1 ]] && echo _direct || true)"
SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_spd_${TAG}_$$"
SUITE="$ROOT/runs/progressive_spd/$SUITE_ID"           # raw suite records (ignored path)
PUBLISH="$ROOT/results/progressive_spd/$SUITE_ID"      # trackable copies (summary + provenance)
[[ -e "$SUITE" || -e "$PUBLISH" ]] && { echo "Suite id exists: $SUITE_ID" >&2; exit 1; }
mkdir -p "$SUITE"
cp "$CONFIG" "$SUITE/progressive.yaml"
cp "$SCRIPT_PATH" "$SUITE/run_progressive_spd.sh"
HEAD_SHA="$(git rev-parse HEAD)"

# Content hash of every source file (tracked AND untracked) -> guard + snapshot.
source_hash() {
    find "${SOURCE_PATHS[@]}" -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \) \
        -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
SOURCE_HASH="$(source_hash)"
tar --exclude='__pycache__' -czf "$SUITE/source_snapshot.tar.gz" "${SOURCE_PATHS[@]}"
git status --porcelain=v1 > "$SUITE/git_status_before.txt"
git diff --binary HEAD -- "${SOURCE_PATHS[@]}" > "$SUITE/source_changes.patch"
git ls-files --others --exclude-standard -- "${SOURCE_PATHS[@]}" > "$SUITE/untracked_sources.txt"
{
    printf 'suite_id=%s\nstarted_utc=%s\ngit_commit=%s\ngit_branch=%s\nconda_env=%s\n' \
        "$SUITE_ID" "$(date -u +%FT%TZ)" "$HEAD_SHA" "$(git branch --show-current)" "$ENV_NAME"
    printf 'mode=%s\ndirect_only=%s\npreflight=%s\narms=%s\nsource_content_sha256=%s\nworktree_dirty=%s\n' \
        "$MODE" "$DIRECT_ONLY" "$PREFLIGHT" "${ARMS[*]}" "$SOURCE_HASH" \
        "$([[ -s "$SUITE/git_status_before.txt" ]] && echo yes || echo no)"
} > "$SUITE/suite_info.txt"
if [[ -s "$SUITE/git_status_before.txt" ]]; then
    echo 'WARNING: worktree is dirty; source_snapshot.tar.gz records the exact files, but commit before the final run.' >&2
fi
(cd "$SUITE" && sha256sum progressive.yaml run_progressive_spd.sh source_snapshot.tar.gz > sha256sums.txt)

CURRENT='setup'
publish() {
    mkdir -p "$PUBLISH"
    for f in suite_info.txt commands.sh completed.tsv sha256sums.txt git_status_before.txt git_status_after.txt \
             source_changes.patch untracked_sources.txt progressive.yaml run_progressive_spd.sh; do
        [[ -f "$SUITE/$f" ]] && cp "$SUITE/$f" "$PUBLISH/"
    done
    [[ -d "$SUITE/summary" ]] && cp -r "$SUITE/summary" "$PUBLISH/"
    [[ -d "$SUITE/preflight_summary" ]] && cp -r "$SUITE/preflight_summary" "$PUBLISH/"
    return 0
}
finish() {
    local rc=$?
    printf 'finished_utc=%s\nexit_code=%s\nlast_stage=%s\n' "$(date -u +%FT%TZ)" "$rc" "$CURRENT" >> "$SUITE/suite_info.txt"
    git status --porcelain=v1 > "$SUITE/git_status_after.txt" || true
    publish || true
    if (( rc == 0 )); then echo "Completed. Suite records: $SUITE  (copies: $PUBLISH)"
    else echo "Failed at $CURRENT (exit $rc). Inspect $SUITE" >&2; fi
}
trap finish EXIT

check_source() {
    if [[ "$(git rev-parse HEAD)" != "$HEAD_SHA" || "$(source_hash)" != "$SOURCE_HASH" ]]; then
        echo 'Experiment source or HEAD changed during the suite; stop to avoid mixing versions.' >&2
        return 1
    fi
}
# Plain tee: the runner is called with run.progress=log (timestamped PROGRESS lines, no \r redraws).
run_logged() {
    local label="$1"; shift
    CURRENT="$label"
    check_source
    { printf '# %s | %s\n' "$label" "$(date -u +%FT%TZ)"; printf '%q ' "$@"; printf '\n'; } >> "$SUITE/commands.sh"
    echo "=== $label ==="
    "$@" 2>&1 | tee "$SUITE/$label.log"
    check_source
    printf '%s\t%s\n' "$label" "$(date -u +%FT%TZ)" >> "$SUITE/completed.tsv"
}
printf '#!/usr/bin/env bash\n# Run from the repository root (source: source_snapshot.tar.gz / git_commit).\nset -Eeuo pipefail\n' > "$SUITE/commands.sh"
printf 'stage\tcompleted_utc\n' > "$SUITE/completed.tsv"

# 0. Regression + v0.4 tests (fail -> stop).
run_logged test_v01 "${PY[@]}" tests/test_progressive.py
run_logged test_v02 "${PY[@]}" tests/test_progressive_v02.py
run_logged test_v03 "${PY[@]}" tests/test_progressive_v03.py
run_logged test_v04 "${PY[@]}" tests/test_progressive_v04.py

# 1. Shared protocol (identical for every arm; read from the config snapshot).
BASE=(--config "$SUITE/progressive.yaml" --set seed=42 --set data.source=nhf --set run.progress=log
      --set model.name=interpolation_residual
      --set model.interpolation_residual.interpolation=linear
      --set model.interpolation_residual.input_mode=xmp
      --set model.interpolation_residual.zero_init=true
      --set train.state_mode=teacher_forced --set train.loss=full_mse
      --set forward.pattern=nested_uniform
      --set "eval.spd_noise_draws=[0,1,2]")
SMOKE_SET=(--smoke)
PILOT_SET=(--no-smoke --set data.max_waveforms=8192 --set train.epochs=5 --set train.batch_size=64
           --set train.lr=0.001 --set train.weight_decay=0.0 --set train.grad_clip=1.0 --set train.deterministic=true
           --set train.subset_seed=42 --set eval.subset_seed=42 --set eval.max_test_waveforms=null
           --set "eval.budgets=[16,32,64,128]" --set "eval.heldout_budgets=[24,48,96]"
           --set "eval.extra_patterns=[independent_uniform]")
if [[ $DIRECT_ONLY == 1 ]]; then
    EVAL_SET=(--set "eval.methods=[linear,pchip,direct]" --set eval.diagnostic_max_waveforms=null)
else
    EVAL_SET=(--set "eval.methods=[linear,pchip,direct,cold,refresh]" --set "eval.reverse_steps=[2,4,all]"
              --set "eval.nearest_path_nfe=[2]")
fi
arm_set() {
    case "$1" in
        P0) ARM_SET=(--set model.input_encoding.mode=legacy) ;;
        S0) ARM_SET=(--set model.input_encoding.mode=positive_zero) ;;
        S1) ARM_SET=(--set model.input_encoding.mode=negative_constant --set model.input_encoding.schedule=fixed) ;;
        S2) ARM_SET=(--set model.input_encoding.mode=negative_noise --set model.input_encoding.schedule=fixed) ;;
        S3) ARM_SET=(--set model.input_encoding.mode=negative_noise --set model.input_encoding.schedule=learned_power
                     --set model.input_encoding.alpha_min=0.25 --set model.input_encoding.alpha_max=4.0
                     --set model.input_encoding.alpha_init=1.0) ;;
    esac
}
run_arms() {   # $1 = stage prefix (smoke|pilot); remaining = protocol args
    local stage="$1"; shift
    SUMMARY_ARGS=()
    for arm in "${ARMS[@]}"; do
        arm_set "$arm"
        local rid="${SUITE_ID}_${stage}_${arm}"
        run_logged "${stage}_${arm}" "${PY[@]}" "$RUNNER" "${BASE[@]}" "$@" "${EVAL_SET[@]}" "${ARM_SET[@]}" \
            --set "run.tag=spd_${arm}" --run-id "$rid"
        SUMMARY_ARGS+=(--run "$arm=results/progressive/$rid")
    done
}

if [[ $MODE == smoke ]]; then
    run_arms smoke "${SMOKE_SET[@]}"
    run_logged summary "${PY[@]}" "$SUMMARIZER" --out "$SUITE/summary" --mode smoke "${SUMMARY_ARGS[@]}"
else
    if [[ $PREFLIGHT == 1 ]]; then   # real-NHF smoke of the same arms before the pilot
        run_arms preflight "${SMOKE_SET[@]}"
        run_logged preflight_summary "${PY[@]}" "$SUMMARIZER" --out "$SUITE/preflight_summary" --mode smoke \
            "${SUMMARY_ARGS[@]}"
    fi
    run_arms pilot "${PILOT_SET[@]}"
    run_logged summary "${PY[@]}" "$SUMMARIZER" --out "$SUITE/summary" --mode pilot "${SUMMARY_ARGS[@]}"
fi
CURRENT='complete'
