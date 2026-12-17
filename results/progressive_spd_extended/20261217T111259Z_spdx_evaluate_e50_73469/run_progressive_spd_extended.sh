#!/usr/bin/env bash
# Progressive v0.4.1: SPD extended training (Stage A) + noise amplitude (Stage B) [+ optional C / D].
# Usage:
#   bash scripts/run_progressive_spd_extended.sh --smoke
#   bash scripts/run_progressive_spd_extended.sh --stage core [--epochs 50]
#   bash scripts/run_progressive_spd_extended.sh --stage fixed-alpha  --base-suite <core_suite_id>     # optional C: F05 F2
#   bash scripts/run_progressive_spd_extended.sh --stage schedule-lr  --base-suite <core_suite_id>     # optional D: L10
#   bash scripts/run_progressive_spd_extended.sh --stage evaluate     --base-suite <core_suite_id> \
#        [--include <optional_suite_id> ...] [--progressive]
# Stages:
#   core         tests (v0.1-v0.4.1, fail fast) -> 7 train-only runs P0 S0 S1 S2 S3 A01 A025 (same seed, decoder
#                init, batches, K draws, eps) -> validation summary + checks (+ 5-epoch prefix check vs the v0.4
#                pilot runs if present). No test metric is computed.
#   fixed-alpha / schedule-lr   same protocol and epoch cap as the base core suite (source content hash and
#                config must be identical), new run ids; validation summary over core + new arms.
#   evaluate     freezes selection_manifest.json (best.pt path / sha256 / epoch / validation ranking) FIRST, then
#                test evaluation (direct + linear / pchip, K 16 32 64 128 + held-out 24 48 96, nested + independent,
#                draws 0 1 2) of every manifest checkpoint. --progressive: also cold / refresh (2 / 4 / all /
#                near2) + exposure for P0 and the best-validation SPD arm only.
#   --smoke      small real-NHF version of all of the above (2 epochs, milestones 1 2, all implemented arms incl.
#                F05 F2 L10, lock, direct + progressive test eval) in ONE suite; never mixed with pilot results.
# Nothing is committed or pushed. Raw records: runs/progressive_spd_extended/<suite>; trackable copies:
# results/progressive_spd_extended/<suite>; arm runs: results/progressive/<suite>_<kind>_<arm>.
set -Eeuo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
ROOT="$(git -C "$(dirname "$SCRIPT_PATH")" rev-parse --show-toplevel)"
cd "$ROOT"

ENV_NAME="${MICROSCOPY_ENV:-microscopy}"
CONFIG="configs/progressive.yaml"
RUNNER="experiments/01_progressive_benchmark.py"
SUMMARIZER="experiments/summarize_progressive_spd_extended.py"
REFERENCE_SUITE="${SPD_V04_REFERENCE_SUITE:-20261217T081304Z_spd_pilot_11568}"   # v0.4 5-epoch pilot (prefix check)
CORE_ARMS=(P0 S0 S1 S2 S3 A01 A025)
STAGE=""
SMOKE=0
EPOCHS=50
EPOCHS_SET=0
BASE=""
INCLUDE=()
PROGRESSIVE=0
while (( $# )); do
    case "$1" in
        --smoke) SMOKE=1 ;;
        --stage) STAGE="$2"; shift ;;
        --epochs) EPOCHS="$2"; EPOCHS_SET=1; shift ;;
        --base-suite) BASE="$2"; shift ;;
        --include) INCLUDE+=("$2"); shift ;;
        --progressive) PROGRESSIVE=1 ;;
        -h|--help) sed -n '2,27p' "$SCRIPT_PATH"; exit 0 ;;
        *) echo "Unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
if [[ $SMOKE == 1 ]]; then
    [[ -z "$STAGE" && -z "$BASE" && $EPOCHS_SET == 0 ]] || { echo "--smoke takes no --stage/--base-suite/--epochs" >&2; exit 2; }
    STAGE=smoke
    PROGRESSIVE=1   # the smoke always locks with --progressive and runs the reverse evaluation
fi
case "$STAGE" in
    smoke|core) [[ -z "$BASE" ]] || { echo "--base-suite is not used by stage $STAGE" >&2; exit 2; } ;;
    fixed-alpha|schedule-lr|evaluate)
        [[ -n "$BASE" ]] || { echo "stage $STAGE needs --base-suite <core_suite_id>" >&2; exit 2; }
        [[ $EPOCHS_SET == 0 ]] || { echo "the epoch cap of stage $STAGE comes from the base suite" >&2; exit 2; } ;;
    *) echo "choose --smoke or --stage core|fixed-alpha|schedule-lr|evaluate" >&2; exit 2 ;;
esac
[[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo "--epochs must be a positive integer" >&2; exit 2; }
(( ${#INCLUDE[@]} == 0 )) || [[ $STAGE == evaluate ]] || { echo "--include is for --stage evaluate" >&2; exit 2; }
(( PROGRESSIVE == 0 )) || [[ $STAGE == evaluate || $STAGE == smoke ]] || { echo "--progressive is for --stage evaluate" >&2; exit 2; }
command -v conda >/dev/null || { echo 'conda not found; initialize your conda shell.' >&2; exit 1; }
SOURCE_PATHS=(src/progressive "$RUNNER" "$SUMMARIZER" experiments/summarize_progressive_spd.py "$CONFIG"
              scripts/run_progressive_spd_extended.sh tests/test_progressive.py tests/test_progressive_v02.py
              tests/test_progressive_v03.py tests/test_progressive_v04.py tests/test_progressive_v041.py)
for f in "${SOURCE_PATHS[@]}"; do [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 1; }; done
PY=(conda run --no-capture-output -n "$ENV_NAME" python)   # activation hook sets HSA_OVERRIDE_GFX_VERSION (ROCm)

source_hash() {
    find "${SOURCE_PATHS[@]}" -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \) \
        -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
SOURCE_HASH="$(source_hash)"
CONFIG_HASH="$(sha256sum "$CONFIG" | cut -d' ' -f1)"

# ---- base suite (optional stages / evaluate) ----------------------------------------------
suite_dir() {   # raw records first, else the trackable copy
    if [[ -d "runs/progressive_spd_extended/$1" ]]; then echo "runs/progressive_spd_extended/$1"
    elif [[ -d "results/progressive_spd_extended/$1" ]]; then echo "results/progressive_spd_extended/$1"
    else echo "Suite not found: $1" >&2; return 1; fi
}
info() { grep -m1 "^$2=" "$1/suite_info.txt" | cut -d= -f2-; }
MODE=pilot
if [[ $STAGE == smoke ]]; then MODE=smoke; fi
if [[ -n "$BASE" ]]; then
    BASE_DIR="$(suite_dir "$BASE")"
    [[ "$(info "$BASE_DIR" stage)" == core ]] || { echo "base suite $BASE is not a core suite" >&2; exit 1; }
    [[ "$(info "$BASE_DIR" exit_code)" == 0 ]] || { echo "base suite $BASE did not complete (exit_code != 0)" >&2; exit 1; }
    EPOCHS="$(info "$BASE_DIR" epochs)"
    MODE="$(info "$BASE_DIR" mode)"
    for d in "$BASE_DIR" $(for s in "${INCLUDE[@]}"; do suite_dir "$s"; done); do
        if [[ "$(info "$d" source_content_sha256)" != "$SOURCE_HASH" || "$(info "$d" config_sha256)" != "$CONFIG_HASH" ]]; then
            echo "Source or config differs from suite $(info "$d" suite_id); results would mix code versions." >&2; exit 1
        fi
        [[ "$(info "$d" epochs)" == "$EPOCHS" ]] || { echo "epoch cap differs from the base suite: $d" >&2; exit 1; }
        [[ "$(info "$d" exit_code)" == 0 ]] || { echo "suite did not complete: $d" >&2; exit 1; }
    done
fi
if [[ $STAGE == smoke ]]; then EPOCHS=2; fi

SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_spdx_${STAGE}_e${EPOCHS}_$$"
SUITE="$ROOT/runs/progressive_spd_extended/$SUITE_ID"
PUBLISH="$ROOT/results/progressive_spd_extended/$SUITE_ID"
[[ -e "$SUITE" || -e "$PUBLISH" ]] && { echo "Suite id exists: $SUITE_ID" >&2; exit 1; }
mkdir -p "$SUITE"
cp "$CONFIG" "$SUITE/progressive.yaml"
cp "$SCRIPT_PATH" "$SUITE/run_progressive_spd_extended.sh"
HEAD_SHA="$(git rev-parse HEAD)"
tar --exclude='__pycache__' -czf "$SUITE/source_snapshot.tar.gz" "${SOURCE_PATHS[@]}"
git status --porcelain=v1 > "$SUITE/git_status_before.txt"
git diff --binary HEAD -- "${SOURCE_PATHS[@]}" > "$SUITE/source_changes.patch"
git ls-files --others --exclude-standard -- "${SOURCE_PATHS[@]}" > "$SUITE/untracked_sources.txt"
{
    printf 'suite_id=%s\nstage=%s\nmode=%s\nepochs=%s\nbase_suite=%s\ninclude=%s\nprogressive=%s\n' \
        "$SUITE_ID" "$STAGE" "$MODE" "$EPOCHS" "$BASE" "${INCLUDE[*]}" "$PROGRESSIVE"
    printf 'started_utc=%s\ngit_commit=%s\ngit_branch=%s\nconda_env=%s\n' \
        "$(date -u +%FT%TZ)" "$HEAD_SHA" "$(git branch --show-current)" "$ENV_NAME"
    printf 'source_content_sha256=%s\nconfig_sha256=%s\nworktree_dirty=%s\n' "$SOURCE_HASH" "$CONFIG_HASH" \
        "$([[ -s "$SUITE/git_status_before.txt" ]] && echo yes || echo no)"
} > "$SUITE/suite_info.txt"
[[ -s "$SUITE/git_status_before.txt" ]] && echo 'WARNING: worktree is dirty; source_snapshot.tar.gz records the exact files.' >&2
(cd "$SUITE" && sha256sum progressive.yaml run_progressive_spd_extended.sh source_snapshot.tar.gz > sha256sums.txt)
printf 'arm\tkind\trun_dir\n' > "$SUITE/runs_manifest.tsv"

CURRENT='setup'
publish() {
    mkdir -p "$PUBLISH"
    local f
    for f in suite_info.txt commands.sh completed.tsv sha256sums.txt git_status_before.txt git_status_after.txt \
             source_changes.patch untracked_sources.txt progressive.yaml run_progressive_spd_extended.sh \
             runs_manifest.tsv selection_manifest.json; do
        if [[ -f "$SUITE/$f" ]]; then cp "$SUITE/$f" "$PUBLISH/"; fi
    done
    for f in train_summary eval_summary; do
        if [[ -d "$SUITE/$f" ]]; then cp -r "$SUITE/$f" "$PUBLISH/"; fi
    done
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
run_logged() {
    local label="$1"; shift
    CURRENT="$label"
    check_source
    { printf '# %s | %s\n' "$label" "$(date -u +%FT%TZ)"; printf '%q ' "$@"; printf '\n'; } >> "$SUITE/commands.sh"
    echo "=== $label ==="
    "$@" </dev/null 2>&1 | tee "$SUITE/$label.log"   # no stdin: callers loop over `while read` input
    check_source
    printf '%s\t%s\n' "$label" "$(date -u +%FT%TZ)" >> "$SUITE/completed.tsv"
}
printf '#!/usr/bin/env bash\n# Run from the repository root (source: source_snapshot.tar.gz / git_commit).\nset -Eeuo pipefail\n' > "$SUITE/commands.sh"
printf 'stage\tcompleted_utc\n' > "$SUITE/completed.tsv"

# ---- protocol ------------------------------------------------------------------------------
BASE_SET=(--config "$SUITE/progressive.yaml" --set seed=42 --set data.source=nhf --set run.progress=log
          --set model.name=interpolation_residual --set model.interpolation_residual.interpolation=linear
          --set model.interpolation_residual.input_mode=xmp --set model.interpolation_residual.zero_init=true
          --set train.state_mode=teacher_forced --set train.loss=full_mse --set forward.pattern=nested_uniform
          --set train.lr=0.001 --set train.weight_decay=0.0 --set train.grad_clip=1.0 --set train.batch_size=64
          --set train.deterministic=true --set "eval.spd_noise_draws=[0,1,2]"
          --set "eval.budgets=[16,32,64,128]" --set "eval.heldout_budgets=[24,48,96]"
          --set "eval.extra_patterns=[independent_uniform]")
if [[ $MODE == smoke ]]; then
    DATA_SET=(--smoke)
    SAVE_SET=(--set "train.save_epochs=[1,2]")
else
    DATA_SET=(--no-smoke --set data.max_waveforms=8192 --set train.subset_seed=42 --set eval.subset_seed=42
              --set eval.max_test_waveforms=null --set train.max_batches_per_epoch=null)
    SAVE_SET=(--set "train.save_epochs=[5,10,20,30,50]")
fi
TRAIN_SET=(--train-only --set "train.epochs=$EPOCHS" "${SAVE_SET[@]}")
EVAL_DIRECT=(--set "eval.methods=[linear,pchip,direct]" --set eval.diagnostic_max_waveforms=null)
EVAL_PROG=(--set "eval.methods=[cold,refresh]" --set "eval.reverse_steps=[2,4,all]" --set "eval.nearest_path_nfe=[2]")
arm_set() {
    local E=model.input_encoding
    case "$1" in
        P0)   ARM_SET=(--set $E.mode=legacy) ;;
        S0)   ARM_SET=(--set $E.mode=positive_zero) ;;
        S1)   ARM_SET=(--set $E.mode=negative_constant --set $E.schedule=fixed --set $E.amplitude=1.0) ;;
        S2)   ARM_SET=(--set $E.mode=negative_noise --set $E.schedule=fixed --set $E.amplitude=1.0) ;;
        S3)   ARM_SET=(--set $E.mode=negative_noise --set $E.schedule=learned_power --set $E.amplitude=1.0
                       --set $E.alpha_min=0.25 --set $E.alpha_max=4.0 --set $E.alpha_init=1.0) ;;
        A01)  ARM_SET=(--set $E.mode=negative_noise --set $E.schedule=fixed --set $E.amplitude=0.1) ;;
        A025) ARM_SET=(--set $E.mode=negative_noise --set $E.schedule=fixed --set $E.amplitude=0.25) ;;
        F05)  ARM_SET=(--set $E.mode=negative_noise --set $E.schedule=fixed_power --set $E.alpha_fixed=0.5
                       --set $E.amplitude=1.0) ;;
        F2)   ARM_SET=(--set $E.mode=negative_noise --set $E.schedule=fixed_power --set $E.alpha_fixed=2.0
                       --set $E.amplitude=1.0) ;;
        L10)  ARM_SET=(--set $E.mode=negative_noise --set $E.schedule=learned_power --set $E.amplitude=1.0
                       --set $E.alpha_min=0.25 --set $E.alpha_max=4.0 --set $E.alpha_init=1.0) ;;
        *) echo "unknown arm $1" >&2; return 1 ;;
    esac
    # schedule_lr is training-only; the checkpoint evaluation does not need it
    if [[ "$1" == L10 && "${2:-train}" == train ]]; then ARM_SET+=(--set train.schedule_lr=0.01); fi
    return 0
}
TRAIN_RUNS=()   # ARM=run_dir for the validation summary / lock
train_arms() {
    local arm rid
    for arm in "$@"; do
        arm_set "$arm" train
        rid="${SUITE_ID}_train_${arm}"
        run_logged "train_${arm}" "${PY[@]}" "$RUNNER" "${BASE_SET[@]}" "${DATA_SET[@]}" "${TRAIN_SET[@]}" \
            "${ARM_SET[@]}" --set "run.tag=spdx_${arm}" --run-id "$rid"
        printf '%s\ttrain\t%s\n' "$arm" "results/progressive/$rid" >> "$SUITE/runs_manifest.tsv"
        TRAIN_RUNS+=(--run "$arm=results/progressive/$rid")
    done
}
add_suite_runs() {   # train runs recorded by another suite
    local dir arm kind path
    dir="$(suite_dir "$1")"
    while IFS=$'\t' read -r arm kind path; do
        if [[ "$kind" == train ]]; then TRAIN_RUNS+=(--run "$arm=$path"); fi
    done < <(tail -n +2 "$dir/runs_manifest.tsv")
}
references() {
    REF_SET=()
    local arm d
    for arm in P0 S0 S1 S2 S3; do
        d="results/progressive/${REFERENCE_SUITE}_pilot_${arm}"
        if [[ -f "$d/train_history.json" ]]; then REF_SET+=(--reference "$arm=$d"); fi
    done
}
evaluate_manifest() {   # $1 = manifest path
    local man="$1" arm ck rid
    local EVAL_RUNS=() PROG_RUNS=()
    while IFS=$'\t' read -r arm ck; do
        arm_set "$arm" eval
        rid="${SUITE_ID}_eval_${arm}"
        run_logged "eval_${arm}" "${PY[@]}" "$RUNNER" "${BASE_SET[@]}" "${DATA_SET[@]}" "${EVAL_DIRECT[@]}" \
            "${ARM_SET[@]}" --set "run.tag=spdx_eval_${arm}" --run-id "$rid" --checkpoint "$ck"
        printf '%s\teval\t%s\n' "$arm" "results/progressive/$rid" >> "$SUITE/runs_manifest.tsv"
        EVAL_RUNS+=(--eval "$arm=results/progressive/$rid")
    done < <("${PY[@]}" -c 'import json,sys; m=json.load(open(sys.argv[1]))
for a,e in m["arms"].items(): print(a, e["best_checkpoint"], sep="\t")' "$man")
    while IFS=$'\t' read -r arm ck; do
        [[ -n "$arm" ]] || continue
        arm_set "$arm" eval
        rid="${SUITE_ID}_prog_${arm}"
        run_logged "prog_${arm}" "${PY[@]}" "$RUNNER" "${BASE_SET[@]}" "${DATA_SET[@]}" "${EVAL_PROG[@]}" \
            "${ARM_SET[@]}" --set "run.tag=spdx_prog_${arm}" --run-id "$rid" --checkpoint "$ck"
        printf '%s\tprog\t%s\n' "$arm" "results/progressive/$rid" >> "$SUITE/runs_manifest.tsv"
        PROG_RUNS+=(--prog "$arm=results/progressive/$rid")
    done < <("${PY[@]}" -c 'import json,sys; m=json.load(open(sys.argv[1])); p=m.get("progressive") or {}
for a in p.get("arms", []): print(a, m["arms"][a]["best_checkpoint"], sep="\t")' "$man")
    run_logged eval_summary "${PY[@]}" "$SUMMARIZER" evaluate --out "$SUITE/eval_summary" --mode "$MODE" \
        --manifest "$man" "${EVAL_RUNS[@]}" "${PROG_RUNS[@]}"
}
run_tests() {
    run_logged test_v01 "${PY[@]}" tests/test_progressive.py
    run_logged test_v02 "${PY[@]}" tests/test_progressive_v02.py
    run_logged test_v03 "${PY[@]}" tests/test_progressive_v03.py
    run_logged test_v04 "${PY[@]}" tests/test_progressive_v04.py
    run_logged test_v041 "${PY[@]}" tests/test_progressive_v041.py
}

# ---- stages ----------------------------------------------------------------------------------
case "$STAGE" in
    smoke)
        run_tests
        train_arms "${CORE_ARMS[@]}" F05 F2 L10
        run_logged train_summary "${PY[@]}" "$SUMMARIZER" train --out "$SUITE/train_summary" --mode smoke \
            --epochs "$EPOCHS" "${TRAIN_RUNS[@]}"
        run_logged lock "${PY[@]}" "$SUMMARIZER" lock --out "$SUITE" --progressive --source-hash "$SOURCE_HASH" \
            "${TRAIN_RUNS[@]}"
        evaluate_manifest "$SUITE/selection_manifest.json"
        ;;
    core)
        run_tests
        train_arms "${CORE_ARMS[@]}"
        references
        run_logged train_summary "${PY[@]}" "$SUMMARIZER" train --out "$SUITE/train_summary" --mode pilot \
            --epochs "$EPOCHS" "${TRAIN_RUNS[@]}" "${REF_SET[@]}"
        ;;
    fixed-alpha|schedule-lr)
        run_tests
        if [[ $STAGE == fixed-alpha ]]; then train_arms F05 F2; else train_arms L10; fi
        add_suite_runs "$BASE"
        references
        run_logged train_summary "${PY[@]}" "$SUMMARIZER" train --out "$SUITE/train_summary" --mode pilot \
            --epochs "$EPOCHS" "${TRAIN_RUNS[@]}" "${REF_SET[@]}"
        ;;
    evaluate)
        add_suite_runs "$BASE"
        for s in "${INCLUDE[@]}"; do add_suite_runs "$s"; done
        LOCK_SET=(--source-hash "$SOURCE_HASH")
        if [[ $PROGRESSIVE == 1 ]]; then LOCK_SET+=(--progressive); fi
        run_logged lock "${PY[@]}" "$SUMMARIZER" lock --out "$SUITE" "${LOCK_SET[@]}" "${TRAIN_RUNS[@]}"
        evaluate_manifest "$SUITE/selection_manifest.json"
        ;;
esac
CURRENT='complete'
