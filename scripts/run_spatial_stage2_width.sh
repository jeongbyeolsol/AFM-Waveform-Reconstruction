#!/usr/bin/env bash
# Spatial Stage 2 width extension (Research Log 10-1): P-W256, S16-W256, MS-W256 (hidden 256),
# 300 epochs on the Stage 2 data contract / plan; width-128 results reused. No test evaluation.
# Usage (one mode is required; there is no default run):
#   bash scripts/run_spatial_stage2_width.sh --smoke [--skip-tests]
#        tests -> smoke A (real NHF subset 64/32 XY, 3 epochs) -> smoke B (stopped after epoch 2, resumed)
#        -> compare A vs B (identical weights / AdamW / history / metrics). A is the gate.
#   bash scripts/run_spatial_stage2_width.sh --pilot --stage prepare [--skip-tests]
#        full-size data preparation only (all centers, contracts, plan, init); no training;
#        the run is left 'prepared' (exit 0) and is continued with --resume
#   bash scripts/run_spatial_stage2_width.sh --pilot --resume results/spatial/stage2_width/<prepared_or_pilot_run_id>
#        --gate results/spatial/stage2_width/<smoke_run_id> [--skip-tests] [--arms ID,ID]
#        verified gate -> train (resumes every unfinished arm from its last full checkpoint) -> report
#   bash scripts/run_spatial_stage2_width.sh --pilot [--gate <smoke_run_dir>]     (new run: prepare + train + report;
#        without --gate a new smoke gate runs first)
# --skip-tests: allowed only if a previous Stage 2 width suite with the IDENTICAL source / config hash passed all
#               test suites (checked here; otherwise exit 2). It never skips the gate or runtime invariants.
# Gate = complete smoke + all_invariants_pass + same code sha / base config / parent identity (not git HEAD).
# Success = exit code 0 + checks.json all_invariants_pass=true + status=complete (prepare: status=prepared).
# Outputs: results/spatial/stage2_width/<run_id>/, runs/spatial/stage2_width/<run_id>/ (checkpoints, arrays; gitignored),
#          runs/spatial/suites/<suite_id>/ (launcher logs). Nothing is committed or pushed.
set -Eeuo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
ROOT="$(git -C "$(dirname "$SCRIPT_PATH")" rev-parse --show-toplevel)"
cd "$ROOT"

ENV_NAME="${MICROSCOPY_ENV:-microscopy}"
CONFIG="configs/spatial_stage2_width.yaml"
RUNNER="experiments/spatial_stage2_width.py"
OUTROOT="results/spatial/stage2_width"
MODE=""
STAGE="all"
RESUME=""
GATE=""
ARMS=""
SKIP_TESTS=0
while (( $# )); do
    case "$1" in
        --smoke) [[ -z "$MODE" ]] || { echo "choose exactly one of --smoke / --pilot" >&2; exit 2; }; MODE=smoke ;;
        --pilot) [[ -z "$MODE" ]] || { echo "choose exactly one of --smoke / --pilot" >&2; exit 2; }; MODE=pilot ;;
        --stage) shift; STAGE="${1:-}" ;;
        --resume) shift; RESUME="${1:-}" ;;
        --gate) shift; GATE="${1:-}" ;;
        --arms) shift; ARMS="${1:-}" ;;
        --skip-tests) SKIP_TESTS=1 ;;
        -h|--help) sed -n '2,24p' "$SCRIPT_PATH"; exit 0 ;;
        *) echo "Unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
[[ -n "$MODE" ]] || { echo "choose --smoke or --pilot (see --help)" >&2; exit 2; }
case "$STAGE" in all|prepare) ;; *) echo "--stage must be all|prepare (train / report run via --resume)" >&2; exit 2 ;; esac
if [[ $MODE == smoke && ( $STAGE != all || -n $RESUME || -n $GATE || -n $ARMS ) ]]; then
    echo "--smoke runs the whole smoke protocol; --stage/--resume/--gate/--arms are pilot options" >&2; exit 2
fi
if [[ $STAGE == prepare && ( -n $RESUME || -n $GATE || -n $ARMS ) ]]; then
    echo "--stage prepare starts a new run (no --resume / --gate / --arms; no training -> no gate needed)" >&2; exit 2
fi
if [[ -n $RESUME ]]; then
    RESUME="$(realpath "$RESUME")"
    [[ -f "$RESUME/run_state.json" ]] || { echo "not a Stage 2 width run dir: $RESUME" >&2; exit 2; }
    [[ -n $GATE ]] || { echo "--resume trains: give --gate <smoke_run_dir> (verified before any training)" >&2; exit 2; }
fi
if [[ -n $GATE ]]; then
    GATE="$(realpath "$GATE")"
    [[ -f "$GATE/run_state.json" ]] || { echo "not a Stage 2 width run dir: $GATE" >&2; exit 2; }
fi
command -v conda >/dev/null || { echo 'conda not found; initialize your conda shell.' >&2; exit 1; }

TESTS=(tests/test_spatial_stage2_width.py tests/test_spatial_stage2.py tests/test_spatial_stage1_extension.py tests/test_spatial_stage1.py
       tests/test_spatial_stage05.py tests/test_spatial_stage0.py tests/test_progressive.py tests/test_progressive_v02.py
       tests/test_progressive_v03.py tests/test_progressive_v04.py tests/test_progressive_v041.py)
SOURCE_PATHS=(src/spatial src/progressive "$RUNNER" experiments/spatial_stage2.py configs/spatial_stage2.yaml experiments/spatial_stage1_extension.py experiments/spatial_stage1.py
              "$CONFIG" configs/spatial_stage1_extension.yaml configs/spatial_stage1.yaml configs/spatial.yaml
              configs/spatial_stage05.yaml configs/progressive.yaml scripts/run_spatial_stage2_width.sh "${TESTS[@]}")
for f in "${SOURCE_PATHS[@]}"; do [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 1; }; done
PY=(conda run --no-capture-output -n "$ENV_NAME" python)

source_hash() {
    find "${SOURCE_PATHS[@]}" -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \) \
        -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
SOURCE_HASH="$(source_hash)"
CONFIG_HASH="$(sha256sum "$CONFIG" | cut -d' ' -f1)"
HEAD_SHA="$(git rev-parse HEAD)"

# --skip-tests only with an earlier passing test record of the identical source / config
TESTS_PASSED_BY=""
if [[ $SKIP_TESTS == 1 ]]; then
    TESTS_PASSED_BY="$(grep -lx "$SOURCE_HASH" "$ROOT"/runs/spatial/suites/*_stage2w_*/tests_passed.txt 2>/dev/null | head -1 || true)"
    if [[ -z $TESTS_PASSED_BY ]]; then
        echo "--skip-tests refused: no earlier Stage 2 width suite passed the tests with source hash $SOURCE_HASH (run without --skip-tests)" >&2
        exit 2
    fi
fi

SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_stage2w_${MODE}_$$"
SUITE="$ROOT/runs/spatial/suites/$SUITE_ID"
[[ -e "$SUITE" ]] && { echo "Suite id exists: $SUITE_ID" >&2; exit 1; }
mkdir -p "$SUITE"
cp "$CONFIG" "$SUITE/spatial_stage2_width.yaml"
cp "$SCRIPT_PATH" "$SUITE/run_spatial_stage2_width.sh"
tar --exclude='__pycache__' -czf "$SUITE/source_snapshot.tar.gz" "${SOURCE_PATHS[@]}"
git status --porcelain=v1 > "$SUITE/git_status_before.txt"
git diff --binary HEAD -- "${SOURCE_PATHS[@]}" > "$SUITE/source_changes.patch"
git ls-files --others --exclude-standard -- "${SOURCE_PATHS[@]}" > "$SUITE/untracked_sources.txt"
{
    printf 'suite_id=%s\nmode=%s\nstage=%s\nresume=%s\ngate=%s\narms=%s\nskip_tests=%s\ntests_passed_by=%s\nstarted_utc=%s\n' \
        "$SUITE_ID" "$MODE" "$STAGE" "${RESUME:-none}" "${GATE:-none}" "${ARMS:-all}" "$SKIP_TESTS" \
        "${TESTS_PASSED_BY:-this suite}" "$(date -u +%FT%TZ)"
    printf 'git_commit=%s\ngit_branch=%s\nconda_env=%s\n' "$HEAD_SHA" "$(git branch --show-current)" "$ENV_NAME"
    printf 'source_content_sha256=%s\nconfig_sha256=%s\nworktree_dirty=%s\n' "$SOURCE_HASH" "$CONFIG_HASH" \
        "$([[ -s "$SUITE/git_status_before.txt" ]] && echo yes || echo no)"
} > "$SUITE/suite_info.txt"
[[ -s "$SUITE/git_status_before.txt" ]] && echo 'WARNING: worktree is dirty; source_snapshot.tar.gz records the exact files.' >&2
printf '#!/usr/bin/env bash\n# Run from the repository root (source: source_snapshot.tar.gz / git_commit).\nset -Eeuo pipefail\n' > "$SUITE/commands.sh"
printf 'stage\tcompleted_utc\n' > "$SUITE/completed.tsv"
printf 'role\trun_id\trun_dir\n' > "$SUITE/runs.tsv"

CURRENT='setup'
RUN_DIRS=()
publish() {   # launcher records -> <run_dir>/launcher/<suite_id>/ (never overwrites the runner's own files)
    local d
    for d in "${RUN_DIRS[@]}"; do
        [[ -d "$d" ]] || continue
        mkdir -p "$d/launcher/$SUITE_ID"
        cp "$SUITE/suite_info.txt" "$SUITE/commands.sh" "$SUITE/completed.tsv" "$SUITE/runs.tsv" "$d/launcher/$SUITE_ID/" || true
    done
    return 0
}
finish() {
    local rc=$?
    printf 'finished_utc=%s\nexit_code=%s\nlast_stage=%s\n' "$(date -u +%FT%TZ)" "$rc" "$CURRENT" >> "$SUITE/suite_info.txt"
    git status --porcelain=v1 > "$SUITE/git_status_after.txt" || true
    publish || true
    if (( rc == 0 )); then echo "Completed ($MODE, stage=$STAGE). Suite: $SUITE"; printf '  run: %s\n' "${RUN_DIRS[@]}"
    else echo "Failed at $CURRENT (exit $rc). Inspect $SUITE" >&2; fi
}
trap finish EXIT
check_source() {   # source content (not HEAD: committing / pushing results must not invalidate a suite)
    if [[ "$(source_hash)" != "$SOURCE_HASH" ]]; then
        echo 'Stage 2 width / spatial / progressive source or config changed during the suite; stop to avoid mixing versions.' >&2
        return 1
    fi
}
run_logged() {
    local label="$1"; shift
    CURRENT="$label"
    check_source
    { printf '# %s | %s\n' "$label" "$(date -u +%FT%TZ)"; printf '%q ' "$@"; printf '\n'; } >> "$SUITE/commands.sh"
    echo "=== $label ==="
    "$@" </dev/null 2>&1 | tee "$SUITE/$label.log"
    check_source
    printf '%s\t%s\n' "$label" "$(date -u +%FT%TZ)" >> "$SUITE/completed.tsv"
}
check_pass() {   # check_pass <run_dir>: all_invariants_pass=true and status=complete
    "${PY[@]}" -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get('all_invariants_pass') is True and c.get('status')=='complete' else 1)" \
        "$1/checks.json" || { echo "not (all_invariants_pass=true and status=complete): $1" >&2; return 1; }
}
check_prepared() {   # check_prepared <run_dir>: status=prepared and every prepare check true
    "${PY[@]}" -c "import json,sys; d=sys.argv[1]; s=json.load(open(d+'/run_state.json')); c=json.load(open(d+'/data/prepare_checks.json')); bad=[k for k,v in c.items() if v is not True]; print('run status:', s['status'], '| prepare checks failing:', bad); sys.exit(0 if s['status']=='prepared' and not bad else 1)" \
        "$1" || { echo "prepare did not pass: $1" >&2; return 1; }
}
show_status() {
    "${PY[@]}" -c "import json,sys; s=json.load(open(sys.argv[1])); print('run status:', s['status'], '| done:', sorted(s['arms_done']), '| progress:', s.get('arms_progress'), '| failed:', s['arms_failed']); sys.exit(1 if s['status']=='failed' else 0)" \
        "$1/run_state.json"
}
s2() {   # s2 <label> <role> <mode> <run_id|-> [extra runner args...]   (- = the --resume dir)
    local label="$1" role="$2" mode="$3" rid="$4"; shift 4
    local dir args=(--config "$SUITE/spatial_stage2_width.yaml" --mode "$mode")
    if [[ $rid == - ]]; then dir="$RESUME"; rid="$(basename "$RESUME")"; else dir="$ROOT/$OUTROOT/$rid"; args+=(--run-id "$rid"); fi
    [[ " ${RUN_DIRS[*]} " == *" $dir "* ]] || RUN_DIRS+=("$dir")
    printf '%s\t%s\t%s\n' "$role" "$rid" "${dir#"$ROOT"/}" >> "$SUITE/runs.tsv"
    run_logged "$label" "${PY[@]}" "$RUNNER" "${args[@]}" "$@"
}
verify_gate() {
    [[ " ${RUN_DIRS[*]} " == *" $1 "* ]] || RUN_DIRS+=("$1")
    printf '%s\t%s\t%s\n' gate_verified "$(basename "$1")" "${1#"$ROOT"/}" >> "$SUITE/runs.tsv"
    run_logged verify_gate "${PY[@]}" "$RUNNER" --config "$SUITE/spatial_stage2_width.yaml" --verify-gate "$1"
}
smoke_gate() {
    s2 smoke_gate smoke_gate smoke "${SUITE_ID}_smokegate"
    check_pass "$ROOT/$OUTROOT/${SUITE_ID}_smokegate"
    verify_gate "$ROOT/$OUTROOT/${SUITE_ID}_smokegate"
}
ARMS_ARGS=()
[[ -n $ARMS ]] && ARMS_ARGS=(--arms "$ARMS")

# ---- preflight -----------------------------------------------------------------------------
if [[ $SKIP_TESTS == 0 ]]; then
    for t in "${TESTS[@]}"; do
        run_logged "$(basename "$t" .py)" "${PY[@]}" "$t"
    done
    printf '%s\n' "$SOURCE_HASH" > "$SUITE/tests_passed.txt"
else
    echo "--skip-tests: identical source / config passed the tests in $(dirname "$TESTS_PASSED_BY")" >&2
fi

# ---- runs ----------------------------------------------------------------------------------
if [[ $MODE == smoke ]]; then
    A="${SUITE_ID}"
    B="${SUITE_ID}_resume"
    s2 smoke smoke smoke "$A"
    check_pass "$ROOT/$OUTROOT/$A"
    s2 smoke_interrupt smoke_resume_check smoke "$B" --stop-after-epoch 2
    show_status "$ROOT/$OUTROOT/$B"
    RESUME="$ROOT/$OUTROOT/$B"
    s2 smoke_resume smoke_resume_check smoke - --resume "$RESUME"
    check_pass "$RESUME"
    run_logged compare_resume "${PY[@]}" "$RUNNER" --compare-runs "$ROOT/$OUTROOT/$A" "$RESUME"
    verify_gate "$ROOT/$OUTROOT/$A"
    echo "Smoke gate: $OUTROOT/$A"
    echo "Next (full-size prepare, no training):"
    echo "  bash scripts/run_spatial_stage2_width.sh --pilot --stage prepare --skip-tests"
elif [[ $STAGE == prepare ]]; then
    s2 pilot_prepare pilot_prepared pilot "${SUITE_ID}" --stage prepare
    check_prepared "$ROOT/$OUTROOT/${SUITE_ID}"
    echo "Prepared: $OUTROOT/${SUITE_ID}"
    echo "Pilot (user-run):"
    echo "  bash scripts/run_spatial_stage2_width.sh --pilot --resume $OUTROOT/${SUITE_ID} --gate <smoke_run_dir> --skip-tests"
elif [[ -z $RESUME ]]; then
    if [[ -n $GATE ]]; then verify_gate "$GATE"; else smoke_gate; fi
    s2 pilot pilot pilot "${SUITE_ID}" "${ARMS_ARGS[@]}"
    if [[ -z $ARMS ]]; then check_pass "$ROOT/$OUTROOT/${SUITE_ID}"; else show_status "$ROOT/$OUTROOT/${SUITE_ID}"; fi
else
    verify_gate "$GATE"
    s2 pilot_resume pilot_resume pilot - --resume "$RESUME" "${ARMS_ARGS[@]}"
    show_status "$RESUME"
    if [[ -z $ARMS ]]; then check_pass "$RESUME"; fi
fi
CURRENT='done'
