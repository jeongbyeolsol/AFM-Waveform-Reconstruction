#!/usr/bin/env bash
# Spatial Stage 1: Naive Spatial Reconstruction (11 arms: center-only P, uniform / weighted-mean / concat
# stride contexts, random concat, capacity-matched widened P). No test evaluation, no multi-file run.
# Usage (one mode is required; there is no default run):
#   bash scripts/run_spatial_stage1.sh --smoke                    # tests -> real-NHF smoke (48/24 XY, 2 epochs, all arms)
#   bash scripts/run_spatial_stage1.sh --pilot                    # tests -> smoke gate -> full pilot (all stages)
#   bash scripts/run_spatial_stage1.sh --pilot --stage prepare    # tests -> new pilot run, data preparation only
#                                                                 #   (no training -> no smoke gate needed)
#   bash scripts/run_spatial_stage1.sh --pilot --resume results/spatial/stage1/<run_id> [--stage all|train|report]
#        [--arms SP-B0,SP-WMEAN-S1] [--gate results/spatial/stage1/<smoke_run_id>]
#                                                                 # resume: --gate verifies an earlier smoke of the
#                                                                 #   same code/config; otherwise a new smoke gate runs
# Options: --skip-tests  skip the preflight test suites (recorded in suite_info.txt; not recommended)
#          --arms        train only these arms in this invocation (status stays partial until all 11 are done)
# A resumed run is refused by the runner if the config, code hash or mode differ (exit 4).
# Outputs: results/spatial/stage1/<run_id>/ (tables, figures, checks.json, summary.md, completed.tsv,
#          launcher/<suite_id>/), runs/spatial/stage1/<run_id>/ (arrays, checkpoints; gitignored),
#          runs/spatial/suites/<suite_id>/ (launcher logs). Nothing is committed or pushed.
set -Eeuo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
ROOT="$(git -C "$(dirname "$SCRIPT_PATH")" rev-parse --show-toplevel)"
cd "$ROOT"

ENV_NAME="${MICROSCOPY_ENV:-microscopy}"
CONFIG="configs/spatial_stage1.yaml"
RUNNER="experiments/spatial_stage1.py"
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
        -h|--help) sed -n '2,19p' "$SCRIPT_PATH"; exit 0 ;;
        *) echo "Unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
[[ -n "$MODE" ]] || { echo "choose --smoke or --pilot (see --help)" >&2; exit 2; }
case "$STAGE" in all|prepare|train|report) ;; *) echo "--stage must be all|prepare|train|report" >&2; exit 2 ;; esac
if [[ $MODE == smoke && ( $STAGE != all || -n $RESUME || -n $GATE || -n $ARMS ) ]]; then
    echo "--smoke runs the whole pipeline; --stage/--resume/--gate/--arms are pilot options" >&2; exit 2
fi
if [[ ( $STAGE == train || $STAGE == report ) && -z $RESUME ]]; then
    echo "--stage $STAGE needs --resume <run_dir> (start with --stage prepare or --stage all)" >&2; exit 2
fi
if [[ $STAGE == prepare && ( -n $RESUME || -n $ARMS ) ]]; then
    echo "--stage prepare starts a new run (no --resume / --arms)" >&2; exit 2
fi
if [[ -n $GATE && -z $RESUME ]]; then
    echo "--gate is used with --resume only (a new pilot always runs its own smoke gate)" >&2; exit 2
fi
if [[ -n $RESUME ]]; then
    RESUME="$(realpath "$RESUME")"
    [[ -f "$RESUME/run_state.json" ]] || { echo "not a Stage 1 run dir: $RESUME" >&2; exit 2; }
fi
if [[ -n $GATE ]]; then
    GATE="$(realpath "$GATE")"
    [[ -f "$GATE/run_state.json" ]] || { echo "not a Stage 1 run dir: $GATE" >&2; exit 2; }
fi
command -v conda >/dev/null || { echo 'conda not found; initialize your conda shell.' >&2; exit 1; }

TESTS=(tests/test_spatial_stage1.py tests/test_spatial_stage05.py tests/test_spatial_stage0.py tests/test_progressive.py
       tests/test_progressive_v02.py tests/test_progressive_v03.py tests/test_progressive_v04.py
       tests/test_progressive_v041.py)
SOURCE_PATHS=(src/spatial src/progressive "$RUNNER" "$CONFIG" configs/spatial.yaml configs/spatial_stage05.yaml
              configs/progressive.yaml scripts/run_spatial_stage1.sh "${TESTS[@]}")
for f in "${SOURCE_PATHS[@]}"; do [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 1; }; done
PY=(conda run --no-capture-output -n "$ENV_NAME" python)

source_hash() {
    find "${SOURCE_PATHS[@]}" -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \) \
        -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
SOURCE_HASH="$(source_hash)"
CONFIG_HASH="$(sha256sum "$CONFIG" | cut -d' ' -f1)"
HEAD_SHA="$(git rev-parse HEAD)"

SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_stage1_${MODE}_$$"
SUITE="$ROOT/runs/spatial/suites/$SUITE_ID"
[[ -e "$SUITE" ]] && { echo "Suite id exists: $SUITE_ID" >&2; exit 1; }
mkdir -p "$SUITE"
cp "$CONFIG" "$SUITE/spatial_stage1.yaml"
cp "$SCRIPT_PATH" "$SUITE/run_spatial_stage1.sh"
tar --exclude='__pycache__' -czf "$SUITE/source_snapshot.tar.gz" "${SOURCE_PATHS[@]}"
git status --porcelain=v1 > "$SUITE/git_status_before.txt"
git diff --binary HEAD -- "${SOURCE_PATHS[@]}" > "$SUITE/source_changes.patch"
git ls-files --others --exclude-standard -- "${SOURCE_PATHS[@]}" > "$SUITE/untracked_sources.txt"
{
    printf 'suite_id=%s\nmode=%s\nstage=%s\nresume=%s\ngate=%s\narms=%s\nskip_tests=%s\nstarted_utc=%s\n' "$SUITE_ID" \
        "$MODE" "$STAGE" "${RESUME:-none}" "${GATE:-none}" "${ARMS:-all}" "$SKIP_TESTS" "$(date -u +%FT%TZ)"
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
check_source() {
    if [[ "$(git rev-parse HEAD)" != "$HEAD_SHA" || "$(source_hash)" != "$SOURCE_HASH" ]]; then
        echo 'Spatial/progressive source or HEAD changed during the suite; stop to avoid mixing versions.' >&2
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
check_pass() {   # check_pass <run_dir>: all_invariants_pass must be true
    "${PY[@]}" -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get('all_invariants_pass') is True else 1)" \
        "$1/checks.json" || { echo "all_invariants_pass is not true: $1" >&2; return 1; }
}
show_status() {   # show_status <run_dir>: print run_state status (partial runs are not failures)
    "${PY[@]}" -c "import json,sys; s=json.load(open(sys.argv[1])); print('run status:', s['status'], '| done:', sorted(s['arms_done']), '| failed:', s['arms_failed']); sys.exit(1 if s['status']=='failed' else 0)" \
        "$1/run_state.json"
}
stage1() {   # stage1 <label> <role> <mode> <run_id|-> [extra runner args...]
    local label="$1" role="$2" mode="$3" rid="$4"; shift 4
    local dir args=(--config "$SUITE/spatial_stage1.yaml" --mode "$mode")
    if [[ $rid == - ]]; then dir="$RESUME"; rid="$(basename "$RESUME")"; else dir="$ROOT/results/spatial/stage1/$rid"; args+=(--run-id "$rid"); fi
    RUN_DIRS+=("$dir")
    printf '%s\t%s\t%s\n' "$role" "$rid" "${dir#"$ROOT"/}" >> "$SUITE/runs.tsv"
    run_logged "$label" "${PY[@]}" "$RUNNER" "${args[@]}" "$@"
}
smoke_gate() {   # new smoke run of this exact code/config, then gate verification
    stage1 smoke_gate smoke_gate smoke "${SUITE_ID}_smokegate"
    check_pass "$ROOT/results/spatial/stage1/${SUITE_ID}_smokegate"
    run_logged verify_gate "${PY[@]}" "$RUNNER" --config "$SUITE/spatial_stage1.yaml" \
        --verify-gate "$ROOT/results/spatial/stage1/${SUITE_ID}_smokegate"
}
ARMS_ARGS=()
[[ -n $ARMS ]] && ARMS_ARGS=(--arms "$ARMS")

# ---- preflight -----------------------------------------------------------------------------
if [[ $SKIP_TESTS == 0 ]]; then
    for t in "${TESTS[@]}"; do
        run_logged "$(basename "$t" .py)" "${PY[@]}" "$t"
    done
else
    echo 'WARNING: --skip-tests: no test preflight in this suite.' >&2
fi

# ---- runs ----------------------------------------------------------------------------------
if [[ $MODE == smoke ]]; then
    stage1 smoke smoke smoke "${SUITE_ID}"
    check_pass "$ROOT/results/spatial/stage1/${SUITE_ID}"
elif [[ -z $RESUME && $STAGE == prepare ]]; then
    stage1 pilot_prepare pilot pilot "${SUITE_ID}" --stage prepare
    show_status "$ROOT/results/spatial/stage1/${SUITE_ID}"
    echo "Prepared. Inspect data/eligibility_summary.json, then continue:"
    echo "  bash scripts/run_spatial_stage1.sh --pilot --resume results/spatial/stage1/${SUITE_ID}"
elif [[ -z $RESUME ]]; then
    smoke_gate
    stage1 pilot_all pilot pilot "${SUITE_ID}" "${ARMS_ARGS[@]}"
    if [[ -z $ARMS ]]; then check_pass "$ROOT/results/spatial/stage1/${SUITE_ID}"
    else show_status "$ROOT/results/spatial/stage1/${SUITE_ID}"; fi
else
    if [[ -n $GATE ]]; then
        RUN_DIRS+=("$GATE")
        printf '%s\t%s\t%s\n' gate_verified "$(basename "$GATE")" "${GATE#"$ROOT"/}" >> "$SUITE/runs.tsv"
        run_logged verify_gate "${PY[@]}" "$RUNNER" --config "$SUITE/spatial_stage1.yaml" --verify-gate "$GATE"
    else
        smoke_gate
    fi
    stage1 "pilot_${STAGE}_resume" pilot_resume pilot - --stage "$STAGE" --resume "$RESUME" "${ARMS_ARGS[@]}"
    if [[ ( $STAGE == all || $STAGE == report ) && -z $ARMS ]]; then
        show_status "$RESUME"
        check_pass "$RESUME"          # every arm / milestone / invariant must pass -> otherwise nonzero exit
    else
        show_status "$RESUME"
    fi
fi
CURRENT='done'
