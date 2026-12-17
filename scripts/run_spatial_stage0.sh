#!/usr/bin/env bash
# Spatial / SCSE v0.1 Stage 0: geometry -> split/patch -> sparse descriptors + oracle diagnostics -> train-fit /
# validation ridge probes -> shortlist. No neural network, no test evaluation, no parameter sweep.
# Usage (one mode is required; there is no default run):
#   bash scripts/run_spatial_stage0.sh --smoke   # preflight tests -> real-NHF smoke (32/16 XY groups) twice
#                                               #   -> rerun comparison (deterministic outputs must be identical)
#   bash scripts/run_spatial_stage0.sh --pilot   # preflight tests -> 1 real-NHF smoke (gate) -> pilot (1024/256)
# Options: --skip-tests  skip the regression/spatial test preflight (recorded in suite_info.txt; not recommended)
# Outputs: results/spatial/stage0/<run_id>/ (aggregates, figures, checks.json, suite_info.txt, commands.sh,
#          completed.tsv), runs/spatial/<run_id>/ (per-pair arrays, coefficients, logs; gitignored).
# Exit 0 only if every run reports all_invariants_pass=true. Nothing is committed or pushed.
set -Eeuo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
ROOT="$(git -C "$(dirname "$SCRIPT_PATH")" rev-parse --show-toplevel)"
cd "$ROOT"

ENV_NAME="${MICROSCOPY_ENV:-microscopy}"
CONFIG="configs/spatial.yaml"
RUNNER="experiments/spatial_stage0.py"
MODE=""
SKIP_TESTS=0
while (( $# )); do
    case "$1" in
        --smoke) [[ -z "$MODE" ]] || { echo "choose exactly one of --smoke / --pilot" >&2; exit 2; }; MODE=smoke ;;
        --pilot) [[ -z "$MODE" ]] || { echo "choose exactly one of --smoke / --pilot" >&2; exit 2; }; MODE=pilot ;;
        --skip-tests) SKIP_TESTS=1 ;;
        -h|--help) sed -n '2,12p' "$SCRIPT_PATH"; exit 0 ;;
        *) echo "Unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
[[ -n "$MODE" ]] || { echo "choose --smoke or --pilot (see --help)" >&2; exit 2; }
command -v conda >/dev/null || { echo 'conda not found; initialize your conda shell.' >&2; exit 1; }

TESTS=(tests/test_spatial_stage0.py tests/test_progressive.py tests/test_progressive_v02.py
       tests/test_progressive_v03.py tests/test_progressive_v04.py tests/test_progressive_v041.py)
SOURCE_PATHS=(src/spatial src/progressive "$RUNNER" "$CONFIG" configs/progressive.yaml scripts/run_spatial_stage0.sh
              "${TESTS[@]}")
for f in "${SOURCE_PATHS[@]}"; do [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 1; }; done
PY=(conda run --no-capture-output -n "$ENV_NAME" python)

source_hash() {
    find "${SOURCE_PATHS[@]}" -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \) \
        -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
SOURCE_HASH="$(source_hash)"
CONFIG_HASH="$(sha256sum "$CONFIG" | cut -d' ' -f1)"
HEAD_SHA="$(git rev-parse HEAD)"

SUITE_ID="$(date -u +%Y%m%dT%H%M%SZ)_stage0_${MODE}_$$"
SUITE="$ROOT/runs/spatial/suites/$SUITE_ID"       # launcher records (logs, tests); run dirs are listed in runs.tsv
[[ -e "$SUITE" ]] && { echo "Suite id exists: $SUITE_ID" >&2; exit 1; }
mkdir -p "$SUITE"
cp "$CONFIG" "$SUITE/spatial.yaml"
cp "$SCRIPT_PATH" "$SUITE/run_spatial_stage0.sh"
tar --exclude='__pycache__' -czf "$SUITE/source_snapshot.tar.gz" "${SOURCE_PATHS[@]}"
git status --porcelain=v1 > "$SUITE/git_status_before.txt"
git diff --binary HEAD -- "${SOURCE_PATHS[@]}" > "$SUITE/source_changes.patch"
git ls-files --others --exclude-standard -- "${SOURCE_PATHS[@]}" > "$SUITE/untracked_sources.txt"
{
    printf 'suite_id=%s\nmode=%s\nskip_tests=%s\nstarted_utc=%s\n' "$SUITE_ID" "$MODE" "$SKIP_TESTS" "$(date -u +%FT%TZ)"
    printf 'git_commit=%s\ngit_branch=%s\nconda_env=%s\n' "$HEAD_SHA" "$(git branch --show-current)" "$ENV_NAME"
    printf 'source_content_sha256=%s\nconfig_sha256=%s\nworktree_dirty=%s\n' "$SOURCE_HASH" "$CONFIG_HASH" \
        "$([[ -s "$SUITE/git_status_before.txt" ]] && echo yes || echo no)"
    printf 'policy=tests (spatial + progressive regression) -> %s\n' \
        "$([[ $MODE == smoke ]] && echo 'smoke run A, smoke run B, --compare-runs A B' || echo 'smoke gate run -> pilot run')"
} > "$SUITE/suite_info.txt"
[[ -s "$SUITE/git_status_before.txt" ]] && echo 'WARNING: worktree is dirty; source_snapshot.tar.gz records the exact files.' >&2
printf '#!/usr/bin/env bash\n# Run from the repository root (source: source_snapshot.tar.gz / git_commit).\nset -Eeuo pipefail\n' > "$SUITE/commands.sh"
printf 'stage\tcompleted_utc\n' > "$SUITE/completed.tsv"
printf 'role\trun_id\trun_dir\n' > "$SUITE/runs.tsv"

CURRENT='setup'
RUN_DIRS=()
publish() {   # suite_info / commands / completed into every run dir of this suite (results/spatial/stage0/<id>)
    local d
    for d in "${RUN_DIRS[@]}"; do
        [[ -d "$d" ]] || continue
        cp "$SUITE/suite_info.txt" "$SUITE/commands.sh" "$SUITE/completed.tsv" "$SUITE/runs.tsv" "$d/" || true
    done
    return 0
}
finish() {
    local rc=$?
    printf 'finished_utc=%s\nexit_code=%s\nlast_stage=%s\n' "$(date -u +%FT%TZ)" "$rc" "$CURRENT" >> "$SUITE/suite_info.txt"
    git status --porcelain=v1 > "$SUITE/git_status_after.txt" || true
    publish || true
    if (( rc == 0 )); then echo "Completed ($MODE). Suite: $SUITE"; printf '  run: %s\n' "${RUN_DIRS[@]}"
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
stage0() {   # stage0 <label> <role> <mode> <run_id>
    local label="$1" role="$2" mode="$3" rid="$4"
    RUN_DIRS+=("$ROOT/results/spatial/stage0/$rid")
    printf '%s\t%s\t%s\n' "$role" "$rid" "results/spatial/stage0/$rid" >> "$SUITE/runs.tsv"
    run_logged "$label" "${PY[@]}" "$RUNNER" --config "$SUITE/spatial.yaml" --mode "$mode" --source nhf --run-id "$rid"
    "${PY[@]}" -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c['all_invariants_pass'] is True else 1)" \
        "$ROOT/results/spatial/stage0/$rid/checks.json" || { echo "all_invariants_pass is not true: $rid" >&2; return 1; }
}

# ---- preflight -----------------------------------------------------------------------------
if [[ $SKIP_TESTS == 0 ]]; then
    for t in "${TESTS[@]}"; do
        run_logged "$(basename "$t" .py)" "${PY[@]}" "$t"
    done
else
    echo 'WARNING: --skip-tests: no regression preflight in this suite.' >&2
fi

# ---- runs ----------------------------------------------------------------------------------
if [[ $MODE == smoke ]]; then
    stage0 smoke_a smoke_a smoke "${SUITE_ID}_a"
    stage0 smoke_b smoke_b smoke "${SUITE_ID}_b"
    run_logged rerun_compare "${PY[@]}" "$RUNNER" --compare-runs \
        "results/spatial/stage0/${SUITE_ID}_a" "results/spatial/stage0/${SUITE_ID}_b"
else
    stage0 smoke_gate smoke_gate smoke "${SUITE_ID}_smokegate"
    stage0 pilot pilot pilot "${SUITE_ID}"
fi
CURRENT='done'
