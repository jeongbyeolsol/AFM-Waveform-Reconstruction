#!/usr/bin/env bash
# v0.3 first NHF experiment: reuse the repository's reviewed suite, not a second implementation.
# Usage: bash scripts/run_progressive_multistep_pilot.sh [--smoke-only|--pilot-only]
# Default: smoke all four arms, then pilot all four arms, using P and nearest 2-NFE.
set -Eeuo pipefail
ROOT="$(git -C "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" rev-parse --show-toplevel)"
cd "$ROOT"
MODE="${1:-both}"
case "$MODE" in both|--smoke-only|--pilot-only) ;; *) echo 'Usage: [--smoke-only|--pilot-only]' >&2; exit 2;; esac
(( $# <= 1 )) || exit 2
SUITE_SCRIPT=scripts/run_progressive_multistep.sh
[[ -f "$SUITE_SCRIPT" ]] || { echo "Missing $SUITE_SCRIPT; update the repository." >&2; exit 1; }
mkdir -p logs results/progressive_multistep
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
ARMS=(P0 U-F U-M D-M)
# Terminal keeps the live tqdm bars (fd 3); the saved log is cleaned of bar redraws.
STRIP=experiments/strip_tqdm_log.sh
[[ -f "$STRIP" ]] || { echo "Missing $STRIP; update the repository." >&2; exit 1; }
exec 3>&1
HEAD_SHA="$(git rev-parse HEAD)"
run_suite() {
    local stage="$1"; shift
    local log="logs/progressive_multistep_${STAMP}_${stage}.log" suite dest
    [[ "$(git rev-parse HEAD)" == "$HEAD_SHA" ]] || { echo 'HEAD changed between suites.' >&2; return 1; }
    bash "$SUITE_SCRIPT" "$@" --model P --nfe 2 "${ARMS[@]}" 2>&1 | tee >(cat >&3) | bash "$STRIP" > "$log"
    # The reviewed suite prints this exact completion marker after successful summary creation.
    suite="$(sed -n 's/^Completed\. Suite records: //p' "$log" | tail -n 1)"
    [[ -n "$suite" && -d "$suite/summary" ]] || { echo 'Suite summary not found; inspect log.' >&2; return 1; }
    suite="$(realpath "$suite")"
    case "$suite" in "$ROOT"/runs/progressive_multistep/*) ;; *) echo "Unexpected suite path: $suite" >&2; return 1;; esac
    # Fail before a subsequent pilot if protocol checks did not pass.
    conda run --no-capture-output -n "${MICROSCOPY_ENV:-microscopy}" python - "$suite/summary/checks.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding='utf-8') as f:
    c = json.load(f)
keys = ('split_hash_equal', 'test_subset_hash_equal', 'validation_subset_hash_equal',
        'init_param_hash_equal', 'batch_order_equal_every_epoch', 'unroll_paths_equal',
        'unroll_settings_equal_except_supervision_detach')
assert set(c['unrolled_arms']) == {'U-F', 'U-M', 'D-M'}, c['unrolled_arms']
assert all(c.get(k) is True for k in keys), c
assert c['unroll_cost_equal'] and all(v is True for v in c['unroll_cost_equal'].values()), c
print('All suite protocol checks passed.')
PY
    # runs/ is gitignored; copy small reproducibility records and aggregate results to a tracked location.
    dest="$ROOT/results/progressive_multistep/$(basename "$suite")"
    [[ ! -e "$dest" ]] || { echo "Refusing to overwrite $dest" >&2; return 1; }
    mkdir "$dest"
    cp -a "$suite/summary" "$dest/summary"
    for f in suite_info.txt commands.sh completed.tsv progressive.yaml sha256sums.txt git_status_before.txt git_status_after.txt source_changes.patch run_progressive_multistep.sh; do
        cp "$suite/$f" "$dest/$f"
    done
    printf 'suite_records=%s\ncombined_log=%s\n' "$suite" "$log" > "$dest/local_records.txt"
    echo "Git-trackable summary: $dest"
}
if [[ "$MODE" != --pilot-only ]]; then run_suite smoke --smoke; fi
if [[ "$MODE" != --smoke-only ]]; then run_suite pilot; fi
