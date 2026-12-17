#!/usr/bin/env bash
# Remove tqdm progress-bar redraws from a captured log (stdin -> stdout), keep every other line.
# tqdm writes "\r<bar>" repeatedly on one line; log lines printed while a bar is active can
# follow a bar fragment. For each "\r"-separated segment: drop ANSI escapes, cut a leading bar
# fragment before a "HH:MM:SS LEVEL" log prefix, drop segments that are only a bar or blank.
# Usage: cmd 2>&1 | tee >(cat >&3) | bash experiments/strip_tqdm_log.sh > clean.log
#        bash experiments/strip_tqdm_log.sh < raw.log > clean.log
set -euo pipefail
LC_ALL=C exec awk '
{
    n = split($0, seg, "\r")
    for (i = 1; i <= n; i++) {
        s = seg[i]
        gsub(/\033\[[0-9;]*[A-Za-z]/, "", s)
        if (match(s, /[0-9][0-9]:[0-9][0-9]:[0-9][0-9] (DEBUG|INFO|WARNING|ERROR|CRITICAL) /)) {
            if (RSTART > 1 && substr(s, 1, RSTART - 1) ~ /\|.*\]$/) s = substr(s, RSTART)
        }
        if (s ~ /^[[:space:]]*$/) continue
        if (s ~ /[0-9]+%\|.*\| *[0-9?.]+[kMG]?\/[0-9?.]+[kMG]? \[/ && s !~ /[0-9][0-9]:[0-9][0-9]:[0-9][0-9] (DEBUG|INFO|WARNING|ERROR|CRITICAL) /) continue
        print s
        fflush()
    }
}'
