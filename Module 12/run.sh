#!/usr/bin/env bash
# Run the Adding Years HRV Engine (builds first if needed).
#
#   ./run.sh                 scenario suite: device list, every kernel variant in both
#                            launch modes (verified), a 1-year scale test, and the
#                            program-binary cache. Also saved to logs/run_<timestamp>.log
#   ./run.sh [options]       run hrv_engine once with your own options, e.g.
#                              ./run.sh --list
#                              ./run.sh --days 180 --variant all --mode both --verify --repeat 5
#                              ./run.sh --type cpu --variant vec16 --wg 128 --csv nights.csv
#                              ./run.sh --build-opts "-cl-fast-relaxed-math" --cache
#   ./run.sh --help          all program options
set -uo pipefail
cd "$(dirname "$0")"

if [ ! -x bin/hrv_engine ] || [ kernels/hrv.cl -nt bin/hrv.cl ] || \
   [ build.sh -nt bin/hrv_engine ] || \
   [ src/main.cpp -nt bin/hrv_engine ] || \
   [ src/cl_utils.cpp -nt bin/hrv_engine ] || \
   [ src/hrv_model.cpp -nt bin/hrv_engine ] || \
   [ src/cl_utils.hpp -nt bin/hrv_engine ] || \
   [ src/hrv_model.hpp -nt bin/hrv_engine ]; then
    echo "==> Building first..."
    bash ./build.sh || exit 1
fi

# With arguments: a single run with exactly those options
if [ "$#" -gt 0 ]; then
    exec ./bin/hrv_engine "$@"
fi

mkdir -p logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="logs/run_$STAMP.log"

scenario() {
    printf '\n=== %s ===\n$ hrv_engine %s\n' "$1" "${*:2}"
    ./bin/hrv_engine "${@:2}" || { echo "!!! scenario exited with status $?"; return 1; }
}

{
    rc=0
    echo "Adding Years HRV Engine — scenario suite"
    echo "Date: $(date)"
    echo "Host: $(uname -a)"

    scenario "Scenario 1: OpenCL platforms and devices" \
        --list || rc=1

    scenario "Scenario 2: all kernel variants x both launch modes, verified (90 nights)" \
        --variant all --mode both --verify --repeat 5 --verbose \
        --csv "logs/nights_$STAMP.csv" --trace "logs/traces_$STAMP.csv" || rc=1

    scenario "Scenario 3: one year of nights, batched launches" \
        --days 365 --variant vec4,vec16,half4 --mode batched --verify --repeat 3 --show 0 || rc=1

    scenario "Scenario 4: stricter thresholds and a 14-night baseline, same data" \
        --window 14 --z-strain -1.5 --hr-strain 4 --verify --show 7 || rc=1

    rm -rf bin/cache
    scenario "Scenario 5a: program binary cache, first run compiles and saves the binary" \
        --days 30 --cache --show 0 || rc=1
    scenario "Scenario 5b: program binary cache, second run loads it (clCreateProgramWithBinary)" \
        --days 30 --cache --show 0 || rc=1

    echo
    [ "$rc" -eq 0 ] && echo "All scenarios succeeded." || echo "Some scenarios FAILED."
    exit "$rc"
} 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
echo "(log saved to $LOG)"
exit "$status"
