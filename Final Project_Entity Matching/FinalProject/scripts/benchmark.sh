#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PROFILE=${1:-standard}
OUT=${2:-results}
if [[ "$PROFILE" != quick && "$PROFILE" != standard && "$PROFILE" != full ]]; then echo 'Usage: scripts/benchmark.sh [quick|standard|full] [new-output-dir]'; exit 2; fi
if [[ -e "$OUT/benchmark.csv" ]]; then echo "Output already exists: $OUT/benchmark.csv; choose a new output directory"; exit 2; fi
mkdir -p "$OUT"
exec > >(tee "$OUT/benchmark.log") 2>&1
trap 'echo "Benchmark failed at line $LINENO; partial results retained in $OUT"' ERR
{ date -u; uname -a; lscpu || true; free -h || true; nvcc --version; nvidia-smi; echo "Profile: $PROFILE"; echo "Git commit (if available):"; git rev-parse HEAD 2>/dev/null || true; echo "Build executable checksum:"; sha256sum bin/entity_match; } > "$OUT/environment.txt" 2>&1
./run.sh --self-test | tee "$OUT/self_test.txt"
case "$PROFILE" in
 quick) sizes=(100 316); reps=1; tuning=316; accuracy=200; blocking=300;;
 standard) sizes=(100 316 1000 2236); reps=3; tuning=1000; accuracy=500; blocking=1000;;
 full) sizes=(100 316 1000 2236 3162); reps=3; tuning=1000; accuracy=1000; blocking=2000;;
esac
run(){ echo "COMMAND: ./run.sh $* --out $OUT"; ./run.sh "$@" --out "$OUT"; }
# Use the same random seed, weights, record counts and candidates for comparisons.
for n in "${sizes[@]}"; do run --label scale --records "$n" --blocking exhaustive --repeats "$reps" --samples 0; done
for t in 64 128 256 512; do run --label block_size --records "$tuning" --blocking exhaustive --threads "$t" --repeats "$reps" --samples 0; done
# Incremental ablation; single stream initially; shared cache is the final change.
common=(--records "$tuning" --blocking exhaustive --mode optimized --repeats "$reps" --samples 0 --batch 65536)
run --label ablation_aos_pageable "${common[@]}" --layout aos --pinned 0 --streams 1 --shared 0
run --label ablation_soa_pageable "${common[@]}" --layout soa --pinned 0 --streams 1 --shared 0
run --label ablation_soa_pinned "${common[@]}" --layout soa --pinned 1 --streams 1 --shared 0
run --label ablation_two_streams "${common[@]}" --layout soa --pinned 1 --streams 2 --shared 0
run --label ablation_four_streams "${common[@]}" --layout soa --pinned 1 --streams 4 --shared 0
run --label ablation_shared "${common[@]}" --layout soa --pinned 1 --streams 2 --shared 1
# Accuracy experiment includes blocked-out true pairs in recall denominator.
for c in 0.10 0.35 0.65; do for t in 0.65 0.75 0.80 0.85 0.90; do run --label accuracy --records "$accuracy" --blocking union --corruption "$c" --threshold "$t" --mode optimized --samples 0; done; done
for b in exhaustive zip year union; do run --label blocking --records "$blocking" --blocking "$b" --corruption .50 --mode all --repeats "$reps" --samples 1 --export-matches 1; done
python3 scripts/plot_results.py "$OUT"
printf 'COMPLETE\n' > "$OUT/status.txt"
echo "BENCHMARK COMPLETE: $OUT"
