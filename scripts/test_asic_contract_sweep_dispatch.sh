#!/usr/bin/env bash
# Dispatch test for run_asic_contract_sweep_3gpu.sh.
#
# Runs the real driver against a stub group-runner and asserts that every
# (method, task) group in the queue is dispatched exactly once and spread over
# the lanes.  This catches the whole class of "the queue loop silently ended
# early" bugs -- including a child process eating the queue from stdin, which
# once made each lane run a single group and then exit cleanly.
#
# The driver under test is copied first, so this is safe to run while a real
# sweep is in flight.  Takes a couple of seconds and starts no containers.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIVER="${DRIVER_UNDER_TEST:-${HERE}/run_asic_contract_sweep_3gpu.sh}"
WORK="$(mktemp -d /home/cao/vla-jepa-runtime/tmp/asic_sweep_test.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

EXPECTED_GROUPS="${1:-20}"
LANES=3
EXPECT_SUITE="${EXPECT_SUITE:-libero_10}"
EXPECT_PCA="${EXPECT_PCA:-32}"
EXPECT_PRECISION="${EXPECT_PRECISION:-asic_bf8_bf16}"
SWEEP_ARGS="${SWEEP_ARGS:-}"

# Stub runner: records its arguments, and reads stdin the way the real runner's
# docker invocations do, so a driver that leaks the queue on stdin still fails.
cat > "$WORK/stub_runner.sh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
cat > /dev/null || true          # consume stdin exactly like a docker child would
method=""; task=""; suite=""; pca="-"; prec="-"; asic="no"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --method) method="$2"; shift 2 ;;
    --task-id) task="$2"; shift 2 ;;
    --task-suite) suite="$2"; shift 2 ;;
    --pca-dim) pca="$2"; shift 2 ;;
    --local-precision) prec="$2"; shift 2 ;;
    --asic-scales|--asic-tag|--asic-output-chunk) asic="yes"; shift 2 ;;
    *) shift ;;
  esac
done
printf '%s %s %s %s %s %s\n' "$method" "$task" "$suite" "$pca" "$prec" "$asic" >> "$STUB_RECORD"
STUB
chmod +x "$WORK/stub_runner.sh"

sed -e "s#^GROUP_RUNNER=.*#GROUP_RUNNER=\"$WORK/stub_runner.sh\"#" \
    -e "s#^LOG_ROOT=.*#LOG_ROOT=\"$WORK/logs\"#" \
    "$DRIVER" > "$WORK/driver_under_test.sh"

export STUB_RECORD="$WORK/dispatched.txt"
: > "$STUB_RECORD"

STUB_RECORD="$STUB_RECORD" bash "$WORK/driver_under_test.sh" \
  --asic-scales /persistent/asic_precision/does_not_matter/scales.json \
  --asic-tag dispatch_test --skips 0.6,0.8 --methods tmt_aux0,single \
  --gpus 0,1,2 $SWEEP_ARGS > "$WORK/driver.out" 2>&1 || {
    echo "FAIL: driver exited non-zero"; cat "$WORK/driver.out"; exit 1; }

dispatched="$(wc -l < "$STUB_RECORD")"
unique="$(sort -u "$STUB_RECORD" | wc -l)"
lanes_used="$(grep -c '^\[lane .\] start' "$WORK/logs/dispatch_test/driver.log" | cat)"
distinct_lanes="$(grep -o '^\[lane .\]' "$WORK/logs/dispatch_test/driver.log" | sort -u | wc -l)"

status=0
if [[ "$dispatched" -ne "$EXPECTED_GROUPS" ]]; then
  echo "FAIL: dispatched ${dispatched} groups, expected ${EXPECTED_GROUPS}"
  echo "      (a lane that stops after one group is the stdin-eaten-queue bug)"
  status=1
fi
if [[ "$unique" -ne "$EXPECTED_GROUPS" ]]; then
  echo "FAIL: ${unique} distinct groups dispatched, expected ${EXPECTED_GROUPS} (duplicates or gaps)"
  status=1
fi
if [[ "$distinct_lanes" -ne "$LANES" ]]; then
  echo "FAIL: work landed on ${distinct_lanes} lanes, expected ${LANES}"
  status=1
fi
if [[ "$lanes_used" -ne "$EXPECTED_GROUPS" ]]; then
  echo "FAIL: ${lanes_used} start lines, expected ${EXPECTED_GROUPS}"
  status=1
fi
wrong_suite="$(awk -v s="$EXPECT_SUITE" '$3!=s' "$STUB_RECORD" | wc -l)"
if [[ "$wrong_suite" -ne 0 ]]; then
  echo "FAIL: ${wrong_suite} groups did not receive --task-suite ${EXPECT_SUITE}"
  status=1
fi
wrong_prec="$(awk -v p="$EXPECT_PRECISION" '$5!=p' "$STUB_RECORD" | wc -l)"
if [[ "$wrong_prec" -ne 0 ]]; then
  echo "FAIL: ${wrong_prec} groups did not receive --local-precision ${EXPECT_PRECISION}"
  status=1
fi
want_asic="yes"; [[ "$EXPECT_PRECISION" == "reference" ]] && want_asic="no"
wrong_asic="$(awk -v a="$want_asic" '$6!=a' "$STUB_RECORD" | wc -l)"
if [[ "$wrong_asic" -ne 0 ]]; then
  echo "FAIL: ${wrong_asic} groups had the wrong --asic-* forwarding (wanted ${want_asic})"
  status=1
fi
wrong_pca="$(awk -v p="$EXPECT_PCA" '$1=="single" && $4!=p' "$STUB_RECORD" | wc -l)"
tmt_pca="$(awk '$1=="tmt_aux0" && $4!="-"' "$STUB_RECORD" | wc -l)"
if [[ "$wrong_pca" -ne 0 || "$tmt_pca" -ne 0 ]]; then
  echo "FAIL: --pca-dim forwarding wrong (single mismatches=${wrong_pca}, tmt received it=${tmt_pca})"
  status=1
fi

if [[ "$status" -eq 0 ]]; then
  echo "PASS: ${dispatched} groups dispatched exactly once across ${distinct_lanes} lanes (suite=${EXPECT_SUITE}, precision=${EXPECT_PRECISION}, single pca=${EXPECT_PCA}, tmt without --pca-dim)"
  awk '{print $1}' "$STUB_RECORD" | sort | uniq -c | sed 's/^/      /'
fi
exit "$status"
