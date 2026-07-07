#!/usr/bin/env bash
# Build + run all RTL testbenches. Usage:
#   ./run_tests.sh          # synthetic random vectors
#   ./run_tests.sh --real   # validate the deployed proto_rom.hex / test_samples.hex (../)
set -u
cd "$(dirname "$0")"
export PATH="$HOME/scoop/apps/iverilog/current/bin:$PATH"

MODE="${1:-}"
echo "=== generating vectors (${MODE:-synth}) ==="
python gen_vectors.py $MODE || exit 2

fail=0
run() {  # name  tb  sources...
    local name="$1"; shift
    local tb="$1";   shift
    echo; echo "=== $name ==="
    iverilog -g2012 -o "${tb%.v}.vvp" "$tb" "$@" || { echo "COMPILE FAIL"; fail=1; return; }
    out="$(vvp "${tb%.v}.vvp")"
    echo "$out" | grep -E '^(PASS|FAIL|  MISMATCH|TIMEOUT)'
    echo "$out" | grep -q '^PASS' || fail=1
}

run "uart loopback"   tb_uart.v ../rtl/uart_tx.v ../rtl/uart_rx.v
run "knn core"        tb_knn.v  ../rtl/knn_classifier.v
run "top (UART chain)" tb_top.v ../rtl/top.v ../rtl/knn_classifier.v ../rtl/uart_rx.v ../rtl/uart_tx.v ../rtl/lcd_ctrl.v

echo
if [ $fail -eq 0 ]; then echo "ALL TESTS PASSED"; else echo "SOME TESTS FAILED"; fi
exit $fail
