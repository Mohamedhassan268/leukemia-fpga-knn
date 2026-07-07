# RTL test harness (`luke/sim/`)

Functional verification of the deployed FPGA design with [Icarus Verilog](http://iverilog.icarus.com/).
Every testbench is **self-checking** against a NumPy reference that uses the identical
manhattan-L1 + argmin (lowest-index tie-break) semantics as the hardware and as
`KNeighborsClassifier(n_neighbors=1, metric='manhattan')`.

## Run

```bash
# synthetic random vectors (32 queries)
./run_tests.sh
# OR validate the REAL deployed ROM/samples (../proto_rom.hex, ../test_samples.hex)
./run_tests.sh --real
```
```powershell
.\run_tests.ps1          # synthetic
.\run_tests.ps1 -Real    # real deployed data
```

Both print a per-test `PASS`/`FAIL` and a final `ALL TESTS PASSED`, exit code 0 on success.

## What each test covers

| File | Scope | Checks |
|---|---|---|
| `tb_uart.v` | `uart_tx` → `uart_rx` loopback | every byte round-trips intact |
| `tb_knn.v` | `knn_classifier` core | `pred_class` == NumPy L1 1-NN, incl. tie-break |
| `tb_top.v` | full chain: `uart_rx` → FSM → `knn_classifier` → `uart_tx` | serial reply byte `{6'b0,class}` matches reference |

`gen_vectors.py` produces `proto_rom.hex`, `queries.hex`, `expected.hex`, and `params.vh`
(shared `N_QUERY`/`N_FEAT`). In `--real` mode it instead ingests the deployed
`../proto_rom.hex` + `../test_samples.hex`, recomputes the expected predictions in NumPy, and
(if `../true_labels.hex` is present) reports the classifier's accuracy vs ground truth.

## Notes

- **Fast-sim timing.** `tb_top.v` / `tb_uart.v` instantiate the DUT with `CLK_FREQ=1 MHz,
  BAUD=62500` → `CLKS_PER_BIT=16`. This only scales the UART bit period for simulation speed;
  the synthesized 100 MHz / 115200 build uses the `top.v` defaults and is logically identical.
- **Byte order / framing** (must match `top.v`): each feature is sent as a 16-bit big-endian
  signed int — **high byte first, then low byte** — 64 features = 128 bytes; UART is 8N1,
  **LSB-first** within each byte. The reply is one byte `{6'b0, class[1:0]}`.
- **Protocol contract (finding B1):** the host must read the 1-byte reply before sending the
  next 128-byte frame; bytes arriving mid-classification are dropped. The tests respect this.
- Requires `python` (NumPy) and `iverilog`/`vvp` on PATH
  (`~/scoop/apps/iverilog/current/bin`).

## Last result

Synthetic: `tb_uart` 16/16, `tb_knn` 32/32, `tb_top` 32/32 — **all pass**.
Real deployed data: `tb_knn` 10/10, `tb_top` 10/10 — **all pass**, and the software
classifier matches `true_labels.hex` 10/10, reproducing the on-board demo result in
simulation end-to-end through the UART.
