# Build + run all RTL testbenches. Usage:
#   .\run_tests.ps1          # synthetic random vectors
#   .\run_tests.ps1 -Real    # validate deployed proto_rom.hex / test_samples.hex (..\)
param([switch]$Real)

Set-Location $PSScriptRoot
$env:Path = "$HOME\scoop\apps\iverilog\current\bin;$env:Path"

$modeArg = if ($Real) { "--real" } else { "" }
Write-Host "=== generating vectors ($(if($Real){'real'}else{'synth'})) ==="
python gen_vectors.py $modeArg
if ($LASTEXITCODE -ne 0) { exit 2 }

$fail = 0
function Run-TB($name, $tb, $srcs) {
    Write-Host "`n=== $name ==="
    $vvp = [IO.Path]::ChangeExtension($tb, ".vvp")
    & iverilog -g2012 -o $vvp $tb @srcs
    if ($LASTEXITCODE -ne 0) { Write-Host "COMPILE FAIL"; $script:fail = 1; return }
    $out = & vvp $vvp
    $out | Select-String -Pattern '^(PASS|FAIL|  MISMATCH|TIMEOUT)' | ForEach-Object { $_.Line }
    if (-not ($out | Select-String -Pattern '^PASS')) { $script:fail = 1 }
}

Run-TB "uart loopback"    "tb_uart.v" @("..\rtl\uart_tx.v", "..\rtl\uart_rx.v")
Run-TB "knn core"         "tb_knn.v"  @("..\rtl\knn_classifier.v")
Run-TB "top (UART chain)" "tb_top.v"  @("..\rtl\top.v", "..\rtl\knn_classifier.v", "..\rtl\uart_rx.v", "..\rtl\uart_tx.v", "..\rtl\lcd_ctrl.v")

Write-Host ""
if ($fail -eq 0) { Write-Host "ALL TESTS PASSED" } else { Write-Host "SOME TESTS FAILED" }
exit $fail
