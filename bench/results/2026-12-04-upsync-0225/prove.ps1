$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0,2,1'
$env:PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;'+$env:PATH
$b='D:\ds4_work\strata\upsync-0225\build'; $lock='D:\ds4_work\strata\lab_locks\bench.lock'
while (Test-Path $lock) { Start-Sleep 2 }
Set-Content $lock 'PROVE-UPSYNC-0225'
function Run-Prova($nome,[scriptblock]$c) { "== $nome"; $o = & $c 2>$null; $rc=$LASTEXITCODE; $o | Select-Object -Last 6; "rc=$rc" }
try {
 Run-Prova 'hc_fast_parity 3080Ti' { & "$b\hc_fast_parity.exe" --check }
 Run-Prova 'routed_stream_test' { & "$b\routed_stream_test.exe" }
 Run-Prova 'expert_cache_elastic_test' { & "$b\expert_cache_elastic_test.exe" }
 Run-Prova 'quantize_il_parity' { & "$b\quantize_il_parity.exe" }
 Run-Prova 'mmvq_il_parity 3080Ti' { & "$b\mmvq_il_parity.exe" }
 foreach ($d in 1,2) { foreach ($t in @(@(18,42),@(17,42),@(21,20),@(18,20))) { $g=$t[0];$w=$t[1]; Run-Prova "peer_fused scheda $d gu $g d $w" { & "$b\peer_fused_test.exe" $d $g $w } } }
 Run-Prova 'peer_fused 2080Ti pacco misto' { & "$b\peer_fused_test.exe" 1 }
 Run-Prova 'peer_fused due server skip+stage' { & "$b\peer_fused_test.exe" 1 --primary 0 --second 2 --skip --stage }
 if (Test-Path "$b\ep_split_test.exe") { Run-Prova 'ep_split_test' { & "$b\ep_split_test.exe" 0 1 } }
} finally { Remove-Item $lock }
