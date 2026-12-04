param([string]$out,[int]$sec=900)
$t0=Get-Date; "ora;luid;pid;nome;MiB" | Out-File $out -Encoding utf8
while(((Get-Date)-$t0).TotalSeconds -lt $sec -and -not (Test-Path "$out.stop")){
 $s=(Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 100MB }
 $h=(Get-Date).ToString('HH:mm:ss'); $r=foreach($x in $s){ if($x.InstanceName -match 'pid_(\d+)_luid_(\S+?)_phys'){ $p=$matches[1];$l=$matches[2]; $n=(Get-Process -Id $p -ErrorAction SilentlyContinue).Name; "$h;$l;$p;$n;$([int]($x.CookedValue/1MB))" } }
 $f=(& nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits).Trim(); $r+="$h;3060;0;LIBERA;$f"
 $r | Out-File $out -Append -Encoding utf8; Start-Sleep -Milliseconds 1200 }
