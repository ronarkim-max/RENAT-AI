# GPU time-sharing between the RENAT AI runner and the Table team (12-15). Shared on this PC; no new service.
#   powershell -File C:\Users\User\AI-Work\renat-pc\gpu-hold.ps1 acquire [-WaitMinutes 300] [-FreeMiB 5000]
#   powershell -File C:\Users\User\AI-Work\renat-pc\gpu-hold.ps1 release
#   powershell -File C:\Users\User\AI-Work\renat-pc\gpu-hold.ps1 status
# acquire: creates GPU-HOLD (the runner starts no new job and stops its resident model server), then waits until the
# runner reports it is idle on the hold (no job of its own running, results\gpu-hold.json) AND nvidia-smi shows at least
# -FreeMiB free. A running AI job is never killed: acquire waits for it (up to -WaitMinutes; exit 2 on timeout, the hold
# stays so the queue does not start another job). release: deletes GPU-HOLD. A hold older than 6 h is ignored by the runner.
param([Parameter(Position = 0)][string]$Cmd = "status", [double]$WaitMinutes = 300, [int]$FreeMiB = 5000)
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$gh = Join-Path $Root "GPU-HOLD"; $st = Join-Path $Root "results\gpu-hold.json"
function Gpu { try { $l = (& nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | Select-Object -First 1) -split ','; @{ used = [int]$l[0].Trim(); total = [int]$l[1].Trim() } } catch { $null } }
function Running { @(Get-ChildItem (Join-Path $Root "results") -Filter *.json -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne "heartbeat.json" -and $_.Name -ne "gpu-hold.json" } | Where-Object { (Get-Content $_.FullName -Raw -ErrorAction SilentlyContinue) -match '"status":\s*"running"' } | ForEach-Object { $_.BaseName }) }
if ($Cmd -eq "release") { Remove-Item -Force -ErrorAction SilentlyContinue $gh; "released"; exit 0 }
if ($Cmd -eq "status") { $g = Gpu; @{ hold = (Test-Path $gh); running_jobs_by_result_files_may_be_stale = (Running); gpu = $g; runner_report = $(if (Test-Path $st) { Get-Content $st -Raw | ConvertFrom-Json } else { $null }) } | ConvertTo-Json -Depth 4; exit 0 }
if ($Cmd -ne "acquire") { "unknown command $Cmd"; exit 1 }
"table hold $(Get-Date -Format o)" | Set-Content $gh
$t0 = Get-Date
while (((Get-Date) - $t0).TotalMinutes -lt $WaitMinutes) {
  (Get-Item $gh).LastWriteTime = Get-Date   # keep the hold fresh while waiting
  $r = if (Test-Path $st) { Get-Content $st -Raw | ConvertFrom-Json } else { $null }
  $g = Gpu
  # the runner writes this report only from its idle loop (between jobs), so a fresh report = no AI job running
  $idle = $r -and $r.hold -and ([datetime]$r.at -gt $t0.AddSeconds(-5))
  if ($idle -and $g -and (($g.total - $g.used) -ge $FreeMiB)) { "acquired after $([math]::Round(((Get-Date) - $t0).TotalMinutes, 1)) min; GPU used $($g.used)/$($g.total) MiB"; exit 0 }
  Start-Sleep -Seconds 15
}
"timeout: AI job still running ($((Running) -join ',')) or VRAM not free; the hold stays"; exit 2
