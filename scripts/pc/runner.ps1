<#
  RENAT PC runner — executes ONLY allowlisted, typed jobs dropped into .\jobs\*.json (written by RENAT development agent).
  Start once:   powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\AI-Work\renat-pc\runner.ps1"
  Stop:         close the window (or create .\STOP).
  Never runs arbitrary shell. Downloads only from official allowlisted URLs. Servers bind to 127.0.0.1 only.
  Every job writes .\results\<id>.json ; heartbeat in .\results\heartbeat.json ; log in .\runner.log
#>
$ErrorActionPreference = "Stop"
# 12-16 (user directive 15:41 §11): every local model run is offline. Children inherit these, so a script that forgets
# its own lines (text_embed 7-0003 did) still cannot reach the Hub or fetch Hub kernels. Downloads go only through
# fetch jobs and their URL allowlist.
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"; $env:HF_DATASETS_OFFLINE = "1"; $env:USE_HUB_KERNELS = "NO"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Jobs = Join-Path $Root "jobs"; $Res = Join-Path $Root "results"; $Done = Join-Path $Root "jobs-done"
$Tools = Join-Path $Root "tools"
# models live on the NVMe D: drive when present (C: is nearly full); override with models-root.txt
$Models = "D:\renat-models"; $mr = Join-Path $Root "models-root.txt"; if (Test-Path $mr) { $Models = (Get-Content $mr -Raw).Trim() }
if (-not (Test-Path (Split-Path -Qualifier $Models))) { $Models = Join-Path $Root "models" }
foreach ($d in @($Jobs, $Res, $Done, $Tools, $Models)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
$Log = Join-Path $Root "runner.log"
function Log($m) { $line = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $line; Write-Host $line }

# Process ownership (12-16, F-043): the runner records every child it starts as (pid, start time, kind, job, runner).
# It never stops a process because of its name or path; other sessions' servers and scripts are left alone.
$Owned = Join-Path $Res "owned-procs.json"
function Proc-Start($procId) { try { (Get-Process -Id $procId -ErrorAction Stop).StartTime.ToUniversalTime().ToString("o") } catch { $null } }
function Read-Owned {
  if (-not (Test-Path $Owned)) { return @() }
  try { return @(Get-Content $Owned -Raw | ConvertFrom-Json | Where-Object { $_ -and $_.pid }) }
  catch { $bad = "$Owned.corrupt-$(Get-Date -Format yyyyMMddHHmmss)"; try { Copy-Item $Owned $bad; Log "ownership ledger unreadable; kept as $bad, starting a new one" } catch {}; return @() }
}
function Save-Owned($list) { ConvertTo-Json -InputObject @($list) -Depth 4 | Set-Content $Owned }
function Track($proc, $kind, $job) {
  if (-not $proc) { return }
  $l = @(Read-Owned | Where-Object { $_.pid -ne $proc.Id -and $_.start -and (Proc-Start $_.pid) -eq $_.start })
  $l += [pscustomobject]@{ pid = $proc.Id; start = (Proc-Start $proc.Id); kind = $kind; job = "$job"; runner_pid = $PID; runner_start = (Proc-Start $PID) }
  Save-Owned $l
}
function Owned-Alive { return @(Read-Owned | Where-Object { $_.start -and (Proc-Start $_.pid) -eq $_.start }) }

$AllowedUrlPrefixes = @(
  "https://github.com/ggml-org/llama.cpp/releases/download/",
  "https://github.com/microsoft/diskspd/releases/download/",
  "https://github.com/Edge0-AI/Edge0/releases/download/",
  "https://huggingface.co/Qwen/", "https://huggingface.co/nvidia/", "https://huggingface.co/google/",
  # user approval 2026-12-12 15:03 KST: CC-BY-4.0 aesthetic predictor for perception experiments (A1/A2)
  "https://huggingface.co/facebook/audiobox-aesthetics/",
  "https://huggingface.co/ggml-org/", "https://huggingface.co/Edge0/", "https://huggingface.co/api/models/",
  # user approval 2026-12-13 17:24 KST: Qwen3.5-9B UD-IQ3_XXS quant (Nemotron Bolt + DFlash and gemma-4-E4B audio use nvidia/ and ggml-org/)
  "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/",
  # user approval 2026-12-14 17:29 KST: 7 base-model GGUFs for comparison (all Apache-2.0, official repos, sha256-pinned jobs)
  "https://huggingface.co/IFM/K2-Horizon-7B-GGUF/", "https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF/",
  "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/", "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/",
  "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/", "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/",
  # user approval 2026-12-15 08:30 KST: LAION-CLAP larger_clap_music (Apache-2.0), commit-pinned, sha256-checked
  "https://huggingface.co/laion/larger_clap_music/",
  # user approval 2026-12-16 15:41 KST: Korean streaming Zipformer 174M (Apache-2.0 weights; AI-Hub-trained) for comparison
  # with Table's SenseVoice only, and the Zeroth-Korean test split (CC BY 4.0, 457 utterances) as the minimal test set
  "https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/resolve/",
  "https://huggingface.co/datasets/kresnik/zeroth_korean/resolve/",
  # user approval 2026-12-16 18:25 KST: the exact sherpa-onnx v2.0.4 VAD+SenseVoice int8 build Table pins (fetch-voice.ts),
  # to recover the identical SenseVoice model and Silero VAD for the same-conditions ASR comparison
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-wasm-2.0.4-vad-asr-sense-voice-int8-silero-vad.tar.bz2",
  # user approval 2026-12-16 22:02 KST: ACE-Step 1.5 2B Turbo code + weights for isolated, offline LOCAL EVALUATION only
  # (MIT). Pinned: HF revision 19671f40..., GitHub commit ca1e85fe...; sha256 per file in the jobs.
  "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/19671f406d603126926c1b7e2adc169acbcade22/",
  "https://codeload.github.com/ACE-Step/ACE-Step-1.5/zip/ca1e85fe9430179831e6bc6be790c332190a3866",
  # user approval 2026-12-17 07:16 KST: Demucs + Basic Pitch official code/weights for isolated, offline LOCAL EVALUATION
  "https://huggingface.co/adefossez/HTDemucs/resolve/cbc8a9b1a87023b7fd74e7b3412e6321c0eab003/",
  # user approval 2026-12-17 08:12 KST: allin1 (All-In-One structure analyzer, MIT) official weights, LOCAL EVALUATION only
  "https://huggingface.co/taejunkim/allinone/resolve/379e5fd010b3fdd0ee8381ff8cbcfa51d70b5c19/",
  # user approval 2026-12-17 08:45 KST: Anticipatory Music Transformer (apache-2.0) weights + code, local offline evaluation;
  # PDMX (CC BY 4.0 package of public-domain / CC-0 scores) for training RENAT's own arrangement model
  "https://huggingface.co/stanford-crfm/music-medium-800k/resolve/93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6/",
  "https://codeload.github.com/jthickstun/anticipation/zip/af37397922665a0fb8d474d7988b0f3755a38d45",
  "https://zenodo.org/records/15571083/files/"
)
$AllowedJsonPrefixes = @(
  "https://api.github.com/repos/ggml-org/llama.cpp/releases", "https://api.github.com/repos/microsoft/diskspd/releases",
  "https://api.github.com/repos/Edge0-AI/Edge0/releases", "https://huggingface.co/api/models/", "https://huggingface.co/api/models?",
  "https://huggingface.co/api/datasets/kresnik/zeroth_korean"
)
# llama-quantize/imatrix/perplexity: quantization Pareto experiments (user approval 2026-12-12 10:08 KST, "all pending")
$AllowedTools = @("llama-bench.exe", "llama-server.exe", "llama-cli.exe", "diskspd.exe", "nvidia-smi.exe", "llama-gguf-split.exe",
  "llama-quantize.exe", "llama-imatrix.exe", "llama-perplexity.exe")
$SafeArg = '^[A-Za-z0-9_\-\.=:,+/\\ ]{1,400}$'

function Write-Result($id, $obj) {
  $obj | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 -Path (Join-Path $Res "$id.json")
}
function Inside-Root($p) { $full = [IO.Path]::GetFullPath((Join-Path $Root $p)); if (-not $full.StartsWith($Root)) { throw "path escapes runner root: $p" }; return $full }
function Inside-Models($p) { $full = [IO.Path]::GetFullPath((Join-Path $Models $p)); if (-not $full.StartsWith($Models)) { throw "path escapes models root: $p" }; $dir = Split-Path -Parent $full; New-Item -ItemType Directory -Force -Path $dir | Out-Null; return $full }
function Find-Tool($name, $dir = "llama") {
  if ($AllowedTools -notcontains $name) { throw "tool not allowlisted: $name" }
  if ($name -eq "nvidia-smi.exe") { return (Get-Command nvidia-smi.exe).Source }
  if ("$dir" -notmatch '^[A-Za-z0-9_\-]+$') { throw "bad tool_dir" }
  $base = Join-Path $Tools $dir; if ($name -eq "diskspd.exe") { $base = Join-Path $Tools "diskspd" }
  $t = Get-ChildItem -Path $base -Recurse -Filter $name -ErrorAction SilentlyContinue | Where-Object { $_.FullName -notmatch '\\(arm64|x86)\\' } | Select-Object -First 1
  if (-not $t) { throw "tool not installed: $name" }; return $t.FullName
}
function Check-Args($a) { foreach ($x in $a) { if ("$x" -notmatch $SafeArg) { throw "unsafe argument: $x" }; if ("$x" -match '\.\.') { throw "path traversal: $x" } } }

function Job-Probe() {
  $gpu = $null; try { $gpu = (& nvidia-smi.exe --query-gpu=name,driver_version,memory.total,memory.used,compute_cap,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader) -join ";" } catch { $gpu = "nvidia-smi failed: $_" }
  $smiHead = ""; try { $smiHead = ((& nvidia-smi.exe) | Select-Object -First 4) -join " | " } catch {}
  $cpu = $null; try { $c0 = Get-CimInstance Win32_Processor | Select-Object -First 1; $cpu = @{ name = $c0.Name; cores = $c0.NumberOfCores; threads = $c0.NumberOfLogicalProcessors; mhz = $c0.MaxClockSpeed } } catch { $cpu = "error: $_" }
  $mem = @(); try { $mem = @(Get-CimInstance Win32_PhysicalMemory | ForEach-Object { @{ capacity_gb = [math]::Round($_.Capacity / 1GB, 1); speed = $_.Speed; configured = $_.ConfiguredClockSpeed } }) } catch { $mem = "error: $_" }
  $os = Get-CimInstance Win32_OperatingSystem
  $disks = @(); try { $disks = @(Get-PhysicalDisk | ForEach-Object { @{ name = $_.FriendlyName; media = "$($_.MediaType)"; bus = "$($_.BusType)"; size_gb = [math]::Round($_.Size / 1GB) } }) } catch { $disks = "error: $_" }
  $vols = @(); try { $vols = @(Get-PSDrive -PSProvider FileSystem | ForEach-Object { @{ drive = $_.Name; free_gb = [math]::Round($_.Free / 1GB, 1); used_gb = [math]::Round($_.Used / 1GB, 1) } }) } catch { $vols = "error: $_" }
  $page = @(); try { $page = @(Get-CimInstance Win32_PageFileUsage | ForEach-Object { @{ name = $_.Name; alloc_mb = $_.AllocatedBaseSize } }) } catch {}
  $have = @{}; foreach ($c in @("python", "py", "git", "ollama", "curl.exe", "tar.exe")) { $have[$c] = [bool](Get-Command $c -ErrorAction SilentlyContinue) }
  $pyv = ""; try { $pyv = (& python --version 2>&1) -join "" } catch {}
  return @{ gpu = $gpu; nvidia_smi_head = $smiHead; cpu = $cpu; memory_modules = $mem; ram_total_gb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2);
            ram_free_gb = [math]::Round($os.FreePhysicalMemory / 1MB, 2); os = "$($os.Caption) $($os.Version)"; disks = $disks; volumes = $vols; pagefile = $page;
            commands = $have; python_version = $pyv; root = $Root }
}

function Job-Fetch($a) {
  $url = "$($a.url)"; $ok = $false; foreach ($p in $AllowedUrlPrefixes) { if ($url.StartsWith($p)) { $ok = $true } }
  if (-not $ok) { throw "url not allowlisted: $url" }
  $dest = Inside-Models $a.name; if ($a.kind -eq "tool") { $dest = Inside-Root ("tools\" + $a.name) }
  $drive = (Split-Path -Qualifier $dest).TrimEnd(":"); $free = (Get-PSDrive $drive).Free / 1GB
  if ($a.min_free_gb -and $free -lt [double]$a.min_free_gb) { throw "not enough free space: $([math]::Round($free,1)) GB < $($a.min_free_gb) GB" }
  $t0 = Get-Date
  $cerr = Join-Path $Res "$($a.id).curl.txt"
  $cp = Start-Process -FilePath "curl.exe" -ArgumentList @("-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", "`"$dest`"", "`"$url`"") -NoNewWindow -Wait -PassThru -RedirectStandardError $cerr
  if ($cp.ExitCode -ne 0) { throw "curl exit $($cp.ExitCode): $((Get-Content $cerr -Raw -ErrorAction SilentlyContinue))" }
  $sec = ((Get-Date) - $t0).TotalSeconds
  $hash = (Get-FileHash -Algorithm SHA256 -Path $dest).Hash.ToLower()
  if ($a.sha256 -and $hash -ne "$($a.sha256)".ToLower()) { throw "sha256 mismatch: $hash" }
  return @{ path = $dest; bytes = (Get-Item $dest).Length; sha256 = $hash; seconds = [math]::Round($sec, 1); url = $url; free_gb_after = [math]::Round((Get-PSDrive $drive).Free / 1GB, 1) }
}

function Job-FetchJson($a) {
  $url = "$($a.url)"; $ok = $false; foreach ($p in $AllowedJsonPrefixes) { if ($url.StartsWith($p)) { $ok = $true } }
  if (-not $ok) { throw "json url not allowlisted: $url" }
  $r = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 60 -Headers @{ "User-Agent" = "renat-pc-runner" }
  $txt = $r.Content; if ($txt.Length -gt 400000) { $txt = $txt.Substring(0, 400000) }
  return @{ status = $r.StatusCode; body = $txt }
}

$AllowedPip = @("numpy", "cryptography", "jsonschema")
function Job-PipInstall($a) {
  $pk = @($a.packages); foreach ($x in $pk) { if ($AllowedPip -notcontains "$x") { throw "package not allowlisted: $x" } }
  $outF = Join-Path $Res "$($a.id).stdout.txt"; $errF = Join-Path $Res "$($a.id).stderr.txt"
  $p = Start-Process -FilePath "python" -ArgumentList (@("-m", "pip", "install", "--user", "--disable-pip-version-check") + $pk) -NoNewWindow -Wait -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
  return @{ exit = $p.ExitCode; tail = (Get-Content $outF -Tail 8) -join "`n"; err = (Get-Content $errF -Tail 8 -ErrorAction SilentlyContinue) -join "`n" }
}

# 12-16 (user approval 18:25): isolated EVALUATION venv from a fixed requirements file (sherpa-onnx, pyarrow, soundfile,
# numpy); separate from train-venv so the training environment is never touched. pip --report records every resolved
# package (version, download URL, sha256); freeze and the venv size are returned.
function Job-EvalEnv($a) {
  $venv = Inside-Root "tools\eval-venv"; $req = Join-Path (Inside-Root "renat-ai") "scripts\pc\requirements-eval.txt"
  # 22:02 approval: a second, separate evaluation venv for ACE-Step (its own torch); never train-venv or eval-venv
  if ("$($a.env)" -eq "ace") { $venv = Inside-Root "tools\ace-venv"; $req = Join-Path (Inside-Root "renat-ai") "scripts\pc\requirements-ace.txt" }
  # 07:16 approval: a third separate evaluation venv for reverse-design tools (Demucs, Basic Pitch); its own torch
  if ("$($a.env)" -eq "rev") { $venv = Inside-Root "tools\rev-venv"; $req = Join-Path (Inside-Root "renat-ai") "scripts\pc\requirements-rev.txt" }
  # 08:45 approval: a fourth separate evaluation venv for the Anticipatory Music Transformer; its own torch
  if ("$($a.env)" -eq "amt") { $venv = Inside-Root "tools\amt-venv"; $req = Join-Path (Inside-Root "renat-ai") "scripts\pc\requirements-amt.txt" }
  $outF = Join-Path $Res "$($a.id).stdout.txt"; $errF = Join-Path $Res "$($a.id).stderr.txt"; $rep = Join-Path $Res "$($a.id).pip-report.json"
  if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    $p = Start-Process -FilePath "python" -ArgumentList @("-m", "venv", "`"$venv`"") -NoNewWindow -Wait -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
    if ($p.ExitCode -ne 0) { throw "venv failed" } }
  $py = Join-Path $venv "Scripts\python.exe"
  $pipArgs = @("-m", "pip", "install", "--disable-pip-version-check", "--only-binary", ":all:", "--report", "`"$rep`"", "-r", "`"$req`"")
  if (("$($a.env)" -eq "ace") -or ("$($a.env)" -eq "rev") -or ("$($a.env)" -eq "amt")) { $pipArgs += @("--extra-index-url", "https://download.pytorch.org/whl/cu128") }
  $p = Start-Process -FilePath $py -ArgumentList $pipArgs -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
  Track $p "eval_env" $a.id
  $code = Wait-Proc $p 3600
  # Basic Pitch 0.4.0 pins tensorflow<2.15.1 for Python>=3.11, which has no Python 3.12 wheel. Its ONNX backend needs no
  # tensorflow, so on the rev venv it is installed WITHOUT dependencies (they are listed explicitly in requirements-rev).
  if (("$($a.env)" -eq "rev") -and ($code -eq 0)) {
    $p2 = Start-Process -FilePath $py -ArgumentList @("-m", "pip", "install", "--disable-pip-version-check", "--only-binary", ":all:", "--no-deps", "--report", "`"$rep.bp.json`"", "basic-pitch==0.4.0") -NoNewWindow -PassThru -RedirectStandardOutput "$outF.bp.txt" -RedirectStandardError "$errF.bp.txt"
    Track $p2 "eval_env" $a.id; $code = Wait-Proc $p2 900 }
  $freeze = (& $py -m pip freeze) -join "`n"
  $mb = [math]::Round(((Get-ChildItem -Recurse -File $venv -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum) / 1MB, 1)
  return @{ exit = $code; venv_mb = $mb; freeze = $freeze; tail = (Get-Content $outF -Tail 10) -join "`n"; err = (Get-Content $errF -Tail 10 -ErrorAction SilentlyContinue) -join "`n" }
}

# FC-02 T1: isolated training venv from a fixed requirements file shipped in renat-ai (no arbitrary packages)
function Job-TrainEnv($a) {
  $venv = Inside-Root "tools\train-venv"; $req = Join-Path (Inside-Root "renat-ai") "scripts\pc\requirements-train.txt"
  $outF = Join-Path $Res "$($a.id).stdout.txt"; $errF = Join-Path $Res "$($a.id).stderr.txt"
  if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    $p = Start-Process -FilePath "python" -ArgumentList @("-m", "venv", "`"$venv`"") -NoNewWindow -Wait -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
    if ($p.ExitCode -ne 0) { throw "venv failed" } }
  $py = Join-Path $venv "Scripts\python.exe"
  $p = Start-Process -FilePath $py -ArgumentList @("-m", "pip", "install", "--disable-pip-version-check", "-r", "`"$req`"") -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
  Track $p "train_env" $a.id
  $code = Wait-Proc $p 5400
  $freeze = (& $py -m pip freeze) -join "`n"
  return @{ exit = $code; tail = (Get-Content $outF -Tail 10) -join "`n"; err = (Get-Content $errF -Tail 10 -ErrorAction SilentlyContinue) -join "`n"; freeze = $freeze }
}
$AllowedPyScripts = @("scripts/pc/qlora_train.py", "scripts/pc/fusion_train.py", "scripts/pc/clap_embed.py", "scripts/pc/train_env_check.py", "third_party/llama.cpp-b12977/convert_lora_to_gguf.py",
  "third_party/llama.cpp-b12977/convert_hf_to_gguf.py",
  # user approval 2026-12-13 17:24 KST: offline CPU adapter merge (merge-base / merge-adapters)
  "scripts/pc/adapter_tools.py",
  # user approval 2026-12-16 13:02 KST: phrase embeddings from the existing Gemma-4 snapshot (no download), EMB-A2 language generalisation
  "scripts/pc/text_embed.py",
  # user approval 2026-12-16 18:25 KST: ASR comparison in the isolated eval venv (venv: "eval")
  "scripts/pc/asr_eval.py",
  # user approval 2026-12-16 22:02 KST: ACE-Step local offline evaluation, only in the ace venv
  "scripts/pc/ace_eval.py",
  # user approval 2026-12-17 07:16 KST: reverse-design evaluation (Demucs, Basic Pitch), only in the rev venv
  "scripts/pc/rev_eval.py",
  # user approval 2026-12-17 08:45 KST: AMT local evaluation (amt venv) and RENAT own arrangement model on PDMX (train venv)
  "scripts/pc/amt_eval.py", "scripts/pc/arr_train.py")
function Job-PyScript($a) {
  $rel = "$($a.script)"; if ($AllowedPyScripts -notcontains $rel) { throw "script not allowlisted: $rel" }
  $repo = Inside-Root "renat-ai"; $vn = "train-venv"; if ("$($a.venv)" -eq "eval") { $vn = "eval-venv" }; if ("$($a.venv)" -eq "ace") { $vn = "ace-venv" }; if ("$($a.venv)" -eq "rev") { $vn = "rev-venv" }; if ("$($a.venv)" -eq "amt") { $vn = "amt-venv" }
  if ($rel -eq "scripts/pc/asr_eval.py" -and $vn -ne "eval-venv") { throw "asr_eval.py runs only in the eval venv" }
  if (($rel -eq "scripts/pc/ace_eval.py") -ne ($vn -eq "ace-venv")) { throw "ace_eval.py runs only in the ace venv, and only it runs there" }
  if (($rel -eq "scripts/pc/rev_eval.py") -ne ($vn -eq "rev-venv")) { throw "rev_eval.py runs only in the rev venv, and only it runs there" }
  if (($rel -eq "scripts/pc/amt_eval.py") -ne ($vn -eq "amt-venv")) { throw "amt_eval.py runs only in the amt venv, and only it runs there" }
  $py = Join-Path (Inside-Root "tools\$vn") "Scripts\python.exe"
  $argv = @(); if ($a.args) { $argv = @($a.args) }; Check-Args $argv; $argv = Resolve-ModelArgs $argv
  $argv = @($argv | ForEach-Object { if ("$_" -match ' ') { "`"$_`"" } else { "$_" } })
  $timeout = 3600; if ($a.timeout_s) { $timeout = [math]::Min(28800, [int]$a.timeout_s) }
  $outF = Join-Path $Res "$($a.id).stdout.txt"; $errF = Join-Path $Res "$($a.id).stderr.txt"
  $p = Start-Process -FilePath $py -ArgumentList (@("`"$(Join-Path $repo $rel)`"") + $argv) -WorkingDirectory $repo -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
  Track $p "pyscript" $a.id
  $code = Wait-Proc $p $timeout
  return @{ exit = $code; stdout_tail = (Get-Content $outF -Tail 60 -ErrorAction SilentlyContinue) -join "`n"; stderr_tail = (Get-Content $errF -Tail 40 -ErrorAction SilentlyContinue) -join "`n" }
}

# Kaggle free compute (user approval 2026-12-17 17:50 KST; rules HARDWARE.md "Kaggle 무료 컴퓨트"). Calls only the WSL2
# Kaggle CLI (~/.local/bin/kaggle) with a fixed set of subcommands. The runner never reads, copies or prints the token
# (~/.kaggle/access_token): the CLI reads it itself. Kernels must be private, internet off, with an explicit
# machine_shape; datasets are created private (never --public) from .\kaggle\datasets\<name> with an open licence.
$KaggleUser = "ronarkim"
$KaggleShapes = @("NvidiaTeslaT4", "TpuV5E8")
$KaggleModelOwners = @("qwen-lm")
$KaggleLicences = @("CC-BY-4.0", "CC0-1.0", "CC-BY-SA-4.0", "Apache 2.0", "MIT")
function To-WslPath($p) { $f = [IO.Path]::GetFullPath($p); if ($f -notmatch '^([A-Za-z]):\\(.*)$') { throw "not a drive path: $f" }; return "/mnt/$($Matches[1].ToLower())/$($Matches[2] -replace '\\','/')" }
function Kaggle-Dir($kind, $name) {
  if ("$name" -notmatch '^[a-z0-9][a-z0-9\-]{2,49}$') { throw "bad kaggle $kind name: $name" }
  $d = Inside-Root "kaggle\$kind\$name"; if (-not (Test-Path $d)) { throw "missing $d" }; return $d
}
function Check-KernelDir($d) {
  $mf = Join-Path $d "kernel-metadata.json"; $m = Get-Content $mf -Raw | ConvertFrom-Json
  if ("$($m.id)" -notmatch "^$KaggleUser/[a-z0-9][a-z0-9\-]{2,49}$") { throw "kernel id must be $KaggleUser/<slug>: $($m.id)" }
  if ("$($m.is_private)" -ne "True" -and "$($m.is_private)" -ne "true") { throw "kernel must be private (is_private true)" }
  # one exception (user approval 2026-12-17 20:20 KST): the ACCEL-1 smoke kernel may have internet on, for pinned pip
  # installs and the public model/data download only
  $netOk = "$($m.id)" -eq "$KaggleUser/renat-accel-smoke"
  if (-not $netOk -and "$($m.enable_internet)" -ne "False" -and "$($m.enable_internet)" -ne "false") { throw "kernel must have internet off (enable_internet false)" }
  if ($KaggleShapes -notcontains "$($m.machine_shape)") { throw "machine_shape must be one of $($KaggleShapes -join ', '): '$($m.machine_shape)'" }
  foreach ($k in @("competition_sources", "kernel_sources")) { if (@($m.$k | Where-Object { $_ }).Count -gt 0) { throw "$k must be empty" } }
  # model_sources: only official publishers' public models (pinned version in the handle), attached on Kaggle's side
  foreach ($s in @($m.model_sources | Where-Object { $_ })) { if ("$s" -notmatch "^($($KaggleModelOwners -join '|'))/[A-Za-z0-9\.\-]+/[A-Za-z]+/[A-Za-z0-9\.\-]+/[0-9]+$") { throw "model source not allowed (official owner + pinned version only): $s" } }
  foreach ($s in @($m.dataset_sources | Where-Object { $_ })) { if ("$s" -notmatch "^$KaggleUser/[a-z0-9\-]+$") { throw "only own private datasets allowed: $s" } }
  $code = "$($m.code_file)"; if ($code -notmatch '^[A-Za-z0-9_\-]+\.(py|ipynb)$') { throw "bad code_file: $code" }
  foreach ($f in (Get-ChildItem $d -File)) { if (@("kernel-metadata.json", $code, "README.md") -notcontains $f.Name) { throw "unexpected file in kernel dir: $($f.Name)" } }
  if ((Get-Item (Join-Path $d $code)).Length -gt 2MB) { throw "code_file over 2 MB" }
  return $m
}
function Check-DatasetDir($d) {
  $m = Get-Content (Join-Path $d "dataset-metadata.json") -Raw | ConvertFrom-Json
  if ("$($m.id)" -notmatch "^$KaggleUser/[a-z0-9][a-z0-9\-]{2,49}$") { throw "dataset id must be $KaggleUser/<slug>: $($m.id)" }
  $lic = @($m.licenses | ForEach-Object { "$($_.name)" }); if ($lic.Count -lt 1 -or @($lic | Where-Object { $KaggleLicences -notcontains $_ }).Count) { throw "licence not allowed: $($lic -join ',')" }
  $tot = 0
  foreach ($f in (Get-ChildItem $d -File -Recurse)) {
    if ($f.Extension -notin @(".npz", ".npy", ".json", ".jsonl", ".md", ".txt", ".csv", ".py", ".gz", ".mid")) { throw "file type not allowed: $($f.Name)" }
    if ($f.FullName -match '(?i)sealed|holdout|locked|hidden|e1-final|access_token|kaggle\.json|\.env') { throw "refused (locked/credential-like name): $($f.Name)" }
    $tot += $f.Length
  }
  if ($tot -gt 4GB) { throw "dataset over 4 GB" }
  return $m
}
function Job-Kaggle($a) {
  $wsl = Join-Path $env:WINDIR "System32\wsl.exe"; if (-not (Test-Path $wsl)) { $wsl = Join-Path $env:WINDIR "Sysnative\wsl.exe" }
  if (-not (Test-Path $wsl)) { throw "wsl.exe not found" }
  $op = "$($a.op)"; $slugRe = "^$KaggleUser/[a-z0-9][a-z0-9\-]{2,49}$"; $timeout = 600; $meta = $null
  if ($op -eq "version") { $kargs = @("--version") }
  elseif ($op -eq "quota") { $kargs = @("quota") }
  elseif ($op -eq "list_mine") { $kargs = @("kernels", "list", "--mine") }
  elseif ($op -eq "push") { $d = Kaggle-Dir "kernels" $a.name; $meta = Check-KernelDir $d; $kargs = @("kernels", "push", "-p", (To-WslPath $d)) }
  elseif ($op -eq "status") { if ("$($a.slug)" -notmatch $slugRe) { throw "bad slug" }; $kargs = @("kernels", "status", "$($a.slug)") }
  elseif ($op -eq "output") {
    if ("$($a.slug)" -notmatch $slugRe) { throw "bad slug" }; $o = Inside-Root "results\kaggle\$(($a.slug -split '/')[1])"; New-Item -ItemType Directory -Force -Path $o | Out-Null
    $kargs = @("kernels", "output", "$($a.slug)", "-p", (To-WslPath $o), "-o"); $timeout = 1800
  }
  elseif ($op -eq "dataset_create") { $d = Kaggle-Dir "datasets" $a.name; $meta = Check-DatasetDir $d; $kargs = @("datasets", "create", "-p", (To-WslPath $d)); $timeout = 3600 }
  elseif ($op -eq "dataset_version") {
    $d = Kaggle-Dir "datasets" $a.name; $meta = Check-DatasetDir $d; if ("$($a.message)" -notmatch '^[A-Za-z0-9 _\-\.,]{1,120}$') { throw "bad message" }
    $kargs = @("datasets", "version", "-p", (To-WslPath $d), "-m", "`"$($a.message)`""); $timeout = 3600
  }
  # read-only discovery of official public models on Kaggle (to attach as model_sources, no download through us)
  elseif ($op -eq "models_help") { $sub = "$($a.sub)"; if ($sub -notmatch '^(|variations|instances|variations versions|instances versions)$') { throw "bad sub" }; $kargs = @("models") + @($sub -split ' ' | Where-Object { $_ }) + @("--help") }
  elseif ($op -eq "models_list") { if ("$($a.search)" -notmatch '^[A-Za-z0-9\.\-]{1,40}$' -or "$($a.owner)" -notmatch '^[a-z0-9\-]{2,40}$') { throw "bad search/owner" }; $kargs = @("models", "list", "-s", "$($a.search)", "--owner", "$($a.owner)") }
  elseif ($op -eq "models_variations") { if ("$($a.model)" -notmatch '^[a-z0-9\-]+/[A-Za-z0-9\.\-]+$') { throw "bad model" }; $kargs = @("models", "variations", "list", "$($a.model)") }
  elseif ($op -eq "dataset_status") { if ("$($a.slug)" -notmatch $slugRe) { throw "bad slug" }; $kargs = @("datasets", "status", "$($a.slug)") }
  else { throw "kaggle op not allowed: $op" }
  $outF = Join-Path $Res "$($a.id).stdout.txt"; $errF = Join-Path $Res "$($a.id).stderr.txt"
  $p = Start-Process -FilePath $wsl -ArgumentList (@("--cd", "~", "-e", "./.local/bin/kaggle") + $kargs) -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
  Track $p "kaggle" $a.id
  $code = Wait-Proc $p $timeout
  return @{ exit = $code; op = $op; argv = ($kargs -join " "); kernel_id = $(if ($meta) { "$($meta.id)" } else { $null }); machine_shape = $(if ($meta -and $op -eq "push") { "$($meta.machine_shape)" } else { $null })
            stdout_tail = (Get-Content $outF -Tail 80 -ErrorAction SilentlyContinue) -join "`n"; stderr_tail = (Get-Content $errF -Tail 40 -ErrorAction SilentlyContinue) -join "`n" }
}

# Keep the PC awake while a job runs (two overnight stalls looked like sleep: server log stopped mid-generation and the
# 2 h job timeout never fired). ES_CONTINUOUS|ES_SYSTEM_REQUIRED only; the display may still turn off.
Add-Type -Namespace RenatPower -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction SilentlyContinue
function Set-Awake($on) { try { if ($on) { [void][RenatPower.Native]::SetThreadExecutionState([uint32]"0x80000001") } else { [void][RenatPower.Native]::SetThreadExecutionState([uint32]"0x80000000") } } catch {} }

$Async = @{}
function Job-FetchAsync($a) {
  $url = "$($a.url)"; $ok = $false; foreach ($p in $AllowedUrlPrefixes) { if ($url.StartsWith($p)) { $ok = $true } }
  if (-not $ok) { throw "url not allowlisted: $url" }
  $dest = Inside-Models $a.name
  $drive = (Split-Path -Qualifier $dest).TrimEnd(":"); $free = (Get-PSDrive $drive).Free / 1GB
  if ($a.min_free_gb -and $free -lt [double]$a.min_free_gb) { throw "not enough free space: $([math]::Round($free,1)) GB" }
  $cerr = Join-Path $Res "$($a.id).curl.txt"
  $cp = Start-Process -FilePath "curl.exe" -ArgumentList @("-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", "`"$dest`"", "`"$url`"") -NoNewWindow -PassThru -RedirectStandardError $cerr
  Track $cp "fetch" $a.id
  $null = $cp.Handle  # keep the handle so ExitCode is readable after exit (F-030)
  $script:Async[$a.name] = @{ proc = $cp; dest = $dest; url = $url; started = (Get-Date) }
  return @{ started = $true; pid = $cp.Id; dest = $dest }
}
function Job-FetchFinalize($a) {
  $e = $script:Async[$a.name]; if (-not $e) { throw "no async download named $($a.name)" }
  $dest = $e.dest; $bytes = 0; if (Test-Path $dest) { $bytes = (Get-Item $dest).Length }
  if (-not $e.proc.HasExited) { return @{ done = $false; bytes = $bytes; seconds = [math]::Round(((Get-Date) - $e.started).TotalSeconds) } }
  if ($null -ne $e.proc.ExitCode -and $e.proc.ExitCode -ne 0) { throw "curl exit $($e.proc.ExitCode)" }  # null exit code: the sha256 check below decides
  $hash = (Get-FileHash -Algorithm SHA256 -Path $dest).Hash.ToLower()
  if ($a.sha256 -and $hash -ne "$($a.sha256)".ToLower()) { throw "sha256 mismatch: $hash" }
  return @{ done = $true; bytes = $bytes; sha256 = $hash; seconds = [math]::Round(((Get-Date) - $e.started).TotalSeconds); path = $dest }
}

$Studio = $null
function Job-StudioStart($a) {
  if ($script:Studio -and -not $script:Studio.HasExited) { return @{ already = $true; pid = $script:Studio.Id } }
  $repo = Inside-Root "renat-ai"; $ws = Join-Path $env:USERPROFILE ".renat\studio"
  $script:Studio = Start-Process -FilePath "python" -ArgumentList @("-m", "genesis", "studio", "--workspace", "`"$ws`"", "--port", "7860") -WorkingDirectory $repo -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $Res "studio.log") -RedirectStandardError (Join-Path $Res "studio.err.log")
  Track $script:Studio "studio" $a.id
  Start-Sleep 6
  $ok = $false; try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 http://127.0.0.1:7860/api/status; $ok = ($r.StatusCode -eq 200) } catch {}
  return @{ ok = $ok; pid = $script:Studio.Id; exited = $script:Studio.HasExited; err = (Get-Content (Join-Path $Res "studio.err.log") -Tail 30 -ErrorAction SilentlyContinue) -join "`n"; url = "http://127.0.0.1:7860/" }
}
function Job-StudioStop() { if ($script:Studio -and -not $script:Studio.HasExited) { $script:Studio.Kill() }; return @{ stopped = $true } }

function Job-Unzip($a) {
  $src = Inside-Root ("tools\" + $a.archive); $dst = Inside-Root ("tools\" + $a.dest)
  Expand-Archive -Force -Path $src -DestinationPath $dst
  return @{ dest = $dst; files = (Get-ChildItem -Recurse $dst | Select-Object -First 80 | ForEach-Object { $_.FullName.Substring($dst.Length) }) }
}

function Resolve-ModelArgs($argsIn) {
  $out = @(); foreach ($x in $argsIn) { $s = "$x"; if ($s.StartsWith("MODEL:")) { $s = Inside-Models $s.Substring(6) } ; if ($s.StartsWith("TOOL:")) { $s = Inside-Root ("tools\" + $s.Substring(5)) }; $out += $s }; return $out
}

function Job-Run($a) {
  $td = "llama"; if ($a.tool_dir) { $td = "$($a.tool_dir)" }
  $exe = Find-Tool $a.tool $td; $argv = @(); if ($a.args) { $argv = @($a.args) }; Check-Args $argv; $argv = Resolve-ModelArgs $argv
  if ($a.tool -eq "llama-server.exe") { throw "use server_start for llama-server" }
  $timeout = 1800; if ($a.timeout_s) { $timeout = [int]$a.timeout_s }
  $outF = Join-Path $Res "$($a.id).stdout.txt"; $errF = Join-Path $Res "$($a.id).stderr.txt"
  $p = Start-Process -FilePath $exe -ArgumentList $argv -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
  Track $p "run" $a.id
  $code = Wait-Proc $p $timeout
  return @{ exit = $code; stdout_tail = (Get-Content $outF -Tail 120 -ErrorAction SilentlyContinue) -join "`n"; stderr_tail = (Get-Content $errF -Tail 60 -ErrorAction SilentlyContinue) -join "`n" }
}

$Server = $null
function Job-ServerStart($a) {
  if ($script:Server -and -not $script:Server.HasExited) { $script:Server.Kill(); Start-Sleep 2 }
  $td = "llama"; if ($a.tool_dir) { $td = "$($a.tool_dir)" }
  $exe = Find-Tool "llama-server.exe" $td; $argv = @(); if ($a.args) { $argv = @($a.args) }; Check-Args $argv
  if ($argv -contains "--host") { throw "host is fixed to 127.0.0.1" }
  $argv = (Resolve-ModelArgs $argv) + @("--host", "127.0.0.1", "--port", "8080")
  $busy = @(Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { $_.OwningProcess })
  if ($busy.Count -gt 0) { throw "port 8080 is in use by another process (pid $($busy -join ',')); it is not ours, so it is left running" }
  $log = Join-Path $Res "server.log"
  $script:Server = Start-Process -FilePath $exe -ArgumentList $argv -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError (Join-Path $Res "server.err.log")
  Track $script:Server "server" $a.id
  $ready = $false; for ($i = 0; $i -lt 600; $i++) { Start-Sleep 1; if ($script:Server.HasExited) { break }; try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8080/health; if ($r.StatusCode -eq 200) { $ready = $true; break } } catch {} }
  $vram = ""; try { $vram = (& nvidia-smi.exe --query-gpu=memory.used,memory.total --format=csv,noheader) -join ";" } catch {}
  return @{ ready = $ready; exited = $script:Server.HasExited; pid = $script:Server.Id; seconds_to_ready = $i; vram = $vram; err_tail = (Get-Content (Join-Path $Res "server.err.log") -Tail 80 -ErrorAction SilentlyContinue) -join "`n" }
}
function Job-ServerStop() { if ($script:Server -and -not $script:Server.HasExited) { $script:Server.Kill() }; return @{ stopped = $true } }

function Job-Http($a) {
  if (-not ($script:Server -and -not $script:Server.HasExited)) { throw "no runner-owned model server is running; requests are never sent to another session's server" }
  $path = "$($a.path)"; if ($path -notmatch '^/[A-Za-z0-9_/\.\-]*$') { throw "bad path" }
  $uri = "http://127.0.0.1:8080$path"; $t0 = Get-Date
  if ($a.method -eq "POST") { $body = ($a.body | ConvertTo-Json -Depth 20 -Compress); $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri $uri -Body ([Text.Encoding]::UTF8.GetBytes($body)) -ContentType "application/json" -TimeoutSec 900 }
  else { $r = Invoke-WebRequest -UseBasicParsing -Uri $uri -TimeoutSec 60 }
  $vram = ""; try { $vram = (& nvidia-smi.exe --query-gpu=memory.used --format=csv,noheader) -join "" } catch {}
  return @{ status = $r.StatusCode; seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2); body = $r.Content; vram_used = $vram }
}

function Wait-Proc($p, $timeoutS) {
  # Cache the handle right away (PowerShell 5.1 otherwise loses ExitCode) and poll HasExited instead of
  # trusting WaitForExit(ms), which was observed returning at once with ExitCode=$null after long jobs.
  $null = $p.Handle
  $sw = [Diagnostics.Stopwatch]::StartNew(); $wall0 = Get-Date
  while (-not $p.HasExited) {
    if ($sw.Elapsed.TotalSeconds -gt $timeoutS -or ((Get-Date) - $wall0).TotalSeconds -gt $timeoutS) { try { $p.Kill() } catch {}; throw "timeout after $timeoutS s" }
    # Operator abort (F-022: llama-server hung mid-generation; the client then waits for the 2 h job timeout).
    # Creating .\ABORT kills the current job's process and the model server; the queue continues.
    $ab = Join-Path $Root "ABORT"
    if (Test-Path $ab) { Remove-Item -Force -ErrorAction SilentlyContinue $ab; try { $p.Kill() } catch {}; if ($script:Server -and -not $script:Server.HasExited) { try { $script:Server.Kill() } catch {} }; throw "aborted by operator (ABORT file)" }
    Start-Sleep -Milliseconds 500
  }
  $p.WaitForExit()
  return $p.ExitCode
}

function Job-Genesis($a) {
  $repo = Inside-Root "renat-ai"; $sub = "$($a.subcommand)"
  if (@("bench", "pc-plan", "grade", "rft-sample", "rft-select", "rft-eval", "law-eval", "replay-gen", "law-sample", "obs-edit", "frontier-probe", "frontier-launch", "art-loop", "percept-eval", "causal-eval") -notcontains $sub) { throw "genesis subcommand not allowlisted: $sub" }
  $argv = @("-m", "genesis", $sub); if ($a.args) { Check-Args @($a.args); $argv += @($a.args) }
  $outF = Join-Path $Res "$($a.id).stdout.txt"; $errF = Join-Path $Res "$($a.id).stderr.txt"
  $p = Start-Process -FilePath "python" -ArgumentList $argv -WorkingDirectory $repo -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
  Track $p "genesis" $a.id
  $code = Wait-Proc $p 7200
  return @{ exit = $code; stdout_tail = (Get-Content $outF -Tail 60) -join "`n"; stderr_tail = (Get-Content $errF -Tail 40 -ErrorAction SilentlyContinue) -join "`n" }
}

# Only one runner per root, by a named lock (12-16, F-043). A second copy waits up to 90 s (self-update hand-over) and
# then exits; nothing is killed. Children of an earlier runner that are still alive are reported, not stopped: the
# per-job VRAM gate below keeps new GPU work off a busy GPU.
$LockName = "Local\RENAT-PC-runner-" + ([BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($Root.ToLower()))).Replace("-", "").Substring(0, 12))
$RunLock = New-Object System.Threading.Mutex($false, $LockName); $got = $false
try { $got = $RunLock.WaitOne(90000) } catch [System.Threading.AbandonedMutexException] { $got = $true }
if (-not $got) { Log "another runner holds $LockName; this copy (pid $PID) exits without touching it"; exit }
Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Root "STOP")  # only the lock holder clears STOP
$orph = @(Owned-Alive | Where-Object { $_.runner_pid -ne $PID })
foreach ($x in $orph) { Log "still running from an earlier runner (left alone): pid $($x.pid) $($x.kind) job $($x.job)" }
Save-Owned $orph
$GpuTypes = @("server_start", "pyscript", "genesis", "run", "studio_start")
$Deferred = @{}
function Free-Vram { try { return [int]((& nvidia-smi.exe --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1).Trim()) } catch { return $null } }
# next runnable job: under GPU-HOLD only GPU jobs wait; a job with min_free_vram_mib waits until that much VRAM is free
function Pick-Job($hold) {
  foreach ($c in (Get-ChildItem $Jobs -Filter *.json | Sort-Object Name)) {
    try { $jj = Get-Content $c.FullName -Raw | ConvertFrom-Json } catch { return $c }
    $gpu = $GpuTypes -contains "$($jj.type)"; if ($null -ne $jj.gpu) { $gpu = [bool]$jj.gpu }
    $why = $null
    if ($gpu -and $hold) { $why = "GPU-HOLD" }
    elseif ($gpu -and $jj.min_free_vram_mib) { $fv = Free-Vram; if ($null -eq $fv) { $why = "free VRAM unknown (nvidia-smi failed)" } elseif ($fv -lt [int]$jj.min_free_vram_mib) { $why = "free VRAM $fv MiB < $($jj.min_free_vram_mib)" } }
    if ($why) { if ($script:Deferred[$c.BaseName] -ne $why) { Log "job $($c.BaseName) waits: $why"; $script:Deferred[$c.BaseName] = $why }; continue }
    return $c
  }
  return $null
}
Log "runner started at $Root (pid $PID), models at $Models"
while (-not (Test-Path (Join-Path $Root "STOP"))) {
  @{ alive = (Get-Date -Format o); pid = $PID; server_running = [bool]($script:Server -and -not $script:Server.HasExited); owned_alive = @(Owned-Alive).Count; waiting = @($script:Deferred.Keys | Where-Object { Test-Path (Join-Path $Jobs "$_.json") }) } | ConvertTo-Json | Set-Content (Join-Path $Res "heartbeat.json")
  # GPU time-sharing with the Table team (12-15, revised 12-16): while .\GPU-HOLD exists (and is < 6 h old) no new GPU job
  # starts; other jobs still run and the running job is never interrupted. Delete the file to release. An older file
  # is ignored (forgotten hold).
  if (Test-Path (Join-Path $Root "PAUSED-CASCADE")) { Start-Sleep -Seconds 10; continue }
  $gh = Join-Path $Root "GPU-HOLD"
  $hold = (Test-Path $gh) -and ((Get-Date) - (Get-Item $gh).LastWriteTime).TotalHours -lt 6
  if ((Test-Path $gh) -and -not $hold -and -not $script:StaleHoldLogged) { Log "GPU-HOLD older than 6 h is ignored (touch it to renew)"; $script:StaleHoldLogged = $true }
  if (-not (Test-Path $gh)) { $script:StaleHoldLogged = $false }
  if ($hold) {
    if (-not $script:HoldLogged) {
      Log "GPU-HOLD present: GPU jobs paused"; $script:HoldLogged = $true
      # free the VRAM this runner holds between jobs (the resident model server), then report what the GPU holds
      if ($script:Server -and -not $script:Server.HasExited) { try { $script:Server.Kill(); Log "GPU-HOLD: model server stopped" } catch {} }
    }
    $smi = "nvidia-smi"; $used = $null; $apps = @()
    try { $used = [int]((& $smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()) } catch {}
    try { $apps = @(& $smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null | Where-Object { $_ }) } catch {}
    $mine = @(Owned-Alive)
    @{ hold = $true; runner_idle = $true; runner_child_processes = $mine.Count; vram_used_mib = $used; gpu_compute_app_count = $apps.Count; at = (Get-Date -Format o) } | ConvertTo-Json | Set-Content (Join-Path $Res "gpu-hold.json")
  }
  if ((-not $hold) -and $script:HoldLogged) { Log "GPU-HOLD released"; $script:HoldLogged = $false; @{ hold = $false; at = (Get-Date -Format o) } | ConvertTo-Json | Set-Content (Join-Path $Res "gpu-hold.json") }
  # one job per pass, re-listed every time: jobs added while the queue runs are seen at the next job (F-024)
  foreach ($f in @(Pick-Job $hold | Where-Object { $_ })) {
    $id = $f.BaseName; $t0 = Get-Date
    try {
      $j = Get-Content $f.FullName -Raw | ConvertFrom-Json; $j | Add-Member -NotePropertyName id -NotePropertyValue $id -Force
      Log "job $id type=$($j.type) start"; Set-Awake $true
      Write-Result $id @{ id = $id; status = "running"; started = (Get-Date -Format o) }
      $t = "$($j.type)"
      if ($t -eq "probe") { $out = Job-Probe }
      elseif ($t -eq "fetch") { $out = Job-Fetch $j }
      elseif ($t -eq "fetch_json") { $out = Job-FetchJson $j }
      elseif ($t -eq "unzip") { $out = Job-Unzip $j }
      elseif ($t -eq "run") { $out = Job-Run $j }
      elseif ($t -eq "server_start") { $out = Job-ServerStart $j }
      elseif ($t -eq "server_stop") { $out = Job-ServerStop }
      elseif ($t -eq "http") { $out = Job-Http $j }
      elseif ($t -eq "genesis") { $out = Job-Genesis $j }
      elseif ($t -eq "self_update") { Move-Item -Force $f.FullName (Join-Path $Done $f.Name); Write-Result $id @{ id = $id; status = "ok"; result = "restarting" }; Log "self-update: restarting"; if ($script:Server -and -not $script:Server.HasExited) { $script:Server.Kill() }; Start-Process powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $Root "runner.ps1")); exit }
      elseif ($t -eq "pip_install") { $out = Job-PipInstall $j }
      elseif ($t -eq "train_env") { $out = Job-TrainEnv $j }
      elseif ($t -eq "eval_env") { $out = Job-EvalEnv $j }
      elseif ($t -eq "pyscript") { $out = Job-PyScript $j }
      elseif ($t -eq "fetch_async") { $out = Job-FetchAsync $j }
      elseif ($t -eq "fetch_finalize") { $out = Job-FetchFinalize $j }
      elseif ($t -eq "studio_start") { $out = Job-StudioStart $j }
      elseif ($t -eq "studio_stop") { $out = Job-StudioStop }
      elseif ($t -eq "kaggle") { $out = Job-Kaggle $j }
      elseif ($t -eq "ls_models") { $out = @(Get-ChildItem -Recurse $Models -File -ErrorAction SilentlyContinue | ForEach-Object { @{ path = $_.FullName.Substring($Models.Length); bytes = $_.Length } }) }
      else { throw "unknown job type: $t" }
      $sec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
      # a non-zero exit is a failed job even though the runner itself did not throw (F-041); say so in status and log
      $ex = $null; if ($out -is [hashtable] -and $out.ContainsKey("exit")) { $ex = $out.exit }
      $st = if ($ex -ne $null -and $ex -ne 0) { "failed" } else { "ok" }
      Write-Result $id @{ id = $id; status = $st; seconds = $sec; result = $out }
      Log "job $id $st$(if ($st -eq "failed") { " (exit $ex)" })"
      # cascade guard (F-040/F-042): 3 jobs in a row that fail within 30 s each pause the queue until PAUSED-CASCADE is deleted
      if ($st -eq "failed" -and $sec -lt 30) { $script:FastFail++ } else { $script:FastFail = 0 }
      if ($script:FastFail -ge 3) { "paused after 3 fast failures, last $id at $(Get-Date -Format o)" | Set-Content (Join-Path $Root "PAUSED-CASCADE"); Log "cascade guard: 3 fast failures in a row, queue paused (delete PAUSED-CASCADE to resume)"; $script:FastFail = 0 }
    } catch {
      Write-Result $id @{ id = $id; status = "error"; error = "$_"; seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1) }
      Log "job $id error: $_"
    }
    if (Test-Path $f.FullName) { Move-Item -Force $f.FullName (Join-Path $Done $f.Name) }  # a job file removed while queued must not kill the runner
  }
  if (-not (Get-ChildItem $Jobs -Filter *.json)) { Set-Awake $false }
  Start-Sleep -Seconds 3
}
if ($script:Server -and -not $script:Server.HasExited) { $script:Server.Kill() }
if ($script:Studio -and -not $script:Studio.HasExited) { $script:Studio.Kill() }
Save-Owned @(Owned-Alive)
try { $RunLock.ReleaseMutex() } catch {}
Log "runner stopped"
