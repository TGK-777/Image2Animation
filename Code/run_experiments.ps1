# Everything after image generation: split and filter, data report, training, evaluation, slides.
#   .\Code\run_experiments.ps1 [-Python <python.exe>] [-Work <data and checkpoint folder>]
# Needs <Work>\data\amateur (Code\data\amateur.py) and <Work>\data\synthetic\{sd15,dreamshaper} (Code\synth\generate.py).
param(
    [string]$Python = ".work\venv\Scripts\python.exe",
    [string]$Work = ".work",
    [switch]$DataOnly
)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot)
$env:PYTHONUTF8 = "1"

function Invoke-Step([string]$name, [string[]]$arguments) {
    $started = Get-Date
    $log = "$Work\out\$name.log"
    & $Python -u @arguments *> $log
    "{0}: exit {1} after {2:N1} minutes" -f $name, $LASTEXITCODE, ((Get-Date) - $started).TotalMinutes
    if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 15; throw "$name failed, see $log" }
}

New-Item -ItemType Directory -Force "$Work\out", "$Work\runs", "Results\eda" | Out-Null
$amateur = "$Work\data\amateur"
$a = "$Work\data\synthetic\sd15"
$b = "$Work\data\synthetic\dreamshaper"

foreach ($s in "sd15", "dreamshaper") {
    Invoke-Step "filter_$s" @("Code\synth\split_filter.py", "$Work\data\synthetic\$s")
    Copy-Item "$Work\data\synthetic\$s\filter_report.json" "Results\eda\filter_$s.json"
}
Invoke-Step "eda" @("Code\data\eda.py", "--set", "amateur=$amateur", "sd15=$a", "dreamshaper=$b", "--out", "Results\eda")
if ($DataOnly) { return }

# The same number of training steps for every run (10 epochs of the real set at batch 32).
$common = @("--batch", "32", "--steps", "1890")
$runs = [ordered]@{
    vit_real       = @{ train = @("$amateur\train.jsonl"); val = @("$amateur\val.jsonl") }
    vit_sd15       = @{ train = @("$a\train.jsonl"); val = @("$a\val.jsonl") }
    vit_dreamshaper = @{ train = @("$b\train.jsonl"); val = @("$b\val.jsonl") }
    vit_synth_both = @{ train = @("$a\train.jsonl", "$b\train.jsonl"); val = @("$a\val.jsonl", "$b\val.jsonl") }
    vit_real_synth = @{ train = @("$amateur\train.jsonl", "$a\train.jsonl", "$b\train.jsonl"); val = @("$amateur\val.jsonl") }
}
foreach ($name in $runs.Keys) {
    if (Test-Path "$Work\runs\$name\history.json") {
        $done = (Get-Content "$Work\runs\$name\history.json" -Raw | ConvertFrom-Json)
        if ($done.history.Count -gt $done.args.epochs) { "$name`: already trained"; continue }
    }
    $r = $runs[$name]
    Invoke-Step $name (@("Code\train\finetune.py", "--train") + $r.train + @("--val") + $r.val +
        @("--out", "$Work\runs\$name") + $common)
}

Invoke-Step "evaluate" @("Code\eval\evaluate_pose.py",
    "--test", "amateur=$amateur\test.jsonl", "synthetic_A=$a\test.jsonl", "synthetic_B=$b\test.jsonl",
    "--model", "synthetic A=$Work\runs\vit_sd15\best", "synthetic B=$Work\runs\vit_dreamshaper\best",
    "synthetic A+B=$Work\runs\vit_synth_both\best", "real drawings=$Work\runs\vit_real\best",
    "real + synthetic=$Work\runs\vit_real_synth\best",
    "--out", "Results\pose_eval")
Invoke-Step "slides" @("Code\make_slides.py")
