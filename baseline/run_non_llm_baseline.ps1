<#
.SYNOPSIS
Reproduces the Phase 10 non-LLM baseline (extractive) from a clean terminal
without modifying or overwriting existing baseline artifacts.
Writes outputs to a new timestamped folder under baseline/reruns/<timestamp>/.
#>

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Expected virtual environment Python at $PythonExe"
}

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$RunDir = Join-Path $RepoRoot "baseline\reruns\$Timestamp"
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

$OutPrefix = "baseline/reruns/$Timestamp/dev_extractive"
Write-Host "Running clean non-LLM baseline into $RunDir ..."

& $PythonExe run_evaluation.py `
    --benchmark data/eval_set_dev.json `
    --mode hybrid_federated `
    --provider extractive `
    --top-k 5 `
    --out-prefix $OutPrefix `
    --save-details

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Rerun complete. Artifacts saved under: $RunDir"
