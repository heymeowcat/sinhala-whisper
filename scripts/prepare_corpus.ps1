# Build the full Sinhala training corpora from a completed OpenSLR-52 download.
#
#   powershell -ExecutionPolicy Bypass -File scripts\prepare_corpus.ps1
#
# Steps, in order: index -> combine -> speaker-disjoint split -> probe/decode ->
# QC report. Idempotent: `decode --in-place` only probes files that are already
# 16 kHz mono, so re-running costs seconds, not 14 GB of audio.
#
# Assumes scripts\fetch_slr52.py has finished (see its docstring for layout).

param(
    [string]$Raw = "data\raw\slr52",
    [string]$Manifests = "data\manifests",
    [string]$Processed = "data\processed",
    [string]$QcReport = "reports\qc.md",
    [int]$Workers = 0,
    [switch]$SkipQc
)

$ErrorActionPreference = "Stop"
$python = ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "no venv at $python - run scripts\bootstrap.ps1 first" }

$step = 0
function Invoke-Step {
    param([string]$Name, [scriptblock]$Body)
    $script:step++
    $t0 = Get-Date
    Write-Host ""
    Write-Host "[$script:step] $Name" -ForegroundColor Cyan
    & $Body
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)" }
    Write-Host ("    {0:N1}s" -f ((Get-Date) - $t0).TotalSeconds) -ForegroundColor DarkGray
}

if (-not (Test-Path "$Manifests\raw_slr52.jsonl")) {
    Invoke-Step "index OpenSLR-52" {
        & $python -m sinhala_asr.prepare openslr52 --raw $Raw --tsv "$Raw\utt_spk_text.tsv" `
            --out "$Manifests\raw_slr52.jsonl"
    }
} else {
    Write-Host "[skip] $Manifests\raw_slr52.jsonl exists" -ForegroundColor DarkGray
}

Invoke-Step "combine sources" {
    & $python -m sinhala_asr.prepare combine --raw $Manifests --out $Manifests
}

Invoke-Step "speaker-disjoint split" {
    & $python -m sinhala_asr.prepare split --raw $Manifests --out $Manifests
}

# --in-place: OpenSLR-52 already ships 16 kHz mono PCM16 FLAC, so the "decode"
# pass only measures duration and SNR. Copying 14 GB would change nothing.
$decodeArgs = @("-m", "sinhala_asr.prepare", "decode", "--manifests", $Manifests, "--out", $Processed, "--in-place")
if ($Workers -gt 0) { $decodeArgs += @("--workers", $Workers) }
Invoke-Step "probe audio (in place)" { & $python @decodeArgs }

if (-not $SkipQc) {
    Invoke-Step "QC report" {
        & $python -m sinhala_asr.prepare qc --manifests $Manifests --out $QcReport
    }
}

Write-Host ""
Write-Host "done. manifests in $Manifests, QC in $QcReport" -ForegroundColor Green
Get-ChildItem "$Manifests\*.jsonl" | ForEach-Object {
    "{0,-16} {1,8:N0} rows  {2,7:N1} MB" -f $_.Name, (Get-Content $_.FullName | Measure-Object -Line).Lines, ($_.Length / 1MB)
}
