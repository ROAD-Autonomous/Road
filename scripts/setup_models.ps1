param(
    [string]$Tag = "v17-models",
    [string]$Repo = "ROAD-Autonomous/Road",
    [string]$LocalZip = "",
    [string]$DestDir = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
$ModelsDir = if ($DestDir) { $DestDir } else { Join-Path $Root "road_vision\models" }
$ZipName = "road-models-v17.zip"
$TmpZip = Join-Path $env:TEMP $ZipName

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

$DownloadedTmp = $false
if ($LocalZip -and (Test-Path $LocalZip)) {
    Write-Host "[1/3] 로컬 ZIP 파일 사용: $LocalZip"
    $ZipPath = $LocalZip
} elseif (Get-Command gh -ErrorAction SilentlyContinue) {
    Write-Host "[1/3] GitHub Releases($Repo @ $Tag)에서 모델 번들($ZipName) 다운로드 중..."
    if (Test-Path $TmpZip) { Remove-Item $TmpZip -Force }
    gh release download $Tag --repo $Repo --pattern $ZipName --dir $env:TEMP
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $TmpZip)) {
        throw "gh release download 실패. 'gh auth login' 상태를 확인하거나 Releases 페이지에서 수동으로 $ZipName 을 내려받은 뒤 -LocalZip 옵션으로 실행하세요."
    }
    $ZipPath = $TmpZip
    $DownloadedTmp = $true
} else {
    Write-Host "GitHub CLI(gh)가 설치되어 있지 않습니다." -ForegroundColor Yellow
    Write-Host "방법 1) gh 설치 후 실행: winget install --id GitHub.cli -e; gh auth login; .\scripts\setup_models.ps1"
    Write-Host "방법 2) 브라우저에서 https://github.com/$Repo/releases/tag/$Tag 의 $ZipName 을 다운로드 후:"
    Write-Host "        .\scripts\setup_models.ps1 -LocalZip `"$env:USERPROFILE\Downloads\$ZipName`""
    exit 1
}

Write-Host "[2/3] 모델 압축 해제 -> $ModelsDir"
Expand-Archive -Path $ZipPath -DestinationPath $ModelsDir -Force
if ($DownloadedTmp -and (Test-Path $TmpZip)) {
    Remove-Item $TmpZip -Force -ErrorAction SilentlyContinue
}

Write-Host "[3/3] 필수 6종 v17 ONNX 모델 존재 및 SHA256 무결성 확인..."
$Required = @(
    "wp_head_aux.onnx",
    "yolo11n_384x640.onnx",
    "yolo11n_192x320.onnx",
    "light_cls.onnx",
    "busstop_det.onnx",
    "busstop_right_det.onnx"
)

# Load expected SHA256 map from SHA256SUMS.txt (extracted or repo copy)
$SumsPath = Join-Path $ModelsDir "SHA256SUMS.txt"
if (-not (Test-Path $SumsPath)) {
    $SumsPath = Join-Path $Root "road_vision\models\SHA256SUMS.txt"
}
$ExpectedHashes = @{}
if (Test-Path $SumsPath) {
    foreach ($line in (Get-Content -Path $SumsPath -Encoding UTF8)) {
        $trim = $line.Trim()
        if (-not $trim -or $trim.StartsWith("#")) { continue }
        if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            $ExpectedHashes[$Matches[2].Trim()] = $Matches[1].ToLowerInvariant()
        }
    }
} else {
    throw "SHA256SUMS.txt 파일을 찾을 수 없습니다: $SumsPath"
}

$Missing = @()
$Mismatches = @()
foreach ($f in $Required) {
    $p = Join-Path $ModelsDir $f
    if (-not (Test-Path $p)) {
        $Missing += $f
        continue
    }
    $mb = [math]::Round((Get-Item $p).Length / 1MB, 2)
    $actual = (Get-FileHash -Path $p -Algorithm SHA256).Hash.ToLowerInvariant()
    if (-not $ExpectedHashes.ContainsKey($f)) {
        $Mismatches += "${f} (SHA256SUMS.txt 항목 누락)"
    } elseif ($actual -ne $ExpectedHashes[$f]) {
        $Mismatches += "${f} (expected $($ExpectedHashes[$f].Substring(0,12)), actual $($actual.Substring(0,12)))"
    } else {
        Write-Host ("  OK  {0,-24} ({1,6} MB)  sha256:{2}..." -f $f, $mb, $actual.Substring(0, 12)) -ForegroundColor Green
    }
}

if ($Missing.Count -gt 0) {
    throw "누락된 모델 파일: $($Missing -join ', ')"
}
if ($Mismatches.Count -gt 0) {
    throw "SHA256 무결성 불일치: $($Mismatches -join '; ')"
}

Write-Host "`n완료! 6/6 v17 ONNX 모델 SHA256 무결성 검증 통과. 이제 .\run_demo_portable.ps1 -Interactive 로 실행할 수 있습니다." -ForegroundColor Cyan
