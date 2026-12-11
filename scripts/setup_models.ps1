param(
    [string]$Tag = "v1.0-models",
    [string]$Repo = "ROAD-Autonomous/Road",
    [string]$LocalZip = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
$ModelsDir = Join-Path $Root "road_vision\models"
$ZipName = "road-models-v1.0.zip"
$TmpZip = Join-Path $env:TEMP $ZipName

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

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
} else {
    Write-Host "GitHub CLI(gh)가 설치되어 있지 않습니다." -ForegroundColor Yellow
    Write-Host "방법 1) gh 설치 후 실행: winget install --id GitHub.cli -e; gh auth login; .\scripts\setup_models.ps1"
    Write-Host "방법 2) 브라우저에서 https://github.com/$Repo/releases/tag/$Tag 의 $ZipName 을 다운로드 후:"
    Write-Host "        .\scripts\setup_models.ps1 -LocalZip `"$env:USERPROFILE\Downloads\$ZipName`""
    exit 1
}

Write-Host "[2/3] 모델 압축 해제 -> $ModelsDir"
Expand-Archive -Path $ZipPath -DestinationPath $ModelsDir -Force

Write-Host "[3/3] 필수 5종 ONNX 모델 무결성 확인..."
$Required = @(
    "wp_head_v2.onnx",
    "lathead_r18_rcv.onnx",
    "yolo11n_384x640.onnx",
    "busstop_det.onnx",
    "busstop_right_det.onnx",
    "light_cls.onnx"
)
$Missing = @()
foreach ($f in $Required) {
    $p = Join-Path $ModelsDir $f
    if (-not (Test-Path $p)) {
        $Missing += $f
    } else {
        $mb = [math]::Round((Get-Item $p).Length / 1MB, 2)
        Write-Host ("  OK  {0,-26} ({1,6} MB)" -f $f, $mb) -ForegroundColor Green
    }
}

if ($Missing.Count -gt 0) {
    throw "누락된 모델 파일: $($Missing -join ', ')"
}

Write-Host "`n완료! 이제 .\run_demo_portable.ps1 로 바로 자율주행 버스를 실행할 수 있습니다." -ForegroundColor Cyan
