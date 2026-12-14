param(
    [string]$CarlaDir = $env:CARLA_ROOT,
    [string]$PythonExe = "",
    [switch]$Interactive,
    [int]$ControlPort = 8767
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

$Root = $PSScriptRoot
$Repo = Join-Path $Root "road_vision"
$AppDir = Join-Path $Root "road_bus_app"
$Bridge = Join-Path $AppDir "bridge.py"

# 1) Verify active ONNX models are installed
if (-not (Test-Path (Join-Path $Repo "models\wp_head_aux.onnx"))) {
    throw "v17 ONNX 모델이 없습니다. 먼저 .\scripts\setup_models.ps1 을 실행해 GitHub Releases(v17-models)에서 모델을 내려받으세요."
}

# 2) Resolve CARLA directory
if (-not $CarlaDir) {
    $Candidates = @(
        "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor",
        "C:\CARLA_0.9.15\WindowsNoEditor"
    )
    foreach ($c in $Candidates) {
        if (Test-Path $c) { $CarlaDir = $c; break }
    }
    if (-not $CarlaDir) {
        throw "CARLA 경로를 지정하세요. 예: .\run_demo_portable.ps1 -CarlaDir 'C:\CARLA_0.9.15\WindowsNoEditor'"
    }
}

# 3) Resolve Python executable
if (-not $PythonExe) {
    $VenvPy = Join-Path $CarlaDir "PythonAPI\examples\.venv310\Scripts\python.exe"
    if (Test-Path $VenvPy) {
        $PythonExe = $VenvPy
    } else {
        $PythonExe = "python"
    }
}

# 4) Check CARLA server (:2000)
$tcp = New-Object System.Net.Sockets.TcpClient
try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(1500) } catch { $ok = $false } finally { $tcp.Close() }
if (-not $ok) { throw "CarlaUE4가 127.0.0.1:2000에서 응답하지 않습니다. 먼저 CarlaUE4.exe를 실행하세요." }

# 5) Start Dashboard Bridge (:8765 — strictly CARLA read-only; optional localhost proxy when -Interactive)
$ControlUrl = "http://127.0.0.1:$ControlPort"
$tcp8765 = New-Object System.Net.Sockets.TcpClient
try { $b_ok = $tcp8765.ConnectAsync("127.0.0.1", 8765).Wait(800) } catch { $b_ok = $false } finally { $tcp8765.Close() }
if (-not $b_ok -and (Test-Path $Bridge)) {
    $BridgeArgs = "`"$Bridge`" --port 8765 --pythonapi `"$CarlaDir\PythonAPI`""
    if ($Interactive) {
        $BridgeArgs += " --control-url `"$ControlUrl`""
        Write-Host "Starting ROAD dashboard bridge on http://127.0.0.1:8765 (control proxy -> $ControlUrl) ..."
    } else {
        Write-Host "Starting ROAD dashboard bridge on http://127.0.0.1:8765 (read-only) ..."
    }
    $env:PYTHONPATH = "$AppDir;$CarlaDir\PythonAPI\carla"
    Start-Process -FilePath $PythonExe -ArgumentList $BridgeArgs -WindowStyle Minimized
    Start-Sleep -Seconds 2
} elseif ($b_ok -and $Interactive) {
    Write-Host "Note: Port 8765 is already active. Ensure bridge.py was launched with --control-url $ControlUrl for interactive controls."
}

# 6) Launch Hybrid-C FSD Autonomous Bus
$env:PYTHONPATH = "$Repo;$CarlaDir\PythonAPI\carla"
if (Test-Path "$Repo\reports\carla\calib.json") {
    $env:ROAD_CARLA_CALIB = "$Repo\reports\carla\calib.json"
} elseif (Test-Path "$Repo\reports\carla_laptop\r11_lane_only\calib.json") {
    $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json"
}

$RunArgs = @(
    "-m", "eval.carla_run",
    "--rows", "route9",
    "--large_map",
    "--route9_scen9",
    "--real_signals",
    "--stop_det", "onnx",
    "--quad_cam",
    "--opt", "preset=hybrid_c_active"
)
if ($Interactive) {
    $RunArgs += @("--live_control", "--live_control_port", "$ControlPort")
}

Set-Location $Repo
Write-Host "Dashboard:         http://127.0.0.1:8765"
Write-Host "3-Cam FSD v17 HUD: http://127.0.0.1:8766"
if ($Interactive) {
    Write-Host "Live Control:      $ControlUrl (Interactive Environment & FSD Telemetry HUD enabled)"
}
Write-Host "Running ROAD Hybrid-C FSD v17 Autonomous Bus (route9 + 9 scenarios + 3-cam wide (118deg) + dual bus-stop vision)..."
& $PythonExe @RunArgs
