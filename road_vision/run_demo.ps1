$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"
$Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"
$Bridge = "C:\Users\lsy\Downloads\road_bus_app_v13\road_bus_app\bridge.py"

$tcp = New-Object System.Net.Sockets.TcpClient
try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(1500) } catch { $ok = $false } finally { $tcp.Close() }
if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000. Please start CarlaUE4.exe first." }

$tcp8765 = New-Object System.Net.Sockets.TcpClient
try { $b_ok = $tcp8765.ConnectAsync("127.0.0.1", 8765).Wait(800) } catch { $b_ok = $false } finally { $tcp8765.Close() }
if (-not $b_ok -and (Test-Path $Bridge)) {
    Write-Host "Starting ROAD dashboard bridge on http://127.0.0.1:8765 ..."
    $env:PYTHONPATH = "C:\Users\lsy\Downloads\road_bus_app_v13\road_bus_app;$Carla\PythonAPI\carla"
    Start-Process -FilePath $Py -ArgumentList "`"$Bridge`" --port 8765 --pythonapi `"$Carla\PythonAPI`"" -WindowStyle Minimized
    Start-Sleep -Seconds 2
}

$env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
Set-Location $Repo

Write-Host "Dashboard:     http://127.0.0.1:8765"
Write-Host "4-Cam FSD HUD: http://127.0.0.1:8766"
Write-Host "Running ROAD Hybrid-C FSD Autonomous Bus (route9 + 9 scenarios + 4-way cam + dual bus-stop vision + dashboard)..."
& $Py -m eval.carla_run --rows route9 --large_map --route9_scen9 --real_signals --stop_det onnx --quad_cam --opt preset=hybrid_c_active
