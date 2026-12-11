# CARLA 검증 실행 (CARLA 0.9.15, Town10HD_Opt) — CARLA 미검증 코드

이 저장소를 `C:\Users\lsy\Desktop\road_vision` 에 복사해 두었다고 가정한다(아래 명령이 경로를 확인한다).
CarlaUE4.exe 가 이미 실행 중(127.0.0.1:2000)이어야 한다. PowerShell 창에 블록 하나를 통째로 붙여 넣으면 된다. 순서는 **1 doctor → 2 calib → 3 평가**이며, 앞 단계가 통과해야 다음 단계로 간다.
R10: 파이썬 패키지는 numpy 1.26.4 + OpenCV 5.1.0이다(노트북 결정). `pip install -r requirements-carla.txt`(carla, numpy 1.26.4, onnxruntime, matplotlib, pytest) 다음에 OpenCV를 **`pip install --no-deps opencv-python-headless==5.1.0.95`** 로 따로 설치한다. 5.1.0 휠이 numpy>=2를 선언하므로 `--no-deps`가 없으면 pip가 numpy를 2.x로 바꾼다. 그래서 `pip check`는 "has requirement numpy>=2"를 보고하는데, 예상된 것이며 실패로 보지 않는다(블록도 pip check를 실행하지 않는다). 5.1.0이 numpy 1.26.4에서 실제로 도는 근거: reports/r9/cv_compat.md(박스 22개 연산·파이프라인 해시 일치), 노트북 `eval.cv_smoke` FAIL 0. 각 블록 첫 줄은 PowerShell 5.1 출력 인코딩을 UTF-8로 맞춰 한글이 깨지지 않게 한다.
박스에서는 carla 모듈을 흉내 낸 스텁(tests/fake_carla.py)으로 import·좌표/제어 변환·시나리오 로딩·짧은 루프 실행만 확인했다.
실제 CARLA 서버에서는 한 번도 돌리지 않았다.
## 실행 순서 (3단계)

### 1단계: doctor (1분 이내)

```powershell
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo  = "C:\Users\lsy\Desktop\road_vision"
$Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
if (-not (Test-Path "$Repo\eval\carla_doctor.py")) { throw "road_vision 저장소가 $Repo 에 없습니다. 먼저 이 폴더로 복사하세요." }
if (-not (Test-Path "$Carla\PythonAPI\carla")) { throw "CARLA PythonAPI 폴더가 없습니다: $Carla\PythonAPI\carla" }
$Venv = @("$Repo\.venv310", "$Carla\PythonAPI\examples\.venv310", "$Carla\.venv310", "C:\Users\lsy\Desktop\Carla-Autoware\.venv310", "C:\Users\lsy\.venv310") |
        Where-Object { Test-Path "$_\Scripts\python.exe" } | Select-Object -First 1
if (-not $Venv) { throw ".venv310 을 찾지 못했습니다 (확인한 위치: $Repo, $Carla\PythonAPI\examples, $Carla, C:\Users\lsy\Desktop\Carla-Autoware, C:\Users\lsy)" }
$Py = "$Venv\Scripts\python.exe"
$env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 가 127.0.0.1:2000 에서 응답하지 않습니다. CarlaUE4.exe 를 먼저 실행하세요." }
& $Py -c "import sys, carla, numpy, cv2, onnxruntime; sys.exit(0 if numpy.__version__ == '1.26.4' and cv2.__version__.startswith('5.1') else 1)"
if ($LASTEXITCODE -ne 0) { & $Py -m pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless; & $Py -m pip install -r "$Repo\requirements-carla.txt"; & $Py -m pip install --no-deps "opencv-python-headless==5.1.0.95" }
Set-Location $Repo
& $Py -m eval.carla_doctor
if ($LASTEXITCODE -ne 0) { throw "doctor FAIL: 위 [FAIL] 줄의 해결 방법을 따른 뒤 다시 실행하세요. 2단계로 넘어가지 마세요." }
```

출력에서 볼 것:
- 마지막 줄이 `=== carla_doctor: FAIL 0개`여야 한다. FAIL이 있으면 그 줄의 `-> 해결:`을 따르고 1단계를 다시 실행한다.
- `[PASS] camera_frame`: 640x360, fov 90.000, f 320.00 px이어야 한다. `reports\carla\doctor_frame.png`를 열어 도로가 보이는지(버스 차체가 화면을 가리지 않는지) 눈으로 확인한다.
- `[PASS] control_sign`: yaw 변화가 +(오른쪽)이어야 한다.
- `[INFO] vehicle_geometry`: max_steer_angle과 축간거리를 확인한다.
- `tick_latency`가 수백 ms이면 평가가 오래 걸린다. 점수에는 영향이 없다(동기 모드).

### 2단계: calib (추정 2–4분, 실측 전; 빈 직선 120 m에서 페달·회전·원점 높이 측정)

```powershell
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo  = "C:\Users\lsy\Desktop\road_vision"
$Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
if (-not (Test-Path "$Repo\eval\carla_calib.py")) { throw "road_vision 저장소가 $Repo 에 없습니다. 먼저 이 폴더로 복사하세요." }
if (-not (Test-Path "$Carla\PythonAPI\carla")) { throw "CARLA PythonAPI 폴더가 없습니다: $Carla\PythonAPI\carla" }
$Venv = @("$Repo\.venv310", "$Carla\PythonAPI\examples\.venv310", "$Carla\.venv310", "C:\Users\lsy\Desktop\Carla-Autoware\.venv310", "C:\Users\lsy\.venv310") |
        Where-Object { Test-Path "$_\Scripts\python.exe" } | Select-Object -First 1
if (-not $Venv) { throw ".venv310 을 찾지 못했습니다 (확인한 위치: $Repo, $Carla\PythonAPI\examples, $Carla, C:\Users\lsy\Desktop\Carla-Autoware, C:\Users\lsy)" }
$Py = "$Venv\Scripts\python.exe"
$env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 가 127.0.0.1:2000 에서 응답하지 않습니다. CarlaUE4.exe 를 먼저 실행하세요." }
& $Py -c "import sys, carla, numpy, cv2, onnxruntime; sys.exit(0 if numpy.__version__ == '1.26.4' and cv2.__version__.startswith('5.1') else 1)"
if ($LASTEXITCODE -ne 0) { & $Py -m pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless; & $Py -m pip install -r "$Repo\requirements-carla.txt"; & $Py -m pip install --no-deps "opencv-python-headless==5.1.0.95" }
Set-Location $Repo
& $Py -m eval.carla_calib
if ($LASTEXITCODE -ne 0) { throw "calib 중단(예외/타임아웃): 위 오류를 확인하고 CarlaUE4 재시작 후 2단계를 다시 실행하세요." }
Get-Content -Encoding UTF8 "$Repo\reports\carla\calib.json"
```

출력에서 볼 것:
- 네 줄 `origin_h`, `thr_map`, `brk_map`, `wheelbase_eff`가 각각 PASS 또는 WARN이다.
  - PASS 항목만 `reports\carla\calib.json`에서 `carla_bridge/config.py`로 자동 적용된다.
  - WARN이면 기본 추정값(가속 1.5 / 감속 5.0 m/s², sim 축간거리 6.0 m, bbox 기준 원점)을 유지한다.
- R9: `thr_map` 정상 범위는 (0.3, 8.0) m/s²다(상한 = 마른 노면 마찰 한계 μg ≈ 0.8 × 9.81). R11: `brk_map` 정상 범위는 CARLA 실측 기준 (2.0, 20.0) m/s²다(R9a 실측 최대 16.336 + 약 20 %). 표 값은 v ≥ 3 m/s 구간 적합값을 쓴다(없으면 0.5 m/s 바닥까지의 적합값). `brake` 줄은 이제 throttle로 10 m/s까지 달린 뒤 제동하며, `start 10.x m/s`와 단계마다 5개 이상 샘플이 나와야 한다.
- `thr_map`: throttle 단계별 가속이 증가해야 한다. 0.2에서 가속이 0이면 그 단계는 표에서 빠진다.
- `wheelbase_eff`: 세 steer 값의 L이 15 % 안에서 비슷하고, `steer + → yaw + 일치`여야 한다.
- `origin_h`: bbox 바닥이 ±0.3 m 안이어야 한다. 카메라 마운트 z가 함께 출력된다.
- 맨 처음 `[WARN] 맵에 차량 N대`가 나오면 CarlaUE4를 재시작하고 다시 실행한다. 남은 차가 측정 경로를 막을 수 있다.
- 마지막 줄의 `적용 [...]` 목록이 3단계에서 쓰일 보정값이다. 3단계 시작 때도 `calib:` 줄로 다시 출력된다.

### 3-0단계 (R10): lane_only 한 행 + 프레임 덤프 — 차선 유지만 먼저 확인

ZIP으로 받은 저장소(`C:\Users\lsy\Downloads\road_vision_r9\road_vision`)에서 보행자·차량 없는 `lane_only` 행만 돌리고, 10프레임마다 원본·오버레이 PNG와 매 프레임 CSV(`t, gt_lat_m, est_lat_m, steer, v, brake_reason` 등)를 `reports\carla\dump_lane_only_<시각>\`에 쓴다. 시작 속도는 실제 throttle 프리롤(채점 제외)로 만든다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\eval\carla_dump.py")) { throw "R10 code not found in $Repo (unzip the new ZIP there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r9a\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo; & $Py -m eval.carla_run --rows lane_only --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_lane_only_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER: $($D.FullName)"
```

출력에서 볼 것: `pre-roll {... 'v_start': ..., 'reached_v0': True ...}`, 마지막 `DUMP FOLDER:` 경로. 그 폴더와 `reports\carla\carla_*.json`을 보내 주면 된다.

R11 재실행(같은 명령, R11 코드): 다음을 확인한다.
- 시작 줄 `calib:` 목록에 `BRK_MAP`이 있어야 한다. R9a calib.json의 brk_map(최대 16.336 m/s²)은 예전 정상 범위 (2, 12) 때문에 WARN이었고, R11부터 CARLA 기준 범위 (2, 20)으로 다시 검사해 적용한다.
- 결과 JSON 행에 `cam_fwd_m`(카메라→뒤차축, R10 실측 7.755 m)이 나온다. 플래너는 이 값을 쓴다(합성 시뮬은 8.6 m 그대로).
- `frames.csv`에 `cw_x_m`(횡단보도 검출 거리)과 `cw_d_m`(추적 거리) 열이 추가된다. t=0 근처 `brake`는 횡단보도 감속 상한 2.5 m/s² × 제동표로 약 0.09 이하가 기대값이다(CARLA 미검증).
- 제동표를 v ≥ 3 m/s 구간으로 다시 맞추려면 2단계 calib를 R11 코드로 한 번 더 돌린다. `brake` 줄의 `v>=3.0 m/s only:` 값이 표에 들어간다.

R12 A/B (같은 블록에서 마지막 실행 줄만 바꾼다): `lane_only`(기존 조향)와 `lane_only_mem`(LaneMemory 조향, R12 실험)을 연달아 돌린다.

```powershell
Set-Location $Repo; & $Py -m eval.carla_run --rows lane_only,lane_only_mem --dump 10
Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_lane_only*" | Sort-Object LastWriteTime | Select-Object -Last 2 | ForEach-Object { Write-Host "DUMP FOLDER: $($_.FullName)" }
```

볼 것: 두 행의 `lane_departures`, `mean_lat_err_m`, 그리고 frames.csv에서 t 24–29 s(커브 탈출) `gt_lat_m` 최대값. `lane_only_mem`은 이 A/B 행에서만 켜진다(합성 시뮬 전체에서 켜면 회귀, R12.md).

### 3-1단계 (R13): route_ppt — Town10 4정류장 외곽 순환 1바퀴(약 638 m) + 정류장 정차 + 정차 전 원본 프레임 수집

BusStop5에서 출발해 BusStop2 → BusStop3 → BusStop4 → BusStop5 순서로 돈다. 정류장마다 15 s 정차한 뒤 출발한다.
- 경로점: `carla_bridge/route_ppt.json`(road_bus_app_4stop/config.json에서 복사)
- 차선 유지: lane_mem ON
- 정차 위치: 아직 학습된 정류장 검출기가 없다. 그래서 내비 힌트(오도메트리 기준 "다음 정류장까지 약 N m") 위치에 서고, 결과 JSON에 `vision: false`로 표시된다.
- 프레임 수집: 정류장 전 60 m 구간의 원본 프레임이 정답 거리(GT)와 함께 저장된다. 이 프레임으로 검출기를 만든다.
- 이 행은 CARLA 미검증이다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\eval\carla_route.py")) { throw "R13 code not found in $Repo (unzip the new ZIP there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo; & $Py -m eval.carla_run --rows route_ppt --dump 10
$S = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "stops_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "STOP FRAMES: $($S.FullName)"
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER: $($D.FullName)"
```

출력에서 볼 것:
- `route_ppt: y sign ...` 줄
  - 경로점의 y 부호(+1 또는 −1)는 맵 차선에 투영해서 자동으로 고른다. 두 부호 모두 2 m 안에 맞지 않거나 진행 방향이 차선과 30° 넘게 어긋나면 그 행은 `error`로 끝난다.
- `stops (route s):` 줄에 정류장 4개의 경로 위치가 나온다.
- 결과 JSON의 `stops` 항목에 정류장마다 다음이 들어간다.
  - `stop_err_m`: GT 기준. 버스 앞 범퍼 − 정류장 위치이고, + 는 지나쳐 선 것이다.
  - `dwell_s`
  - `vision`
  - `t_stop`
- 결과 JSON의 다른 항목: `stops_done` / `stops_total`, `y_sign`
- 보내 줄 것: `STOP FRAMES:` 폴더 전체(`stopN_<t>.png`와 `stops_frames.csv`, 열은 file, t, stop_id, hint_m, gt_dist_m, v, state), `DUMP FOLDER:`의 frames.csv, `reports\carla\carla_*.json`

### 3-4단계 (R14): route9 — Town10 9정류장 순환 1바퀴(1813.6 m)

stop1에서 출발해 stop2 → … → stop9 → stop1 순서로 돈다. 정류장마다 15 s 정차한다. 시간 제한 1500 s.
- 경로점·정류장: `carla_bridge/route9.json`(`/workspace/road_bus_app/config.json`에서 복사, 원본 sha256 기록)
- y 부호와 진행 방향은 route_ppt와 같은 방법으로 실행 중에 고른다.
- 턴바이턴 힌트(경로 폴리라인에서 13개 회전: 좌 6, 우 7)와 정류장 로직(내비 힌트 + 비전 검출기 자리, 지금은 힌트 위치 정차 `vision: false`), lane_mem ON, R14 CARLA_OPTS.
- 이 행은 CARLA 미검증이다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\carla_bridge\route9.json")) { throw "R14 route9 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo; & $Py -m eval.carla_run --rows route9 --dump 10
$S = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "stops_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "STOP FRAMES: $($S.FullName)"
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER: $($D.FullName)"
$J = Get-ChildItem "$Repo\reports\carla" -Filter "carla_*.json" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "RESULT JSON: $($J.FullName)"
```

출력에서 볼 것: `route9: y sign ...`, `stops (route s): ...`(9개), `nav turns ...`(13개) 줄. 보내 줄 것: `STOP FRAMES:` 폴더 전체(정류장 검출기 튜닝 자료), `DUMP FOLDER:`의 frames.csv와 png, `RESULT JSON:`, 콘솔 로그.

### 3-5단계 (R14): 정류장 셸터 검출기(OpenCV, 기본 OFF) 튜닝

route_ppt나 route9를 한 번 돌려 `STOP FRAMES:` 폴더가 생기면, 그 폴더로 검출기를 채점하고 파라미터를 고른다. 박스에서 돌려도 되고 노트북에서 돌려도 된다. 검출기는 합성 이미지로만 시험했으므로 CARLA 미검증이다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\eval\shelter_score.py")) { throw "R14 shelter code not found in $Repo (unzip the new code there)" }
$S = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "stops_route*" | Sort-Object LastWriteTime | Select-Object -Last 1; if (-not $S) { throw "no stops_route* folder under $Repo\reports\carla (run 3-1 or 3-4 first)" }
Set-Location $Repo; & $Py -m eval.shelter_score $S.FullName --out "$Repo\reports\carla\shelter_score"
```

결과는 `shelter_score.json`(파라미터 조합별 recall, false_rate, mae_m, offset_m), `shelter_score_frames.csv`(프레임별 후보 특징), `shelter_score_best_params.json`이다. 실제 프레임에서 false_rate가 0이고 recall이 충분하면, best_params를 `carla_bridge\shelter_params.json`으로 복사한다. 그런 다음 `--stop_det cv`를 붙여 다시 돈다(예: `& $Py -m eval.carla_run --rows route9 --dump 10 --stop_det cv`). TcpClient 포트 확인 줄은 3-4단계와 같다. 결과 JSON의 `stops[].vision`이 true면 검출기가 정차 위치를 정한 것이다.

### 3-27단계 (HYBRID2): rec_r34 seg/ 전송 → NPC·신호·actor 박스 녹화(약 22k 프레임) → 개수 확인

변경 요약 (전부 오프라인 / CARLA 미검증, 근거 `reports/design/HYBRID2_RESULT.md`). 기본값은 하나도 바뀌지 않았다. 아래 스위치는 명령에 붙일 때만 켜진다.
- `--npc_vehicles N --npc_walkers M [--npc_seed S]`: TM 자동주행 차량과 AI 보행자를 시드로 고정해 spawn한다(`carla_bridge/npc.py`). 경로 시작점 주변 40 m 안에는 spawn하지 않고, 끝나면(예외가 나도) 모두 지운다. `--npc_seed`를 주지 않으면 `--seed`를 쓴다.
- `--rec_actors` (`--record` 필요): instance segmentation 카메라를 RGB와 같은 자리에 붙이고 `inst/<n>.png`로 저장한다. 또 프레임마다 `actors.jsonl`을 쓴다. 내용은 차량·보행자·신호등의 2D 박스(3D bbox를 카메라 내부 파라미터로 투영), track id, 거리, 잘림, 가시율(instance → semantic 순), 신호 상태, ego 차로 신호 여부다.
- `--real_signals`: 경로 행에서 신호를 초록으로 고정하지 않는다. 전문가 운전자(`--driver expert`)는 적신호에서 선다.
- `--weather 이름`: `carla.WeatherParameters` 프리셋(ClearNoon, WetCloudyNoon …). 주지 않으면 지금 날씨 그대로다.
- `python -m carla_bridge.to_yolo 폴더 --count_only`: 목표 개수(차량 프레임 ≥5000, 보행자 ≥1500, 신호등 ≥1500, 그중 ego 차로 적·황 ≥300)를 확인한다. `--draw 30 --draw_dir 폴더`를 붙이면 박스 오버레이 JPG를 만든다(녹화 폴더 밖에만 쓴다).
- 투영과 instance id = actor id 가정은 실제 CARLA에서 아직 확인하지 않았다. 그래서 (b-1)의 오버레이를 눈으로 보고 박스가 차·사람·신호등에 맞을 때만 (b-2)로 간다.

머리말 (3-26과 같고 확인 파일과 변수만 다르다):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_hybrid2_rec.py")) { throw "HYBRID2 code not found in $Repo (run (0) first)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
$Rec37 = "$Repo\reports\carla\rec_r37_actors"; $Ov37 = "C:\Users\lsy\Downloads\rec_r37_overlays"
$XA = @("--driver", "expert", "--record", $Rec37, "--rec_hz", "10", "--rec_actors", "--real_signals")
$NPC = @("--npc_vehicles", "40", "--npc_walkers", "80"); $NPCS = @("--npc_vehicles", "20", "--npc_walkers", "40")
function Count37 { & $Py -m eval.data_check $Rec37 --overlays 10; & $Py -m carla_bridge.to_yolo $Rec37 --count_only --draw 30 --draw_dir $Ov37 }
Set-Location $Repo
```

(0) 코드 배포. Downloads에서 가장 최근의 `road_vision_*_lean.zip`을 저장소 위에 풀어 덮어쓴다(지우는 파일 없음, venv 그대로). 출력된 sha256이 보고서의 ZIP sha256과 같아야 한다.

```powershell
$Z = Get-ChildItem "C:\Users\lsy\Downloads" -File -Filter "road_vision_*_lean.zip" | Sort-Object LastWriteTime | Select-Object -Last 1; if (-not $Z) { throw "no road_vision_*_lean.zip in C:\Users\lsy\Downloads" }; Write-Host "ZIP $($Z.FullName) sha256 $((Get-FileHash $Z.FullName -Algorithm SHA256).Hash)"; Expand-Archive -Path $Z.FullName -DestinationPath "C:\Users\lsy\Downloads\road_vision_r9" -Force; $Py = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor\PythonAPI\examples\.venv310\Scripts\python.exe"; Set-Location "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $env:PYTHONPATH = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; & $Py -m eval.carla_run --help | Select-String "npc_vehicles|rec_actors|real_signals|weather"
```

마지막 줄에 네 스위치가 모두 보여야 한다.

(a) rec_r34의 seg/를 DGX로 보낸다. R35와 같은 방식이다(`reports/carla_laptop/r35/PROGRESS.md`). DGX 192.168.0.209:8765에 범위를 좁힌 수신기를 띄우는데, 노트북 192.168.0.95의 PUT만, 이름이 `rec_r34_seg.tar.part`로 시작하는 파일만 받고 30분 뒤 스스로 끝난다. ssh 키나 계정은 건드리지 않는다. 원본 seg 폴더는 그대로 두고, 묶음 tar도 Downloads에 그대로 둔다.

a-1 DGX 셸 (먼저 띄운다. 수신기 코드는 `~/rv35/hybrid2_code`에 이미 있다):

```bash
test -f ~/rv35/hybrid2_code/road_vision/eval/lan_recv.py && hostname -I && python3 ~/rv35/hybrid2_code/road_vision/eval/lan_recv.py --bind 192.168.0.209 --allow 192.168.0.95 --prefix rec_r34_seg.tar.part --dest ~/rv35/incoming --minutes 30 --expect 1
```

a-2 노트북 PowerShell (머리말 없이 단독 실행):

```powershell
$ErrorActionPreference = "Stop"; $Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $T = "C:\Users\lsy\Downloads\rec_r34_seg.tar"
if (-not ((Get-NetIPAddress -AddressFamily IPv4).IPAddress -contains "192.168.0.95")) { throw "this laptop is not 192.168.0.95 (the DGX receiver accepts only that IP)" }
$Dirs = @(Get-ChildItem "$Repo\reports\carla\rec_r34" -Directory | Where-Object { Test-Path (Join-Path $_.FullName "seg") } | ForEach-Object { "rec_r34/$($_.Name)/seg" }); Write-Host "seg folders: $($Dirs.Count)"; if ($Dirs.Count -eq 0) { throw "no rec_r34\*\seg folders under $Repo\reports\carla" }
tar -cf $T -C "$Repo\reports\carla" @Dirs; $H = (Get-FileHash $T -Algorithm SHA256).Hash.ToLower(); Write-Host "LAPTOP sha256 $H bytes $((Get-Item $T).Length)"
$R = (curl.exe -sS --fail -T $T "http://192.168.0.209:8765/rec_r34_seg.tar.part00" | Out-String).Trim(); Write-Host "DGX    sha256 $R"; if ($R -ne $H) { throw "sha256 mismatch: do not unpack on the DGX" } else { Write-Host "TRANSFER OK" }
```

a-3 DGX 셸: 기존 rec_r34 폴더에 seg/만 더한다(`--keep-old-files`: 같은 이름 파일이 있으면 멈추고 덮어쓰지 않는다). 그다음 run별로 라벨 수와 seg 수를 센다.

```bash
sha256sum ~/rv35/incoming/rec_r34_seg.tar.part00 && tar -xf ~/rv35/incoming/rec_r34_seg.tar.part00 --keep-old-files -C ~/rv35/road_vision/data && cd ~/rv35/road_vision/data && for d in rec_r34/*/; do [ -f "$d/labels.jsonl" ] && echo "$(basename $d) labels $(wc -l < $d/labels.jsonl) seg $(ls $d/seg 2>/dev/null | wc -l)"; done
```

(b) 녹화 (머리말을 먼저 붙인다). 원시 프레임은 학습 데이터이므로 지우지 않는다.
- 기준: rec_r34에서 잰 한 바퀴 프레임 수(10 Hz)는 route9 3,386 / 3,253, route_ppt 2,365 / 2,368 / 2,394다.
- 따라서 route9 4바퀴 + route_ppt 4바퀴로 약 22k 프레임에 ppt 시나리오 행이 더해진다. NPC 때문에 기다리는 시간은 이 계산에 들어 있지 않다.
- route9는 ClearNoon으로, route_ppt는 ClearNoon 2바퀴와 WetCloudyNoon 2바퀴로 돈다. 시나리오 행은 NPC를 줄여서(차 20, 보행자 40) 돈다.

b-1 짧은 확인: route_ppt 20–170 m 1회 → 검사와 오버레이.
- `C:\Users\lsy\Downloads\rec_r37_overlays`의 JPG에서 굵은 박스(주황 = 차, 분홍 = 사람, 초록 = 신호등)가 실제 물체에 맞는지 본다.
- data_check에 ERROR가 없고 inst·actors 수가 frames와 같은지 본다.
- 둘 다 맞을 때만 b-2로 간다.

```powershell
$free = [math]::Round((Get-PSDrive C).Free / 1GB, 1); Write-Host "C: free $free GB"; if ($free -lt 15) { throw "need at least 15 GB free on C: (rec_r34: 4.3 GB per 40.8k frames, inst PNG comes on top)" }
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 20 --end_s 170 --reps 1 --seed 300 --weather ClearNoon @XA @NPC
Count37; Invoke-Item $Ov37
```

b-2 본 녹화 (몇 시간 걸린다. 한 블록으로 붙인다):

```powershell
foreach ($k in 301..304) { Test-Carla; & $Py -m eval.carla_run --rows route9 --seed $k --weather ClearNoon @XA @NPC }
foreach ($k in 311..312) { Test-Carla; & $Py -m eval.carla_run --rows route_ppt --seed $k --weather ClearNoon @XA @NPC }
foreach ($k in 313..314) { Test-Carla; & $Py -m eval.carla_run --rows route_ppt --seed $k --weather WetCloudyNoon @XA @NPC }
foreach ($k in 321..322) { Test-Carla; & $Py -m eval.carla_run --rows route_ppt_scen --seed $k --weather ClearNoon @XA @NPCS }
Count37
```

b-3 목표를 채우지 못했을 때만: route9를 한 바퀴씩 더 돌고 매번 다시 센다(최대 4바퀴, `TARGETS ALL OK`가 나오면 멈춘다).

```powershell
foreach ($k in 305..308) { $c = & $Py -m carla_bridge.to_yolo $Rec37 --count_only; $c | Select-Object -Last 6; if ($c -match "TARGETS ALL OK") { break }; Test-Carla; & $Py -m eval.carla_run --rows route9 --seed $k --weather ClearNoon @XA @NPC }
Count37
```

(c) 녹화를 DGX로 보낸다 (a와 같은 수신기, 이름은 `rec_r37.tar.part`, 1 GiB씩 나눈다).

c-1 DGX 셸:

```bash
python3 ~/rv35/hybrid2_code/road_vision/eval/lan_recv.py --bind 192.168.0.209 --allow 192.168.0.95 --prefix rec_r37.tar.part --dest ~/rv35/incoming --minutes 60
```

c-2 노트북 PowerShell (머리말 없이 단독 실행):

```powershell
$ErrorActionPreference = "Stop"; $Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $T = "C:\Users\lsy\Downloads\rec_r37.tar"
tar -cf $T -C "$Repo\reports\carla" rec_r37_actors; Write-Host "TAR sha256 $((Get-FileHash $T -Algorithm SHA256).Hash.ToLower()) bytes $((Get-Item $T).Length)"
$fs = [IO.File]::OpenRead($T); $buf = New-Object byte[] (64MB); $i = 0; while ($fs.Position -lt $fs.Length) { $p = "{0}.part{1:D2}" -f $T, $i; $o = [IO.File]::Create($p); $left = [Math]::Min(1GB, $fs.Length - $fs.Position); while ($left -gt 0) { $n = $fs.Read($buf, 0, [int][Math]::Min($buf.Length, $left)); $o.Write($buf, 0, $n); $left -= $n }; $o.Close(); $i++ }; $fs.Close()
Get-ChildItem "$T.part*" | ForEach-Object { $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(); $r = (curl.exe -sS --fail -T $_.FullName "http://192.168.0.209:8765/$($_.Name)" | Out-String).Trim(); Write-Host "$($_.Name) laptop $h dgx $r"; if ($r -ne $h) { throw "sha256 mismatch on $($_.Name)" } }; Write-Host "TRANSFER OK"
```

c-3 DGX 셸: 조각을 다시 합친다. 합친 tar의 sha256이 c-2의 `TAR sha256`과 같을 때만 푼다. 그다음 개수를 다시 센다(코드는 `~/rv35/hybrid2_code`).

```bash
cat ~/rv35/incoming/rec_r37.tar.part* > ~/rv35/rec_r37.tar && sha256sum ~/rv35/rec_r37.tar && tar -xf ~/rv35/rec_r37.tar --keep-old-files -C ~/rv35/road_vision/data && cd ~/rv35/hybrid2_code/road_vision && ~/rv35/.venv/bin/python -m carla_bridge.to_yolo ~/rv35/road_vision/data/rec_r37_actors --count_only
```

출력에서 볼 것:
- (a) `TRANSFER OK`, a-3의 run마다 `labels N seg N`이 같은지.
- (b) 각 실행 로그의 `npc: 40/40 vehicles, 80/80 walkers`. data_check의 `inst`, `actors` 수(frames와 같아야 함). `actor counts` 네 줄과 `TARGETS ALL OK`. 결과 JSON의 `aborted`(정체 중단)와 `collision`.
- 오버레이에서 박스가 물체보다 계속 위·아래로 밀리거나 크기가 다르면 투영이 틀린 것이다. 그때는 녹화를 멈추고 오버레이 3–4장을 보낸다.
- 보낼 것: 콘솔 로그 전체(각 블록), `C:\Users\lsy\Downloads\rec_r37_overlays`의 JPG 몇 장, c-2/c-3의 sha256 두 줄.

### 3-26단계 (R36): 회복 데이터 수집(DAgger-lite) → DGX 재학습(라벨 정리) → tiny 헤드 게이트 + turn1_L 근본 수정

변경 요약 (전부 오프라인 / CARLA 미검증, 근거 reports/R15.md 25). 기본값은 하나도 바뀌지 않았다. 새 스위치는 모두 `--opt`로만 켠다.
- **학습기 라벨 정리 (`train/lathead/dataset.py`):** |e| > 5 m 또는 |psi| > 0.8 rad 프레임은 버리고, W가 [0, 25] m 밖이면 W만 가린다. 학습·평가·`dataset` 요약이 정리 전/후 개수를 찍는다. rec_r34의 route_gen 3번째 바퀴(|e| 최대 76.6 m)가 여기서 빠진다. `--no_clean`이면 R35 방식.
- **회복 데이터 `--recovery default` (`--driver expert` 필요, `carla_bridge/recovery.py`, 수집 전용):**
  - 전문가가 달리는 중에 버스를 차로 중앙에서 좌우 1–4 m, 요 ±10°로 옮겨 놓는다(속도 유지). 그 오프셋 선을 2–5 s 따라가다가(hold) 중앙으로 돌아온다. 라벨은 GT 기하라서 모든 프레임이 '중앙을 벗어난 화면 + 실제 오프셋'이다.
  - 다음 킥은 이전 킥에서 회복(|d| < 0.5 m, |psi| < 3°)했거나 8 s가 지난 뒤, 30–60 m 간격. 가중 구간(route s 300–430 + 모든 회전 진입 [시작 −25, +10] m)에서는 간격이 1/3이다.
  - 옮길 자리(차체 바깥 모서리 포함)가 CARLA Driving 차로가 아니면 1 m씩 줄이고, 1 m로도 안 되면 건너뛴다.
  - 기록 폴더 이름은 `<row>_rcv_<시각>[_s<시작>]`, labels.jsonl에 `rcv_phase`(hold/recover/none), `rcv_kick`, `xp_doff`가 붙는다.
  - 목표: |e| > 1 m 프레임 15,000장 이상. 오프라인 운동학 추정(`reports/r36/kinematic_yield.json`, CARLA 숫자 아님)으로 킥 1번에 |e| > 1 m 프레임 약 40장(5–7 m/s, hold 2–5 s; hold 없으면 6장). 그래서 킥 약 400번이 필요하다. 수집 뒤 (3)의 개수를 보고 모자라면 (2-b)를 더 돈다.
- **평가 (`train/lathead/eval_images.py`):** 표에 `|e| > 1 m (held-out off-centre)` 줄과 |e| 구간(0–0.5, 0.5–1, 1–2, 2–4, 4–5 m)별 오차가 붙는다.
- **런타임:** `lat_head=cnn`의 기본 가중치가 `models\lathead_tiny.onnx`(+ `.json`)가 됐다(`lat_head_arch=tiny`, 기본 `lat_head_every=1`). r18은 `--opt lat_head_arch=r18` → `models\lathead_r18.onnx`. `lat_head_model=<경로>`가 있으면 그게 우선이다.
- **`lat_head_gate=1.0` (A/B, 기본 0 = 꺼짐):** 차로 적합 est와 헤드 e가 1 m 넘게 다르면 그 프레임에서 est를 쓰지 않고, 헤드 e는 NIS 게이트에 막히면 e 분산을 다시 열고 넣는다. 그래서 차로에 잘못 붙은 적합이 헤드를 이길 수 없다. frames.csv `lf_lhg`(1 = 그 프레임에 게이트가 걸림).
- **`nh_lc_comp=True` (A/B, 기본 꺼짐, `nav_hints=False`와 함께):** turn1_L 조기 L 수락의 원인 수정. 교차로 검출 신호 d_R(10)을 버스 자신의 차로 변경 동안 차로 좌표로 바꾼다: d_R(10) − 10·tan(차로 변경 시작 뒤 오도메트리 요 변화) − 자기 차로 변경 횡이동(회전이 끝날 때까지 유지). 차로 변경 중에는 conf 저하를 교차로 근거로 세지 않는다. 검출 → 회전 시작 거리는 D_TURN_COMP 8 m. frames.csv `nh_d10c, nh_dpsi, nh_lat`.
  - 근거(R35 g2 frames.csv): 조기 L 수락 16건 전부가 버스 자신의 SHIFT 중이었고, 그때 버스는 SHIFT 시작 뒤 왼쪽으로 10.0–18.9° 돌았지만 횡으로는 0.32–0.63 m만 움직였다. d_R(10)은 3.9–5.65 m에서 7.7–7.95 m로 뛰었다(10·tan(요) = 1.8–3.4 m). 교차로가 아니라 자기 요가 만든 '오른쪽 가장자리 열림'이다.

머리말 (3-25와 같고 확인 파일과 변수만 다르다):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r36_turn1.py")) { throw "R36 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
$F31 = @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r31=True")
$NHF = @("--opt", "nav_hints=False", "--opt", "nh_label_floor=True"); $LCC = @("--opt", "nh_lc_comp=True")
$LHT = @("--opt", "lat_head=cnn", "--opt", "lat_head_arch=tiny", "--opt", "lat_head_every=1", "--opt", "lat_head_threads=1", "--opt", "lat_head_gate=1.0")
$Rec36 = "$Repo\reports\carla\rec_r36_rcv"; $Rec36T = "$Repo\reports\carla\rec_r36_rcv_test"
$XR = @("--driver", "expert", "--expert_noise", "triangular:steer=0.3,p=0.1", "--recovery", "default")
function Run-Seg($Row, $A, $B, $Reps, $Opts) {
  Test-Carla
  & $Py -m eval.carla_run --rows $Row --start_s $A --end_s $B --reps $Reps --jitter --seed 1 @Opts
  $C = Get-ChildItem "$Repo\reports\carla" -File -Filter "seg_$($Row)_*.csv" | Sort-Object LastWriteTime | Select-Object -Last 1
  Write-Host "SEGMENT CSV $Row $A-$B : $($C.FullName)"
  Import-Csv $C.FullName | Format-Table rep, result, reason, s_reached, max_lat_LANE, max_lat_HOLD, max_lat_TURN, max_lat_REACQ, contact_ignored -AutoSize
  Import-Csv $C.FullName | Group-Object result | Format-Table Name, Count -AutoSize
}
Set-Location $Repo
```

(1) 짧은 확인: 정류장 구간 회복 수집 2회 → 검사. 로그에 `KICK t ... s ...` 줄이 나오고 data_check에 ERROR가 없을 때만 (2)로 간다.

```powershell
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 300 --end_s 430 --reps 2 --jitter --seed 80 --record $Rec36 --rec_hz 10 @XR @F31
& $Py -m eval.data_check $Rec36 --overlays 20; & $Py -m train.lathead.dataset $Rec36
```

(2) 수집. 원시 프레임은 학습 데이터이므로 지우지 않는다.
- 2-a 가중 구간: 정류장 300–430 20회, turn1_L 119–245 10회, route9 회전 구간 13곳 1회씩.
- 2-b 전체 바퀴: route_ppt 4바퀴, route9 4바퀴.
- 2-c 시험용(학습에 넣지 않는 별도 폴더 `rec_r36_rcv_test`): 정류장 300–430 6회, turn1_L 119–245 4회, 다른 시드.

```powershell
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 300 --end_s 430 --reps 20 --jitter --seed 81 --record $Rec36 --rec_hz 10 @XR @F31
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 119 --end_s 245 --reps 10 --jitter --seed 82 --record $Rec36 --rec_hz 10 @XR @F31
foreach ($S in @(@(81, 200), @(137, 255), @(214.9, 336.9), @(252.9, 369.9), @(307.9, 435.9), @(534.9, 658.9), @(610.8, 728.8), @(661.8, 787.8), @(1087.7, 1211.7), @(1234.7, 1360.7), @(1343.7, 1470.7), @(1471.7, 1591.7), @(1670.6, 1791.6))) {
  Test-Carla; & $Py -m eval.carla_run --rows route9 --start_s $S[0] --end_s $S[1] --reps 1 --jitter --seed 83 --record $Rec36 --rec_hz 10 @XR @F31
}
foreach ($k in 61..64) { Test-Carla; & $Py -m eval.carla_run --rows route_ppt --record $Rec36 --rec_hz 10 --seed $k @XR @F31 }
foreach ($k in 71..74) { Test-Carla; & $Py -m eval.carla_run --rows route9 --record $Rec36 --rec_hz 10 --seed $k @XR @F31 }
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 300 --end_s 430 --reps 6 --jitter --seed 91 --record $Rec36T --rec_hz 10 @XR @F31
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 119 --end_s 245 --reps 4 --jitter --seed 92 --record $Rec36T --rec_hz 10 @XR @F31
```

(3) 검사 + |e| > 1 m 개수. `off_centre_gt1m`이 15000 미만이면 route9 바퀴를 시드 75, 76, …으로 더 돌고 다시 센다.

```powershell
& $Py -m eval.data_check $Rec36 --overlays 50; & $Py -m eval.data_check $Rec36T --overlays 20
& $Py -m train.lathead.dataset $Rec36; & $Py -m train.lathead.dataset $Rec36T
foreach ($k in 75..76) { Test-Carla; & $Py -m eval.carla_run --rows route9 --record $Rec36 --rec_hz 10 --seed $k @XR @F31 }   # 모자랄 때만
```

(4) DGX로 옮길 묶음(seg PNG 제외, 원본 폴더는 그대로):

```powershell
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; tar -cf "C:\Users\lsy\Downloads\rec_r36.tar" --exclude "*/seg/*" -C "$Repo\reports\carla" rec_r36_rcv rec_r36_rcv_test; Get-Item "C:\Users\lsy\Downloads\rec_r36.tar" | Format-List FullName, Length; (Get-FileHash "C:\Users\lsy\Downloads\rec_r36.tar" -Algorithm SHA256).Hash
```

`rec_r36.tar`와 이번 lean ZIP(`road_vision_<HEAD>_lean.zip`)을 DGX 홈 폴더(~) 아래 아무 곳에 복사한다(3-25와 같은 방법). 아래 명령이 `find`로 찾는다.

(5) DGX Spark 재학습. 환경 `~/rv35/.venv`, 기존 데이터 `~/rv35/road_vision/data/rec_r34`는 그대로 둔다(코드만 새 ZIP으로 덮어쓴다).

5-a 코드 갱신 + 새 데이터 풀기 + 개수(정리 전/후, |e| > 1 m):

```bash
Z=$(find ~ -maxdepth 3 -name 'road_vision_*_lean.zip' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-); T=$(find ~ -maxdepth 3 -name 'rec_r36.tar' 2>/dev/null | head -1); echo "ZIP=$Z TAR=$T"; test -n "$Z" && test -n "$T" && python3 -m zipfile -e "$Z" ~/rv35 && tar -xf "$T" -C ~/rv35/road_vision/data && sha256sum "$T" && cd ~/rv35/road_vision && source ~/rv35/.venv/bin/activate && python -m train.lathead.env_check --data data/rec_r34 --need_cuda && python -m train.lathead.dataset data/rec_r34 data/rec_r36_rcv --test 'route_ppt_2*' && python -m train.lathead.dataset data/rec_r36_rcv_test
```

5-b tiny 재학습 + r18 재학습(백그라운드, 동시에 돌려도 된다). 시험셋: rec_r34의 route_ppt 런(`route_ppt_2*`; 회복 런 `route_ppt_rcv_*`는 학습 쪽) + 별도 폴더 rec_r36_rcv_test(5-c에서 평가). 로그 첫 줄에 `labels before …, after …`가 찍힌다.

```bash
cd ~/rv35/road_vision && source ~/rv35/.venv/bin/activate && mkdir -p runs && nohup python -m train.lathead.train data/rec_r34 data/rec_r36_rcv --out runs/lathead36_tiny --model tiny --epochs 40 --bs 256 --workers 8 --every 2 --test 'route_ppt_2*' > runs/lathead36_tiny.log 2>&1 & nohup python -m train.lathead.train data/rec_r34 data/rec_r36_rcv --out runs/lathead36_r18 --model r18 --pretrained --epochs 30 --bs 256 --workers 12 --every 2 --test 'route_ppt_2*' > runs/lathead36_r18.log 2>&1 & sleep 90; head -n 3 ~/rv35/road_vision/runs/lathead36_tiny.log; tail -n 3 ~/rv35/road_vision/runs/lathead36_r18.log
```

5-c 끝난 뒤 결과표. 새 모델 둘과 R35 모델 둘(`runs/lathead_tiny`, `runs/lathead_r18`)을 같은 시험 데이터로 비교한다: rec_r36_rcv_test(중앙 벗어남, |e| 구간별) + 기존 split 시험셋.

```bash
cd ~/rv35/road_vision && source ~/rv35/.venv/bin/activate && tail -n 2 runs/lathead36_tiny.log runs/lathead36_r18.log && for m in lathead36_tiny lathead36_r18 lathead_tiny lathead_r18; do echo "== $m rec_r36_rcv_test"; python -m train.lathead.eval_images runs/$m/lathead.onnx --runs data/rec_r36_rcv_test --json runs/$m/eval_rcv_test.json; done; for m in lathead36_tiny lathead36_r18; do echo "== $m split test"; python -m train.lathead.eval_images runs/$m/lathead.onnx --split runs/$m/split.json --side test --json runs/$m/eval_test.json; python -m train.lathead.bench runs/$m/lathead.onnx --threads 1 2; done; sha256sum runs/lathead36_tiny/lathead.onnx runs/lathead36_tiny/lathead.json runs/lathead36_r18/lathead.onnx runs/lathead36_r18/lathead.json
```

`runs/lathead36_tiny/lathead.onnx`, `lathead.json`(그리고 r18 쪽 두 파일, `eval_rcv_test.json`, `eval_test.json`)을 노트북 `C:\Users\lsy\Downloads\lathead36\tiny\`, `C:\Users\lsy\Downloads\lathead36\r18\`로 가져온다.

(6) 노트북 가중치 설치. 새 이름은 `models\lathead_tiny.onnx/.json`, `models\lathead_r18.onnx/.json`이다(R35의 `models\lathead.onnx`는 지우지 않고 그대로 둔다).

6-a 재학습 전에 바로 게이트를 돌 때: R35 tiny를 sha256(eba6fe83…94be)으로 찾아서 설치한다.

```powershell
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; New-Item -ItemType Directory -Force "$Repo\models" | Out-Null; $T = Get-ChildItem "C:\Users\lsy" -Recurse -Filter "lathead.onnx" -ErrorAction SilentlyContinue | Where-Object { (Get-FileHash $_.FullName -Algorithm SHA256).Hash -eq "EBA6FE839052EFB5BA487B15BC3D309D857B6118ECF97037A138C543A97894BE" } | Select-Object -First 1; if (-not $T) { throw "R35 tiny lathead.onnx (sha256 eba6fe83...94be) not found under C:\Users\lsy" }; Copy-Item $T.FullName "$Repo\models\lathead_tiny.onnx" -Force; Copy-Item (Join-Path $T.DirectoryName "lathead.json") "$Repo\models\lathead_tiny.json" -Force; Get-FileHash "$Repo\models\lathead_tiny.onnx", "$Repo\models\lathead_tiny.json" | Format-Table Hash, Path -AutoSize
```

json 해시는 `1B4112E847A50C76CA4B77A2E733702CA2608A30FC4E71666CB643AAB90320E8`이어야 한다.

6-b 재학습 뒤(5-c의 파일): 같은 이름으로 덮어쓴다.

```powershell
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; foreach ($m in "tiny", "r18") { Copy-Item "C:\Users\lsy\Downloads\lathead36\$m\lathead.onnx" "$Repo\models\lathead_$m.onnx" -Force; Copy-Item "C:\Users\lsy\Downloads\lathead36\$m\lathead.json" "$Repo\models\lathead_$m.json" -Force }; $env:PYTHONPATH = "$Repo"; Set-Location $Repo; & "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor\PythonAPI\examples\.venv310\Scripts\python.exe" -m train.lathead.bench "$Repo\models\lathead_tiny.onnx" --threads 1
```

(7) 게이트 (머리말을 먼저 붙인다). 정류장 330–420 × 20 tiny 헤드(+ 게이트 1 m), turn1_L × 10 (NH + 라벨 하한 + `nh_lc_comp`).

```powershell
if (-not (Test-Path "$Repo\models\lathead_tiny.onnx")) { throw "models\lathead_tiny.onnx missing: run (6) first" }
& $Py -m train.lathead.bench "$Repo\models\lathead_tiny.onnx" --threads 1
Run-Seg "route_ppt" 330 420 20 ($F31 + $LHT)
Run-Seg "route_ppt" 119 245 10 ($F31 + $NHF + $LCC)
```

출력에서 볼 것:
- (1)/(2): 로그의 `KICK` 줄 수, 결과 JSON `expert.kicks`, `kicks_skipped`. (3)의 `off_centre_gt1m` ≥ 15000, `labels before/after`.
- 5-c: `|e| > 1 m (held-out off-centre)` 줄과 |e| 구간별 줄에서 새 모델(lathead36_*)이 R35 모델과 e=0 기준선보다 얼마나 나은지.
- (7) 정류장: 통과 수, `max_lat_LANE`(1.75 m), 결과 JSON `ctl_fps_mean`(tiny는 20 이상이어야 한다), frames.csv `lh_ms`, `lf_lhg`가 1인 프레임 비율.
- (7) turn1: 결과 JSON `nav.taken`의 L 수락 라벨 s(오프라인 replay 기대: s_in − 8 = 107 이전 수락 없음, 111–122), s 177.7 정체가 사라졌는지, frames.csv `nh_d10c`, `nh_dpsi`, `nh_lat`.

### 3-25단계 (R35): 하네스 수정 후 게이트 구간 → turn1_L NH(라벨 하한) → F31 + lat_head(학습 가중치 대기) / DGX Spark 학습

변경 요약 (전부 오프라인 / CARLA 미검증, 근거 reports/R15.md 24). 기본값은 하나도 바뀌지 않았다.
- **하네스 (eval/carla_segment.py, carla_bridge/adapter.py):**
  - t < 2.5 s이거나 버스가 아직 1 m/s에 닿기 전에 생긴 static 접촉('blocked' / 'decel')은 출발 잡음으로 보고 접촉으로 세지 않는다. 결과 JSON에는 `"ignored": "launch"`로 남고, CSV `contact_ignored` 열에 적힌다.
  - |gt_lat| 판정을 제어 상태별로 한다: LANE 1.75 m, REACQ 2.5 m, HOLD/TURN 3.0 m. CSV에 `max_lat_LANE / max_lat_HOLD / max_lat_TURN / max_lat_REACQ` 열이 생긴다.
  - 구간 러너는 이제 `--dump` 없이도 rep마다 `reports\carla\dump_<row>_s<A>_<B>_<시각>\frames.csv`를 쓴다. `route_s`(전체 주행 s, 카메라 점)와 `jn_state` 열이 추가됐다. PNG는 `--dump N`을 줄 때만 저장된다. CSV `dump` 열에 폴더가 적힌다.
- **`nh_label_floor=True` (A/B, 기본 꺼짐, `nav_hints=False`와 함께):** 회전 시작을 라벨 s_in + 8 m보다 앞당기지 않는다. 앞 교차로에서 켜진 검출이 꺼지지 않은 채 다음 명령의 s_in에 닿으면 그때 명령을 받는다.
- **`lat_head=cnn` (A/B, 기본 off, `lat_filter=True` 필요):** 카메라만 보는 학습형 횡위치 헤드(ONNX, onnxruntime CPU). lat_filter에 e·psi 측정으로 들어가고 R = max(`lat_head_r` 0.3 m, 헤드 sd)다. 가중치 `models\lathead.onnx` + `models\lathead.json`이 없으면 바로 멈춘다(FileNotFoundError). frames.csv에 `lh_e, lh_sd, lh_psi, lh_W, lh_ms` 열이 생긴다.
  - box CPU(Xeon 8 vCPU) 측정, 전처리 포함 1프레임: tiny 0.84 ms, r18 7.32 ms(1스레드) / 4.36 ms(2스레드) / 2.77 ms(4스레드).
  - box 가짜 CARLA 전체 제어 루프(F31): tiny는 프레임당 +0.46 ms, r18(1스레드)은 헤드 9.2 ms(YOLOP 스레드와 경쟁). 노트북 ctl_fps_mean 21–24(프레임당 42–48 ms)에 r18 1스레드를 매 프레임 붙이면 20 Hz 아래로 떨어질 수 있다. 그래서 아래 명령은 `lat_head_every=2`, `lat_head_threads=2`로 둔다(평균 약 2.2 ms/프레임, box 기준). 노트북에서는 (4)의 bench 숫자와 결과 JSON의 `ctl_fps_mean` ≥ 20, frames.csv `lh_ms`로 확인한다.

머리말 (3-24와 같고 확인 파일과 변수만 다르다):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r35_harness.py")) { throw "R35 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
$F31 = @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r31=True")
$NH = @("--opt", "nav_hints=False"); $NHF = @("--opt", "nav_hints=False", "--opt", "nh_label_floor=True")
$LH = @("--opt", "lat_head=cnn", "--opt", "lat_head_every=2", "--opt", "lat_head_threads=2")
function Run-Seg($Row, $A, $B, $Reps, $Opts) {
  Test-Carla
  & $Py -m eval.carla_run --rows $Row --start_s $A --end_s $B --reps $Reps --jitter --seed 1 @Opts
  $C = Get-ChildItem "$Repo\reports\carla" -File -Filter "seg_$($Row)_*.csv" | Sort-Object LastWriteTime | Select-Object -Last 1
  Write-Host "SEGMENT CSV $Row $A-$B : $($C.FullName)"
  Import-Csv $C.FullName | Format-Table rep, result, reason, s_reached, max_lat_LANE, max_lat_HOLD, max_lat_TURN, max_lat_REACQ, contact_ignored -AutoSize
  Import-Csv $C.FullName | Group-Object result | Format-Table Name, Count -AutoSize
}
Set-Location $Repo
```

(1) 게이트 구간. 정류장 구간 F31 20회 → turn1_L NH + 라벨 하한 10회. 비교용으로 하한 없는 NH 10회도 이어서 돈다(R32와 같은 조건, 새 하네스).

```powershell
Run-Seg "route_ppt" 330 420 20 $F31
Run-Seg "route_ppt" 119 245 10 ($F31 + $NHF)
Run-Seg "route_ppt" 119 245 10 ($F31 + $NH)
```

(2) F31 + lat_head. **학습 가중치 대기 중**이다. DGX 학습(5)이 끝나고 `models\lathead.onnx`가 생긴 뒤에만 돈다. 가중치가 없으면 이 블록은 메시지만 찍고 넘어간다.

```powershell
if (Test-Path "$Repo\models\lathead.onnx") { & $Py -m train.lathead.bench "$Repo\models\lathead.onnx" --threads 1 2; Run-Seg "route_ppt" 330 420 20 ($F31 + $LH) } else { Write-Host "LAT_HEAD PENDING: $Repo\models\lathead.onnx not found (train on the DGX first, step 5)" }
```

(3) R32 결과를 새 규칙으로 다시 세기 (CARLA 불필요, 노트북 어디서나):

```powershell
Set-Location $Repo; & $Py -m eval.rescore_segments "$Repo\reports\carla_laptop\r32\data\s1\carla_20261130_014927.json" "$Repo\reports\carla_laptop\r32\data\s2\chain32_s2.txt" "$Repo\reports\carla_laptop\r32\data\s3\chain32_s3.txt" --gate 1.75 --gate 2.5 --gate 3.0
```

(4) rec_r34를 DGX로 옮길 묶음 만들기 (수집 체인이 `ALLDONE c5`까지 끝난 뒤. seg PNG는 학습에 안 쓰므로 묶음에서 뺀다. 원본 폴더는 그대로 둔다):

```powershell
Get-Content "C:\Users\lsy\Downloads\chain34.log" -Tail 3; $Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; tar -cf "C:\Users\lsy\Downloads\rec_r34.tar" --exclude "*/seg/*" -C "$Repo\reports\carla" rec_r34; Get-Item "C:\Users\lsy\Downloads\rec_r34.tar" | Format-List FullName, Length
```

`C:\Users\lsy\Downloads\rec_r34.tar`와 이번 lean ZIP(`road_vision_<HEAD>_lean.zip`)을 DGX 홈 폴더(~) 아래 아무 곳에나 복사한다(sparkDash 파일 전송이나 scp). 아래 DGX 명령이 `find`로 찾는다.

(5) DGX Spark (aarch64 Ubuntu, GB10, CUDA 13.0 드라이버). 셸에 그대로 붙인다.

5-a 환경 만들기 + 확인. torch 2.14.1+cu130(DGX OS의 CUDA 13.0과 같은 계열) aarch64 휠을 받는다. 마지막 줄 JSON에서 `"cuda_available": true`, `"gpu": "NVIDIA GB10"`, `"ready": true`를 확인한다.

```bash
Z=$(find ~ -maxdepth 3 -name 'road_vision_*_lean.zip' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-); T=$(find ~ -maxdepth 3 -name 'rec_r34.tar' 2>/dev/null | head -1); echo "ZIP=$Z TAR=$T"; test -n "$Z" && test -n "$T" && mkdir -p ~/rv35 && python3 -m zipfile -e "$Z" ~/rv35 && mkdir -p ~/rv35/road_vision/data && tar -xf "$T" -C ~/rv35/road_vision/data && (command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh) && export PATH="$HOME/.local/bin:$PATH" && uv venv --python 3.12 ~/rv35/.venv && source ~/rv35/.venv/bin/activate && uv pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130 && uv pip install onnx onnxscript onnxruntime opencv-python-headless numpy && cd ~/rv35/road_vision && python -m train.lathead.env_check --data data/rec_r34 --need_cuda
```

5-b 데이터 요약 + r18 학습(백그라운드). route_ppt 런 전체(정류장 확폭 s 401–406 포함)를 시험셋으로 빼고, 나머지는 구간 단위 해시로 train/val/test를 나눈다. 10 Hz 프레임은 겹침이 커서 2장에 1장만 쓴다.

```bash
cd ~/rv35/road_vision && source ~/rv35/.venv/bin/activate && python -m train.lathead.dataset data/rec_r34 --test 'route_ppt_*' && mkdir -p runs && nohup python -m train.lathead.train data/rec_r34 --out runs/lathead_r18 --model r18 --pretrained --epochs 30 --bs 256 --workers 12 --every 2 --test 'route_ppt_*' > runs/lathead_r18.log 2>&1 & sleep 90; tail -n 5 ~/rv35/road_vision/runs/lathead_r18.log
```

5-c CPU 기준선 tiny(같은 분할, 동시에 돌려도 된다):

```bash
cd ~/rv35/road_vision && source ~/rv35/.venv/bin/activate && nohup python -m train.lathead.train data/rec_r34 --out runs/lathead_tiny --model tiny --epochs 40 --bs 256 --workers 8 --every 2 --test 'route_ppt_*' > runs/lathead_tiny.log 2>&1 & sleep 60; tail -n 3 ~/rv35/road_vision/runs/lathead_tiny.log
```

5-d 끝난 뒤 결과표(시험 런 전체, 상태별, route_ppt 401–406 / 330–420 창)와 Grace CPU 측정:

```bash
cd ~/rv35/road_vision && source ~/rv35/.venv/bin/activate && tail -n 2 runs/lathead_r18.log && for m in r18 tiny; do python -m train.lathead.eval_images runs/lathead_$m/lathead.onnx --split runs/lathead_$m/split.json --side test --json runs/lathead_$m/eval_test.json; python -m train.lathead.bench runs/lathead_$m/lathead.onnx --threads 1 2; done; ls -la runs/lathead_r18/lathead.onnx runs/lathead_r18/lathead.json runs/lathead_r18/eval_test.json
```

`runs/lathead_r18/lathead.onnx`, `lathead.json`, `eval_test.json`(그리고 tiny 쪽 같은 세 파일)을 노트북 `C:\Users\lsy\Downloads\`로 가져온다.

(6) 노트북에 가중치 설치 (r18 기준) 후 (2)를 돈다:

```powershell
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; New-Item -ItemType Directory -Force "$Repo\models" | Out-Null; Copy-Item "C:\Users\lsy\Downloads\lathead.onnx", "C:\Users\lsy\Downloads\lathead.json" "$Repo\models\" -Force; $env:PYTHONPATH = "$Repo"; Set-Location $Repo; & "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor\PythonAPI\examples\.venv310\Scripts\python.exe" -m train.lathead.bench "$Repo\models\lathead.onnx" --threads 1 2
```

출력에서 볼 것:
- (1) 표의 `contact_ignored`에 `blocked@2.0` 같은 출발 잡음만 있고, `reason`이 contact인 rep는 t ≥ 2.5 s의 실제 접촉인지.
- 정류장 구간 rep마다 `max_lat_LANE`(1.75 m 판정)과 `max_lat_HOLD/TURN`이 따로 나오는지, `dump` 폴더의 frames.csv에 `route_s`, `jn_state`, `lf_e`, `lf_sb`, `est_fit`, `v_src`, `nh_*`가 있는지.
- turn1 NH+하한: 결과 JSON `nav.taken`에서 L(인덱스 1)을 받은 라벨 s, s 177.7 정체가 사라졌는지. 하한 없는 NH 10회와 비교.
- (2)/(6): bench `median_ms`, 결과 JSON `ctl_fps_mean` ≥ 20, frames.csv `lh_ms`.

### 3-24단계 (R34): 특권 전문가 + 조향 노이즈로 데이터 수집 → 데이터 검사 (학습 데이터 전용; 비전 주행 경로와 무관, 기본값 불변)

변경 요약 (전부 box의 가짜 CARLA 단위 시험만 통과, CARLA 미검증. 근거 reports/R15.md 23).
- **`--driver expert`:** GT 자율주행(`carla_bridge/expert.py`). 데이터 수집과 라벨 전용이다.
  - 조향: GT 경로 위 후축 기준 pure pursuit. 전방 주시 거리는 clip(4 + 0.8 v, 6, 18) m.
  - 속도: 곡률 제한(횡가속 1.2 m/s²), 경로 위 GT 차량·보행자와의 IDM 간격, 적신호 정지.
  - 정차: 기존 StopManager가 GT 정류장에서 맡는다.
  - 비전 스택은 뒤에서 그대로 돌며 기록된다(shadow). `road_vision/`은 `carla_bridge`를 import하지 않는다(AST 시험).
- **`--expert_noise triangular:steer=0.3,p=0.1[,dur=1.0]`:** 실제로 실행하는 조향에만 삼각형 노이즈 구간을 더한다.
  - 노이즈 구간은 초당 확률 p로 시작한다. 최대 크기는 0.5–1.0 × steer(CARLA 정규화 조향), 길이는 dur 초다.
  - 라벨은 언제나 깨끗한 전문가 명령이다. 따라서 차로 중앙을 벗어난 상태와 복귀 조향이 같이 쌓인다(DAgger/CILRS식).
  - 값은 브리프의 시작값이다. 반복마다 시드는 `--seed + rep`이다.
- **기록 라벨 추가:**
  - `driver, expert_steer`(정규화), `expert_steer_rad, expert_accel, noise_steer, xp_s, xp_d, xp_vt, xp_gap, xp_red`.
  - `jt_opts`: 다음 교차로에서 우리 도로·방향으로 열린 가지(L/S/R). CARLA 지도 기준이며 학습·채점 전용이다.
- **대형 지도 옵션 (기본 꺼짐):**
  - `--map Town12`: `get_available_maps()`로 먼저 확인하고, 없으면 설치된 지도 목록과 함께 멈춘다.
  - `--large_map`: 버스 role_name을 hero로 하고 `spectator_as_ego = False`로 둔다.
  - `--tile_stream_distance M`, `--actor_active_distance M`도 있다.
- **노선 생성기:** `python -m carla_bridge.route_gen --from_carla 127.0.0.1:2000 --seed 1 --n 3`.
  - xodr에서 정류장 6–9개짜리 순환 노선을 만든다. 정류장은 연석 직선 구간에 두고 `static.prop.busstop` 위치를 함께 적는다.
  - 결과는 `routes\gen\<town>_gen_s<seed>.json` + `.yaml`이다(534d0c5 형식).
  - `--route_json <json>`으로 달리면 행 이름이 route_gen이 되고, 셸터 소품을 소환하며, 옆의 yaml을 nav 라벨로 쓴다.
  - box 예시 `routes\gen\town10hd_gen_s1.json`: 정류장 6개, 1637 m, 교차로 15개.
- **데이터 검사:** `python -m eval.data_check <기록 폴더>`. 읽기 전용이며 프레임을 지우거나 고치지 않는다.
  - 검사 항목: 프레임·라벨·의미분할 개수 일치, n과 t 순서, 시간 간격, 라벨 범위, 클래스 분포, 교차로 통과 수, 날씨 분포.
  - 무작위 50장 오버레이 PNG를 만든다. 결과는 `<폴더>\_check\data_check.json`과 `overlays\`에 남는다. 치명 오류가 있으면 종료 코드 1이다.
- 디스크: route9 한 바퀴를 10 Hz로 기록하면 수천 장, 수백 MB가 생긴다. **원시 프레임은 학습 데이터이므로 지우지 않는다.**

머리말 (3-23과 같고, 확인 파일과 두 변수만 다르다):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r34_expert.py")) { throw "R34 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
$F31 = @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r31=True")
$Rec = "$Repo\reports\carla\rec_r34"
$XN = @("--driver", "expert", "--expert_noise", "triangular:steer=0.3,p=0.1")
Set-Location $Repo
```

(1) 짧은 확인. route_ppt의 첫 왼쪽 회전 구간을 전문가+노이즈로 2회 돌고 바로 검사한다. 여기서 ERROR가 없을 때만 (2)로 간다.

```powershell
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 119 --end_s 245 --reps 2 --jitter --seed 11 --record $Rec --rec_hz 10 @XN @F31
& $Py -m eval.data_check $Rec --overlays 20
```

(2) 수집.
- route_ppt: 노이즈 없는 전문가 1회, 노이즈 2회.
- route9: 노이즈 2회.
- route9 회전 구간 13곳: 흔들기 + 노이즈로 3회씩.
- 생성 노선 3개: 노이즈 1회씩. 생성기는 지금 CARLA에 올라 있는 Town10HD의 xodr을 쓴다.

```powershell
Test-Carla; & $Py -m eval.carla_run --rows route_ppt --record $Rec --rec_hz 10 --driver expert --seed 20 @F31
foreach ($k in 21..22) { Test-Carla; & $Py -m eval.carla_run --rows route_ppt --record $Rec --rec_hz 10 --seed $k @XN @F31 }
foreach ($k in 31..32) { Test-Carla; & $Py -m eval.carla_run --rows route9 --record $Rec --rec_hz 10 --seed $k @XN @F31 }
foreach ($S in @(@(81, 200), @(137, 255), @(214.9, 336.9), @(252.9, 369.9), @(307.9, 435.9), @(534.9, 658.9), @(610.8, 728.8), @(661.8, 787.8), @(1087.7, 1211.7), @(1234.7, 1360.7), @(1343.7, 1470.7), @(1471.7, 1591.7), @(1670.6, 1791.6))) {
  Test-Carla; & $Py -m eval.carla_run --rows route9 --start_s $S[0] --end_s $S[1] --reps 3 --jitter --seed 40 --record $Rec --rec_hz 10 @XN @F31
}
Test-Carla; & $Py -m carla_bridge.route_gen --from_carla 127.0.0.1:2000 --seed 1 --n 3 --out "$Repo\routes\gen"
foreach ($g in 1..3) { Test-Carla; & $Py -m eval.carla_run --route_json "$Repo\routes\gen\town10hd_gen_s$g.json" --record $Rec --rec_hz 10 --seed (50 + $g) @XN @F31 }
```

(3) 데이터 검사 (전체):

```powershell
& $Py -m eval.data_check $Rec --overlays 50
Write-Host "CHECK REPORT: $Rec\_check\data_check.json"; Write-Host "OVERLAYS: $Rec\_check\overlays"
```

출력에서 볼 것:
- 런마다 `[ok]` 또는 `[FAIL]`, frames = rgb = seg인지.
- `noise share`가 대략 0.1인지(p 0.1 × 1 s).
- `junction passes`, `jt_opts` 분포(LSR / LR / LS / SR …)와 `cmd` 분포.
- 오버레이 50장에서 노란 점(GT 횡오프셋)과 라벨 글자가 화면과 맞는지.
- 생성 노선 런: 로그의 `route_gen: y sign` 줄, 셸터 소품이 오른쪽 연석에 섰는지(소품 방향은 미검증), `stops[].stop_err_m`.
- 결과 JSON의 `expert`(noise, episodes, noise_share)와 `route_complete`.

### 3-23단계 (R33): 구간 러너 → route_ppt fslcf31 3회 → route_ppt fslcf31nh 3회 → route9 fslcf31 3회 → route9 fslcf31nh 3회 (`nav_hints=False`; 모두 A/B, 기본 True)

변경 요약 (전부 오프라인 / CARLA 미검증, 근거 reports/R15.md 22). SeongYeol 결정(01:10 KST): 노선별 라벨 파일(정류장 순서 + 회전 순서)은 허용, 주행은 전부 비전.
- **구간 러너:** `--start_s A --end_s B --reps N --jitter`(기본 ±0.5 m, ±3°, `--jitter 0.3,2`처럼 바꿀 수 있음). route_ppt / route9 행만 된다. s는 전체 주행의 route s다(frames.csv 분석과 같은 값).
  - 버스를 start_s 지점에 정지 상태로 세우고 흔들기를 더한다. 그 뒤 GT s 기준점을 한 번만 넘긴다(전체 주행과 같은 인계). end_s에서 끝난다.
  - 반복마다 `reports\carla\seg_<row>_<A>_<B>_<시각>.csv`에 한 줄씩 쓴다. 열: rep, 흔들기, result(pass/fail/error), reason(contact / stuck 등 abort 사유 / timeout / max |gt_lat| > 1.75), t_s, s_reached, max_abs_gt_lat_m, contact, stops_done.
- **원시 기록기:** `--record DIR --rec_hz 10`. RGB JPEG(품질 90), 의미분할 클래스 PNG, `labels.jsonl`, `meta.json`(도시, 날씨, 카메라, 커밋)을 쓴다. 라벨은 e(카메라·후축), ψ, W, 차로폭, 좌우 차선 종류, 교차로 안/앞 거리, 신호 상태, 다음 정류장 거리다. **학습 전용이다.** 라벨 코드는 `carla_bridge/recorder.py`에만 있고 `road_vision/`은 import하지 않는다(test_r33 검사).
- **`nav_hints=False`:**
  - 경로 기하에서 만든 회전 힌트(`CR.route_turns`/`TurnHints`)와 차로 변경 힌트를 만들지 않는다. 대신 `routes\<route>.yaml` 라벨과 오도메트리만 쓴다.
  - 교차로는 카메라로 검출한다(`road_vision/perception/junction_detect.py`: 오른쪽 도로 경계 d_R(10) > 6 m 또는 차선 conf < 0.5가 1 s 중 60%). 검출되면 라벨의 다음 L/S/R을 꺼낸다(`road_vision/nav/commands.py`). 회전은 검출 후 18 m에서 시작하고, 각도와 반경은 junction 기본값을 쓴다.
  - **어긋남 방지:** 명령은 라벨 거리 창 [s_in − 25 m, s_out + 10 m] 안에서만 꺼낸다. 창 밖 검출은 무시하고, 창이 지나도록 검출이 없으면 그 명령은 버린다. 정류장마다 오도메트리를 라벨 거리로 다시 맞추고 지난 구간의 명령을 버린다.
  - 정차는 라벨 거리에서 하고, CV 셸터 검출기를 자동으로 켠다(±15 m 게이트, 파라미터는 아직 튜닝 전 기본값).
  - 검출 전에는 회전 힌트가 없다. 그래서 회전 40 m 전의 curb 제외와 asphalt 게이트는 검출 뒤에만 걸린다.
  - 새 열: `nh_on, nh_rise, nh_s, nh_ev(take/ignore), nh_i, nh_kind, nh_d, nh_next, nh_miss, nh_ign`. 결과 JSON에는 `nav`(taken, missed, ignored)가 남는다.

구간 목록 (route s, `python -m eval.carla_segment`로 노선 데이터에서 다시 뽑을 수 있다. 회전 구간 = 회전 시작 60 m 전부터 회전 끝 40 m 뒤까지):
- route_ppt: busstop 330–420, turn1_L 119–245, turn2_L 545–668
- route9: turn1_R 81–200, turn2_R 137–255, turn3_L 214.9–336.9, turn4_R 252.9–369.9, turn5_L 307.9–435.9, turn6_L 534.9–658.9, turn7_R 610.8–728.8, turn8_L 661.8–787.8, turn9_L 1087.7–1211.7, turn10_L 1234.7–1360.7, turn11_R 1343.7–1470.7, turn12_R 1471.7–1591.7, turn13_R 1670.6–1791.6

공통 머리말 (아래 두 블록 모두 이것을 먼저 붙여 넣는다):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r33_nav.py")) { throw "R33 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
$F31 = @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r31=True")
$NH = @("--opt", "nav_hints=False")
Set-Location $Repo
```

(1) 구간 러너. 먼저 정류장 구간을 20회 돌고, 그다음 회전 구간을 10회씩 돈다. 첫 줄만 돌려서 CSV가 생기는지 먼저 확인해도 된다.

```powershell
function Run-Seg($Row, $A, $B, $Reps, $Opts) {
  Test-Carla
  & $Py -m eval.carla_run --rows $Row --start_s $A --end_s $B --reps $Reps --jitter --seed 1 @Opts
  $C = Get-ChildItem "$Repo\reports\carla" -File -Filter "seg_$($Row)_*.csv" | Sort-Object LastWriteTime | Select-Object -Last 1
  Write-Host "SEGMENT CSV $Row $A-$B : $($C.FullName)"
}
Run-Seg "route_ppt" 330 420 20 $F31
Run-Seg "route_ppt" 119 245 10 $F31
Run-Seg "route_ppt" 119 245 10 ($F31 + $NH)
Run-Seg "route_ppt" 545 668 10 $F31
Run-Seg "route_ppt" 545 668 10 ($F31 + $NH)
foreach ($S in @(@(81, 200), @(137, 255), @(214.9, 336.9), @(252.9, 369.9), @(307.9, 435.9), @(534.9, 658.9), @(610.8, 728.8), @(661.8, 787.8), @(1087.7, 1211.7), @(1234.7, 1360.7), @(1343.7, 1470.7), @(1471.7, 1591.7), @(1670.6, 1791.6))) {
  Run-Seg "route9" $S[0] $S[1] 10 $F31
}
```

데이터 수집(학습 전용)은 같은 명령에 `--record "$Repo\reports\carla\rec" --rec_hz 10`을 붙인다. 예: `Test-Carla; & $Py -m eval.carla_run --rows route_ppt --start_s 330 --end_s 420 --reps 5 --jitter --seed 2 --record "$Repo\reports\carla\rec" --rec_hz 10 @F31`. 런마다 `reports\carla\rec\route_ppt_<시각>_s330\` 폴더가 생긴다.

(2) 전체 주행 Run-Row (route_ppt 먼저, 그다음 route9):

```powershell
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Run-Row "route_ppt" "fslcf31" $F31
Run-Row "route_ppt" "fslcf31nh" ($F31 + $NH)
Run-Row "route9" "fslcf31" $F31
Run-Row "route9" "fslcf31nh" ($F31 + $NH)
```

출력에서 볼 것:
- 구간 CSV의 pass 수와 fail 사유 분포. 정류장 구간은 20회 중 몇 번 통과하는지.
- nh 런: 로그의 `nav_hints=False: label ...` 줄, `label stops (route s)` 줄. 결과 JSON `nav.taken`(명령 번호, 꺼낸 s), `nav.missed`, `nav.ignored`. frames.csv의 `nh_ev=take` 프레임이 실제 교차로에서 나왔는지, 회전 방향(`nh_kind`)이 맞는지.
- nh 런의 정류장: `stops[].vision`(셸터 검출기가 정차 위치를 정했는지)과 `stop_err_m`(GT 기준).

### 3-22단계 (R31): route_ppt fslcf 3회 → route_ppt fslcf31 3회 → route9 fslcf 3회 → route9 fslcf31 3회 (`lf_r31`; 모두 A/B, 기본 OFF)

변경 요약 (전부 오프라인 open-loop / CARLA 미검증, 근거 reports/R15.md 20). `lf_r31=True`는 `lat_filter=True`와 함께 쓰고, R30의 `lf_r30`을 대체한다(`lf_r30`은 삭제됨).
- **s≈402 정류장 구간:** 추월 동작은 넣지 않았다.
  - 장애물은 맵에 박힌 정적 주차 차량이다. R28–R30의 GT 차량 조회(OBST)에 한 번도 잡히지 않았다.
  - 통과한 런 4개는 모두 차로 중앙(gl −0.3 ~ +0.17)으로 7.7–8.6 m/s, 제동 없이 지나갔다.
  - 멈춘 런은 모두 1.4–3.6 m 오른쪽에 있었다. 차선 피팅이 한 차로 오른쪽 선에 붙어 est가 +2.8 ~ +3.3 m 틀린 것이 원인이다.
- **연관은 버리기만 한다:** 노란선 band와 맞지 않으면 est를 버린다. 차로 단위 이동은 하지 않는다.
- **TURN 뒤 재초기화:** 노란선과 상관없이 conf ≥ 0.5인 첫 est로 한다.
- **W 고정은 유지한다.**
- **도로 가장자리가 est를 이긴다:** d_R이 1 s 동안 계속 버려지는데 est는 받아들여지고, 노란선이 est를 확인하지 않으면 est를 잠근다. 그동안 d_R(W 고정)이 e를 끌고 간다. est가 필터 e와 1 m 안으로 돌아오거나, 노란선이 est를 확인하면 잠금을 푼다.
- **HOLD/TURN에서는 필터가 조향과 속도 상한에 관여하지 않는다.**
- 새 열: `lf_sb`. LANE/REACQ에서 필터 e − 피팅 est(m)이며, 필터가 조향 중심을 바꾼 프레임에만 값이 있다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r31.py")) { throw "R31 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "fslcf" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True")
Run-Row "route_ppt" "fslcf31" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r31=True")
Run-Row "route9" "fslcf" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True")
Run-Row "route9" "fslcf31" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r31=True")
```

출력에서 볼 것:
- s 340–405에서의 gl(통과 런은 −0.3 ~ +0.17), 그 구간의 `est_fit − gt_cam`, `lf_e − gt_cam`, s_end, 완주 수.
- REACQ 비율(R30 fslcf30 52–68%), 깨끗한 프레임의 `lf_assoc` 2–5 비율, `lf_sb`의 분포.
- HOLD에서 v 상한(`v_src` = lat_filter)이 없는지.

### 3-21단계 (R30): route_ppt fslcf 3회 → route_ppt fslcf30 3회 → route9 fslcf 3회 → route9 fslcf30 3회 (`lf_r30`; 모두 A/B, 기본 OFF)

**R31에서 `lf_r30`이 `lf_r31`로 대체돼 이 절은 2258bec 코드로만 재현된다.**

변경 요약 (전부 오프라인 open-loop / CARLA 미검증, 근거 reports/R15.md 19). `lf_r30=True`는 `lat_filter=True`와 함께 쓴다.
- **차로 연관(노란선 물리):** 노란 중앙선은 자차 차로 중심에서 일정한 거리만큼 왼쪽에 있다.
  - 그 거리(band)는 1.75 m(자기 왼쪽 선이 노란선, route9 1차로 구간) 또는 5.25 m(한 차로 건너, Town10 대부분)다. R28/R29 데이터에서 맞춘 값이며, 주행 중에 GT 없이 학습한다(최근 80표본 중 60%).
  - `y8 + est`가 band에 맞지 않으면 est를 차로폭(3.5 m) 단위로 옮긴다. 맞는 이동이 없으면 버린다.
  - 버스 오른쪽에 보이는 노란선(−3.5 m까지)도 쓴다. 버스가 중앙선 왼쪽에 있다는 뜻이다.
  - 피팅 두 선의 폭이 [2.8, 4.2] m 밖이면 est를 버린다.
- **W 고정:** W는 깨끗한 LANE 프레임(LANE, conf ≥ 0.9, 연관 정상)에서만 갱신한다. 그 밖에서는 d_R이 e만 움직인다(W는 값과 분산을 유지).
- **TURN:** 필터 횡방향 갱신과 출력을 멈추고, 기존 est/교차로 로직이 그대로 조향한다. TURN이 끝나면 처음으로 연관이 맞은 est(conf ≥ 0.5)에서 e를 다시 초기화하고, 그 전까지는 출력하지 않는다.
- **복귀 조향:** LANE/REACQ에서 sd < 2.0 m이면 est가 달라도 필터 e를 향해 돌아간다(오프셋 교체). sd 1.0–2.0 m에서는 4 m/s 상한이 걸린다. 헤딩 유지(2.5 m/s)는 sd > 2.0 m일 때만 한다. 분산 상한은 sd 1.0 m에서 시작해 2.0 m에서 3 m/s가 된다.
- 새 열:
  - `est_fit`: 필터 이전의 피팅 est. R29까지 `est_lat_m`은 조향 중심이라 필터 출력과 같았다.
  - `lf_nis_e, lf_nis_d, lf_nis_y`
  - `lf_assoc`: 0 노란선 없음, 1 정상, 2 +이동, 3 −이동, 4 버림, 5 폭 불량
  - `lf_yoff`: 학습된 band
  - `lf_pw, lf_wchk`: 두 선 폭, 폭 정상 여부
  - `lf_yside`: 노란선이 버스 왼쪽이면 1, 오른쪽이면 −1
- **YOLOP가 필요하다**(3-16 추가 절). 세트마다 CarlaUE4를 재시작하는 것을 권한다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r30.py")) { throw "R30 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "fslcf" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True")
Run-Row "route_ppt" "fslcf30" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r30=True")
Run-Row "route9" "fslcf" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True")
Run-Row "route9" "fslcf30" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True", "--opt", "lf_r30=True")
```

출력에서 볼 것:
- 왼쪽 표류(gt > +1.5 m, LANE/REACQ)의 초 수: ppt1 t73–83, r9_1 t134–177 구간이 fslcf30에서 줄어드는지.
- `est_fit`과 `lf_assoc`: 표류 구간에서 2(이동) 또는 4(버림)가 나오는지. 깨끗한 구간에서 2/4가 몇 %인지(오프라인 R29 15.9% / 2.4%).
- `lf_yoff`가 route9 1차로 구간에서 1.75로 바뀌는지.
- `lf_W`가 4.8 상한에 붙은 초 수(R29 23–44 s).
- `lf_hold`의 비율(R29 ppt2 59%), 완주 시간, ctl fps, `lf_ms`.

### 3-20단계 (R29): route_ppt fslc 3회 → route_ppt fslcf 3회 → route9 fslc 3회 → route9 fslcf 3회 (상시 횡방향 칼만 필터 `lat_filter`; 모두 A/B, 기본 OFF)

변경 요약 (전부 오프라인 / CARLA 미검증, 근거 reports/R15.md 18):
- `lat_filter=True`: 차로 좌표계의 상태 [e(횡오프셋), psi(차로 대비 헤딩), W(YOLOP d_R(10) − e)]를 칼만 필터 하나로 매 프레임 추정한다. LANE/HOLD/TURN/REACQ 모든 상태에서 돈다.
  - 예측은 속도와 오도메트리 요(`jpsi`)로 한다.
  - 갱신 단서는 세 가지이고 각각 따로 R을 가진다: 차선 피팅 est(sd는 conf에 따라 0.35/0.7/1.5 m), YOLOP d_R(10)(sd 0.6 m), 왼쪽 노란선(sd 0.5 m).
  - 단서는 상태 플래그로 끄지 않는다. 마할라노비스 게이트(NIS > 9)로만 버린다.
  - lat_ref=curb의 전환 대신 필터 e가 피팅 오프셋을 대신한다(LANE/REACQ, 피팅 모양은 유지).
- W는 R28의 누적 중앙값 대신 필터 상태다. 2.3–4.8 m로 묶는다. d_R이 1 s 동안 계속 버려지는데 est가 받아들여지면 W 분산을 다시 연다(도로 가장자리가 바뀐 경우).
- 분산 속도 상한: 불확실도 sd ≤ 0.8 m면 상한 없음, 1.6 m에서 3 m/s.
- 헤딩 유지: LANE/REACQ에서 sd > 1.5 m이면 est를 쫓지 않고 필터의 차로 헤딩(psi → 0)을 2.5 m/s 이하로 유지한다. HOLD/TURN은 기존 교차로 헤딩 유지 그대로이고, 분산 상한만 더해진다.
- 새 열: `lf_e, lf_sd, lf_psi, lf_W, lf_acc`(받아들인 단서: 1 est, 2 d_R, 4 노란선), `lf_hold, lf_ms`. `fs_dr10`(YOLOP d_R(10))이 이제 lat_ref/lat_filter가 돌면 기록된다. `fs_dr10c`(색)는 가드가 없어도 기록된다.
- **YOLOP가 필요하다**(3-16 추가 절의 onnxruntime과 가중치).
- 세트마다 CarlaUE4를 재시작하는 것을 권한다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r29.py")) { throw "R29 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "fslc" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb")
Run-Row "route_ppt" "fslcf" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True")
Run-Row "route9" "fslc" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb")
Run-Row "route9" "fslcf" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "lat_filter=True")
```

출력에서 볼 것:
- `lf_e`와 gt_lat_cam의 차이(LANE/HOLD/TURN/REACQ별), est와 비교.
- 이탈 직전 구간(끝 30 s)에서 `lf_sd`가 커지는지와 `lf_hold`, v 상한(`v_src` = lat_filter).
- `lf_W`가 2.3/4.8 경계에 붙는 런 수(R28은 6/12가 2.5에 붙음).
- `lf_ms`와 ctl fps(R28 19.4–22.6). fps가 18 아래로 떨어지면 기록해 둔다.
- `fs_dr10`과 `fs_dr10c`가 둘 다 채워졌는지.

### 3-19단계 (R28): route_ppt fslc 3회 → route_ppt curb 3회 → route9 fslc 3회 (연석 횡기준 `lat_ref=curb`; 모두 A/B, 기본 OFF)

변경 요약 (전부 오프라인 / CARLA 미검증, 근거 reports/R15.md 17):
- R27 결정: 가드 설정은 fsl이다(`fs_lane=True`, `fs_lane_fb` 없음). r28-prep을 r9에 합쳤다.
- `lat_ref=curb`: 매 프레임 `e_curb = d_R(10) − W`를 계산한다(YOLOP 주행가능 마스크, X 10 m에서 오른쪽 도로 경계까지의 거리). `|est − e_curb| > 1.5 m`가 5프레임 연속이면(`lat_ref_n`) est를 버린다. 피팅 모양은 그대로 두고 오프셋만 e_curb로 바꿔 조향한다. 1.0 m 안으로 5프레임 연속 돌아오면 est로 복귀한다.
- 꺼지는 조건: LANE이 아님, 회전 힌트 40 m 안, d_R 없음(YOLOP 결과가 0.3 s보다 오래된 경우 포함), d_R > W + 2 m. 노란 중앙선이 보이고 est와 1.0 m 안에서 맞으면 전환하지 않는다.
- W는 GT 없이 온라인으로 학습한다. 50표본 전에는 3.01 m이고, **R28부터 [2.5, 3.5] m로 묶는다**(R25 fsy2의 1.85 m 방지).
- **fs_lane 복구에서 직선 앵커를 뺐다.** 가드가 켜지면 아래 순서로 원호를 고른다.
  - `lat_ref=curb`이고 이번 프레임 e_curb가 유효하면, 노란선 오른쪽 원호 중 d_R(10)이 W에 가장 가까운 원호를 고르고 3 m/s로 간다(`fs_mode` 5).
  - 그렇지 않으면 노란선 오른쪽 원호 중 도로가 가장 많은 원호를 1.5 m/s로 간다(`fs_mode` 4, R25 방식).
  - 그런 원호도 없으면 best_arc를 1.5 m/s로 간다(`fs_mode` 6).
- **노란선 오검출 수정:** R27 광장에서는 가드가 오른쪽 마른 잔디를 노란선으로 봤다(`fs_yel` −1 ~ −7 m). 그래서 모든 원호가 탈락하고 앵커 추종(mode 2)으로 떨어졌다. 이제 버스 오른쪽 1 m보다 먼 "노란선"은 무시한다.
- `post_stop_cap=True`(3-19 행에는 넣지 않음, 3-19b 참조): R28b부터 1 s 이상 정지했다가 출발하면 오도메트리로 `post_stop_m`(기본 30 m)을 갈 때까지 5 m/s 상한을 건다. 인지 입력(d_R, e_curb)은 쓰지 않는다.
- **YOLOP가 필요하다**(3-16 추가 절의 onnxruntime과 가중치). `fs_source`와 상관없이 `lat_ref=curb`면 YOLOP를 돌린다.
- 새 열: `lr_on, lr_ec, lr_d10, lr_W, lr_yel`, `fs_dr10c`(색 마스크 직진 d_R(10), 매 프레임), `ps_on, ps_dist`. `fs_mode`에 5/6이 추가됐다.
- 세트마다(fslc, curb, r9 fslc) CarlaUE4를 재시작하는 것을 권한다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r28.py")) { throw "R28 code not found in $Repo (unzip the new code there)" }
if (-not (Select-String -Path "$Repo\tests\test_r28.py" -Pattern "test_post_stop_cap" -Quiet)) { throw "R28 final code not found in $Repo (test_r28.py is the r28-prep draft)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "fslc" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb")
Run-Row "route_ppt" "curb" @("--opt", "lat_ref=curb")
Run-Row "route9" "fslc" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb")
```

출력에서 볼 것:
- stop2 커브(t 68–80, route_s 259–320): est 급변 시각(오프라인 기준 t 70–74)과 `lr_on`이 처음 켜지는 시각, 그때 `lr_ec`와 gt_lat, 차로 안(|gt_lat| ≤ 1) 유지 여부.
- fslc에서 가드가 켜질 때 `fs_mode`(5가 대부분이어야 함)와 `fs_yel`(오른쪽 잔디 값은 이제 무시됨).
- curb(가드 없음): lat_ref만으로 광장 진입을 막는지.
- 직선에서 `lr_on` 비율(오프라인 0.7%)과 `lr_W`(2.5–3.5에 묶임, 2.7–3.3 근처 기대). 교차로 입구·정류장에서 `lr_on`이 켜지지 않는지.
- `fs_dr10c`와 `lr_d10`(YOLOP)을 같은 프레임에서 비교한다(색 d_R만으로 YOLOP를 대신할 수 있는지 판단할 자료).
- r9: 3번째 교차로 HOLD 화단과 우회전 모서리에서 stuck 여부, ctl fps ≥ 22.

### 3-19b단계 (R28b, 선택): route_ppt fslcp 3회 (fslc + 출발 후 30 m 동안 5 m/s 상한)

3-19가 끝난 뒤 시간이 있으면 돌린다. 같은 PowerShell 창에서 3-19 블록을 실행한 다음이면 `Run-Row` 함수가 이미 있다. 새 창이면 3-19 블록에서 `Set-Location $Repo` 줄까지 먼저 붙여 넣는다. 근거는 reports/R15.md 17-12다(오프라인 / CARLA 미검증).

```powershell
Run-Row "route_ppt" "fslcp" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "lat_ref=curb", "--opt", "post_stop_cap=True")
```

출력에서 볼 것:
- stop2 출발 뒤 `ps_on`이 1이고 v ≤ 5 m/s인지, `ps_dist`가 30 m에 이르면 0이 되는지.
- est 급변 시각의 v(R27에서는 6.6–7.7 m/s였다)와 gt_lat. fslc와 비교한다.
- 다른 정류장·신호 정지 뒤에도 30 m 동안 5 m/s로 묶인다. 구간 시간이 늘어나는 정도를 본다.

### 3-18단계 (R27): route_ppt 3회 다음 route9 3회 (차선 앵커 가드 `fs_lane`; 모두 A/B, 기본 OFF)

변경 요약 (전부 오프라인 / CARLA 미검증, 근거는 reports/R15.md 16):
- `fs_lane=True`: 가드는 색 회랑 비율 < 0.20이 3프레임 연속일 때 켜진다(EMA 대신). 켜지면 est 대신, 노란 중앙선의 오른쪽에 차체가 남고(차체 반폭 1.2 m) 앵커에서 ±1.5 m 안에 있으며 도로 비율 ≥ 0.30인 원호 중 가장 도로가 많은 원호로 간다. 속도 상한은 3 m/s다. 그런 원호가 없으면 앵커 선을 pure pursuit로 따라가고(앵커가 없으면 직진) 상한은 1.5 m/s다. 가드는 버스를 세우지 않는다(장애물 정지는 그대로).
- 앵커: 가드가 꺼져 있을 때 LANE, conf ≥ 0.9, |est| ≤ 2.5인 마지막 est를 슬루 오도메트리로 이어 간 직선 차로 중심선이다. TURN·차로 변경 중에는 버리고, 10 s가 지나도 버린다.
- `fs_lane_fb=yellow`(A/B): 앵커 근처 원호가 없을 때 앵커를 따라가지 않고, 노란선 오른쪽 원호 중 최선을 1.5 m/s로 탄다. 오프라인에서 R25 stop2 커브의 성공한 복구 원호가 앵커 ±1.5 m 안에 하나도 없었다(R15.md 16-3). 그래서 같이 돌려 본다.
- `fs_hold=True`는 유지한다. r9 우회전 모서리(n=1)는 건드리지 않았다.
- 새 열: `fs_anc`(앵커 대비 카메라 횡오프셋, 왼쪽 +), `fs_anc_age`(m), `fs_yel`(노란선 y8), `fs_mode`(1 차선 원호, 2 앵커 추종, 3 앵커 없음 직진, 4 노란선 전용 원호).

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r27.py")) { throw "R27 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "base" @()
Run-Row "route_ppt" "fsl" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True")
Run-Row "route_ppt" "fsly" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "fs_lane_fb=yellow")
Run-Row "route9" "base" @()
Run-Row "route9" "fsl" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True")
Run-Row "route9" "fsly" @("--opt", "freespace_guard=True", "--opt", "fs_hold=True", "--opt", "fs_lane=True", "--opt", "fs_lane_fb=yellow")
```

출력에서 볼 것:
- ppt 첫 회전 출구(t 33–40): `fs_on`이 켜지지 않는지, gt_lat이 +1.5 m 안에 남는지.
- 가드가 켜질 때 `fs_mode`와 `fs_yel`, `fs_anc`, 그리고 gt_lat이 노란선을 넘지 않는지(+3.5 m 이하).
- stop2 커브(t 68–80): 가드가 켜지고 차로 안(|gt_lat| ≤ 1)에 남는지. fsl과 fsly를 비교한다.
- r9 3번째 교차로 HOLD 화단: `fs_on` 발동, stuck 여부.
- 정상 구간 `fs_on` 비율, ctl fps ≥ 22.

### 3-17단계 (R26): route_ppt 3회 다음 route9 3회 (가드 복구 모드, HOLD 가드, 색+YOLOP 조합; 모두 A/B, 기본 OFF)

변경 요약 (전부 오프라인 / CARLA 미검증):
- `fs_recover=True`: 가드가 켜지면 est를 무시하고 best_arc를 따라 ≤1.5 m/s로 간다. 가드가 꺼진 뒤에도 1 s는 유지한다. 가드 정지(v < 0.3)가 `fs_stop_cap`(기본 8 s)을 넘으면 `fs_stuck=1`이 된다. 그때부터 `carla_run`은 이 정지를 deliberate로 보지 않고 가드 정지 시작부터 stuck 시간을 센다. 그래서 10 s에 stuck 중단이 걸린다. 동시에 확대 단계로 best_arc에 도로가 조금이라도(≥ 0.30) 있으면 1.0 m/s로 기어간다.
- `fs_hold=True`: 가드를 HOLD에서도 평가한다(r9 3번째 교차로 화단).
- `fs_source=color+yolop320`: 색이 판정한다. 색 비율이 0.30–0.45로 애매할 때만 YOLOP(< 0.80)가 판정한다. YOLOP가 오래되면 색만 쓴다.
- 기록만: ppt route_s 370–415에서 1 s마다 전방 0–40 m, 좌우 8 m 안의 차량(GT, 종류 dx/dy/속도)을 로그 `OBST`와 frames.csv `obst` 열에 남긴다.
- 새 열: `fs_frac_c, fs_frac_y`(색·YOLOP 회랑 비율, 계산된 것만), `fs_rec, fs_stop_s, fs_stuck, fs_esc, obst`. json에 `guard_stuck_s, guard_stuck_first_t`.
- R27: fsc 행(color+yolop320)은 문서에서 뺐다(R26 CARLA에서 fsr와 차이 없음, 3/3 실패). 옵션 자체는 남아 있다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r26.py")) { throw "R26 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "base" @()
Run-Row "route_ppt" "fsr" @("--opt", "freespace_guard=True", "--opt", "fs_recover=True", "--opt", "fs_hold=True")
Run-Row "route9" "base" @()
Run-Row "route9" "fsr" @("--opt", "freespace_guard=True", "--opt", "fs_recover=True", "--opt", "fs_hold=True")
```

시간이 남으면 분리 A/B(각 3회): HOLD 가드 효과만 보려면 `fsr`에서 `fs_hold=True`를 뺀 행(`fsrn`)을 route9에서 돌린다.

출력에서 볼 것:
- "v < 0.3으로 10 s"의 원인: 가드 정지 교착이 `GUARD STUCK` 다음 stuck 중단 또는 `fs_esc` 기어가기로 바뀌는지.
- r9 3번째 교차로 HOLD(t118–150)에서 `fs_on`이 켜지고 화단 정면 stuck이 없어지는지.
- ppt route_s ≥ 404(fsy 최대)까지 가는지, 그 구간의 `OBST` 줄.
- 정상 구간 `fs_on` 비율(색 ≤ 10%), ctl fps ≥ 22.

### 3-16단계 (R25): route_ppt 3회 다음 route9 3회 (도로면 기반 불신 검사 A/B, 비동기 UFLD veto)

R24/R24v 결과(4ca3579, reports/carla_laptop/r24)에 대한 수정이다(reports/R15.md 14절). 기본 CARLA_OPTS는 R24와 같다. 새 기능은 모두 `--opt` A/B로만 켠다. CARLA 미검증. 판정은 3회 중앙값이다.
- `freespace_guard=True`: 버스 폭 회랑(조향 원호를 따라 X 5–12 m)의 아스팔트 비율이 낮은 상태가 이어지면 "불신"으로 들어간다(LANE/REACQ만). 불신 중에는 est를 버리고, 아스팔트가 가장 많은 원호로 조향하며 3 m/s로 제한한다. 주행 가능한 원호가 없으면(< 0.5) 정지한다.
- `lane_model=fit_ufld_veto`: R25부터 UFLD는 백그라운드 스레드에서 돈다. 제어 루프는 기다리지 않는다.
- UFLD 기본 모델 경로는 이제 `models\ufldv2_culane_res18_320x1600.onnx`이다. 다른 파일을 쓰려면 `$env:ROAD_UFLD_ONNX = "C:\...\ufldv2_culane_res18_320x1600.onnx"`를 지정한다. `onnxruntime`이 필요하다.
- frames.csv에 새 열이 생긴다: `th_lane, k_fit, k_odom, fs_frac, fs_on, fs_dr, fs_kb, fs_fb, veto_trig, veto_run, veto_used, veto_agree`(veto 카운터는 누적값), `ufld_ms`(마지막으로 끝난 UFLD 호출).

기본 실행(각 3회):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r25.py")) { throw "R25 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "base" @()
Run-Row "route9" "base" @()
```

A/B (같은 스크립트에서 마지막 두 줄을 바꾼다. 각 3회, ppt 먼저):

```powershell
Run-Row "route_ppt" "fs" @("--opt", "freespace_guard=True")
Run-Row "route9" "fs" @("--opt", "freespace_guard=True")
Run-Row "route_ppt" "fsveto" @("--opt", "freespace_guard=True", "--opt", "lane_model=fit_ufld_veto")
Run-Row "route9" "fsveto" @("--opt", "freespace_guard=True", "--opt", "lane_model=fit_ufld_veto")
```

출력에서 볼 것:
- ppt stop2 커브(t 74–78)에서 `fs_on`이 1로 바뀌는 시각과, 그때 GT cam을 본다. 오프라인에서는 보도 위 첫 프레임에서 켜졌다.
- 정상 구간에서 `fs_on` 비율을 본다.
- fs A/B에서 화단·보도 정면 충돌 대신 정지(v 0)가 나오는지 본다.
- ctl fps가 22 이상인지 본다.
- veto 런에서는 `veto_trig/veto_used/veto_agree`를 본다.

#### 3-16 추가 (R25b): fsy — YOLOP-320 주행가능 마스크를 회랑 소스로 (각 3회, ppt 먼저)

노트북 준비:
- `onnxruntime`이 필요하다(UFLD와 같다, torch는 필요 없다): `& $Py -m pip install onnxruntime`.
- 가중치 `yolop-320-320.onnx`(31 MB, git 밖)를 `$Repo\models\yolop-320-320.onnx`에 두거나 `$env:ROAD_YOLOP_ONNX = "C:\...\yolop-320-320.onnx"`를 지정한다. 원본은 `research/yolop/weights/`(hustvl 공식, MIT)이다.
- 위 기본 스크립트의 `test_r25.py` 검사 줄을 `test_r25b.py`로 바꾼다.

```powershell
if (-not ($env:ROAD_YOLOP_ONNX -or (Test-Path "$Repo\models\yolop-320-320.onnx"))) { throw "YOLOP weights missing" }
Run-Row "route_ppt" "fsy" @("--opt", "freespace_guard=True", "--opt", "fs_source=yolop320")
Run-Row "route9" "fsy" @("--opt", "freespace_guard=True", "--opt", "fs_source=yolop320")
```

- YOLOP는 백그라운드 스레드에서 3프레임마다(진행 중이면 건너뜀) 돈다. 결과는 그 이미지 시각부터 0.3 s 유효하다. 오래되면 그 프레임은 색(아스팔트 HSV) 마스크로 판정한다.
- 새 열: `fs_src`(1 = YOLOP, 0 = 색 대체), `fs_dr10`(YOLOP d_R at X 10 m), `fs_adj`(d_R10 ≥ 3.5 m, LANE이고 회전 힌트가 ENTER_M 밖일 때만; **기록만, 제어 영향 없음**).
- 볼 것: `fs_src` 1 비율(노트북에서 YOLOP가 따라오는지), ppt stop2 커브에서 `fs_on` 시각, 정상 구간 `fs_on` 비율, ctl fps ≥ 22.

### 3-15단계 (R24): route_ppt 3회 다음 route9 3회 (odometry 조향 슬루, lat_odo_gate OFF)

R23 결과(d613dc2, reports/carla_laptop/r23, r23c)에 대한 수정이다(reports/R15.md 13절). CARLA_OPTS 변경은 두 가지다. 시뮬 기본값은 바뀌지 않았다. CARLA 미검증. 판정은 3회 중앙값으로 한다.
- `odo_steer_slew=2.78`: odometry yaw가 명령 조향을 그대로 쓰지 않고, 2.78 rad/s(carla_steer 단위로 2.5/s)로 슬루 제한한 조향을 쓴다. 18개 로그 leave-one-out에서 채택했다.
- `lat_odo_gate=False`.

UFLDv2(`lane_model=ufld`)는 오프라인 기준을 통과하지 못해 기본값에 넣지 않았다. 순서: route_ppt 먼저, 그다음 route9.

기본 실행(각 3회):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r24.py")) { throw "R24 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
function Test-Carla { $tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" } }
function Run-Row($Row, $Tag, $Opts) {
  foreach ($k in 1..3) {
    Test-Carla
    & $Py -m eval.carla_run --rows $Row --dump 10 @Opts
    $D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_$($Row)_*" | Sort-Object LastWriteTime | Select-Object -Last 1
    Write-Host "DUMP FOLDER $Row $Tag run $($k): $($D.FullName)"
  }
}
Set-Location $Repo
Run-Row "route_ppt" "base" @()
Run-Row "route9" "base" @()
```

A/B (같은 스크립트에서 마지막 두 줄을 바꾼다. 각 3회):

```powershell
Run-Row "route_ppt" "noslew" @("--opt", "odo_steer_slew=0")
Run-Row "route9" "noslew" @("--opt", "odo_steer_slew=0")
Run-Row "route_ppt" "gate" @("--opt", "lat_odo_gate=True")
Run-Row "route9" "gate" @("--opt", "lat_odo_gate=True")
```

R24b A/B: `fit_ufld_veto`. 고전 피팅이 의심스러울 때만 UFLD-culane을 동기 실행한다. 의심 조건은 이전 출력 대비 |Δest| > 0.8 m, X 8 m 폭이 2.5–4.2 m 밖, conf < 0.5 중 하나이다. 실행은 최대 0.25 s에 1회이고, 결과는 0.5 s 유지한다. UFLD 자체 게이트를 통과할 때만 채택한다. 동기 모드라 시뮬 시간은 멈추지 않고 벽시계만 느려진다. 호출 ms는 frames.csv의 `ufld_ms` 열에 남는다. 노트북에 `onnxruntime`과 `models\ufldv2_culane_res18_320x1600.onnx`가 필요하다. 오프라인 결과는 reports/R15.md 13-5절. 각 3회, ppt 다음 r9:

```powershell
Run-Row "route_ppt" "veto" @("--opt", "lane_model=fit_ufld_veto")
Run-Row "route9" "veto" @("--opt", "lane_model=fit_ufld_veto")
```

참고용(권장하지 않음, 오프라인 불합격). UFLDv2 실험에는 노트북에 `pip install onnxruntime`과 `models\ufldv2_culane_res18_320x1600.onnx`(PINTO model zoo 324, 825 MB)가 필요하다. 이 상자의 CPU에서 프레임당 63 ms였으므로 3프레임마다 실행한다:

```powershell
Run-Row "route_ppt" "ufld" @("--opt", "lane_model=ufld", "--opt", "ufld_every=3")
```

출력에서 볼 것:
- ppt 교차로 직전 HOLD 차선 변경(t 12–17 s)에서 GT cam이 드리프트하지 않는지 본다(gate ON 5/5 발생).
- frames.csv의 `jpsi_deg`와 `gt_yaw_deg`의 2 s 변화 차이를 본다. 오프라인 기준으로는 최악 약 9° 이내가 나와야 한다(명령 그대로 쓰면 30°).
- route9 t 120–130 s SHIFT 드리프트를 본다.
- 커브 직진(ppt stop2 커브, route9 REACQ t 141–155)은 이번 라운드에서 고치지 않았다.

### 3-14단계 (R22): route_ppt 다음 route9 재실행 (연속 회전을 경로 하나로, odometry yaw 이득, 아스팔트 OFF)

R22/R22b 노트북 결과(9d02162, reports/carla_laptop/r22, r22b)에 대한 수정이다(reports/R15.md 12절). CARLA_OPTS 변경: `lane_asphalt=False`(R20 동작으로 복귀), `lat_odo_gate=True`(R21 수정판 유지), 새 `chain_path=True`(첫 TURN 시작 때 회전 1 원호 + 직선 + 회전 2 원호를 odometry 좌표의 경로 하나로 만들고 pure pursuit로 따라간다. TURN은 80 % yaw가 아니라 경로 끝에서 끝난다), 새 `odo_yaw_gain=0.946`(CARLA odometry yaw가 GT보다 1.057배 크게 읽힘, 로그로 오프라인 보정. 주행 중 GT 사용 없음). `lane_asphalt`를 켜도 이제 LANE 상태이고 회전 힌트가 40 m 밖이며 오른쪽 아스팔트 경계가 1–4 m일 때만 동작한다. 시뮬 기본값은 바뀌지 않았다. CARLA 미검증. 순서: route_ppt 먼저, 그다음 route9.

기본 실행:

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r22.py")) { throw "R22 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

A/B (범위를 줄인 아스팔트 켜기). 같은 스크립트에서 두 행을 이렇게 바꾼다:

```powershell
& $Py -m eval.carla_run --rows route_ppt --dump 10 --opt lane_asphalt=True
& $Py -m eval.carla_run --rows route9 --dump 10 --opt lane_asphalt=True
```

경로 추종을 끄고 R21 TURN과 비교하려면 `--opt chain_path=False --opt odo_yaw_gain=1.0`을 쓴다.

출력에서 볼 것: route9 첫 좌회전(R22 t 96–118 s)에서 오른쪽 힌트가 와도 `junction`이 TURN을 유지해야 한다(이전에는 REACQ/HOLD로 바뀌었다). 좌회전 끝의 `gt_yaw_deg` 변화가 약 90°인지(R22 67°), t 110–120 s에 섬 접촉(static_contact)이 없는지 본다. route_ppt t 13–14 s에서 est가 GT cam 근처(0.4–0.6 m)인지 본다(R22b −2.84 / +4.69).

### 3-13단계 (R21): route_ppt 다음 route9 재실행 (lat_odo_gate가 측정을 만들어내지 않음)

R21 노트북 결과(35b6467, reports/carla_laptop/r21)에 대한 수정이다(reports/R15.md 11절). `lat_odo_gate`는 이제 점프만 걸러 내고, 측정이 없으면 conf 0을 그대로 통과한다. HOLD/TURN/REACQ와 회전 종료 때는 게이트를 끄고 리셋한다. hold 예산은 15 m 또는 0.5 s 중 먼저 오는 쪽이고, 일관된 측정 5프레임이면 재고정한다. `lane_asphalt`는 R20과 같다. 시뮬 기본값은 꺼져 있다. CARLA 미검증. 순서: route_ppt 먼저, 그다음 route9.

기본 실행(수정된 게이트 ON, 아스팔트 ON):

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r21.py")) { throw "R21 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

A/B (게이트 없이 아스팔트만, 우커브 t 73.5–74 효과를 분리한다). 같은 스크립트에서 두 행을 이렇게 바꾼다:

```powershell
& $Py -m eval.carla_run --rows route_ppt --dump 10 --opt lat_odo_gate=False --opt lane_asphalt=True
& $Py -m eval.carla_run --rows route9 --dump 10 --opt lat_odo_gate=False --opt lane_asphalt=True
```

`--opt KEY=VALUE`는 CARLA_OPTS 위에 덮어쓴다(반복 가능, 알 수 없는 키는 거부). 이후 스위치 A/B는 이 플래그를 쓴다.

출력에서 볼 것: frames.csv의 `lane_conf == 0` 프레임이 다시 있어야 한다(R21은 ppt 0 / r9 0, R20은 137 / 114). route9 첫 회전 출구(약 t 20 s)에서 est가 GT cam 대비 3 m 넘게 고정되면 이전과 같은 실패다. A/B 실행에서는 route_ppt t 73.50–74.00 s의 est 점프 여부(아스팔트만의 효과)를 본다.

### 3-12단계 (R20): route_ppt 다음 route9 재실행 (우커브 아스팔트 경계 + 운동학 게이트)

R20 노트북 결과(2b1215a, reports/carla_laptop/r20)의 병목 1 수정이다(reports/R15.md 10절). 새 CARLA 전용 OPTS는 `lane_asphalt`(하단 중앙 시드 아스팔트 영역, 보도 쪽 선 기각, 갓길이 없을 때만 연석+LANE_W/2)와 `lat_odo_gate`(자전거 모델로 불가능한 est 점프를 기각하고 odometry 예측을 최대 15 m 유지)이다. 시뮬 기본값은 꺼져 있다. CARLA 미검증. 순서: route_ppt 먼저, 그다음 route9.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r20.py")) { throw "R20 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

출력에서 볼 것: route_ppt stop2 출발 뒤 우커브, frames.csv t 73.50–74.00 s에서 est_lat이 GT cam 대비 0.5 m 안에 머물러야 한다. t 73.75 s에 +3.4 m로 점프하면 이전과 같은 실패다. 같이 보내 줄 것: 두 행의 frames.csv, route_ppt t 72–77 s 오버레이.

### 3-11단계 (R19): route_ppt 다음 route9 재실행 (frames.csv에 gt_yaw_deg 추가)

이번 변경은 eval/carla_dump.py / eval/carla_run.py뿐이다. frames.csv에 `gt_yaw_deg` 열을 추가했다(CARLA 실제 yaw를 left +로 unwrap한 값, `jpsi_deg`와 같은 부호). 채점 전용이고 플래너에는 들어가지 않는다. 주행 코드는 R17/R18과 같아서 route_ppt t 72–76 s와 route9 t 104–117 s 실패가 다시 날 것으로 예상한다. 이번 실행의 목적은 회전 중 `jpsi_deg`와 `gt_yaw_deg` 차이(odometry yaw 과대 추정)를 재는 것이다. `--stop_det cv`는 켜지 않는다(reports/R15.md 9절). CARLA 미검증. 순서: route_ppt 먼저, 그다음 route9.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r19.py")) { throw "R19 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

같이 보내 줄 것: 두 행의 frames.csv(gt_yaw_deg 열 포함). route9 t 95–120 s 좌→우 연속 회전 구간의 jpsi_deg − gt_yaw_deg로 WHEELBASE_EFF를 보정한다. 그리고 route9 t 5–9 s 원본 프레임 + 오버레이(트랙 박스 표시). ped 오검출이 빨간 주차 차량 위인지 확인하려는 것이다.

### 3-10단계 (R18): route_ppt 다음 route9 재실행 (static_contact decel 오탐 수정)

R18 노트북 결과(d6cacdf, reports/carla_laptop/r18)에 대한 수정이다(reports/R15.md 8절). 바뀐 것은 CARLA 채점(`static_contact`)뿐이다. decel 이벤트는 이제 brake < 0.05이고 명령 accel ≥ 0일 때만 센다. 주행 코드는 R17과 같아서 route_ppt t 72–76 s와 route9 t 104–117 s 실패는 그대로 재현될 것으로 예상한다. 이번 실행의 목적은 채점 확인이다. CARLA 미검증. 순서: route_ppt 먼저, 그다음 route9.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r18.py")) { throw "R18 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

출력에서 볼 것: `static_contact`에 의도된 제동(occ/ped/stop_mgr) 시각이 decel로 나오지 않아야 한다. R18 frames.csv에 오프라인으로 적용하면 남는 이벤트는 ppt decel 75.55 / blocked 77.95, 85.35, r9 decel 117.2 / blocked 119.45다.

같이 보내 줄 것: DUMP FOLDER의 원본 프레임 중 route_ppt t 72–76 s, route9 t 5–9 s와 t 104–117 s, 그리고 정류장 정차 전 프레임. R18의 차로 적합, ped 오검출, stop_det cv 평가는 오버레이만으로는 할 수 없었다(reports/R15.md 8절).

### 3-9단계 (R17): route_ppt 다음 route9 재실행 (정적 접촉 채점, 곡선 연석 적합 거부, 연속 회전 HOLD 오른쪽 여유)

R17 노트북 결과(35ea1e0 route_ppt / route9, reports/carla_laptop/r17)에 대한 수정이다(reports/R15.md 7절). 새 CARLA 전용 OPTS는 `static_contact`(채점), `lane_jump_w`(차로 기억 점프 가드), `hold_right_m`(HOLD 오른쪽 경계 여유 0.5 m)이고 시뮬 기본값은 모두 꺼져 있다. CARLA 미검증. 순서: route_ppt 먼저, 그다음 route9.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r17.py")) { throw "R17 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

출력에서 볼 것: 결과 json/md에 새 `static_contact` 필드가 있다(이벤트 목록 `t`, `kind` = `decel` 또는 `blocked`). 이벤트가 하나라도 있으면 `collision`이 true다. 즉 R16/R17처럼 연석에 박혀 멈춘 경우는 이제 충돌로 센다. route_ppt t 69–71 s 부근(왼쪽 곡선)에서 est_lat이 1 m 넘게 튀어도 steer_rad가 오른쪽으로 꺾이지 않아야 한다. route9 t 104–109 s(좌회전 뒤 바로 우회전) HOLD 구간에서 오른쪽 선/연석이 가까우면 steer_rad가 왼쪽(양수)으로 조금 보정된다.

### 3-8단계 (R16): route_ppt 다음 route9 재실행 (회전 뒤 차로 폭 검사, 차로 변경 중 적합 점프, 노란선 HOLD 보정, 정류장 정지 조건, ped 화단)

R16 노트북 결과(b100ed4 route_ppt / route9, reports/carla_laptop/r16)에 대한 수정이다(reports/R15.md 6절). 바뀐 것은 CARLA 전용 OPTS(`post_turn_w` 새로 추가, `ped_far_gate`, `yellow_rule`, `junction`, `lane_change`)와 route 행 코드(carla_route, carla_run)이고 CARLA 미검증이다. 순서: route_ppt 먼저, 그다음 route9.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r16.py")) { throw "R16 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

출력에서 볼 것: route9 `nav turns`에 s 606 회전이 없어지고 약 617 m에서 시작하는 우회전(약 90°)이 있다. `nav lane changes`에 약 607 m 오른쪽(교차로 진입 차로 이동)과 약 648 m 왼쪽이 새로 있고 `announced at` 값은 회전 25 m 전으로 당겨진 안내 위치다. frames.csv: `junction` 열에서 회전 뒤 30 m 안에 LANE → REACQ가 보이면 차로 폭 검사(2.8–3.9 m)가 적합을 거부한 것이다. 반대 차로에 들어가면 `v_src`가 `yellow`이고 HOLD에서도 조향이 오른쪽(steer_rad 음수)이어야 한다. 정류장 `stops[]`에 `skipped: true`가 있으면 차로 검증이 안 돼 정차하지 않고 지나간 것이다.

### 3-7단계 (R15): route_ppt 다음 route9 재실행 (폐루프 회전, 회전 1회, 노란 중앙선, 정지 교착, 제동 이유)

R15 노트북 결과(e458136 route_ppt / route9, a04d932 route9)에 대한 수정이다(reports/R15.md). 바뀐 것은 모두 CARLA 전용 OPTS 또는 route 행 코드이고 CARLA 미검증이다. 순서: route_ppt 먼저, 그다음 route9.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\road_vision\perception\centerline.py")) { throw "R15 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo
& $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route_ppt: $($D.FullName)"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000 (before route9)" }
& $Py -m eval.carla_run --rows route9 --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route9_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER route9: $($D.FullName)"
```

출력에서 볼 것: `nav turns ... deg` 값은 이제 회전 전후 도로 헤딩 차이다(route_ppt 89.4 / 90.6°; 예전 값 82.0 / 81.4°는 곡률 임계값 안쪽 호만 잰 값). frames.csv 새 열: `jpsi_deg`(오도메트리 yaw, 회전 1회당 이 값이 nav 각도만큼 바뀌어야 한다), `yellow_y8`(회전 뒤 60 m 동안 노란 중앙선 Y, 음수면 버스 오른쪽 = 반대 차로). `brake_reason`은 brake > 0인 모든 프레임에서 비어 있지 않다(`hold(<src>)` = 정지 상태에서 어댑터가 brake 1.0으로 잡은 프레임과 그 가속 출처). `junction` 열에서 한 회전 힌트당 TURN 진입은 한 번이어야 한다.

### 3-6단계 (R14-6): route_ppt 재실행 (차로 변경, HOLD 도로 헤딩, 정지 교착, ped 뒤 트랙 수정)

route 행은 Town10 신호를 녹색으로 고정하고 신호 검출을 끈다(R14.md 5–6). 이 행은 CARLA 미검증이다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\road_vision\control\lane_change.py")) { throw "R14-6 code not found in $Repo (unzip the new code there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo; & $Py -m eval.carla_run --rows route_ppt --dump 10
$D = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "DUMP FOLDER: $($D.FullName)"
$S = Get-ChildItem "$Repo\reports\carla" -Directory -Filter "stops_route_ppt_*" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "STOP FRAMES: $($S.FullName)"
```

출력에서 볼 것: `nav lane changes ...` 줄(2개, 둘 다 left). frames.csv에서 볼 것: t 12–20 s의 `lane_change`(SHIFT → SETTLE → 빈칸), `gt_lat_cam_m`(0 근처여야 한다), `junction`(HOLD 동안 steer가 0이 아니다).

### 3-3단계 (R14): route_ppt 재실행 — 교차로 주행, 연석 거부, 속도 수정, 정지 고착 중단

R13 route_ppt 실행(27aeac0) 실패 원인에 대한 수정이다. 모두 CARLA 전용 OPTS(`carla_bridge/config.py` `CARLA_OPTS`)이고 CARLA 미검증이다.
- `junction`: 경로 폴리라인에서 만든 턴바이턴 힌트("N m 앞 좌회전/우회전", 오도메트리 기준 거리)로 교차로 안에서는 차선 적합을 조향에 쓰지 않는다. 진입 방향을 유지하다가 뒤차축이 회전 시작점에 오면 일정 곡률로 돌고, 새 도로의 차선을 다시 잡으면 복귀한다.
- `lane_band`, `lane_ridge`: 차선 적합이 자기 쪽 띠(X 8 m에서 0.3–3.9 m) 밖이거나 비스듬하거나 많이 휘면 버린다. 차선 픽셀은 양쪽 0.35 m가 더 어두운 좁은 밝은 띠여야 한다(연석·보도 경계의 한쪽 계단은 거부).
- `occ_ff_skip`: 가려진 영역 feed-forward가 0.0으로 가속을 막던 문제(R13 t 5.5–14 s, 2.4–2.9 m/s 관성 주행)를 고친다.
- 보행자 오검출: 차로 가장자리에서 3 m 넘게 떨어진, 방위각 표본이 0.6 s에 8개 미만인 보행자 트랙은 충돌로 보지 않는다(`ped_young_wait`, 시뮬 기본값 ON).
- 정지 고착 중단: 일부러 서 있는 상황이 아닌데 v < 0.3 m/s가 10 s 넘게 이어지면 그 행을 실패(`aborted`)로 끝낸다.
- `route_ppt_noridge`: 같은 행에서 `lane_ridge`만 끈 비교 행이다.

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\road_vision\control\junction.py")) { throw "R14 code not found in $Repo (pull branch r9 there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo; & $Py -m eval.carla_run --rows route_ppt,route_ppt_noridge --dump 10
Get-ChildItem "$Repo\reports\carla" -Directory -Filter "dump_route_ppt*" | Sort-Object LastWriteTime | Select-Object -Last 2 | ForEach-Object { Write-Host "DUMP FOLDER: $($_.FullName)" }
$J = Get-ChildItem "$Repo\reports\carla" -Filter "carla_*.json" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "RESULT JSON: $($J.FullName)"
```

출력에서 볼 것:
- `nav turns (route s start, end, kind, deg):` 줄: route_ppt에서는 좌회전 2개(경로 s 약 180, 606)가 나와야 한다.
- `ABORT stuck: ...` 줄이 나오면 그 시각 전후를 본다.
- frames.csv 새 열: `ped_hits`(충돌로 본 보행자 트랙 Z/Y/dY/방위각 수), `v_src`·`v_tgt`(속도를 묶은 후보와 값), `occ_d`, `junction`(LANE/HOLD/TURN/REACQ), `nav_turn`(kind/d_m). 보행자 제동 프레임은 모두 raw/overlay png로 저장된다.
- 보내 줄 것: 두 `DUMP FOLDER:`의 frames.csv와 png, `RESULT JSON:` 파일, 콘솔 로그

### 3-2단계 (R13-C): route_ppt_scen — 시뮬 7행(s1/s2/s3/s7/s8/s9/s10)을 route_ppt 순환로 구간에서 재생

`--rows route_ppt_scen`은 `ppt_s1_jaywalk`, `ppt_s2_crosswalk_late`, `ppt_s3_occluded`, `ppt_s7_jam`, `ppt_s8_hard_brake`, `ppt_s9_cut_in`, `ppt_s10_traffic_light` 7행으로 펼쳐진다. 한 행만 돌리려면 그 이름을 쓴다.
- 경로: 탐색한 Town10 직선로 대신 `carla_bridge/route_ppt.json` 순환로의 한 구간을 쓴다. y 부호와 진행 방향은 route_ppt와 같은 방법으로 실행 중에 확인한다.
- 구간 선택(실행 중): 보행자·차량이 버스와 만나는 구간(시뮬 s 기준 이벤트 −50 m ~ +20 m, 움직이는 앞차는 시작 위치부터 120 m)의 방향 변화 합이 가장 작은 시작점을 고른다. 결과 JSON `ppt_segment`의 `event_turn_deg`, `ppt_start_idx`에 남는다.
- s10: CARLA API(`traffic.traffic_light`, `get_stop_waypoints()`)로 정지선이 순환로 위(2.5 m 이내, 진행 방향 30° 이내)에 있는 실제 신호등을 찾는다. 정지선이 시뮬 정지선 s에 오도록 구간을 잡는다. 이런 신호등이 없으면 그 행은 `error`로 끝난다. 결과 JSON `ppt_segment`에 `tl_id`, `stop_xy`, `d_m`, `run_in_turn_deg`가 남는다.
- 구간 위의 다른 실제 신호등은 행이 도는 동안 초록으로 고정한다.
- lane_mem은 시뮬 기본값(OFF)이다. 정류장 정차는 없다.
- 이 행들은 CARLA 미검증이다(fake_carla 테스트만 통과).

```powershell
$ErrorActionPreference = "Stop"; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo = "C:\Users\lsy\Downloads\road_vision_r9\road_vision"; $Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
$Py = "$Carla\PythonAPI\examples\.venv310\Scripts\python.exe"; $env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
if (-not (Test-Path "$Repo\tests\test_r13_ppt_scen.py")) { throw "R13-C code not found in $Repo (pull branch r9 there)" }
if (-not (Test-Path "$Repo\reports\carla\calib.json")) { $env:ROAD_CARLA_CALIB = "$Repo\reports\carla_laptop\r11_lane_only\calib.json" }
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 is not answering on 127.0.0.1:2000" }
Set-Location $Repo; & $Py -m eval.carla_run --rows route_ppt_scen --dump 10
$J = Get-ChildItem "$Repo\reports\carla" -Filter "carla_*.json" | Sort-Object LastWriteTime | Select-Object -Last 1; Write-Host "RESULT JSON: $($J.FullName)"
```

출력에서 볼 것:
- 행마다 `ppt_<행>: ppt segment {...}` 줄(y 부호, 시작 인덱스, 이벤트 구간 방향 변화, s10이면 신호등 id와 정지선 위치)
- `RESULT JSON:` 파일과 `reports\carla\dump_ppt_*` 폴더의 frames.csv를 보내 준다.

### 3단계: 폐루프 평가 — 13행(s1–s9 + s10, s5n/s6n/s9n 포함), 피치 진동 없음 + 있음

```powershell
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo  = "C:\Users\lsy\Desktop\road_vision"
$Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
if (-not (Test-Path "$Repo\eval\carla_run.py")) { throw "road_vision 저장소가 $Repo 에 없습니다. 먼저 이 폴더로 복사하세요." }
if (-not (Test-Path "$Carla\PythonAPI\carla")) { throw "CARLA PythonAPI 폴더가 없습니다: $Carla\PythonAPI\carla" }
$Venv = @("$Repo\.venv310", "$Carla\PythonAPI\examples\.venv310", "$Carla\.venv310", "C:\Users\lsy\Desktop\Carla-Autoware\.venv310", "C:\Users\lsy\.venv310") |
        Where-Object { Test-Path "$_\Scripts\python.exe" } | Select-Object -First 1
if (-not $Venv) { throw ".venv310 을 찾지 못했습니다 (확인한 위치: $Repo, $Carla\PythonAPI\examples, $Carla, C:\Users\lsy\Desktop\Carla-Autoware, C:\Users\lsy)" }
$Py = "$Venv\Scripts\python.exe"
$env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 가 127.0.0.1:2000 에서 응답하지 않습니다. CarlaUE4.exe 를 먼저 실행하세요." }
& $Py -c "import sys, carla, numpy, cv2, onnxruntime; sys.exit(0 if numpy.__version__ == '1.26.4' and cv2.__version__.startswith('5.1') else 1)"
if ($LASTEXITCODE -ne 0) { & $Py -m pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless; & $Py -m pip install -r "$Repo\requirements-carla.txt"; & $Py -m pip install --no-deps "opencv-python-headless==5.1.0.95" }
Set-Location $Repo
& $Py -m eval.carla_run
& $Py -m eval.carla_run --pitch_osc
Get-ChildItem "$Repo\reports\carla\carla_*.md" | Sort-Object LastWriteTime | Select-Object -Last 2 | ForEach-Object { Get-Content $_.FullName }
```

출력에서 볼 것:
- 첫 줄 `calib:`에 2단계 PASS 항목이 나와야 한다.
- 행마다 `row <이름>`과 JSON 한 줄이 나온다. `error` 키가 있는 행은 실패한 행이다(나머지 행은 계속 돈다).
- 마지막에 출력되는 md 두 개(진동 없음/있음)에서 행별 PASS strict/2 m, 충돌, 최소 보행자 거리를 본다.

- 결과: `reports\carla\carla_<시각>.json` / `.md` (행별 충돌, 불필요 제동, 차로 이탈, 최소 보행자 거리, 최소 차간, 정지 오차, route_complete, PASS strict/2 m, FPS, approx 메모).
- 채점 기준은 합성 시뮬과 같다(eval/evaluator.py, reports/r8/cmp.py). 시나리오 스크립트(차량·보행자 움직임, 트리거 거리, 차로 변경, s10 신호 위상)도 sim/scenarios.py 의 객체를 그대로 재생한다. 행위자는 차로 중심선 (s, d) 좌표에서 운동학적으로 움직인다.
- CARLA 에 없는 요소(행별 `approx` 열): 파란 정류장 박스 노면 표시(s4/s5/s5n/s6/s6n은 내비 거리만 사용), 교차로 밖 횡단보도(s2), s6n 건물 그림자, s10은 실제 CARLA 신호등(상태를 시뮬 위상으로 강제).
- 자차는 `vehicle.mitsubishi.fusorosa`(없으면 carlacola)이고, 카메라는 640x360, HFOV 90°, 앞 범퍼, 지면 위 3.0 m다(road_vision/config.py). 가속·제동 환산(최대 1.5 / 5.0 m/s²)은 추정치다.


## 부록 A) 같은 CARLA 프레임에서 blob 대 YOLO11n 비교 (수집 + 자동 라벨 + 평가)

```powershell
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; $env:PYTHONIOENCODING = "utf-8"
$Repo  = "C:\Users\lsy\Desktop\road_vision"
$Carla = "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor"
if (-not (Test-Path "$Repo\carla_bridge\det_compare.py")) { throw "road_vision 저장소가 $Repo 에 없습니다. 먼저 이 폴더로 복사하세요." }
if (-not (Test-Path "$Carla\PythonAPI\carla")) { throw "CARLA PythonAPI 폴더가 없습니다: $Carla\PythonAPI\carla" }
$Venv = @("$Repo\.venv310", "$Carla\PythonAPI\examples\.venv310", "$Carla\.venv310", "C:\Users\lsy\Desktop\Carla-Autoware\.venv310", "C:\Users\lsy\.venv310") |
        Where-Object { Test-Path "$_\Scripts\python.exe" } | Select-Object -First 1
if (-not $Venv) { throw ".venv310 을 찾지 못했습니다 (확인한 위치: $Repo, $Carla\PythonAPI\examples, $Carla, C:\Users\lsy\Desktop\Carla-Autoware, C:\Users\lsy)" }
$Py = "$Venv\Scripts\python.exe"
$env:PYTHONPATH = "$Repo;$Carla\PythonAPI\carla"
$tcp = New-Object System.Net.Sockets.TcpClient; try { $ok = $tcp.ConnectAsync("127.0.0.1", 2000).Wait(2000) } catch { $ok = $false } finally { $tcp.Close() }; if (-not $ok) { throw "CarlaUE4 가 127.0.0.1:2000 에서 응답하지 않습니다. CarlaUE4.exe 를 먼저 실행하세요." }
& $Py -c "import sys, carla, numpy, cv2, onnxruntime; sys.exit(0 if numpy.__version__ == '1.26.4' and cv2.__version__.startswith('5.1') else 1)"
if ($LASTEXITCODE -ne 0) { & $Py -m pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless; & $Py -m pip install -r "$Repo\requirements-carla.txt"; & $Py -m pip install --no-deps "opencv-python-headless==5.1.0.95" }
Set-Location $Repo
& $Py -m carla_bridge.det_compare collect --out "$Repo\autolabel_cmp" --frames 1200
& $Py -m carla_bridge.det_compare evaluate --data "$Repo\autolabel_cmp"
Get-ChildItem "$Repo\reports\carla\detcmp_*.md" | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { Get-Content $_.FullName }
Get-ChildItem "$Repo\reports\carla\detcmp_*_pr.png", "$Repo\reports\carla\detcmp_*_confusion.png" | Sort-Object LastWriteTime | Select-Object -Last 2 | ForEach-Object { Invoke-Item $_.FullName }
```

- 수집: `carla_bridge/collect_autolabel.py --every 1 --keep_empty`(1200틱 연속 = 60 s, 날씨 7종 순환, 차량 40대와 보행자 60명은 오토파일럿). 자차 버스 앞 범퍼 3.0 m 높이 카메라로 찍고, 3D 박스 투영과 깊이 가림 검사로 2D GT를 만든다.
- 평가: 같은 프레임과 같은 GT로 두 백엔드(`det_backend=blob` / `yolo`)를 같은 파이프라인(차로 ROI, 추적 전 검출 출력)에 통과시킨다. 결과는 클래스(person/vehicle) × 거리대(0–15/15–30/30–45 m)별 precision, recall, 평균 거리 오차다. GT는 파이프라인의 담당 영역(≤ 45 m, |횡| ≤ 8.5 m)으로 제한하며 두 백엔드에 똑같이 적용한다.
- 결과: `reports\carla\detcmp_<시각>.json` / `.md`. 박스에서는 합성 시뮬 프레임 12장으로 배선만 확인했다(tests/test_det_compare.py). 실제 CARLA 결과는 아직 없다.
- 그림(R8-31, 평가 단계에서 자동 생성): `reports\carla\detcmp_<시각>_pr.png`, `detcmp_<시각>_confusion.png`. 위 블록 마지막 줄이 두 그림을 연다.
  - `_pr.png`: 클래스별 PR 곡선. 전체 거리 + 0–15 / 15–30 / 30–45 m 패널.
    - YOLO11n은 점수 곡선이며, 기본 det_conf 0.25부터 시작한다.
    - blob은 점수가 없어서 점 하나로 표시된다.
    - 검출이 없으면 recall 0에 ×로 표시된다.
  - `_confusion.png`: 백엔드 × 거리대별 혼동 행렬(GT 보행자/차량/배경 × 검출 보행자/차량/배경). 배경 행은 오검출, 배경 열은 미검출이다.
  - 다시 그리기: `& $Py -m carla_bridge.det_plots <json 경로>`
  - 박스에서는 합성 시뮬 12프레임 스모크로만 확인했다. 예시: docs/figs/detcmp_smoke_pr.png / detcmp_smoke_confusion.png. 이 프레임은 차량 1대·보행자 0명이라 대부분의 패널이 "GT 없음"이다.

## 부록 B) 어댑터 위험 체크리스트 (CARLA ↔ 합성 시뮬 가정, 모든 차이는 `carla_bridge/config.py` 한 곳에)

✓ = 같거나 변환이 코드에 있고 박스 테스트로 확인했다. ✗ = 실제로 다르거나 측정하지 않은 값이다(위험이 남음). 전부 CARLA 미검증이며, 실제 확인은 1단계 doctor와 2단계 calib로 한다.

| # | 항목 | 합성 시뮬 | CARLA 0.9.15 | 처리 (config.py) | 상태 |
|---|---|---|---|---|---|
| 1 | 좌표계·손잡이 | 도로 (s, d), d 왼쪽 + | 왼손 좌표, x 앞, y 오른쪽, z 위 | `LATERAL_SIGN_SIM_TO_CARLA = -1`, `adapter.RouteFrame`(오른쪽 벡터 (−sin ψ, cos ψ)) | ✗ 다름 → 변환 ✓ (왕복 테스트) |
| 2 | 단위 | m, rad, s | API는 m, 각도는 도(degree), 속도 m/s (UE 내부 cm는 API에 안 보임). 예외: `WheelPhysicsControl.position`은 cm | yaw는 `math.radians`로 변환, 바퀴 위치는 /100 (doctor) | ✓ |
| 3 | FOV ↔ 초점거리 | F = 320 px | `fov` = 수평 FOV, f = W / (2·tan(FOV/2)), 정사각 픽셀, 주점은 중앙 | `HFOV_DEG` = 90.000 → f = 320.00 px, `focal_from_fov` 테스트 | ✓ |
| 4 | 장착 높이·피치 부호 | 지면 위 3.0 m, 피치 + = 기수 아래 | 위치는 액터 원점 기준(차량 원점은 바닥 근처), `Rotation.pitch` + = 기수 위 | `camera_mount`: z = CAM_H − 원점 높이, `PITCH_SIGN_SIM_TO_CARLA = -1`. 피치 노이즈는 CARLA 변환 대신 정확한 회전 호모그래피 `pitch_warp`로 적용 | ✗ 부호 다름 → 변환 ✓, 원점 높이는 2단계 calib가 `ORIGIN_H`로 측정 ✗ → calib |
| 5 | 프레임 주기 | DT 0.05 s (20 Hz) | `fixed_delta_seconds` | `FIXED_DT = 0.05` | ✓ |
| 6 | 동기 모드·tick 순서·센서 큐 | 렌더(상태 k) → 제어 → 1스텝 | 동기 모드에서 `world.tick()`이 프레임 번호를 돌려주고, 그 프레임의 이미지를 받은 뒤 제어를 넣으면 다음 tick에 반영(시뮬과 같은 1프레임 지연) | `queue.Queue` + 프레임 번호 일치(`carla_run.get_frame`, 2 s 넘으면 TimeoutError). `SENSOR_TICK = "0.0"`(매 tick). TrafficManager도 동기 모드(`TM_PORT 8000`) | ✓ (R8-28에서 수정, 아래 API 수정 1–3) |
| 7 | 이미지 크기·형식 | 640×360 BGR | `image_size_x/y`, `raw_data` BGRA 바이트 | `image_to_bgr`: frombuffer → (H, W, 4) → BGR, 크기가 다르면 ValueError | ✓ |
| 8 | 조향 부호·범위 | 앞바퀴 각 rad, 왼쪽 + | `VehicleControl.steer` [−1, 1], 오른쪽 + (왼손 좌표에서 yaw 증가), 최대각 = `wheels[0].max_steer_angle`(도) | `STEER_SIGN_SIM_TO_CARLA = -1`, 실제 최대각을 읽고 기본값은 35°. doctor `control_sign`이 실제 차로 부호를 확인 | ✗ 다름 → 변환 ✓, 실차 부호는 doctor로 확인 |
| 9 | 속도 출처 | bus.v (부호 있는 전진 속도) | `get_velocity()` 월드 벡터 m/s | 크기 \|v\|(후진 구분 없음, 후진은 쓰지 않음) | ✓ |
| 10 | 가속·제동 환산 | 가속 m/s² | 페달 0–1 | 기본 `A_THR_MAX 1.5`, `A_BRK_MAX 5.0` 추정치. 2단계 calib가 `THR_MAP`/`BRK_MAP` 표로 측정·대체 | ✗ 미측정 → calib로 측정 |
| 11 | 축간거리 | WHEELBASE 6.0 m (추정) | 버스 실측값 모름 | calib가 L = R·tan(δ)로 `WHEELBASE_EFF` 측정. 어댑터는 같은 곡률이 되도록 tan(δ_c) = L_eff/L_sim·tan(δ)로 조향 변환 | ✗ 미측정 → calib로 측정 |

### 부록 B-1) 공식 API 대조 결과 (R8-28)
기준은 carla.readthedocs.io/en/0.9.15/python_api 와, 박스 임시 venv(Python 3.10)에 설치한 실제 `carla==0.9.15` 휠의 시그니처다. 확인 스크립트는 `tests/api_conformance.py`이며, 코드가 쓰는 API 이름 59개가 실제 휠과 스텁 양쪽에 모두 있다.
- 실제 시그니처: `Client(host='127.0.0.1', port=2000, worker_threads=0)`, `set_timeout(seconds)`, `get_world()`, `load_world(map_name, reset_settings=True, map_layers=All)`(설정 초기화 → 동기 설정은 로드 뒤에 적용), `World.apply_settings(settings, seconds=0.0) -> int`(프레임 번호), `World.tick(seconds=0.0) -> int`, `TrafficManager.set_synchronous_mode(bool)`, `Sensor.listen(callback)`, `Image.raw_data/width/height/fov/frame`, `VehicleControl(throttle, steer, brake, hand_brake, reverse, manual_gear_shift, gear)`, `CollisionEvent.actor/other_actor/normal_impulse/frame`, `TrafficLight.set_state/freeze/get_stop_waypoints`. 문서상 `TrafficLight.freeze`는 맵의 모든 신호등을 멈추므로, s10 종료 후 `freeze(False)`로 푼다(이미 구현됨).
- 코드 수정:
  1. `carla_run`: 마지막 이미지를 dict에 덮어쓰고 바쁜 대기(타임아웃 없음, 프레임이 빠지면 영원히 멈춤)하던 것을 `queue.Queue` + 프레임 번호 일치 + 2 s 타임아웃으로 바꿨다. 미러 카메라도 같다.
  2. `sensor_tick`을 "0.050"에서 "0.0"으로 바꿨다. 동기 모드에서 매 tick 1장을 받는다. 같은 0.05 값은 부동소수 누적으로 프레임을 건너뛸 수 있다.
  3. `carla_run`이 TrafficManager(8000)도 동기 모드로 두고 끝나면 되돌린다.
  4. 피치 진동(`--pitch_osc`)을 부착 카메라 `set_transform`(부모 기준 동작이 문서에 명시되지 않음) 대신 정확한 회전 호모그래피 이미지 워프로 바꿨다.
  5. 카메라 마운트 피치를 config에서 받는다.
- 스텁(tests/fake_carla.py) 수정: `get_server_version/get_client_version/get_trafficmanager` 추가, `load_world(map_name, reset_settings, map_layers)`, `tick(seconds)`, `apply_settings`가 int를 반환, 실제 필드 이름의 `WorldSettings`, `Image.width/height/fov`, `VehicleControl` 전체 필드, `TrafficLightState.Off/Unknown`, `Actor.destroy`, 바퀴 위치(cm), steer + → yaw + 운동 추가.

