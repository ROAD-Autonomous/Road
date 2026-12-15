# ROAD — 순수 카메라 비전 기반 FSD 자율주행 셔틀버스

> **충북대학교 지능로봇공학과 팀 ROAD** (이성열 · 신진영 · 이정민)  
> CARLA 0.9.15 `Town10HD_Opt` 기반 **지도·GT 0% 순수 4-Way 카메라 비전 자율주행 버스 + 91-bin 학습 ETA 관제 대시보드**

---

## 핵심 성능 요약 (`hybrid_c_active` · `iter10_final`)

| 지표 | Baseline (`r7`) | 최종 FSD 고도화판 (`iter10_final`) | 비고 |
|---|---:|---:|---|
| **FSD 100점 벤치마크** | 54.3 / 100 | **91.8 / 100** (Rep1 89.5 / Rep2 91.8) | 10회 반복 개선 |
| **연속 무사고 완주** | 3/3 | **3/3 (충돌 0 · 정지접촉 0)** | 1,868 m 풀랩 |
| **네이티브 정류장 정차** | 중복 쉘터 | **9/9 PASS (평균 MAE 0.62 m)** | 중복 쉘터 0개 · 14/14 탑승 |
| **출발-정지 스터터 / 불필요 제동** | 28회 / 30회 | **0회 / 0~1회** | 채터링 172 → 12회 (-93%) |
| **9대 TTC 시나리오 통과** | 9/9 (타이밍 어색) | **9/9 PASS (3연속)** | 직선 S2 · 2차로 S9 재배치 |
| **실시간 제어 속도 (노트북 CPU)** | 11.8 FPS | **21.0 FPS** | 별도 dGPU 없이 20 FPS 돌파 |

---

## 저장소 구조

```text
Road/
├── road_vision/                  # 순수 비전 자율주행 코어 (5종 ONNX + FSD 제어 + 4-Way HUD + 9시나리오)
│   ├── road_vision/              # config, perception(wphead/lathead/dl_detector/tracker/busstop_det/light_cls), control(planner)
│   ├── carla_bridge/             # quad_cam(4-Way FSD HUD :8766), route9_scenarios(9대 TTC 시나리오), CARLA 어댑터
│   ├── eval/                     # carla_run, carla_route(듀얼 StopManager), benchmark_fsd(100점 자동 채점)
│   ├── train/                    # 네이티브 듀얼 정류장·WPHead·LatHead·LightCls 학습 스크립트
│   ├── routes/                   # Town10HD_Opt route9 노선 및 정류장 정의
│   ├── models/                   # 메타데이터(*.json, SHA256SUMS.txt) — 가중치(*.onnx, *.pt)는 Releases에서 다운로드
│   ├── reports/                  # calib.json + iter1~10 FSD 벤치마크 리포트
│   └── tests/                    # 단위 테스트 (R1 GT 금지 검증 포함)
├── road_bus_app/                 # CARLA Read-Only 관제 대시보드 (:8765) + 91-bin 학습 ETA 예측기
├── scripts/
│   └── setup_models.ps1          # GitHub Releases(v1.0-models)에서 활성 5종 ONNX 모델 자동 설치
├── run_demo_portable.ps1         # 원클릭 데모 실행 (대시보드 :8765 + 4-Way HUD :8766 + route9 풀랩)
├── CONTRIBUTING.md               # GitHub Flow 협업 규칙 및 PR 가이드
└── .github/workflows/ci.yml      # CARLA 없는 핵심 단위 테스트 자동 CI
```

---

## 팀원 초기 환경 세팅 (Windows + CARLA 0.9.15)

### 1. 저장소 클론 (초경량 ~5 MB)
```powershell
git clone https://github.com/ROAD-Autonomous/Road.git
cd Road
```

### 2. 활성 5종 ONNX 모델 다운로드 (대역폭 무제한 GitHub Releases)
Git LFS 월 대역폭 제한을 피하기 위해 모델 가중치(`road-models-v1.0.zip`, 93 MB)는 **GitHub Releases(`v1.0-models`)**로 배포합니다. PC당 최초 1회만 실행하세요:

```powershell
# 방법 A: GitHub CLI(gh)로 자동 다운로드 & 압축 해제 (권장)
powershell -ExecutionPolicy Bypass -File .\scripts\setup_models.ps1

# 방법 B: 브라우저에서 Releases 페이지의 road-models-v1.0.zip 을 직접 내려받은 경우
powershell -ExecutionPolicy Bypass -File .\scripts\setup_models.ps1 -LocalZip "$env:USERPROFILE\Downloads\road-models-v1.0.zip"
```

### 3. 파이썬 의존성 설치 (CARLA Python 3.10 `.venv310` 기준)
```powershell
pip install -r road_vision\requirements-carla.txt
pip install --no-deps opencv-python-headless==5.1.0.95
```

### 4. 원클릭 데모 실행
1. 먼저 `CARLA_0.9.15\WindowsNoEditor\CarlaUE4.exe`를 실행합니다. *(날씨는 기본 `Default` 맑은 낮 유지)*
2. PowerShell에서 CARLA 설치 경로를 지정해 실행합니다:
```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo_portable.ps1 -CarlaDir "C:\경로\CARLA_0.9.15\WindowsNoEditor"
```
- 관제 대시보드: `http://127.0.0.1:8765`
- 4-Way FSD HUD: `http://127.0.0.1:8766`

### 5. FSD 100점 정량 벤치마크 & 단위 테스트
```powershell
# CARLA 없이 실행 가능한 핵심 단위 테스트 (CI와 동일)
cd road_bus_app; pytest tests\test_eta_learned.py tests\test_loop.py -v
cd ..\road_vision; pytest tests\test_vision_only.py tests\test_s5_depart.py tests\test_tlight.py tests\test_cutin.py tests\test_lead_vstruct.py tests\test_route_complete.py -v

# CARLA 실행 상태에서 FSD 100점 벤치마크 1랩 평가
$env:PYTHONPATH = "$PWD;C:\경로\CARLA_0.9.15\WindowsNoEditor\PythonAPI\carla"
python eval\benchmark_fsd.py --tag my_check --reps 1
```

---

## 포함된 5종 ONNX 모델 (`v1.0-models`)

| 모델 | 크기 | 역할 및 검증 성능 |
|---|---:|---|
| `wp_head_v2.onnx` | 44.3 MB | 명령 조건 ResNet-18 웨이포인트 예측 (교차로 FDE@2s = `0.411 m`, 매 프레임) |
| `lathead_r18_rcv.onnx` | 43.4 MB | 차선 이탈 복귀 보조 ResNet-18 (`e_MAE = 0.0215 m`, 2프레임 주기) |
| `yolo11n_384x640.onnx` | 10.2 MB | 차량·보행자·신호등 검출 + 75 m HUD 시각화 (2프레임 주기) |
| `busstop_det.onnx` | 0.7 MB | 전방 네이티브 정류장 FastBusStopNet_DSCNN (179K, F1 `95.9%`, MAE `1.27 m`) |
| `busstop_right_det.onnx` | 0.7 MB | 우측 연석 네이티브 정류장 FastBusStopNet_DSCNN (179K, 정밀도 `99.42%`, MAE `0.70 m`) |
| `light_cls.onnx` | 0.1 MB | 신호등 4-class 상태 분류 CNN (25K, Val Acc `99.06%`) |

---

## 협업 가이드
브랜치 생성, PR 작성, 커밋 규칙은 [CONTRIBUTING.md](CONTRIBUTING.md)를 참고해 주세요.

---

## Route9 S1·S3 전용 검증 (2026-12-16)

### 실행 경로와 대시보드 경계

Route9 S1/S3는 `road_vision/eval/carla_run.py --route9_scen9`가 `Route9ScenarioManager`를 통해 실행합니다. `road_bus_app`의 일반 이벤트 엔진과는 별도 경로이며, 이번 변경은 대시보드 이벤트/API를 연결하거나 대시보드 코드를 수정하지 않습니다.

### 재현 명령

CARLA 0.9.15 서버를 `Town10HD_Opt`에 둔 상태에서, 매 실행마다 기존 파일과 겹치지 않는 새 출력 디렉터리를 사용합니다. 시나리오 액터(보행자, S3 밴)는 Route9 매니저가 생성하며, `NPC=0`은 배경 차량/보행자 수를 뜻합니다.

```bash
cd road_vision
PY=/home/a/ROAD_team_work/.venv_s3/bin/python
RUN_ROOT=/path/to/a/new-unique-run-directory
mkdir "$RUN_ROOT"
mkdir "$RUN_ROOT/S1"
PYTHONDONTWRITEBYTECODE=1 "$PY" -B eval/carla_run.py \
  --host 127.0.0.1 --port 2000 --rows route9 \
  --start_s 425 --end_s 505 --reps 1 --seed 1 \
  --map Town10HD_Opt --driver vision \
  --npc_vehicles 0 --npc_walkers 0 --stop_det none \
  --opt preset=hybrid_c_active --route9_scen9 --out "$RUN_ROOT/S1"
mkdir "$RUN_ROOT/S3"
PYTHONDONTWRITEBYTECODE=1 "$PY" -B eval/carla_run.py \
  --host 127.0.0.1 --port 2000 --rows route9 \
  --start_s 1520 --end_s 1640 --reps 1 --seed 1 \
  --map Town10HD_Opt --driver vision \
  --npc_vehicles 0 --npc_walkers 0 --stop_det none \
  --opt preset=hybrid_c_active --route9_scen9 --out "$RUN_ROOT/S3"
```

`--stop_det none`은 정류장 시각 검출기를 활성화하지 않는 설정입니다. S3 구간의 Stop 8 측정은 nav-hint fallback을 사용했으며 카메라 확인 결과로 해석하면 안 됩니다.

### CARLA 결과

CARLA Python API와 서버 모두 0.9.15, map `Town10HD_Opt`로 확인했습니다. 두 실행 모두 seed 1, 반복 1회, jitter 0, 배경 NPC 0, `hybrid_c_active`였습니다. 날씨는 변경하지 않았으며 실행 전 관측값은 cloudiness 20, precipitation 0, wind 10, sun azimuth 300°, sun altitude 45°, fog density 2, wetness 0이었습니다. 각 구간에서 의도된 S1 또는 S3만 도달했고 나머지 Route9 시나리오는 `NOT_REACHED`였습니다. 실행별 원본 로그/CSV/JSON은 소스 트리 밖의 새 디렉터리 `/home/a/ROAD_team_work/route9-s1s3-v17-validation-20261215T164506Z/{S1,S3}/`에 보존했습니다.

| 측정 | S1 (`425–505 m`) | S3 (`1520–1640 m`) |
|---|---:|---:|
| Route9 시나리오 매니저 | PASS | PASS |
| 보행자 실제 위치 기반 완료 / 정지 | 완료 / 정지 | 완료 / 정지 |
| 보행자 평균 수평 속도 | 1.569 m/s | 1.473 m/s |
| 매니저 최소 거리 | 4.10 m | 3.82 m |
| 보행자 이벤트 brake response / TTC | 확인 / 3.83 s | 확인 / 3.67 s |
| 이벤트 중 적용 brake 명령 | 40 frames, max 0.083 | 46 frames, max 0.083 |
| 충돌 | 없음 (`collision=false`, actor 목록 비어 있음) | 없음 (`collision=false`, actor 목록 비어 있음) |
| 구간 평가 | PASS, `s_reached=505.1 m`, contact 0 | PASS, `s_reached=1640.3 m`, contact 0 |
| 전체 CARLA 평가 | PASS strict, PASS 2 m | FAIL strict, FAIL 2 m |

S1 전체 평가는 `route_complete=true`, 불필요 제동 0, lane-departure frame count 0, 충돌 0입니다. 시작 시점의 `blocked@2.0`은 runner가 `ignored=launch`로 제외한 정적 접촉 heuristic이며 collision callback이나 구간 contact로 집계되지 않았습니다.

S3 전체 평가는 `route_complete=true`, 불필요 제동 0, 충돌 0이지만 lane-departure frame count가 **314**여서 FAIL입니다. runner는 `|lat| > 0.5 m`인 샘플 frame 수를 이 필드에 기록하고, `judge()`는 그 값이 0이어야 하므로 strict/2 m 모두 실패했습니다. 따라서 S3의 시나리오 매니저 PASS 및 구간 PASS를 전체 주행 PASS로 간주하지 않습니다. Stop 8은 1/1 완료, fallback 기준 정차 오차 0.08 m, dwell 3.05 s로 기록됐으나 `vision=false`였습니다.

### 검증 범위와 제출 상태

- 오프라인 Route9 회귀 묶음: **57 passed, 1 skipped**.
- S1/S3 보행자의 실제 위치 기반 완료와 정지를 PASS 조건에 포함하도록 마지막으로 scorer를 강화했습니다. 해당 추가 회귀 테스트는 변경 전 FAIL, 변경 후 전체 묶음 PASS를 확인했습니다.
- CARLA 각 1회 실행은 마지막 scorer-only 변경 직전에 수행했습니다. 실행 당시 `route9_scenarios.py` SHA-256은 `7eee2c18df98b6bf50197d57369bbacc692047ed59ac75ff17ef37938755c78d`였고, 현재 scorer gate 강화 후 SHA-256은 `d4ac6b7a38fe4933a636cffddcd72794ba3c5f407a460c040f25da2df8c8c3e9`입니다. 저장된 두 실행의 telemetry에는 모두 `walker_completed=true`, `walker_stopped=true`가 있어 새 gate 조건도 충족하지만, 1회 실행 제한을 지켜 CARLA를 다시 실행하지 않았습니다. 따라서 최종 변경본에 대한 CARLA 재실행 결과로 표현하지 않습니다.
- 기준 후보는 `origin/feat/fsd-allweather-live`의 `a03850f5d59037e433a04d1c481b5ba0967beb60`입니다.
- 모델 비교 한계: 로컬 V17 실행 트리와 a03850f5의 manifest 대상 ONNX 6종은 현재 SHA-256이 일치했고 양쪽 `SHA256SUMS.txt` 검증도 통과했습니다. 다만 clean V17 Git 체크아웃에는 ONNX 바이너리가 추적되어 있지 않습니다. V17 설치 스크립트는 `v1.0-models` 및 `wp_head_v2`·`lathead_r18_rcv` 계열을 요구하고, a03850f5 설치 스크립트는 `v17-models`와 manifest SHA 검증을 사용합니다. CARLA 실행 로그에는 실제 로드된 모델 경로·SHA가 기록되지 않았으므로, 로컬 실행 트리 파일의 일치는 확인했지만 공식 V17 모델 번들과의 완전한 동일성은 확정할 수 없습니다.
- S2 작업 트리와 로그는 별도 경로에 보존했습니다. Planner·인지·제어 및 대시보드 파일은 이번 변경에 포함되지 않습니다.
- S3 전체 CARLA 평가는 FAIL입니다. 이 결과를 전체 주행 PASS 또는 GitHub 제출 완료로 간주하지 않으며, push·PR은 별도 승인 전까지 보류합니다.
