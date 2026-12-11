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
