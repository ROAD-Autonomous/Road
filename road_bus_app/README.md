# ROAD — Town10 버스 노선 앱

정류장 이름·노선·버스 위치·진행 방향·속도·예상 도착 범위를 보여주는 **로컬 HTML 앱**입니다. 카카오버스의 기능에서 착안했지만 화면·로고·지도·API는 복제/사용하지 않습니다.

**중요:** 실제 CARLA 서버에서의 실차량 연동은 아직 검증하지 않았습니다. 로컬 HTTP, 순수 계산, 모의 CARLA 테스트를 통과한 독립 초안입니다. 실제 노선을 모르는 상태에서 그럴듯한 ETA를 만들어 내지 않습니다. 첫 실행은 위치 확인 → 후보 노선 확인 → 사용자가 노선 승인 → ETA 순서입니다.

## 1. 기존 프로그램과 어떻게 분리되나요?

```text
CARLA + 기존 manual_control / 팀 주행 코드 / 4방향 카메라
                       │ 기존대로 실행 (변경하지 않음)
                       └─ 읽기만 → bridge.py → http://127.0.0.1:8765
                                               └─ index.html
```

- 차량 생성·삭제·자동주행·조향·가감속·정차·출발·승하차를 수행하지 않습니다.
- 센서를 붙이거나 기존 카메라를 바꾸지 않습니다. OpenCV가 필요 없습니다.
- world.tick, 월드 설정 변경, 제어 명령을 호출하지 않습니다. 동기 모드에서도 **기존 주행 프로그램이 tick을 담당**해야 합니다.
- 연결이 끊겨도 웹 서버는 살아 있고 백그라운드 관찰자만 재시도합니다.
- 로컬 127.0.0.1에만 바인딩합니다. 스마트폰/다른 PC에 공개하는 배포용 서버가 아닙니다.

## 2. Windows에서 실행하기

Python 3.10.10 / CARLA 0.9.15가 이미 작동하는 `.venv310`을 그대로 사용합니다. NumPy/OpenCV를 새 버전으로 올릴 필요가 없습니다.

### A. 폴더 배치

압축을 풀어 `road_bus_app` 폴더를 `PythonAPI\examples` 아래에 놓으세요. 기존 `manual_control.py`, `camera_4views.py`는 수정/덮어쓰지 마세요.

```text
PythonAPI\
├─ carla\agents\navigation\global_route_planner.py  ← CARLA 배포본에 포함된 원본
└─ examples\
   ├─ .venv310\
   ├─ manual_control.py
   ├─ camera_4views.py
   └─ road_bus_app\
      ├─ index.html
      ├─ bridge.py
      ├─ core.py
      ├─ config.json
      ├─ README.md
      └─ tests\
```

### B. 원래 프로그램을 먼저 켜기

1. CARLA 본체를 실행하고 `Town10HD_Opt` 또는 `Town10HD`를 사용합니다. 이 앱이 맵을 바꾸지는 않습니다.
2. **평소 쓰던 버스 manual_control을 한 개만 실행**합니다. 이미 켜져 있다면 또 켜지 마세요.
3. 관찰 대상은 `role_name=hero` 차량 정확히 1대이며 기본 모델은 `vehicle.mitsubishi.fusorosa`입니다.
4. 4방향 카메라는 필요하면 별도 실행합니다. 앱에는 카메라 영상이 아니라 차량 위치가 표시됩니다.

### C. 새 PowerShell에서 브리지 실행

예시 경로입니다. 본인의 `examples` 위치가 다르면 그 위치로 이동하세요.

```powershell
cd "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor\PythonAPI\examples"
.\.venv310\Scripts\python.exe -c "import sys, carla; print(sys.version); print(carla.__file__)"
.\.venv310\Scripts\python.exe .\road_bus_app\bridge.py
```

브라우저 주소창에서 **http://127.0.0.1:8765** 를 여세요. HTML 더블클릭만으로 CARLA Python API에 직접 연결되지는 않습니다.

종료는 브리지 창에서 **Ctrl+C**입니다. 버스/센서는 유지됩니다. `8765` 포트가 이미 사용 중이면:

```powershell
.\.venv310\Scripts\python.exe .\road_bus_app\bridge.py --port 8766
```

이때 웹 주소도 `http://127.0.0.1:8766`입니다. 브리지와 API는 같은 포트에서 동작합니다.

## 3. 먼저 화면만 보고 싶다면

```powershell
.\.venv310\Scripts\python.exe .\road_bus_app\bridge.py --offline
```

CARLA를 import/접속하지 않습니다. 처음에는 **연결 전 개략도**와 입력된 정류장 좌표만 보이고, 버스나 ETA는 없습니다.

상단 **예시 보기**를 누르면 *Town10이 아닌 가상 사각형 좌표*에 고정 버스·고정 도착 범위를 표시합니다. 화면 전반에 `예시 모드`/`실시간 아님`이 표시됩니다. 움직이는 버스를 실시간 데이터인 척 만들지 않습니다. `실시간으로 돌아가기`를 누르면 가상 데이터는 즉시 지워집니다.

`index.html`만 더블클릭해도 연결 전/예시 화면을 볼 수 있습니다. 외부 CDN·지도 키·인터넷 폰트가 필요 없습니다.

## 4. 정류장 설정

`config.json`을 메모장 또는 VS Code로 열고 **UTF-8**로 저장합니다. JSON에는 주석을 쓰거나 마지막 항목 뒤에 쉼표를 붙이지 마세요. 수정 뒤에는 브리지를 종료하고 다시 실행해야 합니다.

| 순서 | 임시 표시 이름 | 이미지에서 전달받은 에셋 이름 | X, Y (m) |
|---|---|---|---|
| 1 | 1번 정류장 | BP_BusStop5_SM_0 | 28.4, 13.3 |
| 2 | 2번 정류장 | SM_BusStop2_2509_SM_0 | -113.8, 87.3 |
| 3 | 3번 정류장 | SM_BusStop3_2512_SM_0 | 57.3, 141.2 |
| 4 | 4번 정류장 | SM_BusStop4_2515_SM_0 | 109.5, 55.0 |

- 이름은 실제 지역명이 아닙니다. 각 `display_name`을 팀에서 정한 이름으로 바꾸세요.
- `position`은 CARLA 월드 X/Y(m)입니다. 정류장 소품 좌표와 실제 버스 정차 중심은 다를 수 있으므로 실제 위치를 확인하세요.
- `asset_name`은 화면 설명용입니다. 이 앱은 정류장 소품을 생성하거나 에셋 이름으로 위치를 자동 검색하지 않습니다.
- `stops` 배열 순서가 **1 → 2 → 3 → 4 → 1** 운행 순서입니다.
- 큰 버스로 교체하면 `vehicle_types`에 **실제 blueprint ID**를 설정하세요. 무관한 hero 차량이 버스로 오인되지 않도록 기본값은 한 모델만 허용합니다.
- 외곽 순환은 **목표 노선 이름**입니다. 내부 노선 확장은 구현하지 않았으며 계산된 최단 후보가 목표 외곽 노선과 같다고 보장하지 않습니다.

## 5. 실제 노선을 확인하고 ETA 켜기 — 필수 단계

### A. 후보 노선 계산

기본 `route.points`는 빈 배열입니다. 이때 배포본의 `agents.navigation.global_route_planner.GlobalRoutePlanner(map, 2.0)`과 `trace_route()`를 사용해 각 정류장 사이를 도로를 따라 계산합니다. 정류장 좌표에 가장 가까운 운전 차선을 사용하므로 맞은편 차선을 고를 수도 있습니다.

이는 **계산한 후보 노선**이지, 팀의 주행 코드에서 읽어 온 경로가 아닙니다. 지름길·중앙 도로·불필요한 차선 변경·중복 구간이 들어갈 수 있습니다. 기본적으로 ETA는 꺼져 있습니다.

`PythonAPI\carla\agents`가 없거나 Python 경로가 다른 경우:

```powershell
.\.venv310\Scripts\python.exe .\road_bus_app\bridge.py --pythonapi "C:\Users\lsy\Desktop\Carla-Autoware\runtime\CARLA_0.9.15\WindowsNoEditor\PythonAPI"
```

표준 배치라면 상위 `PythonAPI` 폴더를 확인해 `carla\agents`를 자동 탐색합니다. 임의 폴더를 무작정 검색하지 않습니다. 배포본의 `agents` 소스는 이 ZIP에 복사하지 않았습니다.

후보 계산에는 원본 planner의 `numpy`, `networkx`가 필요합니다. 기존 NumPy 1.26.4는 유지하세요. **networkx가 없을 때만**, 네트워크 사용이 가능한 환경에서 아래 선택 설치를 할 수 있습니다. 기존 코드 파일은 바꾸지 않지만 가상환경에 패키지 한 개가 추가됩니다.

```powershell
.\.venv310\Scripts\python.exe -c "import numpy, networkx; print(numpy.__version__, networkx.__version__)"
# 위에서 networkx 없음이 확인된 경우에만 실행
.\.venv310\Scripts\python.exe -m pip install --no-deps networkx==3.2.1
```

설치하지 않아도 위치·도로·정류장은 표시됩니다. 경로/ETA만 대기합니다. 현재 잘 작동하는 carla/NumPy/OpenCV를 재설치할 필요는 없습니다.

### B. 이미지의 외곽 경로와 비교

1. 앱의 `노선` 표시를 켜세요. 점선은 아직 승인하지 않은 후보입니다.
2. 실제로 manual_control 버스를 천천히 운전하면서 점선과 차량 진행 방향이 일치하는지 한 바퀴 확인하세요. 버스가 실제로 가는 차선, 정류장 방문 순서, 4→1 연결까지 확인합니다.
3. 중앙을 가로지르는 등 다르면 **승인하지 마세요**. 각 정류장의 `via_after`에 *직접 확인한 CARLA X/Y 경유점*을 순서대로 추가할 수 있습니다. 예를 들어 1번 정류장의 `via_after`는 1번과 2번 사이에 거칠 좌표 배열입니다. 잘못된 좌표를 예시로 주입하지 않도록 기본값은 모두 빈 배열입니다.
4. 경유점이나 정류장 좌표를 바꾼 뒤 재시작하여 다시 비교하세요. 경유점도 가까운 차선으로 투영되므로 실제 방향을 확인해야 합니다.
5. 팀에서 실제 경로 좌표를 받았다면 `route.points`에 `[x,y]` 배열을 진행 순서대로 넣을 수도 있습니다. 정류장 중심만 직선으로 이으면 안 됩니다. 도로를 따른 촘촘한 좌표가 필요하며 이 경우 planner가 없어도 됩니다.

수동 경로/계산 경로 모두 다음 조건을 통과해야 ETA 후보로 쓰입니다:
- 닫힌 순환, 전체 30m 이상, 인접 좌표 간격 12m 이하(권장 2m).
- 각 정류장이 경로 20m 이내이고 위치를 모호하게 중복 방문하지 않음.
- 설정한 정류장 순서대로 한 바퀴 진행함.

이 검사는 기하학 검사이지 도로 규칙·실제 운행 경로 보증이 아닙니다. 특히 직접 입력한 경로의 도로 준수는 사용자가 확인해야 합니다.

### C. 경로 지문 승인

1. 한 바퀴 비교 후 앱 아래 **노선 확인 및 ETA 계산 기준**을 펼칩니다.
2. 64자리 SHA-256 문자열을 복사합니다. `/api/route` JSON에서도 `sha256`을 확인할 수 있습니다.
3. `config.json`의 `route.confirmed_sha256`의 빈 문자열 안에 붙여 넣습니다.
4. 브리지를 다시 실행합니다. 동일 지문의 경로일 때만 실선과 `사용자 확인 경로`가 표시됩니다.
5. 버스가 경로 진행 방향으로 실제 움직이고 연속 위치가 확인되면 정류장별 ETA가 나옵니다. 정지 중에는 ETA가 보류되는 것이 정상입니다.

**확인 없이 해시만 붙여 넣으면 잘못된 노선에 잘못된 ETA가 생깁니다.** 이 값은 사람의 경로 확인 표시이지 자동 정확도 인증이 아닙니다. 맵 변종(Town10HD/Opt), 좌표, 경유점, 이름 등이 바뀌면 지문도 바뀌므로 다시 확인하세요. 승인 취소는 빈 문자열 `""`로 되돌리면 됩니다.

## 6. ETA가 뜻하는 것

- 버스 위치를 **순서가 있는 경로 선분**에 투영하고 다음 정류장까지 남은 순환 경로 길이를 사용합니다. 정류장까지의 직선거리를 도착시간으로 쓰지 않습니다.
- `남은 경로 길이 / 설정한 기준 속도 + 앞서 방문할 정류장 수 × 설정 정차시간`입니다.
- 기본값은 `reference_speed_kmh=20`, `dwell_seconds=15`입니다. 현재 속도는 별도로 실측 표시하며 ETA의 기준 속도는 **가정값**입니다. 속도가 0인데 나누기를 하거나 임의 출발 시각을 만들지 않습니다.
- 결과는 계산값의 0.75~1.25배를 30초 단위로 넓혀 표시합니다. 이는 **표시용 경험적 범위**이지 통계적으로 검증한 신뢰구간/정확도 수치가 아닙니다.
- ETA 단위는 **시뮬레이션 분**입니다. CARLA가 실시간보다 빠르거나 느리면 현실 시간의 분과 다릅니다. 실제 시각 도착 예정(예: 09:32 KST)은 제공하지 않습니다.
- 신호 대기·교통 정체·장애물·승객 수·B 키 입력·승하차 완료 신호는 읽지 않습니다. 실제 버스 앱의 교통 기반 예측 모델이 아닙니다.
- 정류장 근처에서 속도가 낮으면 `정류장 부근 정지 추정 · 승하차 미확인`이라고만 표시합니다. 승하차 완료나 문 개폐를 알아낸 것으로 표시하지 않습니다.
- 정지(1km/h 미만)·역방향·경로 이탈(기본 12m)·위치 모호·급격한 점프·재생 시간 역행·차량 교체 시 ETA를 숨기고 위치를 재확인합니다. 새 연속 위치가 확인되면 자동 재개합니다.
- 새 프레임이 3초(설정 가능) 이상 없으면 일시정지/통신 지연 가능 상태로 전환하고 **버스 마커와 ETA 모두 숨깁니다**. 같은 프레임을 반복 읽어 신선한 데이터처럼 취급하지 않습니다.

## 7. 지도 사용법 / 상태 표시

- 지도와 왼쪽 목록의 정류장을 클릭하면 정류장 이름·에셋·좌표가 선택됩니다. 키보드 사용자는 정류장 목록 버튼으로 선택할 수 있습니다.
- `노선` 체크로 경로를 숨기거나 표시합니다. `전체 보기`는 전체 좌표를 다시 맞춥니다. 데스크톱은 지도 위 Ctrl+휠로 확대할 수 있습니다.
- 실제 연결 시 CARLA `generate_waypoints()`의 도로 좌표를 SVG로 그립니다. 임의 항공사진에 좌표를 겹치지 않습니다. 각 차선이 보이므로 도로 하나가 여러 선으로 보일 수 있습니다.
- 화면의 **X는 오른쪽, Y는 아래쪽**입니다. 위쪽이 북쪽이라는 뜻이 아닙니다. 원본 이미지의 방향과 다를 수 있습니다. 수평/수직 축 모두 같은 축척입니다.
- 버스 화살표는 CARLA yaw를 같은 좌표계에 표시한 진행 방향입니다.
- 화면이 좁으면 지도와 정류장 목록이 세로로 정렬됩니다. 모바일 레이아웃이 있지만 실제 서버는 로컬 전용이므로 휴대폰 네트워크 접속은 열어 두지 않았습니다.

| 표시 | 확인 사항 |
|---|---|
| hero 차량 없음 | 기존 버스 manual_control 실행 여부 |
| hero 차량 여러 대 | manual_control 중복 실행 여부 |
| hero 모델 다름 | config의 vehicle_types와 실제 모델 비교 |
| CARLA 연결 끊김 | 본체 실행, host/port, 서버 상태 확인 |
| 프레임 갱신 중단 | CARLA 일시정지, 외부 tick 담당 프로그램 중단 여부 |
| 다른 맵 | Town10HD 또는 Town10HD_Opt로 기존 프로그램에서 전환 |
| 경로 계산 실패 | 배포본 agents 경로, networkx/numpy, 경로 연속성/정류장 순서 확인 |
| 연결됨 / ETA 대기 | 노선 승인 여부, 주행 방향, 정지 상태, 위치 이탈 확인 |

기술 설정: CARLA 연결 기본 `127.0.0.1:2000`, RPC timeout 1.5초, 읽기 간격 약 0.2초, HTTP 폴링 약 0.9초, 실패 시 최대 6초 backoff, HTTP 요청 timeout 2.5초. API는 GET만 있고 CORS를 열지 않습니다. Host/Origin 검사를 하며 외부 사이트에서 로컬 앱을 호출하거나 파일을 고치는 기능은 없습니다. 설정 변경은 파일 직접 편집만 지원합니다.

## 8. 검증 방법

`examples`에서:

```powershell
.\.venv310\Scripts\python.exe -m unittest discover -s .\road_bus_app\tests -v
```

Node.js가 있다면(앱 실행에는 불필요):

```powershell
node .\road_bus_app\tests\test_frontend.cjs
```

현재 검증 결과는 `VERIFICATION.md`에 있습니다. `tests/test_app.py`의 `fixture()`는 **가상 정사각형 경로**이며 실제 Town10 경로가 아닙니다. `test_mock_live_confirmed`는 이 가상 경로의 지문을 설정한 뒤 모의 snapshot으로 ETA 활성화를 검사합니다. 가상 경로를 실제 설정으로 복사하지 마세요.

실제 제출/시연 전 권장 확인:
1. 목표 외곽 경로를 한 바퀴 주행하며 정류장 방문 순서와 지도상 버스 방향 확인.
2. 정지/B 키 이벤트가 실제 승하차 판정으로 오인되지 않는지 확인.
3. CARLA 일시정지, 서버 종료, hero 재생성, 다른 맵 전환 후 마커/ETA가 사라지고 다시 복구되는지 확인.
4. 확인된 노선에서 각 정류장 실제 도착 시뮬레이션 시각을 기록해 ETA 절대오차를 측정. 현재 추정 범위를 검증된 성능으로 발표하지 않기.

## 9. 확인한 공식 자료

CARLA **0.9.15** 문서와 해당 태그의 원본 planner 서명을 확인했습니다.
- Python API: https://carla.readthedocs.io/en/0.9.15/python_api/
  - `Client.set_timeout`, `get_world`, `get_client_version`, `get_server_version`
  - `World.get_map`, `get_actors`, `get_snapshot`, `WorldSnapshot.find`, `timestamp.elapsed_seconds`
  - `ActorSnapshot.get_transform`, `get_velocity`, `Map.generate_waypoints`
- CARLA agents와 경로 계산 설명: https://carla.readthedocs.io/en/0.9.15/adv_agents/
- 0.9.15 원본 `GlobalRoutePlanner(map, sampling_resolution)` / `trace_route(origin,destination)`:
  https://github.com/carla-simulator/carla/blob/0.9.15/PythonAPI/carla/agents/navigation/global_route_planner.py
- Town10 도로망 소개: https://carla.readthedocs.io/en/0.9.15/map_town10/

앱의 도로망은 실행 중인 CARLA 맵에서 읽는 것이며, 위 문서의 사진을 지도 타일로 사용하는 것이 아닙니다. 정류장 좌표의 출처는 사용자가 전달한 이미지이며 현장에서 다시 측정한 값이 아닙니다.

## 10. 업데이트: 실제 Town10 항공 지도

기본 지도는 이제 **CARLA 0.9.15 공식 Town10 항공 이미지**입니다. 위 3·7절의 기본 개략도 설명 대신 이 절을 적용하세요. 이미지는 HTML에 내장되어 외부 지도 API/추가 파일/인터넷이 필요 없습니다. **index.html만 교체하고 Ctrl+F5** 하세요.

이미지에는 CARLA 월드 X/Y와 연결되는 기준점이 없으므로, 처음에는 사진만 보이고 버스·정류장·노선을 임의로 겹치지 않습니다.
1. 지도 아래 `지도 좌표 보정 · 최초 1회`를 펼치고 `4점 선택 시작`을 누르세요.
2. 실제 위치를 확인한 **1→2→3→4번 정류장** 위치를 사진에서 차례대로 누르세요. 처음 네 정류장을 기준으로 사용하며 잘못 눌렀으면 `마지막 점 취소`를 누르세요.
3. 표시된 평균/최대 픽셀 잔차와 실제 위치를 확인하고 `보정 적용`을 누르세요. 이후 같은 지도/정류장 좌표에 한해 정류장·노선·버스가 변환되어 표시됩니다. 현재 버스가 없거나 데이터가 오래되면 버스 마커는 여전히 숨깁니다.
4. 사진 위치를 알 수 없거나 결과가 맞지 않으면 적용하지 마세요. `도식 보기`로 기존 월드 좌표 지도를 사용할 수 있습니다. `보정 해제`로 사진만 표시하도록 되돌릴 수 있습니다.

4점 최소제곱 평면 변환을 사용합니다. 픽셀 잔차는 **클릭한 점에 맞춘 정도**이지 실제 위치 정확도/오차(m)가 아닙니다. 이미지 원근·건물 높이·정류장 소품 좌표 차이 때문에 위치가 어긋날 수 있습니다. 최대 잔차 32px 초과, 중복/일직선 기준점, 과도한 왜곡은 적용을 막습니다. 사진 범위 밖의 마커·경로도 표시하지 않습니다. 원본 좌표와 실제 차량/노선은 변경하지 않습니다.

보정점은 이미지 지문+맵 이름+정류장 ID/좌표에 묶어 **현재 브라우저에만 저장**합니다. 맵/좌표가 바뀌면 무효화됩니다. 브라우저 저장소가 차단되면 이번 화면에서만 유지됩니다. **지도 보정과 실제 노선 승인은 별개**이며, 보정만 해서는 ETA가 켜지지 않습니다. 예시 모드는 여전히 실제 지도가 아닌 별도의 가상 도식입니다.

이미지 원본: https://raw.githubusercontent.com/carla-simulator/carla/0.9.15/Docs/img/catalogue/maps/town10/town10aerial.webp
문서/출처: https://carla.readthedocs.io/en/0.9.15/map_town10/
실시간 위성 영상이나 외부 지도 서비스가 아닌 고정 공식 이미지입니다. 다운로드한 원본과 내장 이미지가 바이트 동일함을 확인했습니다. 실제 브라우저 시각 렌더링과 사용자 CARLA 실연동은 아직 미검증입니다.

추가 테스트(Node.js가 있는 경우): `node .\road_bus_app\tests\test_map.cjs`

## 노선 경로 (2026-11-10 갱신)
- `index.html`의 `TOWN10_ROUTE`와 `config.json`의 `route.points`는 같은 경로입니다: Town10HD.xodr 주행 차선 중심선을 따라 1→2→3→4→1 (우측 통행, 약 638 m, 1 m 간격, 차선 변경 구간은 부드럽게 보간).
- 다시 만들기: `python tools/build_route.py <CARLA 경로>/Town10HD.xodr` (numpy, scipy 필요) → `tools/route_points.json`.
- 브리지가 실제 경로(`configured_polyline` 또는 CARLA 플래너)를 보내면 그 경로를 그립니다. 경로가 없거나 정류장 직선 연결선(예시 서버)이면 내장 xodr 경로를 대신 그립니다.
- ETA는 이 경로의 호 길이(도로 따라 남은 거리) ÷ 20 km/h + 앞선 정류장당 15초입니다. 확인 해시(`confirmed_sha256`) 전에는 기존처럼 ETA를 숨깁니다.
- 실제 CARLA에서 주행 확인 전이므로 지도에는 점선(미확인 후보)으로 표시합니다.

## 표시용 도로·노선 (2026-11-10 갱신)
- 회색 도로: 모든 xodr 차도(주행 차선만)를 합친 뒤 둥글게 다듬은 모양 (`tools/build_display.py`, shapely 필요 → `tools/road_shape.json`).
- 빨간 노선: 화면에서는 도로 가운데(주행 차선 묶음의 중앙선)를 따라 그립니다 (`TOWN10_CENTER_ROUTE`). 정류장·버스 아이콘은 이 선 위로 붙여 표시합니다(10 m 이내일 때만).
- ETA·브리지는 그대로 차선 기준 경로(`TOWN10_ROUTE` = `config.json route.points`)를 씁니다. 실제 버스는 차선 위를 달리기 때문입니다.
