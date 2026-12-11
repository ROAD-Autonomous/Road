# ROAD 팀 협업 가이드 (CONTRIBUTING)

팀 ROAD (충북대학교 지능로봇공학과 · 이성열, 신진영, 이정민)의 `ROAD-Autonomous/Road` 저장소 협업 규칙입니다.

---

## 1. 브랜치 전략 (GitHub Flow)

- **`main` 브랜치는 항상 현장 시연 가능한 안정 버전**으로 유지합니다. (`main` 직접 push 금지)
- 모든 작업은 `main`에서 새 브랜치를 생성한 뒤 **Pull Request(PR)**로 병합합니다.

| 브랜치 접두사 | 용도 | 예시 |
|---|---|---|
| `feat/` | 신규 기능 추가 | `feat/yolop-weather-seg` |
| `fix/` | 버그·주행 결함 수정 | `fix/stop2-approach-margin` |
| `tune/` | 제어·시나리오 파라미터 튜닝 | `tune/corner-ema-speed` |
| `docs/` | README·발표·설계 문서 수정 | `docs/ubuntu-setup-guide` |
| `chore/` | CI·스크립트·환경 정비 | `chore/add-ubuntu-launcher` |

### 작업 흐름 예시
```bash
# 1) 최신 main 동기화
git checkout main
git pull origin main

# 2) 기능 브랜치 생성
git checkout -b feat/my-feature

# 3) 작업 및 커밋
git add <수정 파일>
git commit -m "feat: add rain weather road segmentation"

# 4) 원격 push 후 GitHub에서 PR 생성
git push -u origin feat/my-feature
```

---

## 2. 절대 준수 공학 규칙 (R1 · R4 · R5)

1. **R1 (순수 카메라 비전)**: `road_vision/` 런타임 주행 코드(조향·차로·장애물·신호·전방/우측 정류장)에 CARLA GT, HD 맵 좌표, 타 액터 좌표를 절대 import하거나 사용하지 않습니다. (`test_vision_only.py`가 CI에서 자동 검증합니다.)
2. **대용량 모델·데이터 커밋 금지**: `*.onnx`, `*.pt`, `data/`, `reports/carla/dump_*`, `*.mp4`는 `.gitignore`로 차단되어 있습니다. 학습한 새 모델은 팀 합의 후 **GitHub Releases** 새 태그(예: `v1.1-models`)로 배포합니다.
3. **주행 코드 수정 시 정량 검증**: 제어/인식 로직을 바꾼 PR에는 `eval/benchmark_fsd.py` 1랩 이상 실측 점수(FSD 점수·충돌·스터터·정류장·FPS)를 PR 본문에 함께 적어주세요.

---

## 3. 커밋 메시지 규칙 (Conventional Commits)

- `feat:` 새 기능 추가
- `fix:` 버그 수정
- `tune:` 제어/인식 파라미터 조정
- `test:` 테스트 추가·수정
- `docs:` 문서 변경
- `chore:` 빌드·CI·스크립트 설정
