# 그림 출처 (합성 시뮬, CARLA 미검증)

다시 만들기: `python docs/figs/make_figs.py`. 모든 PNG는 1920×1080이다.

## fig1_system.png — 시스템 구성도
코드 구조(road_vision/perception, road_vision/control, carla_bridge, eval)를 요약한 그림이다. 수치는 road_vision/config.py의 값이다(640×360, HFOV 90°, 높이 3.0 m, DT 0.05 s).

## fig2_pass_progress.png — PASS 추이
각 점은 해당 json을 `reports/r8/cmp.py`의 판정식(`row()`)으로 다시 계산한 값이다. 5시드가 모두 있는 행만 센다. 같은 수치가 reports/R8.md 각 절에도 적혀 있다.

| 점 | 엄격 | 2 m | 행 | 파일 | R8.md 근거 |
|---|---|---|---|---|---|
| R8 시작 41e325b | 15 | 16 | 26 | reports/r7/results_r75b.json | 머리말 4행 "엄격 15/26, 2 m 16/26" |
| R8-2 (occ_phantom_rej, occ_res_gate) | 15 | 16 | 26 | reports/r8/abl_full_a1.json | R8 통합 절의 기준(R8-2 전체 실행) |
| R8-3 (cutin, cutin_park_latch) | 15 | 16 | 26 | reports/r8/abl_full_k.json | "R8 통합 전체 회귀" |
| R8-5 (tlight + s10 2행, side_scale) | 16 | 17 | 28 | reports/r8/abl_full_r85.json | R8-6 머리말 "28행, 엄격 16/28, 2 m 17/28" |
| R8-6 (lead_vstruct) | 17 | 18 | 28 | reports/r8/abl_full_r86c.json | R8-7 머리말 "엄격 17/28, 2 m 18/28" |
| R8-7 (lead_res_hold) | 17 | 18 | 28 | reports/r8/abl_full_r87.json | R8-7 "PASS: 엄격 17/28, 2 m 18/28" |
| R8-14 (alt_clip_lead) | 18 | 18 | 28 | reports/r8/abl_full_r814.json | R8-14 "엄격 18/28, 2 m 18/28" |
| R8-15 (alt_avg) | 18 | 18 | 28 | reports/r8/abl_full_r815.json | R8-15 "엄격 18/28, 2 m 18/28" |
| R8-18 (ped_static + lead_ped_supp) | 20 | 20 | 28 | reports/r8/abl_full_r818.json | R8-18 / R8 마감 "PASS 18 → 20/28" |

- 기각된 전체 회귀(`abl_full_r86.json`, 18/19, s7 퇴행으로 기각)와 `abl_full_tl.json`(s10 행이 별도 파일)은 점으로 넣지 않았다.
- "충돌 0" 문구: 위 R8 파일 전부에서 충돌 합계가 0이다. 41e325b 파일(results_r75b.json)의 충돌 1건은 26행 밖의 1회짜리 추가 행이다.

## fig3_accept_reject.png — 채택 vs 기각
docs/TECH_NOTES.md의 "R8-A. 채택한 기법" 표(11행)와 "R8-B. 기각한 시도" 표(12행)를 스크립트가 그대로 읽어서 그린다. 표의 각 수치는 reports/R8.md의 해당 절에서 가져온 것이다.
