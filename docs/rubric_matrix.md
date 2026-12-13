# AI 설계 프로젝트 평가 항목 대응표

발표 자료: [16장 PDF](../deliverables/AI_영상복원_기말발표.pdf). 슬라이드의 수치는 이 저장소의 `results/` 파일을 기준으로 반올림했다.

| 평가 항목 | 발표 장 | 확인 가능한 산출물 | 해석 범위 |
|---|---:|---|---|
| 1. 대상 교과목·문제 정의 | 3–4 | `c_baseline/original/`, `results/benchmark_summary.json` | 영상처리 교과목의 회색조 RAW 영상 처리 과제를 대상으로 함. 과제 번호는 발표에 표기하지 않음. |
| 2. AI 적용 타당성 | 4–6, 12 | `results/showcase_noise_eval.json`, `results/lolv2_real_eval_summary.json`, `results/sice_eval_summary.json` | 합성 저조도에서 감마와 초기 융합은 동률. AI의 핵심 이점은 실제 장면에서 복원 대상 선택과 원본 보존임. |
| 3. 아이디어·설계 | 6, 9–10 | `ai/models.py`, `restoration/pipeline.py`, `docs/research_results.md` | 진단 CNN은 직접 학습. Retinexformer 등 공개 모델은 가중치를 가져와 회색조 입력에 맞춰 적용. |
| 4. 시스템 구조 | 7 | `docs/architecture.md`, `restoration/pipeline.py`, `presentation_app.py` | RAW/PNG 입력 → 진단 → 고확신 선택 → 복원 → 검증. |
| 5. 프로토타입·구현 | 11 | `presentation_app.py`, `run_presentation.command`, `results/presentation_low.png`, `results/presentation_normal.png` | 발표용 단일 모드. `pytest` 13개 통과 및 Streamlit 시작 확인. 현장 장비에서 시연 리허설 필요. |
| 6. 실질적 개선 | 5, 8, 12 | `results/showcase_noise_eval.json`, `results/lolv2_real_eval_summary.json`, `results/sice_eval_summary.json` | LOL-v2 Real 100쌍에서 고정 감마 16.28→AI 최종 23.15 dB. SICE 47장면도 별도 비교. 처리 시간 단축을 주장하지 않음. |
| 7. 테스트·한계 | 10, 12–13 | `tests/test_project.py`, `docs/research_results.md`, 평가 CSV·JSON | SICE 저조도 17/47 미보정. 결과 확인 후 경로를 수정했으므로 외부 결과는 탐색적이며 독립 재시험이 필요. |
| 8. 협업·관리 | 2, 14 | `docs/project_log.md`, Git 커밋 기록 | 시작일·역할·마감과 12/4 구현 착수는 팀 기재 정보. 12/4~10 팀 기재 일정과 12/11~12 Git 기록을 구분함. |
| 9. 문서화·발표 | 15 | `README.md`, `docs/`, `results/`, 발표 PDF | 별도 지정 양식 없음(팀 확인). 발표 PDF에는 발표자 노트가 포함되지 않으므로 핵심 범위·한계를 슬라이드에도 표시. |
| 10. 품질·확장성 | 16 | `docs/presentation_mode.md`, `docs/research_results.md` | 새 촬영 환경에서 독립 검증 후 스캔 문서·현장 영상 전처리 적용을 검토할 수 있음. 현장 적용 성능은 입증되지 않음. |

## 발표에서 구분할 값

- 슬라이드 5의 +10.97 dB는 선택한 **한 영상**의 21×21 평균 필터 대비 수치다.
- 슬라이드 8·12·16의 16.28→23.15 dB는 LOL-v2 Real **100쌍**의 기존 융합과 최종 모드 비교다.
- 슬라이드 12의 13.11→16.08 dB와 1.52→0.30/255는 SICE **47장면**의 기존 자동 모드와 최종 모드 비교다.
- LOL-v2와 SICE의 PSNR 절대값은 서로 직접 비교하지 않는다. 두 외부 평가는 공식 RGB 점수가 아니며 탐색 결과다.
