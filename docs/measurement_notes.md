# 발표·보고서 측정 조건 대응

- 공동 U-Net: LOL-v2 Real 100쌍에서 초기 융합 16.2803 → 합성 공동 복원 20.4467 dB. 차이 4.1664 dB를 **+4.17 dB**로 표기한다. `results/lolv2_real_eval_summary.json`이 근거다. 별도 합성 5장면에서의 +4.47 dB(`docs/research_results.md`)는 다른 실험이며 혼용하지 않는다.
- 발표 4장의 잡음 25.94→33.65 dB: Public Square의 192×192 영역 세 개에 Gaussian σ=25를 적용한 평균이다. `evaluate.py`와 `results/benchmark_summary.json`이 근거다.
- 보고서 4쪽과 발표 5장의 18.39→29.36 dB: 별도 선택한 camera 1장 크롭에 대한 예시다. `results/showcase_noise_eval.json`이 근거다.
- SICE 13.11 dB는 **초기 자동 모드(기준)**이며 순수 비AI 기법이 아니다. 코드의 `recommended auto`와 대응한다.
- 적용한 확대 모델 변형은 **SwinIR-S**다. 참고문헌의 논문 제목 SwinIR은 원제 그대로 유지한다.
- SwinIR-S +0.12 dB는 `results/research_eval_summary.json`의 `results.sr_bicubic_x4`에서 EDSR 30.7466과 SwinIR 30.8628의 차이다. 존재하지 않는 `research_sr_eval_summary.json` 경로를 발표자 노트에서 정정했다.
- 공동 복원 비교의 `repair` 모델은 합성 저조도·복합 손상에 학습한 잔차 게이트 U-Net이다. 정상 보존 학습을 포함한 별도 `balanced` 변형과 구분한다.
- 0.95는 진단 CNN의 저조도 **점수** 문턱값이며 교정된 신뢰도나 정확도 95%를 의미하지 않는다. 문턱 미달은 정상 확정 판정이 아니며 밝기 보정을 생략하고 필요한 잡음 처리는 별도로 수행한다.
- 정상 입력 변화 MAE 1.52→0.30/255는 SICE 정상 정답 입력 47장면의 결과다. LOL-v2의 PSNR과 다른 시험이다.
- 데모 1.00초: `presentation_app.py`가 표시하는 `result.timing_seconds['total']`로, `restoration/pipeline.py`의 진단과 복원 등 단계 계측 합이다. 캐시가 없는 최초 호출에는 모델 로딩이 포함될 수 있다. 웹 파일 읽기, 지표 계산, 화면 렌더링 전체를 재는 시간이 아니다.
- SICE 0.1361초(약 0.14초): 47장면 `confidence auto`의 처리 호출과 장치 동기화를 포함한 실측 평균이다. `scripts/sice_eval.py`에서 파일 읽기와 지표 계산은 타이머 밖에 있다. 순수 모델만의 추론 시간으로 표현하지 않는다.
