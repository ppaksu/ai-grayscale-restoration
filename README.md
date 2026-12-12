# 회색조 영상 자동 복원 — AI 설계 프로젝트

[공개본 실행 안내](PUBLIC_RELEASE.md)부터 확인하세요. 원본 RAW와 외부 데이터·가중치는 배포하지 않습니다. `scripts/prepare_public_samples.py`로 실행 확인용 대체 영상을 만들 수 있습니다. 대체 영상으로 기존 평가 수치를 재현할 수는 없습니다.

## 제출 산출물

- [최종 보고서 PDF](deliverables/AI_설계프로젝트_최종보고서.pdf)
- [편집 가능한 보고서 Word](deliverables/AI_설계프로젝트_최종보고서.docx)
- [발표 슬라이드 PDF](deliverables/AI_영상복원_기말발표.pdf)
- [평가 항목 대응표](docs/rubric_matrix.md)
- [AI 활용 및 일정 기록](docs/project_log.md)

팀: 인공지능공학전공 여태원(설계), 컴퓨터공학전공 박수현(구현), 인공지능공학전공 조우현(설계).

## 최종 선택: 고확신 자동 복원

직접 학습한 CNN의 저조도 점수가 0.95 이상일 때 Retinexformer를 회색조에 적용합니다. 문턱은 교정된 확률이 아니며, 놓치는 저조도 장면도 존재합니다.

| 8비트 회색조 탐색 평가 | 기준 | 최종 |
|---|---:|---:|
| LOL-v2 Real 100쌍 PSNR | 고정 감마 16.28 dB | 23.15 dB |
| SICE 47장면 PSNR | 기존 자동 13.11 dB | 16.08 dB |
| SICE 정상 입력 변화 MAE | 1.52/255 | 0.30/255 |

결과를 확인한 뒤 경로를 수정한 탐색 시험이며 공식 RGB 점수가 아닙니다. 새 촬영 자료에서 독립 검증이 필요합니다. 자세한 설정과 한계는 아래 원 개발 문서 및 보고서에 기록했습니다.

<details><summary>개발 문서와 전체 실험 기록</summary>

# AI 설계 프로젝트: 회색조 영상 자동 복원

영상처리 교과목의 회색조 RAW 영상 처리 과제에 있는 네 가지 8비트 흑백 처리 기능을 출발점으로, 영상 상태를 자동 진단하고 복원 방법을 적용하는 실행 가능한 프로토타입입니다. 원본 C 소스는 `c_baseline/original/`에 보관했고, 비교 실행을 위해 입력 검증과 경계 처리를 보완한 C CLI를 `c_baseline/baselines.c`에 구현했습니다.

발표 자료는 [16장 PDF](deliverables/AI_영상복원_기말발표.pdf)입니다. [평가 항목별 근거](docs/rubric_matrix.md)와 [프로젝트 일정·AI 활용 기록](docs/project_log.md)에 슬라이드와 구현 파일의 대응 관계를 정리했습니다.

## 발표용 단일 모드

발표에서는 [고확신 자동 복원](docs/presentation_mode.md) **한 모드**를 확정해 사용합니다. 모드 선택이 없는 [시연 앱](presentation_app.py)을 실행하세요. macOS에서는 [실행 파일](run_presentation.command)을 더블클릭해도 됩니다.

```bash
.venv/bin/python scripts/download_models.py --research
.venv/bin/streamlit run presentation_app.py
```

시연 앱은 실제 저조도 사진과 같은 장면의 정상 사진을 차례로 보여 줍니다. 실제 사진이 없는 새 설치에서는 내장 합성 예제로 실행됩니다. 전체 방법을 탐색할 때는 기존 `app.py`를 사용합니다. [저조도 복원 화면](results/presentation_low.png)과 [정상 사진 보존 화면](results/presentation_normal.png)을 발표 자료에 사용할 수 있습니다.

## 실행

macOS / Linux, Python 3.12 권장. 최초 설치 시 약 65 MB의 Real-ESRGAN 가중치와 NIQE 기준 파일을 인터넷에서 내려받습니다. 공개본에는 작은 자체 학습 체크포인트만 포함하며 외부 가중치는 다운로드 명령으로 준비해야 합니다.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download_models.py
make -C c_baseline
.venv/bin/python -m ai.train --epochs 20 --train-patches 500 --val-patches 120
.venv/bin/python -m ai.train_adaptive --epochs 30 --train-patches 700 --val-patches 120
.venv/bin/streamlit run app.py
```

`pip`가 없는 가상환경에서는 `uv pip install --python .venv/bin/python -r requirements.txt`를 사용할 수 있습니다. 이 전달 폴더에는 학습된 체크포인트도 포함했습니다. 웹 데모는 예제 선택 또는 PNG/JPG/RAW 업로드, 예제 영상의 손상 합성, RAW 크기 검사, 자동/수동 진단, **열 가지 처리 모드**, ROI 선택, 4배 확대, 전후 와이프 비교, 변화량·가중치·보정 지도, 처리 시간, NIQE, 정답이 있을 때 PSNR/SSIM, PNG/RAW 저장을 지원합니다. 사이드바의 **성능 대시보드**와 **연구형 비교**에서 평가 결과를 대화형 그래프로 볼 수 있습니다.

## 구현 구조

| 구성 | 구현 내용 |
|---|---|
| 기존 과제 재현 | 히스토그램 명세화, 21×21 평균필터, 5×5 언샤프, 한 번에 4배 양선형 보간. C CLI 및 Python 대응 구현 |
| 고전 비교 방법 | 감마, CLAHE, 양방향 필터, BM3D, bicubic |
| 상태 진단 | 직접 학습한 작은 CNN. 저조도·노이즈를 독립 확률로 출력. 고주파 절댓값 중앙값을 추가 특징으로 사용 |
| 속도 우선 | 저조도: Zero-DCE, 노이즈: DnCNN |
| 기존 융합 | 저조도: 입력·감마·CLAHE, 노이즈: 입력·양방향 필터·DnCNN의 픽셀별 softmax 융합 |
| 개선형 융합 | softmax 후보 가중합에 제한된 학습 오차 보정을 더하는 CNN. 가중치와 보정 지도를 각각 표시 |
| 추천 모드 | 저조도만 있으면 기존 융합, 노이즈만 있으면 개선형 융합. 둘 다 있으면 구조 보존을 고려해 기존 융합. 비교 실험을 토대로 선택 |
| 고화질 모드 | 고주파와 DnCNN 잔차로 노이즈 강도를 추정한 뒤 DnCNN·BM3D 결과를 반반 결합. 512×512 ROI 한도, 느리지만 일부 장면에서 품질 개선 |
| 4배 확대 | EDSR, SwinIR-S 또는 Real-ESRGAN. 큰 영상은 ROI 처리 |
| 평가 | 별도 보류 영상의 합성 열화에 대해 PSNR·SSIM·NIQE·처리 시간 측정 |

논문 조사 후 추가한 **연구형 비교 경로**는 DRUNet(잡음 지도 입력), Restormer 회색조 blind, SwinIR-S ×4, 장면 보존 게이트가 있는 소형 1채널 공동 복원기, 실제 저조도 데이터에 학습된 Retinexformer의 회색조 적응입니다. 이 경로는 앱에서 직접 선택할 수 있으며 기존 추천 모드를 자동으로 대체하지 않습니다. 모델별 성능과 실패를 먼저 확인하도록 설계했습니다.

`restoration/pipeline.py`가 입력 검사 → 진단 → 저조도 복원 → 노이즈 제거 → 선택적 선명화·확대 순서를 관리합니다. 두 문제가 동시에 감지되면 이 순서로 처리합니다. 진단/기존 융합 학습은 `ai/train.py`, 개선형 학습은 `ai/train_adaptive.py`입니다.

## 재현 명령

```bash
make -C c_baseline
.venv/bin/python -m pytest -q
.venv/bin/python evaluate.py
.venv/bin/python scripts/stress_eval.py
.venv/bin/python scripts/holdout_eval.py
.venv/bin/python scripts/ultra_eval.py
.venv/bin/python scripts/make_figures.py
.venv/bin/python scripts/build_report.py
```

## 연구형 모델과 외부 시험

```bash
.venv/bin/python scripts/download_models.py --research
.venv/bin/python -m ai.train_preservation --strategy balanced --epochs 30 --train-patches 1200 --val-patches 120 --side 96 --batch-size 8
.venv/bin/python -m ai.train_preservation --strategy repair --epochs 40 --train-patches 1600 --val-patches 120 --side 96 --batch-size 8
.venv/bin/python scripts/download_bsd68.py --count 20
.venv/bin/python -m scripts.bsd68_eval --count 20 --levels 15 25 50
.venv/bin/python -m scripts.research_eval --count 10
.venv/bin/python scripts/download_lolv2.py
.venv/bin/python -m ai.train_real
.venv/bin/python -m scripts.lolv2_eval
.venv/bin/python -m scripts.real_identity_eval
.venv/bin/python -m scripts.lolv2_shift_audit
.venv/bin/python -m scripts.download_sice
.venv/bin/python -m scripts.sice_eval
.venv/bin/python -m scripts.sice_strength_eval
```

외부 연구형 가중치 네 개의 합계는 약 256 MB이고, `scripts/download_models.py`가 SHA-256을 확인합니다. BSD68 원본은 [FFDNet의 고정 커밋](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets/BSD68)에서 내려받아 `data/generated/BSD68/`에만 두며 Git 제출 파일에 포함하지 않습니다. `results/bsd68_eval.csv`는 **첫 20장 중앙 192×192 크롭**의 별도 시험이고 공식 BSD68 전체 점수가 아닙니다. DRUNet의 `oracle`은 실제 합성 σ를 입력하며 `estimated`는 영상에서 σ를 추정합니다.

`scripts/research_eval.py`는 학습·검증·시험 원본을 장면 단위로 분리하고 고정 시드의 잡음, 저조도, 복합 손상, 원본 보존, bicubic ×4 확대를 비교합니다. 초해상도 저해상도 입력은 Pillow `BICUBIC` 안티앨리어싱 축소로 만듭니다. 정확한 원본 해시·장면 목록·설정·행별 점수는 `results/research_eval_summary.json`과 `results/research_eval.csv`에 기록합니다. SwinIR-S는 RGB 사전학습 가중치에 회색조를 세 채널로 복제해 적용합니다.

실제 저조도 시험은 [LOL-v2 Real 원 저자 저장소](https://github.com/flyywh/CVPR-2020-Semi-Low-Light)의 자료를 [고정 버전 미러](https://huggingface.co/datasets/okhater/lolv2-real)에서 받아 수행합니다. 약 588 MB의 입력·정답 이미지는 `data/generated/LOLv2_Real/`에만 두고 제출물에는 포함하지 않습니다. 동일 정답 이미지의 여러 입력이 학습과 검증에 갈라지지 않도록 정답 SHA-256으로 묶습니다. 원래 Train 689쌍은 학습 622쌍·검증 67쌍으로 나누며, 원래 Test 100쌍은 체크포인트 학습과 선택에 쓰지 않았습니다. 다만 첫 결과를 본 뒤 기능 선택에 참고했고 재평가도 했으므로 **반복 시험 결과는 탐색적**입니다. Test에는 서로 다른 정답 이미지가 43개여서 쌍 평균과 정답별 장면 평균을 함께 보고합니다. RGB를 PIL 8비트 회색조로 변환한 과제 전용 수치이며 공식 RGB 점수가 아닙니다. [평가 CSV](results/lolv2_real_eval.csv)와 [요약](results/lolv2_real_eval_summary.json)을 저장했습니다.

공동 복원기는 입력과 잔차 사이의 게이트를 학습합니다. `balanced`는 정상 입력까지 함께 학습하고, `repair`는 저조도와 복합 손상 복원에 집중합니다. 실제 데이터 미세조정 모델은 검증 패치 오차를 낮췄지만 별도 Test의 PSNR은 `repair`보다 낮았습니다. 자연스럽게 어두운 장면을 자동으로 구별하는 성능은 검증되지 않았습니다. 앱의 복원 강도 0은 원본을 정확히 유지합니다. Retinexformer는 수동 모드와 별도의 **고확신 실험 모드**에서 제공합니다. 후자는 LOL-v2 검증쌍의 정상 입력 오판을 줄이도록 저조도 확률 95% 이상에서만 적용하며 기본 추천 경로를 바꾸지 않습니다.

실측 수치와 실패 사례는 [논문 기반 확장 결과](docs/research_results.md), 장면별 비교는 앱의 **연구형 비교** 페이지에서 볼 수 있습니다.

추가 교차 시험은 SICE 파생 자료의 시험 47장면에서 `low1.jpg`만 사전에 고정하여 수행합니다. 원본 이미지는 `data/generated/SICE/`에만 저장하고 Git에는 넣지 않습니다. 긴 변을 512픽셀로 맞춘 회색조 수치와 정상 정답 입력의 원본 훼손 정도를 함께 보며, [상세 CSV](results/sice_eval.csv)와 [요약](results/sice_eval_summary.json)을 제공합니다. Retinexformer의 적용 강도는 앱에서 0~1로 직접 조절할 수 있고, 0은 입력을 정확히 유지합니다. [강도별 결과](results/sice_strength_eval.csv)는 복원 이득과 원본 보존의 상충을 보여줍니다.

정량 결과는 `results/benchmark.csv`, 평균은 `results/benchmark_summary.json`, 다중 영상 스트레스 실험은 `results/stress.csv`, 별도 두 영상 확인은 `results/holdout.csv`, 비교 그림은 `results/figures/`에 생성됩니다. 원래 기준 평가는 Public Square 영상의 서로 다른 192×192 세 영역을 사용합니다. 저조도는 `I = 0.75 × (GT/255)^2 × 255`, 노이즈는 표준편차 25의 가우시안 노이즈입니다. 확대는 192×192 정답을 48×48로 축소한 뒤 4배 복원합니다. 시간은 모델 로딩을 제외하고 실제 처리 호출을 측정하며, C 실행은 프로세스 시작 및 RAW 입출력 시간을 포함합니다. NIQE 측정 시간은 처리 시간에 포함하지 않았습니다. 같은 장비에서 비교한 소규모 실험이며 범용 성능을 뜻하지 않습니다.

## 주요 측정값

고화질 결합의 9영상·27조건 상세 결과는 `results/ultra.csv`, 개발/도전 영상별 평균은 `results/ultra_summary.json`에 있습니다. 웹 앱의 **성능 대시보드**에서도 이 표와 강도별 그래프를 볼 수 있습니다.

설치 없이 열어 볼 수 있는 [세로형 결과 보고서](results/report.html)는 수치와 그래프를 한 HTML 파일에 담습니다. `scripts/build_report.py`로 측정값을 다시 반영할 수 있습니다.

| 과제 | 기존 C 방식 PSNR / SSIM | 비교 방법 PSNR / SSIM | 해석 |
|---|---:|---:|---|
| 저조도 | 히스토그램 6.19 dB / 0.203 | 감마 및 융합 27.42 dB / 0.794 | 지정한 합성 열화에 감마 보정이 가장 잘 맞음 |
| 노이즈 | 평균필터 25.94 dB / 0.655 | DnCNN 33.31 dB / 0.818; BM3D 34.18 dB / 0.855 | BM3D가 이 조건에서는 최고 화질이나 더 느림 |
| 4배 확대 | 양선형 34.81 dB / 0.847 | EDSR 35.70 dB / 0.870 | Real-ESRGAN은 이 합성 조건에서 PSNR 31.31 dB로 낮음 |

진단 CNN의 Lena 검증 패치 120개 정확도는 저조도 93.3%, 노이즈 80.8%입니다. 자세한 결과와 실패 분석은 [`docs/evaluation.md`](docs/evaluation.md)에 적었습니다.

개선형 노이즈 융합은 Public Square에서 **33.65 dB / 0.825**, DnCNN 단독의 **33.31 dB / 0.818**보다 높았습니다. 별도 공개 예제 4장의 12가지 잡음 조건 평균은 **30.21 dB**, DnCNN **30.14 dB**였습니다. 개선형 저조도 융합은 심한 어두움에서 크게 이기지만 원래 어두운 장면을 과하게 밝힐 수 있어 실험형 모드로 두었습니다.

시각적 예시는 [노이즈 복원 비교](results/figures/showcase_noise.png), [심한 저조도 복원 비교](results/figures/showcase_lowlight.png), [강도별 성능 그래프](results/figures/stress_comparison.png)에서 볼 수 있습니다.

고화질 결합은 Public Square 기준 평가에서 DnCNN **33.31 → 34.00 dB**, 개발 영상 15조건 평균 **30.56 → 30.75 dB**, 별도 질감·장면 12조건 평균 **32.00 → 32.08 dB**였습니다. 대신 192×192 처리 시간은 약 **0.02초 → 0.5초**로 늘어납니다. [결합 전후 비교](results/figures/showcase_ultra.png)와 [강도별 그래프](results/figures/ultra_comparison.png)를 함께 제공합니다.

두 손상이 함께 있으면 밝기 보정이 노이즈 분포를 바꿔 독립 학습한 개선형 노이즈 모델이 흔들릴 수 있습니다. 이 경우 추천 모드는 기존 융합을 적용합니다. 빠른 경로와 실험형은 직접 선택해 비교할 수 있습니다. 강도별·복합 손상 결과는 [`docs/evaluation.md`](docs/evaluation.md)에서 확인할 수 있습니다.

## 자료와 모델 출처

원본 C 코드와 RAW 네 개는 제공된 ZIP에서 가져왔습니다. 사전학습 모델은 [KAIR DnCNN](https://github.com/cszn/KAIR), [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE), [torchSR EDSR](https://github.com/Coloquinte/torchSR), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)의 공개 체크포인트를 사용합니다. 모델별 정확한 URL과 SHA-256은 `scripts/download_models.py`에 있습니다. **Zero-DCE 원 저장소는 비상업적 사용으로 제한**합니다. 따라서 상업적 배포 전에는 각 모델·데이터의 사용 조건을 다시 확인해야 합니다.

## 확인된 제한

- 초기 softmax 융합 모델은 한 후보에 가중치가 몰려 단독 후보보다 개선되지 않았습니다. 개선형은 노이즈 성능을 소폭 높였지만 저조도에서는 장면별 편차가 큽니다.
- 초기 진단·융합 학습 원본은 Pentagon·Snow 두 장, 검증은 Lena 한 장입니다. 이후 연구형 모델은 별도 장면 분리 합성 시험과 LOL-v2 Real 독립 시험을 수행했습니다. 실제 촬영 저조도 시험도 한 데이터셋에 한정되어 일반화 성능을 보증하지 않습니다.
- Real-ESRGAN은 시각적 선명도를 높일 수 있지만 본 평가의 PSNR·SSIM은 EDSR보다 낮습니다. NIQE도 정답 없는 통계 점수이므로 단독으로 화질을 판정하지 않습니다.
- 가이드 문서의 Public Square 높이 `1081`과 달리 제공된 RAW는 1,189,080바이트라 **1101×1080**이 정확합니다. RAW는 파일 크기가 지정 크기와 다르면 오류를 냅니다.
- 진단 확률은 모델의 이진 분류 출력이고 보정된 신뢰도나 화질 보증 수치가 아닙니다.
- 고화질 결합은 모든 영상에서 이기지 않습니다. BM3D가 질감을 뭉갤 수 있어 별도 도전 영상 12조건 중 8조건에서 두 후보보다 PSNR이 높았습니다.

발표 슬라이드는 이 구현과 측정 결과를 토대로 별도 제작하면 됩니다.


</details>
