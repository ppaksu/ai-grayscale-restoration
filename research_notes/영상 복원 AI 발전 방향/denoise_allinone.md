# 영상 복원 AI 발전 방향 — 잡음 제거와 올인원 복원

조사일: 2026-12-11. 범위: 현재 **KAIR DnCNN + BM3D 50/50 Ultra + 소형 진단/융합 CNN**을 쓰는 로컬 Mac 흑백 영상 복원 앱. 현재 4장 챌린지에서 Ultra의 이득은 평균 약 **+0.08 dB**, 처리 시간은 **192 px당 약 0.5초**라는 프로젝트 내부 측정값이다. 아래 논문의 PSNR은 각 저자의 데이터셋과 조건에서 얻은 수치이므로 이 프로젝트의 개선 폭을 뜻하지 않는다.

## 핵심 질문 1 — 다음 잡음 제거 기준선은 무엇인가?

### Takeaway

**1순위는 기존 코드 계열의 DRUNet 회색조 가중치와 Restormer 회색조 blind 가중치를 같은 테스트셋에 붙이는 것**이다. 둘 다 입력이 1채널인 공식 경로가 있어서, RGB 모델에 회색조를 복제해 넣는 편법이 필요 없다. DRUNet은 잡음 강도 지도를 명시적으로 입력받고, Restormer의 blind 모델은 여러 Gaussian 잡음 강도를 단일 모델로 다룬다. [DRUNet 공식 테스트 코드](https://github.com/cszn/DPIR/blob/master/main_dpir_denoising.py), [Restormer 공식 Denoising 설명](https://github.com/swz30/Restormer/blob/main/Denoising/README.md)

### Cited Findings

| 후보 | 공식 근거와 준비 상태 | 이 앱에서의 적합성 |
| --- | --- | --- |
| **DRUNet / DPIR (TPAMI 2021)** | KAIR 제작자의 [DPIR 저장소](https://github.com/cszn/DPIR)는 회색조/컬러 DRUNet을 구분한다. [공식 테스트 코드](https://github.com/cszn/DPIR/blob/master/main_dpir_denoising.py)는 `drunet_gray`에 영상 1채널과 `sigma/255` 잡음 지도 1채널을 결합한다. 코드 라이선스는 [MIT](https://github.com/cszn/DPIR/blob/master/LICENSE). | 기존 KAIR 의존성과 비슷한 구조. σ를 아는 합성 실험에서는 oracle σ, 모르는 영상에서는 추정 σ를 분리해 비교할 수 있다. |
| **Restormer (CVPR 2022)** | [논문](https://openaccess.thecvf.com/content/CVPR2022/html/Zamir_Restormer_Efficient_Transformer_for_High-Resolution_Image_Restoration_CVPR_2022_paper.html)과 [공식 Denoising 안내](https://github.com/swz30/Restormer/blob/main/Denoising/README.md)에 회색조 Gaussian blind/non-blind 및 RGB 실제 잡음(SIDD) 모델이 별도로 있다. 회색조 blind 공식 체크포인트와 평가 스크립트가 제공된다. [보충자료](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Zamir_Restormer_Efficient_Transformer_CVPR_2022_supplemental.pdf)는 Restormer를 26.11M 파라미터로 기재한다. 저장소는 [MIT](https://github.com/swz30/Restormer/blob/main/LICENSE.md). | 회색조 합성 잡음에서 유력한 강한 기준선. 다만 모델 및 실행 부담은 현재 작은 CNN보다 클 것으로 예상되므로 Mac 실측이 필요하다. |
| **NAFNet (ECCV 2022)** | [공식 저장소](https://github.com/megvii-research/NAFNet)는 SIDD 실제 스마트폰 잡음용 width32/width64 사전학습 모델을 공개하고, width32의 SIDD PSNR 39.9672 dB, width64의 40.3045 dB를 **공식 평가 조건**에서 보고한다. 설치 예시는 Python 3.9/PyTorch 1.11/CUDA 11.3이며 코드 라이선스는 [MIT](https://github.com/megvii-research/NAFNet/blob/main/LICENSE). | **실제 sRGB 잡음** 확장에 적합한 후보. 공개 SIDD 모델은 RGB용이므로 회색조 3채널 복제는 실험적 변환이며 회색조 성능 근거가 없다. |
| **FBI-Denoiser (CVPR 2021)** | [논문](https://openaccess.thecvf.com/content/CVPR2021/html/Byun_FBI-Denoiser_Fast_Blind_Image_Denoiser_for_Poisson-Gaussian_Noise_CVPR_2021_paper.html)과 [공식 코드](https://github.com/csm9493/FBI-Denoiser)는 PGE-Net의 Poisson–Gaussian 잡음 파라미터 추정 및 blind-spot denoiser를 제안한다. | 카메라/센서 잡음으로 확장할 때 참고할 추정기 계열. 기존 앱의 단순 Gaussian σ 추정에 바로 연결되는 가중치나 Mac 실행은 별도 검증이 필요하다. |

### Inferences

- **DRUNet의 장점은 조건부 제어**다. 동일 모델에서 σ만 바꾸어 진단부 오차의 영향을 분리해 측정할 수 있다. 단, Gaussian σ 하나로 JPEG 블록, 압축 링잉, 줄무늬/고정 패턴 잡음까지 설명할 수는 없다. 이는 [DPIR의 Gaussian 입력 설계](https://github.com/cszn/DPIR/blob/master/main_dpir_denoising.py)로부터의 적용 범위 해석이다.
- **Restormer blind 회색조는 현 앱과 입력 형식이 정확히 맞는다.** 단, 실제 촬영 노이즈를 평가하려면 별도의 RGB SIDD 모델 또는 회색조 재학습이 필요하다. [공식 모델 구분](https://github.com/swz30/Restormer/blob/main/Denoising/README.md)

### Gaps

- DRUNet 및 NAFNet의 **실제 Mac MPS 지연·메모리**, 체크포인트 메모리 점유, 최신 PyTorch 호환성은 논문 수치로 판단할 수 없다. 이 기기에서 직접 측정해야 한다.
- 기존 4장 테스트의 +0.08 dB는 표본이 너무 작고 손상 종류가 좁아 일반화 근거가 아니다. 영상/피사체 단위 독립 테스트를 늘려야 한다.

## 핵심 질문 2 — 올인원 모델이 현재 앱에 유용한가?

### Takeaway

**PromptIR은 '한 모델이 잡음·비·안개를 자동 복원'한다는 연구 시연에 적합하지만, 이 앱의 현재 회색조 Gaussian 잡음 문제에 바로 성능 이득을 보장하지 않는다.** **InstructIR**은 사용자 문장으로 복원 과제를 지정한다는 데모 가치가 있으나, 텍스트 인터페이스와 RGB 입력으로 배포 복잡성이 올라간다. 올인원은 단일 잡음 제거 성능 검증 뒤 2단계로 다룬다. [PromptIR 논문](https://papers.neurips.cc/paper_files/paper/2023/hash/e187897ed7780a579a0d76fd4a35d107-Abstract-Conference.html), [InstructIR 공식 저장소](https://github.com/mv-lab/InstructIR)

### Cited Findings

| 후보 | 해결하는 문제 | 가중치·규모·라이선스 | 구현 판단 |
| --- | --- | --- | --- |
| **AirNet (CVPR 2022)** | 잡음·비·안개처럼 종류를 모르는 손상을 단일 네트워크에서 처리. [논문](https://openaccess.thecvf.com/content/CVPR2022/html/Li_All-in-One_Image_Restoration_for_Unknown_Corruption_CVPR_2022_paper.html) | [공식 코드](https://github.com/XLearning-SCU/2022-CVPR-AirNet)는 올인원 체크포인트와 `mode=3` 사용법을 제공. 저장소에서 명시 라이선스를 확인하지 못함. | PromptIR과 함께 올인원 기준선으로 유용하지만 라이선스와 로컬 실행을 먼저 확인. |
| **PromptIR (NeurIPS 2023)** | 입력 특성에서 생성한 학습 가능한 prompt가 잡음·비·안개 복원을 조절하며 손상 유형을 사용자에게 받지 않는 blind 설정. [논문](https://proceedings.neurips.cc/paper_files/paper/2023/file/e187897ed7780a579a0d76fd4a35d107-Paper-Conference.pdf) | [공식 코드와 체크포인트](https://github.com/va1shn9v/PromptIR) 제공. [GitHub 릴리스](https://github.com/va1shn9v/PromptIR/releases/tag/v1.0)의 `model.ckpt` **다운로드 파일**은 약 407 MB(모델 파라미터 크기와 다름). [라이선스](https://github.com/va1shn9v/PromptIR/blob/main/LICENSE.md)는 학술·비영리 사용을 허용하며 상용 사용을 제한. | 과제 연구 데모로 적합. 코드가 Ubuntu/CUDA 환경에서 시험되었고 Mac 지원은 입증되지 않음. [설치 문서](https://github.com/va1shn9v/PromptIR/blob/main/INSTALL.md) |
| **InstructIR (ECCV 2024)** | 텍스트 지시로 잡음·비·흐림·안개·저조도 보정. [논문](https://arxiv.org/abs/2401.16468), [공식 코드](https://github.com/mv-lab/InstructIR) | 저자 배포 [HF 체크포인트](https://huggingface.co/marcosv/InstructIR/tree/main): 영상 모델 63.6 MB, 언어 모델 403 kB의 **파일 크기**. 저장소 및 모델 카드는 [MIT](https://github.com/mv-lab/InstructIR/blob/main/LICENSE)로 표기. 공식 실행 예시는 `--device 0` GPU와 별도 언어 모델 파일을 사용. | UI 데모 효과는 크지만 현 회색조 실험과 입력 분포·처리 경로가 달라 후순위. |

### Inferences

- 현재 손상이 대부분 Gaussian 잡음이면 올인원 모델의 다른 과제 능력이 실제 이득으로 이어진다고 추론할 수 없다. 먼저 **같은 입력·같은 테스트 이미지·같은 채널 처리**에서 비교해야 한다.
- RGB 사전학습 모델에 `gray → RGB(동일 3채널) → gray`를 쓰는 것은 실행 가능한 호환 어댑터일 수 있으나 원 논문의 학습 분포와 다르다. 원본 RGB 테스트와 회색조 변환 테스트를 따로 보고해야 한다.

### Gaps

- PromptIR/InstructIR의 단일 이미지 Mac MPS 실행 시간과 타일 경계 아티팩트는 공개 벤치마크에서 확인되지 않았다. PromptIR은 [공식 데모](https://github.com/va1shn9v/PromptIR/blob/main/README.md)에 타일 옵션이 있다.
- 공개 체크포인트 **파일 크기**는 정확한 추론 메모리가 아니다. 활성화 텐서, 입력 해상도, dtype, 타일 크기에 따라 달라진다.

## 핵심 질문 3 — 어떤 실험을 어떤 순서로 해야 하나?

### Takeaway: 우선순위 3개

1. **DRUNet 회색조 + σ 추정 진단 (가장 빠른 설계 검증).** 공식 `drunet_gray`와 현재 DnCNN/BM3D/Ultra를 동일한 흑백 원본에서 Gaussian σ=15/25/50, 그리고 σ 불일치 조건으로 비교한다. 먼저 *oracle σ*로 상한을 재고, 그다음 추정 σ를 넣어 진단 오차를 측정한다. 각 영상의 PSNR·SSIM·실행시간·최대 메모리, 품질 악화 비율을 제시한다. [공식 DRUNet 입력 방식](https://github.com/cszn/DPIR/blob/master/main_dpir_denoising.py)
2. **Restormer grayscale blind 강한 기준선.** [공식 체크포인트·스크립트](https://github.com/swz30/Restormer/blob/main/Denoising/README.md)로 동일한 σ 및 독립 테스트셋에 평가한다. 192/512 px 패치의 CPU와 MPS 지연·메모리를 측정하고, 영상 원본 단위로 학습/검증/테스트가 분리되었는지 확인한다. 개선이 관찰되면 현재 융합부에 넣기 전에 **단독 모델**로 먼저 보고한다.
3. **실제 잡음/다중 손상 확장 게이트.** 실제 sRGB 잡음은 [NAFNet-SIDD 공식 모델](https://github.com/megvii-research/NAFNet)의 RGB 입력에서 먼저 검사한다. 잡음+JPEG/blur 등 혼합 손상 필요성이 확인되면 [PromptIR](https://github.com/va1shn9v/PromptIR) 또는 [InstructIR](https://github.com/mv-lab/InstructIR)의 공식 체크포인트를 대상으로 단독·연쇄 처리·현 Ultra를 비교한다. RGB→회색조 변환 결과는 별도 표로 둔다. 올인원 후보는 왜/언제 선택하는지 자동 판정 오류까지 같이 측정한다.

### Mac 배포 확인표

- [PyTorch 공식 MPS 문서](https://docs.pytorch.org/docs/stable/notes/mps.html)는 Mac의 MPS 백엔드와 연산 제약을 안내한다. 먼저 `torch.backends.mps.is_available()`을 확인하고, 체크포인트 로드→`eval()`→고정 시드 입력의 CPU/MPS 결과 차이와 예외를 확인한다. 특정 연산이 지원되지 않으면 [MPS CPU fallback](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)을 시험하되 fallback 발생 시 지연을 별도 기록한다.
- 로컬 배포의 표준 측정 단위: **모델 다운로드 MB / 로딩 초 / 이미지별 p50·p95 초 / 최대 resident 및 MPS 메모리 / 192·512·원본 해상도 / 타일 overlap 이음새 오류**. 정확도와 속도 모두 같은 영상 집합에서 페어 비교한다.
- 발표 문구는 ‘논문에서 높은 점수’와 ‘우리 프로젝트에서 측정한 점수’를 명확히 분리한다. **속도나 PSNR 개선 폭은 Mac 실험 전까지 약속하지 않는다.**
