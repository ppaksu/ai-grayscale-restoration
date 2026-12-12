# 저조도·잡음 공동 복원: 논문 기반 발전 방향

조사일: 2026-12-11. 대상: 8비트 단일 채널 영상, Python/Streamlit, Mac에서 실행하는 학부 과제 시제품. 아래 수치는 각 논문의 **자체 평가**이며 서로 다른 데이터·설정 간 순위로 해석하지 않는다.

## 어떤 기술이 ‘원래 어두운 장면을 과하게 밝힘’과 ‘저조도+잡음 혼합 입력 실패’를 줄일까?

### Takeaway

가장 설득력 있는 방향은 **조명 보정량과 잡음 억제량을 함께 결정하는 단일 복원기**에, **원본 밝기를 유지할 수 있는 선택지(identity/약한 보정)와 출력 노출 상한**을 넣는 것이다. 조명 추정만으로 자연스러운 어둠과 촬영 실패를 완벽히 구별할 수는 없으므로, 일부 어두운 장면을 ‘보정하지 않는’ 학습 예시와 별도 검증 세트가 필요하다. 이는 논문들의 구성 요소를 현재 문제에 맞게 결합한 **제안**이며, 논문이 이 과제 데이터에서 성능을 입증했다는 뜻은 아니다.

### Cited Findings

- Retinexformer(ICCV 2023)는 추정 조명으로 밝힌 뒤, 그 과정에서 드러나거나 생긴 잡음·아티팩트·노출 문제를 한 단계 네트워크에서 복원한다. 조명 특징이 복원기의 attention을 안내한다. [논문](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf)
- SNR-Aware(CVPR 2022)는 위치마다 다른 신호대잡음비(SNR)를 추정하고, 저 SNR 영역과 다른 영역의 처리 및 특징 융합을 다르게 한다. 논문은 저조도 이미지에서 잡음이 함께 나타나는 LOL-v1/v2와 RAW 변환 SID/SMID 등을 평가했다. [논문](https://openaccess.thecvf.com/content/CVPR2022/papers/Xu_SNR-Aware_Low-Light_Image_Enhancement_CVPR_2022_paper.pdf)
- ZERO-IG(CVPR 2024)는 단일 저조도 입력만으로 영상별 학습을 수행해 조명 추정, 잡음 제거, 픽셀별 적응 밝기 조정을 결합한다. 저자는 균일한 밝기 증강이 밝은 영역 과노출을 유발하며, 밝기 조절 손실이 과노출을 줄인다고 설명한다. [논문](https://openaccess.thecvf.com/content/CVPR2024/papers/Shi_ZERO-IG_Zero-Shot_Illumination-Guided_Joint_Denoising_and_Adaptive_Enhancement_for_Low-Light_CVPR_2024_paper.pdf)
- DarkIR(CVPR 2025)은 저조도·잡음·흐림을 함께 다루는 CNN 기반 다중 과제 복원기다. 공식 저장소는 LOL-Blur, LOLv2-real/synthetic, Real-LOLBlur 결과와 사전학습 가중치를 제공한다. [논문 초록·공식 구현](https://github.com/cidautai/DarkIR)
- IAT(BMVC 2022)는 위치별 보정과 전역 노출/감마 보정을 결합한 약 9만 매개변수 모델이다. 공식 저장소는 `256×256`에서 1.44 GFLOPs라고 정정했으며, 게시된 0.004초는 단일 Nvidia 3090에서 100장 배치 평가 조건이다. [논문 및 공식 구현](https://github.com/cuiziteng/Illumination-Adaptive-Transformer)

### Inferences

- 현재의 고정 감마·Zero-DCE·후단 융합은 ‘얼마나 밝힐지’와 ‘밝힐 때 얼마나 잡음이 증폭될지’를 독립적으로 다루기 쉽다. 조명 지도와 국소 잡음/SNR 지도를 같이 사용하면 혼합 손상에 대한 의사결정을 한 곳에서 학습할 수 있다.
- Public Square처럼 원래 어두운 영상은 단일 입력만으로 원하는 밝기를 유일하게 결정할 수 없다. 손상된 저조도 입력의 정답은 밝게, 원래 어두운 정상 입력의 정답은 입력 그대로 두는 **명시적 보존 과제**가 필요하다. UI에 ‘원본 분위기 유지 ↔ 가시성 우선’ 제어를 제공하면 모호성을 사용자가 해결할 수 있다.
- 흑백 시제품에서는 RGB 사전학습 가중치에 채널을 세 번 복제하는 방식이 작동할 가능성은 있지만, 같은 성능을 보장하지 않는다. 특히 색상 보정 성분의 가치가 없어지고 입력 분포가 달라진다. RGB 모델은 별도 비교군으로만 취급하고, 핵심 과제 모델은 1채널로 설계하는 편이 명료하다.

### Gaps

- 조사한 논문 어느 것도 이 과제의 Pentagon/Snow 2장 학습, Lena 검증, Public Square/skimage 미공개 평가 조건에서 성능을 입증하지 않는다.
- ‘자연스러운 어둠 보존’에 대한 해당 모델들의 정량 지표는 확인하지 못했다. 밝기 향상 PSNR만으로 이 문제를 판정할 수 없다.

## 공식 구현을 현재 Mac·흑백 시제품에 도입할 수 있나?

### Takeaway

**사전학습 모델 비교 실험**은 Retinexformer와 DarkIR-m부터 시도할 가치가 있다. 그러나 둘 다 공식 재현 환경은 CUDA 중심이므로 Mac 실행 성공과 속도는 검증 전까지 미확인이다. 실제 제품 경로는 가벼운 1채널 공동 복원기를 구현·학습하는 편이 더 현실적이다.

### Cited Findings

| 후보 | 논문·공식 구현에서 확인한 사항 | 현 시제품에서의 판단 |
|---|---|---|
| Retinexformer | 공식 저장소는 MIT 라이선스, LOL-v1/v2 real/synthetic 등 개별 가중치, Hugging Face 다운로드 및 단일 이미지 `infer.py`를 제공한다. 논문은 대표 설정 **1.61M 매개변수, 15.57 GFLOPs**를 보고한다. 재현 문서는 PyTorch 1.11/CUDA 11.3 또는 PyTorch 2.5.1/CUDA 11.8을 안내하며, NTIRE 학습 예시는 8 GPU다. [논문](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf) · [공식 저장소](https://github.com/caiyuanhao1998/Retinexformer) · [공식 가중치](https://huggingface.co/CaiYuanhao/Retinexformer) | 논문 근거가 풍부하고 평가 비교군으로 좋음. 본 프로젝트의 소량 학습 이미지로 재학습하는 것은 비현실적. Mac MPS/CPU 동작은 별도 검증 필요. |
| DarkIR-m | 공식 저장소는 MIT 라이선스와 사전학습 체크포인트를 제공한다. **3.31M 매개변수, 7.25 GMACs**; 공식 의존성은 Python 3.10.12/PyTorch 2.5.1/CUDA 12.4. LOLv2-real, LOLv2-synth, LOL-Blur 평가 결과를 따로 싣고 있으며 일부 결과는 다중 데이터 학습 모델에서 얻었다고 명시한다. [논문·공식 저장소](https://github.com/cidautai/DarkIR) | 저조도+잡음+흐림 동시 복원에 가장 직접적인 비교군. CUDA 전제 코드를 Mac에 맞게 수정해야 할 수 있음. |
| SNR-Aware | 공식 저장소는 LOL-v1, LOL-v2-real, LOL-v2-synthetic, SID, SMID, SDSD 체크포인트를 제공한다. 안내 환경은 Python 3.6과 분산 학습 스크립트다. 저장소 표시에서 라이선스 파일/라이선스 표기는 확인되지 않았다. [논문](https://openaccess.thecvf.com/content/CVPR2022/papers/Xu_SNR-Aware_Low-Light_Image_Enhancement_CVPR_2022_paper.pdf) · [공식 저장소](https://github.com/JIA-Lab-research/SNR-Aware-Low-Light-Enhance) | 국소 SNR 지도 설계의 좋은 근거. 구형 환경과 불명확한 재사용 조건 때문에 즉시 제품 코드에 합치기보다 구조 참고. |
| IAT | 약 90k 매개변수, Apache-2.0 코드. 공식 환경은 PyTorch 1.7.1/CUDA 11.0이며, 모델은 조명/노출 보정 중심이다. [논문·공식 저장소](https://github.com/cuiziteng/Illumination-Adaptive-Transformer) | 계산량을 줄인 밝기 경로의 근거. 강한 잡음을 함께 해결하는 주력 모델로 보기는 어려움. |
| ZERO-IG | 공식 코드는 영상 한 장으로 학습을 권고하고 Python 3.7/PyTorch 1.13/CUDA 11.7을 명시한다. **공개된 모델은 논문 결과를 생성한 모델이 아니라고 저자가 직접 경고**한다. 저장소에 라이선스 표기도 확인되지 않았다. [논문](https://openaccess.thecvf.com/content/CVPR2024/papers/Shi_ZERO-IG_Zero-Shot_Illumination-Guided_Joint_Denoising_and_Adaptive_Enhancement_for_Low-Light_CVPR_2024_paper.pdf) · [공식 저장소](https://github.com/Doyle59217/ZeroIG) | 적응 노출·공동 잡음 제거의 아이디어는 중요하지만, 시연용 일괄 추론 엔진으로는 우선순위 낮음. |

### Inferences

- 공식 저장소의 CUDA 설치 안내는 Mac에서 **실행 불가의 증거**는 아니다. `torch.load(map_location)`, CUDA 고정 호출, 연산자 호환성, 실제 지연 시간을 로컬에서 확인해야 한다.
- 1.61M Retinexformer와 3.31M DarkIR-m은 매개변수 수만 보면 소형에 가깝지만 전체 영상의 메모리·지연 시간은 입력 크기와 구현에 좌우된다. 사전학습 가중치를 먼저 단일 이미지에 적용하고, 본격 통합은 흑백 품질과 실행 시간을 측정한 뒤 결정한다.

### Gaps

- Mac의 CPU/MPS에서 실제 추론 시간·최대 메모리, RGB→흑백 재변환 품질은 측정하지 않았다.
- IAT의 공식 가중치 위치와 SNR-Aware/ZERO-IG의 명시적 라이선스는 조사 범위에서 확정하지 못했다. 발표/배포 전 확인이 필요하다.

## 무엇을 먼저 실험해야 논문 조사 이상의 결과가 되나?

### Takeaway

**우선순위 1: 1채널 조명·잡음 조건부 공동 복원기 + 보존 게이트**. **우선순위 2: DarkIR-m 및 Retinexformer 공개 가중치 비교**. **우선순위 3: ZERO-IG/SNR-Aware의 모듈 아이디어를 소형 모델로 옮기는 ablation**. 모든 실험은 장면 단위 분리와 실제 저조도·합성 손상·원래 어두운 정상 영상의 세 갈래 평가를 둔다.

### Cited Findings

- LOL-v2는 real captured와 synthetic이 구분되며, Retinexformer와 SNR-Aware 공식 평가가 이를 각각 별도 모델/시험으로 다룬다. [Retinexformer 논문](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf) · [SNR-Aware 공식 저장소](https://github.com/JIA-Lab-research/SNR-Aware-Low-Light-Enhance)
- Retinexformer 공식 저장소는 정답 영상의 **평균 밝기를 사용해 출력 밝기를 맞추는** 평가 옵션을 권하지 않는다고 명시한다. 따라서 비교 시 해당 `--GT_mean`을 쓰면 실사용 불가능한 정답 정보를 활용한다. [공식 저장소](https://github.com/caiyuanhao1998/Retinexformer)
- DarkIR 공식 저장소도 LOLv2-real, LOLv2-synth, LOL-Blur를 분리해 평가하며, Real-LOLBlur는 짝이 없는 자료로 별도 지표를 사용한다. [공식 저장소](https://github.com/cidautai/DarkIR)

### Inferences

1. **데이터**: 현재 2장 기반 합성 패치만 반복하지 말고, 내용이 겹치지 않는 원본 영상 단위로 학습/검증/시험을 분리한다. `정상→합성 저조도+Poisson/Gaussian 잡음`과 `실제 촬영 저조도→정상 노출`을 구별한다. 보존 게이트를 위해 정상적으로 어두운 장면을 입력=정답인 예시로 추가한다. 공개 데이터의 사용 조건은 개별 확인한다.
2. **모델**: 입력 1채널과 국소 조명 지도·잡음 지도/추정 SNR을 작은 U-Net에 넣고, `출력 = 입력 + g(x)·잔차` 형태의 제한된 게이트를 둔다. `g(x)=0`이면 원본 보존. 출력 평균 밝기 상한/하이라이트 보존 손실, 잡음 억제 손실, 구조 손실을 분리해 제거 실험을 한다. 이 구조는 본 과제용 제안으로, 논문의 공식 모델이 아니다.
3. **평가**: 저조도/저조도+잡음/자연스러운 어둠 각각 PSNR·SSIM·출력/정답 평균 밝기 오차·과노출 픽셀 비율을 기록한다. 원래 어두운 정상 영상은 PSNR보다 원본 대비 밝기 변화와 원본 보존 실패율이 중요하다. 비교군은 현재 감마/Zero-DCE, 순차 복원, 공동 복원, 공동 복원+게이트, 공개 가중치 모델로 둔다.
4. **시연**: Streamlit에는 진단 지도(조명·잡음/SNR), 보정 강도, 장면 분위기 유지 선택과 원본/결과/차이 영상을 표시한다. 성능 수치가 없을 때 ‘SOTA’라고 표현하지 않는다.

### Gaps

- 공개 데이터의 학습/재배포 조건, 현재 코드의 모델 입력 형식, Mac 실측 속도, 최종 과제의 시간·용량 제한을 확인한 뒤 구현 범위를 정해야 한다.
