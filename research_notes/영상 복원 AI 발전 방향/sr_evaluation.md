# 초해상도 및 평가 설계 조사 (2026-12-11)

## 1. 지금 모델을 어떻게 발전시키는 것이 현실적인가?

**Takeaway.** 먼저 데이터와 평가 프로토콜을 고정하고, 합성 bicubic ×4에는 **SwinIR-S 또는 SwinIR-M의 classical SR** 가중치를, 실제 저품질 사진에는 **SwinIR real-world / Real-ESRGAN**을 별도 트랙으로 비교한다. HAT-S는 시간과 메모리가 허용될 때의 후속 확장이다.

**Cited findings**

- [SwinIR 논문](https://openaccess.thecvf.com/content/ICCV2021W/AIM/papers/Liang_SwinIR_Image_Restoration_Using_Swin_Transformer_ICCVW_2021_paper.pdf)과 [공식 저장소](https://github.com/JingyunLiang/SwinIR)는 classical/lightweight/real-world SR 및 grayscale denoising을 구분하며, ×4 사전학습 가중치와 시험 명령을 제공한다. [공식 release](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0)의 lightweight SwinIR-S 또는 classical SwinIR-M 가중치를 사용할 수 있다. SR 모델은 RGB 입력이므로 회색조 이미지는 3채널 복제 후 출력에서 동일한 규칙으로 단일 채널을 얻는 어댑터가 필요하다. 단, 복제 채널 입력은 **회색조 전용 SR 학습 모델과 동일하지 않다**.
- [HAT CVPR 2023/공식 저장소](https://github.com/XPixelGroup/HAT)는 HAT-S와 HAT, Real_HAT_GAN 가중치를 제공한다. 공식 표의 ×4 설정에서 HAT-S는 9.6M 파라미터/54.9G 연산, HAT는 20.8M/102.4G(64×64 입력 기준)다. 공식 저장소에 타일 추론 예제가 있지만, 설치 및 가중치 획득 경로가 SwinIR보다 복잡하다. 따라서 Mac MPS에서는 우선 SwinIR-S로 지연시간을 측정하고 HAT-S를 선택적으로 추가하는 편이 합리적이다.
- [Real-ESRGAN 논문](https://openaccess.thecvf.com/content/ICCV2021/papers/Wang_Real-ESRGAN_Training_Real-World_Blind_Super-Resolution_With_Pure_Synthetic_Data_ICCV_2021_paper.pdf)과 [공식 학습 문서](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/Training.md)는 고차 열화와 L1·perceptual·GAN 손실을 사용한다. [Blau–Michaeli의 perception–distortion 논문](https://openaccess.thecvf.com/content_cvpr_2018/papers/Blau_The_Perception-Distortion_Tradeoff_CVPR_2018_paper.pdf)은 낮은 왜곡과 높은 지각적 자연스러움 사이의 근본적 긴장을 설명한다. 따라서 현재의 **합성 축소 Public Square 한 장**에서 Real-ESRGAN의 PSNR이 EDSR보다 낮은 것은 이상 현상이라기보다 학습 목표·열화 가정의 차이와 부합한다. 이것만으로 실제 사진 복원 성능이 낮다고 결론 내릴 수 없다.

**Inferences / prioritized upgrades (incremental effort, compute).** (1) 평가 프로토콜·데이터 확대: 낮음, CPU 중심; 현재 점수 해석의 가장 큰 불확실성을 줄인다. (2) 공식 SwinIR-S classical ×4 추가: 중간, MPS 추론; PSNR 지향 모델을 EDSR와 공정하게 비교한다. (3) SwinIR real-world 추가와 RealSR 별도 평가: 중간, MPS 추론 및 데이터 관리; 실제 열화 일반화를 본다. (4) HAT-S: 중상, 추론 메모리·설치 부담 증가; 모델 비교가 충분히 안정된 후 진행한다. (5) 소량 이미지에서 HAT/Real-ESRGAN 재학습: 매우 높음, 현 데이터로는 과적합 우려가 커서 권하지 않는다.

**Gaps.** Apple Silicon MPS의 실제 속도·메모리 사용량은 기기/이미지 크기/타일 크기에 좌우되므로 로컬에서 측정해야 한다. 각 모델의 코드 라이선스와 **가중치 및 학습 데이터 재배포 권리**는 별도로 확인해야 한다.

## 2. 어떤 데이터로 저조도·잡음·초해상도를 검증할까?

**Takeaway.** 하나의 통합 점수로 합치지 말고 열화 유형별로 분리한다. 각 데이터의 원본 RGB에서 고정된 회색조 변환을 일괄 적용하고, 원본 이미지/장면 단위로 학습·검증·시험을 나눈다.

**Cited findings**

| 목적 | 근거가 있는 데이터와 용도 | 회색조·권리 메모 |
|---|---|---|
| 합성 ×4 SR | [DIV2K 공식 페이지](https://data.vision.ee.ethz.ch/cvl/DIV2K/)는 800 train/100 validation의 HR·LR 쌍과 ×2/×3/×4 축소를 제공한다. [SwinIR 공식 저장소](https://github.com/JingyunLiang/SwinIR)는 Set5/Set14/BSD100/Urban100/Manga109를 전형적인 classical SR 시험세트로 명시한다. | DIV2K는 RGB이므로 회색조 변환을 HR/LR에 일관 적용. **학술 연구 전용**, 이미지 저작권은 원소유자에게 있음. |
| 실제 카메라 SR | [RealSR 논문](https://arxiv.org/abs/1904.00523) 및 [공식 저장소](https://github.com/csjcai/RealSR)는 카메라 초점거리 변화를 이용한 실측 LR–HR 쌍을 제공한다. [NTIRE 2019 보고서](https://openaccess.thecvf.com/content_CVPRW_2019/papers/NTIRE/Cai_NTIRE_2019_Challenge_on_Real_Image_Super-Resolution_Methods_and_Results_CVPRW_2019_paper.pdf)는 bicubic 합성 자료에서 학습한 모델이 실제 열화에 일반화하기 어렵다고 보고한다. | RGB→회색조 후 사용 가능하나 변환 전 쌍의 정렬/크롭을 유지. 공식 저장소에서 명시적인 데이터 재배포 라이선스를 확인하지 못했으므로 원본 데이터 자체는 제출물에 포함하지 않는 편이 안전함. |
| 저조도 향상 | [LOL 원 논문](https://www.icst.pku.edu.cn/struct/Pub%20Files/2018/chen_bmvc18.pdf)은 실측 저조도/정상 조명 500쌍을 제시한다. 저자 측 [LOL/LOL-v2 링크](https://github.com/flyywh/CVPR-2020-Semi-Low-Light)는 LOL-v2 확장 데이터도 제공한다. | 원래 RGB와 색상 변화가 중요한 자료다. 회색조 변환 시 색 복원 평가는 제거되므로 **휘도 복원 실험**으로 명확히 이름 붙일 것. LOL-v1과 LOL-v2 사이 중복 가능성을 검증해 교차 데이터셋 독립성 주장에 주의. 데이터 라이선스는 원저자 링크에서 별도 확인 필요. |
| 실측 잡음 제거 | [SIDD 공식 사이트](https://abdokamel.github.io/sidd/)는 스마트폰 5종의 실제 잡음/GT 자료와 MIT 라이선스를 제공한다. [DND 공식 benchmark](https://noise.visinf.tu-darmstadt.de/benchmark/)는 50개 사진의 1,000개 crop 시험을 운영하며 [비상업적 사용 조건](https://noise.visinf.tu-darmstadt.de/license/)을 명시한다. | sRGB에서 회색조 변환 가능하나 raw 센서 노이즈 분포를 보존하지 못한다. DND는 benchmark 절차와 접근 조건 준수. |
| 합성 회색조 잡음 | [SwinIR 공식 저장소](https://github.com/JingyunLiang/SwinIR)는 grayscale denoising 테스트로 Set12/BSD68/Urban100을 명시하고, BSD68/BSD100을 학습에서 제외했다고 기록한다. | 현재 8-bit grayscale 파이프라인과 가장 직접적으로 맞는 입문 벤치마크. 잡음 수준 σ=15/25/50 등은 평가 설정으로 고정·공개할 것. |

**Inferences.** 최소 평가 묶음은 (a) DIV2K 검증 일부 또는 표준 SR 세트에서 bicubic ×4, (b) RealSR의 공개 테스트쌍에서 실제 SR, (c) LOL-v1 또는 v2의 공식 테스트쌍에서 저조도, (d) BSD68 고정 seed의 합성 잡음이다. SIDD/DND는 실측 잡음 영역의 확장이다. 과제 규모에 맞춰 각 트랙은 10–30장만 우선 돌리되 **사전 고정한 목록**을 전부 보고하고 이미지별 점수/평균/분산을 함께 보관한다. 이 10–30장은 공식 벤치마크 전체 결과로 호칭하면 안 된다.

**Gaps.** LOL/RealSR 데이터 사용 조건은 다운로드 전 원 배포처에서 다시 확인할 것. 서로 다른 벤치마크의 이미지 분포와 크기가 달라 점수 자체를 직접 평균해 모델 순위를 매기면 안 된다.

## 3. 어떤 지표와 프로토콜이 공정한가?

**Takeaway.** 참조 영상이 있는 경우 **PSNR/SSIM + LPIPS**를 같은 정렬·크롭·색공간에서 계산하고, 참조 없는 실제 사진에는 NIQE와 블라인드 인간 검토를 보조로 쓴다. 속도는 동일 장치·입력 크기·warm-up·동기화 조건으로 별도 보고한다.

**Cited findings**

- [LPIPS 원 논문/공식 구현](https://github.com/richzhang/PerceptualSimilarity)은 쌍으로 정렬된 영상의 지각적 거리를 측정하며, 공식 입력은 **N×3×H×W RGB, 값 범위 −1~1**이고 낮을수록 가깝다. 회색조는 3채널 복제로 넣을 수 있지만 이는 RGB로 학습된 지표의 우회적 적용이며 회색조 인간 선호와의 검증은 별개다.
- [NIQE 원 논문](https://live.ece.utexas.edu/research/quality/niqe_spl.pdf)은 자연 장면 통계 기반 **무참조** 화질 지표다. GT 충실도를 측정하지 않으므로 GAN이 만든 허구적 디테일을 검사하는 충분조건이 아니다. [perception–distortion 논문](https://openaccess.thecvf.com/content_cvpr_2018/papers/Blau_The_Perception-Distortion_Tradeoff_CVPR_2018_paper.pdf)의 취지상 PSNR/SSIM과 지각 지표를 분리해서 보여주는 것이 적절하다.
- [SwinIR 공식 실험](https://github.com/JingyunLiang/SwinIR)은 classical/real-world SR와 grayscale/color denoising의 훈련·시험 자료를 분리한다. 이처럼 열화 방식 및 채널 프로토콜을 먼저 정해야 모델 간 비교가 해석 가능하다.

**Inferences / executable protocol.** ① 데이터 파일 목록/해시, HR→LR 축소 커널, x4 배율, 픽셀 범위(0–255 또는 0–1), RGB→Y 또는 회색조 변환식, border shave(예: ×4에서 4픽셀), 정렬 규칙을 설정 파일로 고정한다. ② 같은 LR을 모든 모델에 공급하고 동일 출력 크기/색공간으로 평가한다. ③ PSNR/SSIM은 기준 영상과의 충실도, LPIPS는 쌍의 지각적 거리, NIQE는 참조 없는 자연스러움으로 각각 표기한다. ④ 매 이미지 결과·평균·표준편차/부트스트랩 CI를 저장하고 모범 사진만 선별하지 않는다. ⑤ 속도는 모델 로드 제외, warm-up 이후 반복, MPS 동기화 포함, 512×512 등의 고정 입력 및 원본 크기별 결과를 모두 보고한다. ⑥ Public Square/skimage 내장 사진은 개발 sanity check로 유지하고, 외부 벤치마크를 실제 성능 주장에 사용한다.

**Leakage and selection risks.** 현재 2장 train·1장 val·1장 정량 benchmark는 장면에 민감한 예시 결과일 뿐 모집단 성능의 증거가 아니다. 사진의 crop/스케일/색변환 파생본이 train과 test에 동시에 들어가면 누출된다. 공개 사전학습 모델의 데이터(DIV2K/DF2K 등)를 해당 데이터에서 독립 일반화 검증으로 주장할 때도 훈련 중복 여부를 밝혀야 한다. 시험 세트에 맞춰 전처리·모델·설정·지표 가중치를 고르면 test overfitting이 생기므로 최종 설정 전 validation과 test를 분리한다.

**Gaps.** PSNR/SSIM의 회색조 vs Y 채널, border shave, MATLAB bicubic vs PIL/OpenCV 리사이즈 차이는 기존 모델 보고 수치와 비교하려면 정확한 구현을 맞춰야 한다. 논문 수치를 프로젝트 수치와 직접 대조하기 전에 동일 설정 재현이 필요하다.
