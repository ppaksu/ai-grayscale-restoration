# 시스템 구조

```mermaid
flowchart TB
    A[RAW / PNG / JPG] --> B[크기 검증 및 ROI]
    B --> C[진단 CNN]
    C --> X{추천 모드이며 둘 다 손상?}
    X -->|예| Y[기존 저조도 융합 → 기존 노이즈 융합]
    Y --> L
    X -->|아니오| D{저조도?}
    D -->|예| E{모드}
    E -->|빠름| F[Zero-DCE]
    E -->|추천·기존| G[입력·감마·CLAHE / 기존 융합 CNN]
    E -->|실험형| R[후보 융합 + 학습 오차 보정]
    E -->|직접 선택·고확신 자동| T[Retinexformer 회색조 적응]
    E -->|공동 복원| P[1채널 잔차 게이트 복원]
    D -->|아니오| H{노이즈?}
    F --> H
    G --> H
    R --> H
    T --> L
    P --> L
    H -->|예| I{모드}
    I -->|빠름| J[DnCNN]
    I -->|기존| K[입력·Bilateral·DnCNN / 기존 융합 CNN]
    I -->|추천·실험형| Q[후보 융합 + 학습 오차 보정]
    I -->|고화질| U[잡음 σ 추정 → DnCNN + BM3D 결합]
    I -->|연구형| V[DRUNet 또는 Restormer]
    H -->|아니오| L[선택적 Unsharp]
    J --> L
    K --> L
    Q --> L
    U --> L
    V --> L
    L --> M[선택적 EDSR / SwinIR-S / Real-ESRGAN ×4]
    M --> N[이미지·확률·가중치·시간·NIQE]
```

| 모듈 | 입력 | 출력 및 책임 |
|---|---|---|
| `restoration/io.py` | RAW 파일과 명시한 크기 또는 일반 영상 파일 | 정확한 바이트 수 확인, 2차원 `uint8` |
| `ai/models.py` | 영상 또는 후보 3장 | 진단 logits, 픽셀별 softmax 가중치, 개선형 제한 오차 보정, 공동 복원기 |
| `ai/pretrained.py` | 2차원 `uint8` | 사전학습 복원·확대, 회색조 Retinexformer 강도 0~1, 대형 영상 타일 처리 |
| `restoration/pipeline.py` | 영상, 모드, 수동 설정 | 처리 순서와 결과·가중치·시간 |
| `restoration/ultra.py` | 잡음 영상 | 고주파·DnCNN 잔차 기반 σ 추정, BM3D와 DnCNN 결합 |
| `evaluate.py` | 보류 영상과 고정 열화식 | 방법별 PSNR·SSIM·NIQE·시간 CSV |
| `app.py` | 사용자 입력 | 비교 가능한 웹 인터페이스 |
| `pages/01_성능_대시보드.py` | 저장된 CSV·그림 | 대화형 성능 그래프와 원시 수치 탐색 |
| `pages/02_연구형_비교.py` | 외부 시험 CSV·그림 | BSD68·LOL-v2·SICE 장면별 비교와 원본 보존 시험 |

융합 가중치는 후보마다 동일한 위치의 세 픽셀에 대해 합이 1입니다. 기존 융합의 출력은 순수 가중합이고, 개선형은 최대 ±0.20의 학습된 보정을 더합니다. 가중치 지도와 보정 지도를 UI에서 모두 볼 수 있습니다. 기본 추천 모드는 저조도만 있으면 기존 융합, 노이즈만 있으면 개선형을 사용합니다. 두 손상이 겹치면 기존 융합 순서로 전환합니다. 별도의 고확신 실험 모드는 검증 자료에서 선택한 진단 확률 0.95 이상에서만 Retinexformer를 적용하고, 그 밖에는 저조도 보정을 건너뜁니다. Retinexformer와 공동 복원기는 저조도·잡음 공동 출력을 만들기 때문에 같은 요청에서 뒤에 노이즈 단계를 중복 적용하지 않습니다.
