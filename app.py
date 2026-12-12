"""Streamlit demonstration for grayscale image restoration."""
from __future__ import annotations
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
import pyiqa
import streamlit as st
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from restoration.classical import bilateral, clahe, gamma_brighten, histogram_specification, mean_filter, unsharp
from restoration.io import SAMPLES, load_sample, load_raw
from restoration.pipeline import restore

st.set_page_config(page_title="AI 영상 복원 실험실", layout="wide")
st.title("AI 영상 복원 실험실")
st.caption("기존 C 영상처리 과제와 AI 진단·복원 결과를 나란히 비교합니다. 8비트 흑백 영상 기준입니다.")

@st.cache_resource
def niqe_metric():
    return pyiqa.create_metric("niqe", device="cpu")

with st.sidebar:
    st.header("입력")
    source = st.selectbox("예제 영상", ["직접 업로드", *SAMPLES])
    upload = None
    if source == "직접 업로드":
        upload = st.file_uploader("PNG·JPG·RAW", type=["png", "jpg", "jpeg", "raw"])
        if upload and Path(upload.name).suffix.lower() == ".raw":
            raw_w = st.number_input("RAW 너비", min_value=2, value=512)
            raw_h = st.number_input("RAW 높이", min_value=2, value=512)
    else:
        synthetic = st.selectbox("예제에 손상 추가",["없음","저조도","노이즈","둘 다"],index=0)
        if synthetic in {"저조도","둘 다"}:
            exposure = st.slider("어두워지는 정도",1.2,3.0,2.0,step=.1)
        if synthetic in {"노이즈","둘 다"}:
            noise_sigma = st.slider("잡음 표준편차",5,40,25)
    st.header("실험 조건")
    mode = st.radio("처리 모드", ["recommended", "confidence", "joint", "retinexformer", "drunet", "restormer", "ultra", "adaptive", "quality", "fast"],
                    format_func=lambda x: {"recommended":"추천 · 손상 조합에 따라 자동 선택",
                                           "confidence":"실험형 · 저조도 고확신 자동 선택",
                                           "joint":"연구형 · 저조도·잡음 공동 복원",
                                           "retinexformer":"실사진 비교 · Retinexformer",
                                           "drunet":"비교 · DRUNet 잡음 제거",
                                           "restormer":"비교 · Restormer 잡음 제거",
                                           "ultra":"고화질 · DnCNN + BM3D (느림)",
                                           "adaptive":"실험형 · 두 작업 모두 오차 보정",
                                           "quality":"기존 융합 · 비교용", "fast":"속도 우선 · 사전학습 모델"}[x])
    selection = st.radio("복원 항목", ["자동 진단", "저조도", "노이즈", "저조도 + 노이즈", "복원 없이 선명화/확대"])
    if mode == "joint":
        preservation_strength = st.slider("공동 복원 강도 · 원본 유지 ↔ 가시성", 0.0, 1.5, 1.0, .1)
    elif mode in {"retinexformer", "confidence"}:
        preservation_strength = st.slider("Retinexformer 적용 강도 · 0은 원본", 0.0, 1.0, 1.0, .1)
        if mode == "retinexformer":
            st.caption("직접 선택한 모드는 자동 진단 결과와 관계없이 저조도 복원을 적용합니다. 원래 어두운 분위기는 강도를 낮춰 유지할 수 있습니다.")
        else:
            st.caption("저조도 확률이 95% 이상일 때만 Retinexformer를 씁니다. 그 밖에는 저조도 보정을 건너뛰고 필요한 잡음 처리만 합니다. 확률은 보정된 신뢰도가 아닙니다.")
    else:
        preservation_strength = 1.0
    sharpen = st.checkbox("선명화 추가")
    upscale = st.selectbox("4배 확대", ["없음", "EDSR", "SwinIR-S", "Real-ESRGAN"])
    reference = st.file_uploader("정답 영상 (선택, PSNR/SSIM 계산)", type=["png", "jpg", "jpeg"], key="ground_truth")

if source == "직접 업로드" and upload is None:
    st.info("예제 영상을 선택하거나 영상을 업로드하세요.")
    st.stop()

try:
    if source == "직접 업로드":
        if Path(upload.name).suffix.lower() == ".raw":
            data = np.frombuffer(upload.getvalue(), dtype=np.uint8)
            if data.size != raw_w * raw_h:
                raise ValueError(f"RAW 파일 크기 {data.size:,}바이트와 지정한 {raw_w}×{raw_h}가 일치하지 않습니다.")
            image = data.reshape(raw_h, raw_w).copy()
        else:
            image = np.asarray(Image.open(BytesIO(upload.getvalue())).convert("L"), dtype=np.uint8)
    else:
        image = load_sample(source)
except Exception as exc:
    st.error(f"영상을 읽지 못했습니다: {exc}")
    st.stop()

clean_reference=None
if source != "직접 업로드" and synthetic != "없음":
    clean_reference=image.copy()
    if synthetic in {"저조도","둘 다"}:
        image=np.uint8(np.clip(np.rint((image/255.0)**exposure*.75*255),0,255))
    if synthetic in {"노이즈","둘 다"}:
        rng=np.random.default_rng(20261211)
        image=np.uint8(np.clip(np.rint(image.astype(np.float32)+rng.normal(0,noise_sigma,image.shape)),0,255))

h, w = image.shape
st.write(f"입력 크기: **{w:,} × {h:,}**")
if image.size > 1_500_000:
    st.info("큰 영상은 복원 영역을 선택합니다. 전체 영상 처리는 메모리와 실행 시간이 많이 필요합니다.")
roi = st.checkbox("영역 선택", value=image.size>1_500_000 or upscale!="없음" or mode=="ultra")
if roi:
    max_side = min(512 if mode=="ultra" else 1024, w, h)
    side = max_side if max_side<=64 else st.slider("정사각형 영역 크기",64,max_side,min(512,max_side),step=1)
    x = 0 if w==side else st.slider("시작 X",0,w-side,(w-side)//2)
    y = 0 if h==side else st.slider("시작 Y",0,h-side,(h-side)//2)
    image = image[y:y+side, x:x+side].copy()
    if clean_reference is not None:
        clean_reference=clean_reference[y:y+side,x:x+side].copy()
elif image.size > 1_500_000:
    st.error("1.5백만 픽셀을 초과합니다. 영역 선택을 켜 주세요.")
    st.stop()

lowlight = noise = None
if selection != "자동 진단":
    lowlight = selection in {"저조도", "저조도 + 노이즈"}
    noise = selection in {"노이즈", "저조도 + 노이즈"}

if st.button("복원 실행", type="primary"):
    try:
        with st.spinner("진단·복원 중입니다. 첫 실행은 모델을 불러오는 시간이 추가됩니다."):
            result = restore(image, mode, lowlight, noise, sharpen,
                             None if upscale=="없음" else upscale,
                             preservation_strength=preservation_strength)
    except Exception as exc:
        st.error(f"처리 실패: {exc}")
        st.stop()
    st.subheader("진단과 처리 결과")
    d = result.diagnosis
    a,b,c = st.columns(3)
    a.metric("저조도 확률", f"{d['lowlight_probability']:.1%}")
    b.metric("노이즈 확률", f"{d['noise_probability']:.1%}")
    c.metric("처리 시간", f"{result.timing_seconds['total']:.2f}초")
    if "estimated_noise_sigma" in d:
        st.metric("추정한 잡음 σ",f"{d['estimated_noise_sigma']:.1f} / 255")
    if min(result.image.shape) >= 192:
        with st.spinner("NIQE 계산 중"):
            niqe_x=torch.from_numpy(result.image.copy()).float()[None,None].repeat(1,3,1,1)/255
            with torch.inference_mode(): niqe_value=float(niqe_metric()(niqe_x).item())
        st.write(f"NIQE (정답 없이 측정, 낮을수록 좋음): **{niqe_value:.2f}**")
    st.write("처리 단계:", " → ".join(result.steps) if result.steps else "진단만 수행")
    if mode == "joint":
        st.info("공동 복원은 연구형입니다. 자연스럽게 어두운 장면도 밝힐 수 있습니다. 원래 분위기를 유지하려면 복원 강도를 낮추거나 0으로 설정하세요.")
    if mode == "retinexformer":
        st.info("Retinexformer는 실제 저조도 촬영 영상에서 비교한 모델입니다. 원래 어두운 장면도 크게 바꿀 수 있으므로 저조도 복원이 필요할 때 직접 선택해 주세요.")
    if mode == "confidence":
        st.info("고확신 자동 선택은 연구형입니다. 어두운 장면의 의미까지 판단하지는 못하므로 원본과 결과를 비교해 주세요.")
    if mode=="ultra" and "lowlight fusion" in result.steps and "DnCNN + BM3D" in result.steps:
        st.info("고화질 결합은 단독 잡음에서 검증했습니다. 저조도와 잡음이 함께 있는 경우 기본 추천 모드와 점수를 비교해 주세요.")
    col1,col2,col3 = st.columns(3)
    col1.image(image, caption="입력", clamp=True)
    classic = histogram_specification(image) if (lowlight or (lowlight is None and d['lowlight_probability']>=.5)) else mean_filter(image)
    col2.image(classic, caption="기존 과제 방식 (히스토그램 명세화 / 21×21 평균)", clamp=True)
    col3.image(result.image, caption="AI 복원", clamp=True)
    st.subheader("전후 비교")
    reveal=st.slider("복원 결과 표시 비율",0,100,50)
    before=cv2.resize(image,(result.image.shape[1],result.image.shape[0]),interpolation=cv2.INTER_CUBIC)
    split=int(result.image.shape[1]*reveal/100)
    comparison=before.copy();comparison[:,:split]=result.image[:,:split]
    st.image(comparison,caption="왼쪽: 복원 결과 · 오른쪽: 입력 (확대 시 bicubic 비교)",clamp=True)
    with st.expander("변화량 지도"):
        difference=cv2.absdiff(result.image,before)
        st.image(difference,caption=f"화소 절댓값 차이 · 평균 {difference.mean():.1f}/255",clamp=True)
    for kind, maps in result.weight_maps.items():
        st.subheader("공동 복원 게이트" if kind == "preservation_gate" else f"{kind} 융합 가중치")
        cols = st.columns(len(result.candidate_names[kind]))
        for i, name in enumerate(result.candidate_names[kind]):
            cols[i].image(np.uint8(np.rint(maps[i]*255)), caption=f"{name}: 평균 {maps[i].mean():.1%}", clamp=True)
        if kind in result.correction_maps:
            correction=result.correction_maps[kind]
            st.image(np.uint8(np.clip(np.rint((correction+.20)/.40*255),0,255)),
                     caption=f"학습된 오차 보정 지도 (회색=0, 평균 절댓값 {np.abs(correction).mean()*255:.1f} 밝기값)",
                     clamp=True)
    if reference or clean_reference is not None:
        gt = np.asarray(Image.open(BytesIO(reference.getvalue())).convert("L"), dtype=np.uint8) if reference else clean_reference
        if gt.shape == image.shape == result.image.shape:
            before_psnr=peak_signal_noise_ratio(gt,image,data_range=255)
            after_psnr=peak_signal_noise_ratio(gt,result.image,data_range=255)
            before_ssim=structural_similarity(gt,image,data_range=255)
            after_ssim=structural_similarity(gt,result.image,data_range=255)
            p1,p2=st.columns(2)
            p1.metric("PSNR",f"{after_psnr:.2f} dB",f"{after_psnr-before_psnr:+.2f} dB")
            p2.metric("SSIM",f"{after_ssim:.4f}",f"{after_ssim-before_ssim:+.4f}")
        else:
            st.warning("PSNR/SSIM은 정답 영상과 결과의 크기가 같을 때만 계산합니다. ROI 또는 4배 확대 설정을 확인하세요.")
    buffer=BytesIO(); Image.fromarray(result.image).save(buffer, format="PNG")
    st.download_button("결과 PNG 저장", buffer.getvalue(), "restored.png", "image/png")
    st.download_button("결과 RAW 저장", result.image.tobytes(), f"restored_{result.image.shape[1]}x{result.image.shape[0]}.raw")

with st.expander("이 앱에서 비교하는 방법"):
    st.write("기존 과제의 히스토그램 명세화, 평균필터, 언샤프, 4배 보간을 보존하고, "
             "진단 CNN·DnCNN·Zero-DCE·화소별 가중치 융합·EDSR·Real-ESRGAN을 추가했습니다. "
             "저조도 융합 후보는 입력/감마/CLAHE, 노이즈 융합 후보는 입력/양방향 필터/DnCNN입니다. "
             "개선형은 후보 가중합 뒤에 최대 ±51 밝기값의 학습된 보정을 더합니다. "
             "고화질 모드는 잡음 강도를 추정해 DnCNN과 BM3D 결과를 반반 결합하므로 느리지만 일부 영상에서 더 선명합니다. "
             "연구형 비교에는 DRUNet·Restormer·SwinIR-S와 별도 학습한 1채널 공동 복원기를 포함합니다. "
             "공동 복원기는 원래 어두운 영상에서 실패할 수 있어 직접 강도를 조절하도록 했습니다. "
             "확률과 가중치는 모델의 출력이며 품질 보증 점수가 아닙니다.")
