"""Single-mode presentation demo for the chosen grayscale restoration route."""
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from restoration.io import ROOT, load_sample
from restoration.pipeline import restore

SIDE = 512
SICE_SCENE = ROOT / "data/generated/SICE/test/samples/sample_49"
SICE_READY = all((SICE_SCENE / name).is_file() for name in ("low1.jpg", "label.jpg"))


def resize_gray(image: Image.Image, size: tuple[int, int] | None = None) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("L")
    if size is None:
        w, h = image.size
        ratio = min(1.0, SIDE / max(w, h))
        size = max(1, round(w * ratio)), max(1, round(h * ratio))
    return np.asarray(image.resize(size, Image.Resampling.BICUBIC), dtype=np.uint8)


@st.cache_data(show_spinner=False)
def paired_example() -> tuple[np.ndarray, np.ndarray]:
    with Image.open(SICE_SCENE / "label.jpg") as file:
        label = resize_gray(file)
    size = label.shape[1], label.shape[0]
    with Image.open(SICE_SCENE / "low1.jpg") as file:
        low = resize_gray(file, size)
    return low, label


def built_in_example(dark: bool) -> tuple[np.ndarray, np.ndarray]:
    normal = load_sample("Lena")
    if not dark:
        return normal, normal
    degraded = np.uint8(np.clip(np.rint(.75 * (normal / 255.0) ** 2 * 255), 0, 255))
    return degraded, normal


def read_upload(upload) -> np.ndarray:
    suffix = Path(upload.name).suffix.lower()
    if suffix == ".raw":
        width = int(st.session_state.raw_width)
        height = int(st.session_state.raw_height)
        values = np.frombuffer(upload.getvalue(), dtype=np.uint8)
        if values.size != width * height:
            raise ValueError(f"RAW 파일은 {width}×{height}={width*height:,}바이트여야 합니다. 실제 크기: {values.size:,}바이트")
        image = Image.fromarray(values.reshape(height, width))
    else:
        image = Image.open(BytesIO(upload.getvalue()))
    return resize_gray(image)


st.set_page_config(page_title="AI 영상 복원 · 발표 시연", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container {max-width: 1050px; padding-top: 2rem;}
h1,h2,h3,p,li,div[data-testid="stMetricLabel"] {font-family: 'Apple SD Gothic Neo','Malgun Gothic',sans-serif;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stToolbar"] {display:none;}
</style>""", unsafe_allow_html=True)
st.title("AI 영상 복원 · 발표 시연")
st.subheader("최종 선택: 고확신 자동 복원")
st.write("진단 CNN의 저조도 점수가 **95% 이상**일 때만 Retinexformer 복원을 적용합니다. 그 밖에는 원래 밝기를 유지하고 필요한 잡음 처리만 합니다.")

summary = json.loads((ROOT / "results/sice_eval_summary.json").read_text())
lol = json.loads((ROOT / "results/lolv2_real_eval_summary.json").read_text())
one, two, three = st.columns(3)
one.metric("LOL-v2 저조도 PSNR", f"{lol['results']['confidence auto']['psnr_db']:.2f} dB",
           f"기존 융합 대비 +{lol['results']['confidence auto']['psnr_db']-lol['results']['current fusion']['psnr_db']:.2f} dB")
two.metric("SICE 저조도 PSNR", f"{summary['results']['enhance_low1']['confidence auto']['psnr_db']:.2f} dB",
           f"기존 자동 대비 +{summary['results']['enhance_low1']['confidence auto']['psnr_db']-summary['results']['enhance_low1']['recommended auto']['psnr_db']:.2f} dB")
three.metric("SICE 정상 입력 변화", f"{summary['results']['preserve_label']['confidence auto']['mae']:.2f}/255",
             f"{summary['results']['preserve_label']['confidence auto']['mae']-summary['results']['preserve_label']['recommended auto']['mae']:+.2f}/255",
             delta_color="inverse")
st.caption("8비트 회색조 탐색 평가입니다. LOL-v2 100쌍과 SICE 47장면의 결과를 보고 모드를 다듬었으므로 새 촬영 자료에서 재확인이 필요합니다.")

st.divider()
st.header("한 번에 시연하기")
if SICE_READY:
    options = ["실제 저조도 사진", "같은 장면의 정상 사진", "직접 업로드"]
else:
    options = ["합성 저조도 예제", "원본 보존 예제", "직접 업로드"]
source = st.radio("입력 영상", options, horizontal=True)
upload = None
if source == "직접 업로드":
    upload = st.file_uploader("PNG · JPG · RAW 파일", type=["png", "jpg", "jpeg", "raw"])
    if upload and Path(upload.name).suffix.lower() == ".raw":
        a, b = st.columns(2)
        a.number_input("RAW 너비", min_value=2, value=512, key="raw_width")
        b.number_input("RAW 높이", min_value=2, value=512, key="raw_height")
    if upload is None:
        st.info("영상을 업로드하면 동일한 최종 모드로 처리합니다.")
        st.stop()

try:
    if source == "직접 업로드":
        image, target = read_upload(upload), None
    elif SICE_READY:
        low, normal = paired_example()
        image, target = (low, normal) if source == "실제 저조도 사진" else (normal, normal)
    else:
        image, target = built_in_example(source == "합성 저조도 예제")
except (OSError, ValueError) as exc:
    st.error(f"입력을 읽지 못했습니다: {exc}")
    st.stop()

st.caption(f"시연 입력: {image.shape[1]}×{image.shape[0]}픽셀 · 처리 속도를 위해 긴 변 최대 {SIDE}픽셀")
if st.button("최종 모드로 복원", type="primary", width="stretch"):
    try:
        with st.spinner("저조도 판별과 복원 중입니다..."):
            result = restore(image, mode="confidence", preservation_strength=1.0)
    except Exception as exc:
        st.error(f"복원 실패: {exc}")
        st.stop()

    st.subheader("처리 결과")
    if any("Retinexformer" in step for step in result.steps):
        st.success("저조도를 고확신으로 판별해 복원했습니다.")
    elif result.steps:
        st.info("저조도 보정을 건너뛰고 잡음만 처리했습니다.")
    else:
        st.info("저조도 보정을 건너뛰고 원본을 유지했습니다.")
    before, after = st.columns(2)
    before.image(image, caption="입력", clamp=True, width="stretch")
    after.image(result.image, caption="최종 모드 결과", clamp=True, width="stretch")
    a, b, c = st.columns(3)
    a.metric("저조도 진단값", f"{result.diagnosis['lowlight_probability']:.1%}")
    b.metric("처리 시간", f"{result.timing_seconds['total']:.2f}초")
    c.metric("평균 밝기 변화", f"{result.image.mean()-image.mean():+.1f}/255")
    if target is not None:
        if np.array_equal(image, target):
            st.metric("정상 입력 변화 MAE", f"{np.abs(result.image.astype(np.float32)-target).mean():.2f}/255")
        else:
            p0 = float(peak_signal_noise_ratio(target, image, data_range=255))
            p1 = float(peak_signal_noise_ratio(target, result.image, data_range=255))
            s0 = float(structural_similarity(target, image, data_range=255))
            s1 = float(structural_similarity(target, result.image, data_range=255))
            left, right = st.columns(2)
            left.metric("이 장면 PSNR", f"{p1:.2f} dB", f"{p1-p0:+.2f} dB")
            right.metric("이 장면 SSIM", f"{s1:.3f}", f"{s1-s0:+.3f}")
    buffer = BytesIO()
    Image.fromarray(result.image).save(buffer, format="PNG")
    st.download_button("결과 PNG 저장", buffer.getvalue(), "restored_presentation.png", "image/png")

with st.expander("선택 근거와 해석 범위"):
    st.write("기존 자동 경로보다 실제 저조도 복원이 좋아졌고, 정상 노출 사진의 불필요한 변화는 줄었습니다. "
             "SICE에서는 저조도 47장면 중 17장면이 95% 기준에 못 미쳐 밝기 보정을 받지 않았습니다. "
             "따라서 이 모드는 저조도 복원과 원본 보존을 함께 고려한 발표용 선택이며 모든 사진에서 최고의 화질을 보장하지 않습니다.")
