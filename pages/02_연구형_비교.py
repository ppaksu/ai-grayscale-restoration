"""Interactive scene-level evidence for literature-inspired experiments."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
st.set_page_config(page_title="연구형 비교 · AI 영상 복원", layout="wide")
st.title("연구형 모델 비교")
st.caption("같은 영상·같은 손상에서 비교한 결과입니다. 첫 20장 BSD68 중앙 크롭과 별도 합성 장면 시험은 공식 전체 벤치마크 점수가 아닙니다.")

bsd_path = RESULTS / "bsd68_eval.csv"
pilot_path = RESULTS / "research_eval.csv"
if not bsd_path.exists() or not pilot_path.exists():
    st.info("README의 연구형 평가 명령을 실행하면 비교 결과가 표시됩니다.")
    st.stop()

bsd = pd.read_csv(bsd_path)
pilot = pd.read_csv(pilot_path)
tab1, tab2, tab3, tab4, tab5 = st.tabs(["외부 잡음 시험", "복합 손상과 보존", "4배 확대", "실제 저조도", "다른 촬영 자료"])

with tab1:
    st.subheader("BSD68 첫 20장 · 중앙 192×192 · Gaussian 잡음")
    sigma = st.select_slider("잡음 σ", options=sorted(bsd.sigma.dropna().unique()), value=25)
    frame = bsd[bsd.sigma == sigma]
    means = frame.groupby("method", as_index=False)[["psnr_db", "ssim", "seconds"]].mean()
    means["측정 수"] = frame.groupby("method").size().reindex(means.method).to_numpy()
    st.dataframe(means.sort_values("psnr_db", ascending=False).round(4), hide_index=True, width="stretch")
    fig = px.box(frame, x="method", y="psnr_db", points="all", color="method",
                 labels={"psnr_db": "장면별 PSNR (dB)", "method": "방법"})
    fig.update_layout(showlegend=False, height=440)
    st.plotly_chart(fig, width="stretch")
    joined = frame[frame.method.isin(["current recommended", "DRUNet estimated"])].pivot_table(
        index="scene", columns="method", values="psnr_db")
    diff = (joined["DRUNet estimated"] - joined["current recommended"]).dropna()
    if len(diff):
        rng = np.random.default_rng(20261211)
        boot = rng.choice(diff.to_numpy(), size=(5000, len(diff)), replace=True).mean(axis=1)
        a, b, c = st.columns(3)
        a.metric("DRUNet 추정 σ − 기존 추천", f"{diff.mean():+.2f} dB")
        b.metric("이긴 영상", f"{int((diff > 0).sum())}/{len(diff)}")
        c.metric("장면 재표본 95% 구간", f"{np.percentile(boot, 2.5):+.2f} ~ {np.percentile(boot, 97.5):+.2f} dB")
    st.caption("oracle은 합성 시 사용한 실제 σ를 입력합니다. 추정 σ 경로는 정답 없이 작동합니다. 시간은 가중치 적재를 제외하고 MPS 작업 완료까지 측정했습니다.")

with tab2:
    st.subheader("장면 분리 합성 시험")
    scenario = st.selectbox("손상", ["lowlight", "mixed", "identity", "identity_dark"],
                            format_func=lambda x: {"lowlight": "저조도", "mixed": "저조도 + 잡음",
                                                   "identity": "정상 입력 보존", "identity_dark": "원래 어두운 Moon 보존"}[x])
    frame = pilot[pilot.scenario == scenario]
    means = frame.groupby("method", as_index=False)[["psnr_db", "ssim", "mae", "brightness_error", "seconds"]].mean()
    st.dataframe(means.round(4), hide_index=True, width="stretch")
    fig = px.bar(frame, x="scene", y="mae", color="method", barmode="group",
                 labels={"mae": "정답 대비 평균 절댓값 오차 (0~255)", "scene": "시험 영상"})
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")
    st.warning("공동 복원기는 학습 장면과 다른 자연스러운 어둠을 자동으로 구별하지 못했습니다. 과한 밝기 보정 사례가 있어 기본 추천 경로에 넣지 않았습니다.")
    example = RESULTS / "research_joint_example.png"
    if example.exists():
        st.image(str(example), caption="정답 · 복합 손상 · 순차 융합 · 연구형 공동 복원 (한 장면 예시)")

with tab3:
    st.subheader("합성 bicubic ×4 시험")
    st.caption("Pillow bicubic 안티앨리어싱으로 만든 동일한 48×48 입력을 192×192로 복원합니다. EDSR와 SwinIR-S에는 회색조를 RGB 3채널로 복제해 입력했습니다.")
    sr = pilot[pilot.scenario == "sr_bicubic_x4"]
    means = sr.groupby("method", as_index=False)[["psnr_db", "ssim", "mae", "seconds"]].mean()
    st.dataframe(means.sort_values("psnr_db", ascending=False).round(4), hide_index=True, width="stretch")
    fig = px.line(sr, x="scene", y="psnr_db", color="method", markers=True,
                  labels={"psnr_db": "PSNR (dB)", "scene": "시험 영상"})
    fig.update_layout(height=430)
    st.plotly_chart(fig, width="stretch")
    st.caption("이 합성 조건은 실제 촬영 초해상도 자료를 대체하지 않습니다. Real-ESRGAN은 지각 품질 목적이 달라 이 PSNR 순위에 섞지 않았습니다.")

with tab4:
    real_path = RESULTS / "lolv2_real_eval.csv"
    if not real_path.exists():
        st.info("LOL-v2 Real 학습과 독립 시험을 마치면 결과가 표시됩니다.")
    else:
        real = pd.read_csv(real_path)
        st.subheader("LOL-v2 Real · 독립 시험 100쌍")
        st.caption("원본 RGB를 8비트 회색조로 변환한 과제 전용 결과입니다. 같은 정답 사진의 여러 노출 입력은 장면 그룹으로 묶었습니다. 공식 RGB 점수와 비교할 수 없습니다.")
        pair_means = real.groupby("method", as_index=False)[["psnr_db", "ssim", "mae", "seconds"]].mean()
        group_means = real.groupby(["scene_group", "method"], as_index=False).psnr_db.mean()
        scene_means = group_means.groupby("method").psnr_db.mean().rename("장면 평균 PSNR")
        pair_means["장면 평균 PSNR"] = pair_means.method.map(scene_means)
        st.dataframe(pair_means.sort_values("장면 평균 PSNR", ascending=False).round(4), hide_index=True, width="stretch")
        pivot = group_means.pivot(index="scene_group", columns="method", values="psnr_db")
        if {"real fine-tuned", "synthetic joint"}.issubset(pivot.columns):
            delta = (pivot["real fine-tuned"] - pivot["synthetic joint"]).dropna()
            st.metric("실제 학습 − 합성 학습 · 장면 평균", f"{delta.mean():+.2f} dB",
                      f"{int((delta > 0).sum())}/{len(delta)}장면 우세")
            fig = px.histogram(delta.rename("PSNR 차이").reset_index(), x="PSNR 차이", nbins=20,
                               labels={"PSNR 차이": "장면별 실제 학습 − 합성 학습 (dB)"})
            fig.update_layout(height=390)
            st.plotly_chart(fig, width="stretch")
        if {"Retinexformer gray-adapted", "synthetic joint"}.issubset(pivot.columns):
            delta = (pivot["Retinexformer gray-adapted"] - pivot["synthetic joint"]).dropna()
            st.metric("Retinexformer − 합성 학습 · 장면 평균", f"{delta.mean():+.2f} dB",
                      f"{int((delta > 0).sum())}/{len(delta)}장면 우세")
        st.warning("실제 데이터 미세조정은 독립 시험 PSNR을 높이지 못했습니다. Retinexformer도 이미 적절하게 어두운 사진을 크게 바꿀 수 있으므로 자동 추천에는 넣지 않았습니다.")
        example = RESULTS / "lolv2_real_example.png"
        if example.exists():
            st.image(str(example), caption="정답 · 저조도 · 기존 융합 · 합성 학습 · 실제 미세조정 · Retinexformer (고정 첫 시험 장면)")
        identity_path = RESULTS / "real_identity_eval.csv"
        if identity_path.exists():
            st.subheader("정상 입력을 강제로 복원했을 때의 변화")
            st.dataframe(pd.read_csv(identity_path).round(2), hide_index=True, width="stretch")
            st.caption("제공 예제와 skimage 예제 다섯 장의 왼쪽 위 192×192 패치입니다. 정답 복원 점수가 아니라 원본 훼손 정도입니다.")

with tab5:
    sice_path = RESULTS / "sice_eval.csv"
    if not sice_path.exists():
        st.info("SICE 시험 자료를 내려받고 평가하면 교차 데이터셋 결과가 표시됩니다.")
    else:
        sice = pd.read_csv(sice_path)
        st.subheader("SICE · 다른 촬영 자료 47장면")
        st.caption("고정된 low1 노출과 정답을 512픽셀 긴 변으로 축소해 8비트 회색조로 비교했습니다. 공식 SICE RGB 점수가 아닙니다.")
        enhanced = sice[sice.task == "enhance_low1"]
        means = enhanced.groupby("method", as_index=False)[["psnr_db", "ssim", "mae", "seconds"]].mean()
        st.dataframe(means.sort_values("psnr_db", ascending=False).round(4), hide_index=True, width="stretch")
        paired = enhanced.pivot(index="scene", columns="method", values="psnr_db")
        delta = (paired["Retinexformer manual"] - paired["synthetic joint manual"]).dropna()
        rng = np.random.default_rng(20261212)
        boot = rng.choice(delta.to_numpy(), size=(5000, len(delta)), replace=True).mean(axis=1)
        a, b, c = st.columns(3)
        a.metric("Retinexformer − 공동 복원", f"{delta.mean():+.2f} dB")
        b.metric("우세한 장면", f"{int((delta > 0).sum())}/{len(delta)}")
        c.metric("장면 재표본 95% 구간", f"{np.percentile(boot, 2.5):+.2f} ~ {np.percentile(boot, 97.5):+.2f} dB")
        if {"confidence auto", "recommended auto"}.issubset(paired.columns):
            gain = (paired["confidence auto"] - paired["recommended auto"]).dropna()
            st.metric("고확신 자동 선택 − 기존 추천", f"{gain.mean():+.2f} dB",
                      f"{int((gain > 0).sum())}/{len(gain)}장면 우세")
        st.subheader("정상 노출 정답을 그대로 입력한 보존 시험")
        identity = sice[sice.task == "preserve_label"]
        preservation = identity.groupby("method", as_index=False)[["mae", "ssim", "brightness_error"]].mean()
        st.dataframe(preservation.sort_values("mae").round(4), hide_index=True, width="stretch")
        st.caption("수동 저조도 모델은 정상 입력에서도 큰 변화를 만들 수 있습니다. 기존 자동 추천은 47장면 중 한 장면에서 큰 밝기 오판이 있었습니다. 고확신 경로는 저조도 보정을 95% 이상으로 제한한 탐색적 실험입니다.")
        strength_path = RESULTS / "sice_strength_eval.csv"
        if strength_path.exists():
            strength = pd.read_csv(strength_path)
            curve = strength.groupby(["task", "strength"], as_index=False)[["psnr_db", "mae"]].mean()
            st.subheader("Retinexformer 적용 강도")
            left, right = st.columns(2)
            with left:
                fig = px.line(curve[curve.task == "enhance_low1"], x="strength", y="psnr_db", markers=True,
                              labels={"strength": "적용 강도", "psnr_db": "저조도 복원 PSNR (dB)"})
                st.plotly_chart(fig, width="stretch")
            with right:
                fig = px.line(curve[curve.task == "preserve_label"], x="strength", y="mae", markers=True,
                              labels={"strength": "적용 강도", "mae": "정상 입력 변화 MAE (0~255)"})
                st.plotly_chart(fig, width="stretch")
            st.caption("강도를 낮추면 이 자료에서는 정상 입력 변화가 줄지만 저조도 복원 PSNR도 떨어집니다. 강도는 사용자가 원본 분위기에 맞게 선택합니다.")

st.download_button("외부 잡음 CSV", bsd_path.read_bytes(), "bsd68_eval.csv", "text/csv")
st.download_button("장면 분리 시험 CSV", pilot_path.read_bytes(), "research_eval.csv", "text/csv")
