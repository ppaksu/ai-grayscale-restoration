"""Interactive evidence dashboard for the project presentation."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
st.set_page_config(page_title="성능 대시보드 · AI 영상 복원",layout="wide")
st.title("성능 대시보드")
st.caption("측정한 결과를 그대로 보여줍니다. 합성 손상·소규모 영상의 결과이며 실제 촬영 영상 성능을 보장하지 않습니다.")

benchmark=pd.read_csv(RESULTS/"benchmark.csv")
stress=pd.read_csv(RESULTS/"stress.csv")
holdout=pd.read_csv(RESULTS/"holdout.csv")
ultra_path=RESULTS/"ultra.csv"
ultra=pd.read_csv(ultra_path) if ultra_path.exists() else None

def value(task,method,field="psnr_db"):
    return float(benchmark.loc[(benchmark.scenario==task)&(benchmark.method==method),field].mean())

denoise_gain=value("noise","Ultra 50/50")-value("noise","DnCNN")
sr_gain=value("upscale","EDSR")-value("upscale","C bilinear")
lowlight_gain=value("lowlight","gamma")-value("lowlight","C histogram")
a,b,c=st.columns(3)
a.metric("고화질 결합 vs DnCNN",f"{value('noise','Ultra 50/50'):.2f} dB",f"+{denoise_gain:.2f} dB")
b.metric("EDSR vs C 양선형",f"{value('upscale','EDSR'):.2f} dB",f"+{sr_gain:.2f} dB")
c.metric("감마 vs C 히스토그램",f"{value('lowlight','gamma'):.2f} dB",f"+{lowlight_gain:.2f} dB")

tab1,tab2,tab3,tab4=st.tabs(["핵심 비교","강도별 실험","고화질 결합","데이터와 한계"])
with tab1:
    task=st.selectbox("과제",["noise","lowlight","upscale"],
                      format_func=lambda x:{"noise":"노이즈 제거","lowlight":"저조도 복원","upscale":"4배 확대"}[x])
    frame=benchmark[benchmark.scenario==task].groupby("method",as_index=False)[["psnr_db","ssim","niqe","seconds"]].mean()
    metric=st.radio("지표",["psnr_db","ssim","niqe","seconds"],horizontal=True,
                    format_func=lambda x:{"psnr_db":"PSNR ↑","ssim":"SSIM ↑","niqe":"NIQE ↓","seconds":"처리 시간 ↓"}[x])
    fig=px.bar(frame.sort_values(metric,ascending=metric in {"niqe","seconds"}),x=metric,y="method",
               orientation="h",text=metric,color="method",title=f"{task} · {metric}")
    fig.update_traces(texttemplate="%{text:.3f}",textposition="outside")
    fig.update_layout(showlegend=False,height=440,margin=dict(l=20,r=40,t=55,b=20))
    st.plotly_chart(fig,width="stretch")
    figure=RESULTS/"figures"/("showcase_noise.png" if task=="noise" else "showcase_lowlight.png" if task=="lowlight" else "upscale.png")
    st.image(str(figure),caption="동일 입력에서의 시각적 비교")
    st.caption("처리 시간은 모델 적재 시간을 제외합니다. C 기준선에는 별도 프로세스와 RAW 입출력이 포함됩니다.")

with tab2:
    st.subheader("다른 공개 예제 4장에서 강도를 바꿔 측정")
    task=st.selectbox("손상 종류",["noise","lowlight","combined"],
                      format_func=lambda x:{"noise":"노이즈","lowlight":"저조도","combined":"복합 손상"}[x])
    chosen=stress[stress.task==task]
    if task!="combined":
        means=chosen.groupby(["severity","method"],as_index=False)[["psnr_db","ssim"]].mean()
        fig=px.line(means,x="severity",y="psnr_db",color="method",markers=True,
                    labels={"severity":"손상 강도","psnr_db":"평균 PSNR (dB)"})
        fig.update_layout(height=480)
        st.plotly_chart(fig,width="stretch")
    else:
        means=chosen.groupby("method",as_index=False)[["psnr_db","ssim"]].mean()
        st.dataframe(means,hide_index=True,width="stretch")
    st.write("**추가 확인 영상 (Moon·Chelsea)**")
    st.dataframe(holdout[holdout.task==task].groupby("mode",as_index=False)[["psnr_db","ssim"]].mean(),
                 hide_index=True,width="stretch")
    st.caption("저조도 지수 1.4·2.0·2.8, 가우시안 노이즈 σ 10·25·40. 복합 손상은 지수 2.0과 σ 25입니다.")

with tab3:
    st.subheader("DnCNN + BM3D 고화질 결합")
    if ultra is None:
        st.info("`python scripts/ultra_eval.py`를 실행하면 이 평가가 표시됩니다.")
    else:
        group=st.radio("영상 집합",["개발 비교","별도 도전 영상"],horizontal=True)
        names=["camera","coins","astronaut","coffee","public_square"] if group=="개발 비교" else ["moon","chelsea","brick","grass"]
        subset=ultra[ultra.image.isin(names)]
        avg=subset.groupby("method",as_index=False)[["psnr_db","ssim","seconds"]].mean()
        st.dataframe(avg,hide_index=True,width="stretch")
        by_sigma=subset.groupby(["sigma","method"],as_index=False).psnr_db.mean()
        fig=px.line(by_sigma,x="sigma",y="psnr_db",color="method",markers=True,
                    labels={"sigma":"입력 잡음 σ","psnr_db":"평균 PSNR (dB)"})
        fig.update_layout(height=420)
        st.plotly_chart(fig,width="stretch")
        st.caption("BM3D와 고화질 결합에 같은 σ를 사용합니다. σ는 정답을 보지 않고 고주파·DnCNN 잔차의 중앙값으로 추정합니다. 처리 시간은 모델 적재 시간을 제외합니다.")

with tab4:
    st.subheader("전체 측정 데이터")
    dataset=st.selectbox("결과 파일",["benchmark.csv","stress.csv","holdout.csv","ultra.csv"])
    path=RESULTS/dataset
    if path.exists():
        st.dataframe(pd.read_csv(path),hide_index=True,width="stretch")
        st.download_button("CSV 내려받기",path.read_bytes(),dataset,"text/csv")
    st.subheader("해석할 때 주의할 점")
    st.markdown("""
    - 진단 CNN은 두 학습 원본과 한 검증 원본으로 학습했습니다. 실제 촬영 환경 일반화는 확인하지 못했습니다.
    - 기본 softmax 융합은 한 후보에 쏠립니다. 개선형 노이즈 보정의 이득은 작으며 영상마다 달라집니다.
    - 개선형 저조도 모델은 심한 합성 손상에 강하지만 원래 어두운 장면을 과하게 밝힙니다.
    - NIQE는 정답 없는 통계 지표입니다. PSNR·SSIM과 순위가 다를 수 있습니다.
    """)
    report=ROOT/"docs/evaluation.md"
    st.download_button("평가 방법과 실패 분석 내려받기",report.read_bytes(),"evaluation.md","text/markdown")
    html_report=RESULTS/"report.html"
    if html_report.exists():
        st.download_button("세로형 결과 보고서 HTML 내려받기",html_report.read_bytes(),"AI_영상복원_평가보고서.html","text/html")
