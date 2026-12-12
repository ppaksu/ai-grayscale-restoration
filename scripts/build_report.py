"""Build a self-contained, portrait-friendly Korean evaluation report."""
from __future__ import annotations
import base64
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
benchmark=json.loads((RESULTS/"benchmark_summary.json").read_text(encoding="utf-8"))
ultra=json.loads((RESULTS/"ultra_summary.json").read_text(encoding="utf-8"))
stress=json.loads((RESULTS/"stress_summary.json").read_text(encoding="utf-8"))
lol=json.loads((RESULTS/"lolv2_real_eval_summary.json").read_text(encoding="utf-8"))["results"]
sice=json.loads((RESULTS/"sice_eval_summary.json").read_text(encoding="utf-8"))["results"]
shift=json.loads((RESULTS/"lolv2_shift_audit.json").read_text(encoding="utf-8"))

def fig(name):
    encoded=base64.b64encode((RESULTS/"figures"/name).read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{encoded}" alt="{name}">'

def metric(task,method,key="psnr_db"):
    return benchmark[task][method][key]

html=f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI 영상 복원 프로젝트 · 구현 및 평가 보고서</title>
<style>
@page {{ size:A4 portrait; margin:17mm; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; color:#111; background:#fff; font:16px/1.65 'Apple SD Gothic Neo','Malgun Gothic',sans-serif; }}
main {{ max-width:790px; margin:30px auto 70px; padding:0 24px; }}
h1 {{ font-size:29px; line-height:1.3; margin:0 0 8px; }}
h2 {{ font-size:21px; margin:34px 0 12px; padding-bottom:4px; border-bottom:2px solid #111; }}
h3 {{ font-size:17px; margin:22px 0 7px; }}
p {{ margin:9px 0 14px; }}
.date {{ font-size:14px; color:#444; margin-bottom:28px; }}
.summary {{ border:1px solid #333; padding:16px 20px; margin:22px 0; }}
.summary strong {{ font-size:19px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; margin:12px 0 20px; }}
th,td {{ border:1px solid #aaa; padding:8px 9px; text-align:left; vertical-align:top; }}
th {{ background:#eee; }}
td.num {{ text-align:right; white-space:nowrap; }}
img {{ max-width:100%; height:auto; display:block; margin:18px auto 7px; }}
.caption {{ font-size:13px; color:#444; text-align:center; margin:0 0 20px; }}
ul {{ padding-left:22px; }} li {{ margin-bottom:8px; }}
code {{ font:14px/1.4 Menlo,monospace; overflow-wrap:anywhere; }}
@media print {{ main {{ margin:0; padding:0; }} h2,h3 {{ break-after:avoid; }} table,img {{ break-inside:avoid; }} }}
</style></head><body><main>
<h1>AI 영상 복원 프로젝트<br>구현 및 평가 보고서</h1>
<div class="date">2026년 12월 12일 · 8비트 회색조 영상</div>
<div class="summary"><strong>핵심 결과</strong><br>
기존 C 평균필터 {metric('noise','C mean 21'):.2f} dB → 고화질 결합 {metric('noise','Ultra 50/50'):.2f} dB.<br>
실제 LOL-v2 Real 저조도: 기존 융합 {lol['current fusion']['psnr_db']:.2f} → 고확신 실험 {lol['confidence auto']['psnr_db']:.2f} dB.<br>
다른 SICE 촬영 자료: 기존 자동 {sice['enhance_low1']['recommended auto']['psnr_db']:.2f} → 고확신 실험 {sice['enhance_low1']['confidence auto']['psnr_db']:.2f} dB.<br>
발표 시연은 이 고확신 자동 복원 한 모드로 고정했습니다.
</div>
<h2>1. 무엇을 구현했나</h2>
<p>기존 영상처리 과제의 히스토그램 명세화, 21×21 평균필터, 언샤프, 4배 양선형 보간을 C 기준선으로 보존했습니다. Python·Streamlit 시제품에는 저조도/노이즈 진단 CNN, DnCNN, Zero-DCE, 픽셀별 후보 융합, 제한된 오차 보정, EDSR/Real-ESRGAN 확대를 연결했습니다.</p>
<p>추가한 고화질 모드는 영상의 고주파와 DnCNN 잔차로 잡음 표준편차를 추정하고, DnCNN과 BM3D의 출력을 50:50으로 결합합니다. 실험형 저조도 경로는 Retinexformer를 회색조에 적용하고 강도를 0~1로 조절합니다. 고확신 자동 선택은 검증 영상에서 정한 진단 확률 95% 이상에서만 이 모델을 적용합니다. 웹 앱은 RAW 크기 검증, ROI, 예제 손상 생성, 자동/수동 복원, 전후 비교, PSNR/SSIM/NIQE, 결과 저장을 지원합니다.</p>
<h2>2. 기존 과제와의 정량 비교</h2>
<table><thead><tr><th>작업</th><th>기존 C 기준선</th><th>개선 방법</th><th>PSNR 변화</th></tr></thead><tbody>
<tr><td>저조도</td><td>히스토그램 {metric('lowlight','C histogram'):.2f} dB</td><td>감마 {metric('lowlight','gamma'):.2f} dB</td><td class="num">+{metric('lowlight','gamma')-metric('lowlight','C histogram'):.2f} dB</td></tr>
<tr><td>노이즈</td><td>평균필터 {metric('noise','C mean 21'):.2f} dB</td><td>고화질 결합 {metric('noise','Ultra 50/50'):.2f} dB</td><td class="num">+{metric('noise','Ultra 50/50')-metric('noise','C mean 21'):.2f} dB</td></tr>
<tr><td>4배 확대</td><td>양선형 {metric('upscale','C bilinear'):.2f} dB</td><td>EDSR {metric('upscale','EDSR'):.2f} dB</td><td class="num">+{metric('upscale','EDSR')-metric('upscale','C bilinear'):.2f} dB</td></tr>
</tbody></table>
<p>기준 비교는 학습에 쓰지 않은 Public Square 영상의 192×192 영역 세 개에 합성 손상을 적용했습니다. 저조도는 감마 지수 2·밝기 0.75배, 노이즈는 가우시안 σ=25입니다. 확대는 원본을 4분의 1로 축소한 뒤 복원했습니다. PSNR·SSIM은 정답 영상 기준이고, NIQE는 정답 없이 계산했습니다.</p>
<h2>3. 고화질 결합의 재현 평가</h2>
<table><thead><tr><th>영상 집합</th><th>DnCNN</th><th>BM3D</th><th>결합</th><th>두 후보 모두 이긴 조건</th></tr></thead><tbody>
<tr><td>개발 비교 5장 × 3강도</td><td class="num">{ultra['development']['DnCNN']['psnr_db']:.2f}</td><td class="num">{ultra['development']['BM3D blind']['psnr_db']:.2f}</td><td class="num"><b>{ultra['development']['Ultra 50/50']['psnr_db']:.2f} dB</b></td><td class="num">{ultra['development']['ultra_wins_vs_both']}/{ultra['development']['cases']}</td></tr>
<tr><td>별도 도전 4장 × 3강도</td><td class="num">{ultra['challenge']['DnCNN']['psnr_db']:.2f}</td><td class="num">{ultra['challenge']['BM3D blind']['psnr_db']:.2f}</td><td class="num"><b>{ultra['challenge']['Ultra 50/50']['psnr_db']:.2f} dB</b></td><td class="num">{ultra['challenge']['ultra_wins_vs_both']}/{ultra['challenge']['cases']}</td></tr>
</tbody></table>
<p>9장 × 잡음 σ 10·25·40의 27조건입니다. BM3D 단독과 결합 모두 같은 추정 σ를 사용했습니다. 도전 집합에서 결합의 평균 PSNR 이득은 {ultra['challenge']['Ultra 50/50']['psnr_db']-ultra['challenge']['DnCNN']['psnr_db']:+.2f} dB로 작습니다. SSIM은 DnCNN {ultra['challenge']['DnCNN']['ssim']:.4f}, 결합 {ultra['challenge']['Ultra 50/50']['ssim']:.4f}입니다.</p>
{fig('ultra_comparison.png')}<p class="caption">도전 영상까지 포함한 잡음 강도별 평균 PSNR</p>
<h2>4. 실제 촬영 자료와 원본 보존</h2>
<table><thead><tr><th>자료와 작업</th><th>기존 자동/융합</th><th>고확신 실험</th><th>Retinexformer 수동</th></tr></thead><tbody>
<tr><td>LOL-v2 Real 저조도 100쌍 · PSNR</td><td class="num">{lol['current fusion']['psnr_db']:.2f} dB</td><td class="num"><b>{lol['confidence auto']['psnr_db']:.2f} dB</b></td><td class="num">{lol['Retinexformer gray-adapted']['psnr_db']:.2f} dB</td></tr>
<tr><td>SICE 저조도 47장면 · PSNR</td><td class="num">{sice['enhance_low1']['recommended auto']['psnr_db']:.2f} dB</td><td class="num"><b>{sice['enhance_low1']['confidence auto']['psnr_db']:.2f} dB</b></td><td class="num">{sice['enhance_low1']['Retinexformer manual']['psnr_db']:.2f} dB</td></tr>
<tr><td>SICE 정상 입력 47장면 · 변화 MAE</td><td class="num">{sice['preserve_label']['recommended auto']['mae']:.2f}/255</td><td class="num"><b>{sice['preserve_label']['confidence auto']['mae']:.2f}/255</b></td><td class="num">{sice['preserve_label']['Retinexformer manual']['mae']:.2f}/255</td></tr>
</tbody></table>
<p>LOL-v2 Real은 입력·정답을 회색조로 바꾼 100쌍 중 정답이 서로 다른 43장면을 포함합니다. SICE는 다른 촬영 자료의 고정 low1 노출 47장면을 긴 변 512픽셀로 축소했습니다. 둘 다 논문의 공식 RGB 점수가 아닙니다. LOL-v2에서는 같은 정답 장면이 반복되므로 장면별 평균도 별도 기록했습니다. SICE는 고확신 경로를 수정할 때 결과를 참고했으므로 탐색적 확인이며, 기본 추천 경로를 교체하지 않았습니다.</p>
<p>LOL-v2의 Train 정답 밝기는 장면 평균 {shift['train_gt_mean']:.1f}/255, Test는 {shift['test_gt_mean']:.1f}/255로 {abs(shift['gt_relative_difference_percent']):.1f}% 낮았습니다. 입력 밝기는 비슷합니다. 실제 자료로 미세조정한 작은 모델이 검증 패치에서는 좋아졌으나 Test에서는 나빠진 이유의 하나일 수 있습니다. 이 시험 정답에 맞춘 밝기 보정은 적용하지 않았습니다.</p>
<h2>5. 실패 사례와 해석</h2>
<ul>
<li>처음 학습한 softmax 융합망은 노이즈에서 DnCNN, 저조도에서 감마 후보 하나에 거의 모든 가중치를 주었습니다. 개선형 보정망의 노이즈 이득도 작습니다.</li>
<li>개선형 저조도망은 매우 어두워진 영상에 강하지만 원래 어두운 장면을 과하게 밝히기도 합니다. 그래서 기본 추천 모드는 더 안정적인 기존 융합을 사용합니다.</li>
<li>BM3D는 강한 질감에서 세부를 뭉갤 수 있습니다. 고화질 결합은 도전 집합 {ultra['challenge']['cases']}조건 중 {ultra['challenge']['ultra_wins_vs_both']}조건에서만 두 후보 모두를 이겼고, 처리 시간이 크게 증가합니다.</li>
<li>초기 진단·융합 학습은 Pentagon·Snow 두 장과 Lena 검증 한 장에 의존합니다. 후속 실제 촬영 시험도 두 자료에 한정되어 다른 카메라와 자연스러운 야간 장면의 성능을 보증하지 않습니다.</li>
<li>고확신 자동 경로는 SICE의 정상 입력 훼손을 줄였지만 저조도 47장면 중 17장면은 95% 기준에 못 미쳐 밝기 보정을 받지 못했습니다. 확률은 보정된 신뢰도가 아닙니다.</li>
</ul>
<h2>6. 실행과 재현</h2>
<p>실행: <code>.venv/bin/streamlit run app.py</code><br>
테스트: <code>.venv/bin/python -m pytest -q</code><br>
평가: <code>.venv/bin/python evaluate.py</code>, <code>.venv/bin/python -m scripts.lolv2_eval</code>, <code>.venv/bin/python -m scripts.sice_eval</code></p>
<p>원시 수치: <code>results/benchmark.csv</code>, <code>results/ultra.csv</code>, <code>results/lolv2_real_eval.csv</code>, <code>results/sice_eval.csv</code>. 실제 촬영 원본은 Git에 포함하지 않습니다.</p>
</main></body></html>"""

out=RESULTS/"report.html"
out.write_text(html,encoding="utf-8")
print(out,out.stat().st_size,"bytes")
