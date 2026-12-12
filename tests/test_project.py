from __future__ import annotations
import numpy as np
import pytest
import torch
import cv2

from ai.models import FusionNet, AdaptiveFusionNet, PreservationNet
from ai.pretrained import (denoise_dncnn, denoise_drunet, denoise_restormer,
                           enhance_zero_dce, restore_preservation, upscale_edsr,
                           upscale_real_esrgan, upscale_swinir)
from ai.research_data import SPLITS, patches
from ai.real_data import DATA, load_pair, split_names
from restoration.io import ROOT, load_sample, load_raw
from restoration.pipeline import diagnose, restore
from restoration.ultra import estimate_noise_sigma, ultra_denoise
from scripts.research_eval import bicubic_down_x4


def test_raw_dimensions_and_strict_size(tmp_path):
    square=load_sample("Public Square")
    assert square.shape == (1080,1101)
    file=tmp_path/"bad.raw"; file.write_bytes(b"\x00"*3)
    with pytest.raises(ValueError,match="RAW size mismatch"):
        load_raw(file,2,2)


def test_fusion_probabilities():
    net=FusionNet()
    inp=torch.rand(2,1,16,16); candidates=torch.rand(2,3,16,16)
    fused,w=net(inp,candidates)
    assert fused.shape == inp.shape
    assert torch.allclose(w.sum(dim=1),torch.ones_like(inp[:,0]),atol=1e-6)
    assert torch.all(fused>=candidates.min(dim=1,keepdim=True).values-1e-6)
    assert torch.all(fused<=candidates.max(dim=1,keepdim=True).values+1e-6)


def test_adaptive_fusion_bounds_and_probabilities():
    net=AdaptiveFusionNet()
    inp=torch.rand(2,1,16,16); candidates=torch.rand(2,3,16,16)
    fused,weights,residual=net(inp,candidates)
    assert fused.shape==inp.shape and residual.shape==inp.shape
    assert torch.allclose(weights.sum(1),torch.ones_like(inp[:,0]),atol=1e-6)
    assert residual.abs().max()<=.20+1e-6
    assert fused.min()>=0 and fused.max()<=1


def test_pretrained_inference_shapes():
    image=np.arange(32*32,dtype=np.uint8).reshape(32,32)
    for fn in (denoise_dncnn,enhance_zero_dce):
        result=fn(image)
        assert result.shape==image.shape and result.dtype==np.uint8
    for fn in (upscale_edsr,upscale_real_esrgan):
        result=fn(image)
        assert result.shape==(128,128) and result.dtype==np.uint8


def test_blind_ultra_denoising():
    rng=np.random.default_rng(7)
    clean=np.full((96,96),128,np.uint8)
    noisy=np.uint8(np.clip(np.rint(clean+rng.normal(0,25,clean.shape)),0,255))
    assert abs(estimate_noise_sigma(noisy)-25)<4
    result,sigma=ultra_denoise(noisy)
    assert result.shape==clean.shape and result.dtype==np.uint8
    assert 15<sigma<35


def test_research_models_and_scene_separation():
    sets = [set(v) for v in SPLITS.values()]
    assert all(not a.intersection(b) for i, a in enumerate(sets) for b in sets[i+1:])
    assert {name for name, _ in patches("test", 5, 192, 20261211)} == set(SPLITS["test"])
    image = np.random.default_rng(9).integers(0, 256, (65, 71), dtype=np.uint8)
    for fn in (denoise_drunet, denoise_restormer):
        output = fn(image)
        assert output.shape == image.shape and output.dtype == np.uint8
    sr = upscale_swinir(image)
    assert sr.shape == (260, 284) and sr.dtype == np.uint8
    same, gate = restore_preservation(image, strength=0)
    np.testing.assert_array_equal(same, image)
    assert gate.shape == image.shape and gate.min() >= 0 and gate.max() <= 1
    same_repair, _ = restore_preservation(image, strength=0, strategy="repair")
    np.testing.assert_array_equal(same_repair, image)


def test_sr_downsampling_filters_aliasing():
    high_frequency = np.random.default_rng(19).integers(0, 256, (192, 192), dtype=np.uint8)
    antialiased = bicubic_down_x4(high_frequency)
    naive = cv2.resize(high_frequency, (48, 48), interpolation=cv2.INTER_CUBIC)
    assert antialiased.shape == (48, 48)
    assert antialiased.std() < naive.std() / 2


def test_real_pairs_keep_shared_references_in_one_split():
    if not (DATA / "manifest.json").exists():
        pytest.skip("optional LOL-v2 Real data is not installed")
    import json
    manifest = json.loads((DATA / "manifest.json").read_text())
    groups = {item["name"]: item["gt_sha256"] for item in manifest["splits"]["Train"]}
    split = split_names()
    assert not ({groups[name] for name in split["train"]} &
                {groups[name] for name in split["validation"]})
    low, high = load_pair(split["test"][0], "test")
    assert low.shape == high.shape == (400, 600)


def test_sice_subset_uses_all_pinned_test_scenes():
    from scripts.sice_eval import DATA, SIDE, load_gray
    if not (DATA / "manifest.json").exists():
        pytest.skip("optional SICE data is not installed")
    import json
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert manifest["count"] == len(manifest["scenes"]) == 47
    assert manifest["exposure"] == "low1.jpg"
    folder = DATA / "test/samples" / manifest["scenes"][0]["scene"]
    low, high = load_gray(folder / "low1.jpg", (SIDE, 341)), load_gray(folder / "label.jpg", (SIDE, 341))
    assert low.shape == high.shape == (341, SIDE)


def test_pipeline_and_weight_maps():
    image=load_sample("Lena")[:64,:64]
    d=diagnose(image)
    assert 0<=d["noise_probability"]<=1
    result=restore(image,mode="quality",lowlight=False,noise=True)
    assert result.image.shape==image.shape
    assert result.candidate_names["noise"]==["input","bilateral","DnCNN"]
    np.testing.assert_allclose(result.weight_maps["noise"].sum(axis=0),1,atol=1e-6)
    improved=restore(image,mode="adaptive",lowlight=True,noise=False)
    assert improved.image.shape==image.shape
    assert improved.correction_maps["lowlight"].shape==image.shape
    recommended=restore(image,mode="recommended",lowlight=True,noise=True)
    assert recommended.steps==["lowlight fusion","noise fusion"]
    assert not recommended.correction_maps
    joint=restore(image,mode="joint",lowlight=True,noise=True,preservation_strength=0)
    assert joint.steps==["조명·잡음 공동 복원"]
    np.testing.assert_array_equal(joint.image,image)
    retinex=restore(image,mode="retinexformer",lowlight=True,noise=True)
    assert retinex.steps==["Retinexformer · 회색조 적응"]
    assert retinex.image.shape==image.shape and retinex.image.dtype==np.uint8
    half=restore(image,mode="retinexformer",lowlight=True,noise=False,preservation_strength=.5)
    expected=np.rint((image.astype(np.float32)+retinex.image.astype(np.float32))/2).astype(np.uint8)
    np.testing.assert_array_equal(half.image,expected)
    untouched=restore(image,mode="retinexformer",lowlight=None,noise=False,preservation_strength=0)
    assert untouched.steps==["Retinexformer · 회색조 적응"]
    np.testing.assert_array_equal(untouched.image,image)
    confidence=restore(image,mode="confidence",lowlight=True,noise=False,preservation_strength=0)
    assert confidence.steps==["Retinexformer · 고확신 자동 선택"]
    np.testing.assert_array_equal(confidence.image,image)


def test_confidence_route_uses_research_model_only_above_threshold(monkeypatch):
    from restoration import pipeline
    image = np.full((32, 32), 40, np.uint8)
    monkeypatch.setattr(pipeline, "diagnose", lambda _: {
        "lowlight_probability": .96, "noise_probability": 0., "mean_brightness": 40.})
    selected = pipeline.restore(image, mode="confidence", preservation_strength=0)
    assert selected.steps == ["Retinexformer · 고확신 자동 선택"]
    np.testing.assert_array_equal(selected.image, image)
    monkeypatch.setattr(pipeline, "diagnose", lambda _: {
        "lowlight_probability": .94, "noise_probability": 0., "mean_brightness": 40.})
    fallback = pipeline.restore(image, mode="confidence")
    assert fallback.steps == []
    np.testing.assert_array_equal(fallback.image, image)


def test_streamlit_startup():
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not at.exception
    at.selectbox[0].set_value("Lena");at.run()
    at.selectbox[1].set_value("노이즈");at.radio[1].set_value("노이즈");at.run()
    at.button[0].click().run()
    assert not at.exception
    assert any(m.label=="PSNR" for m in at.metric)
    at.radio[0].set_value("ultra");at.run()
    at.button[0].click().run()
    assert not at.exception
    assert any(m.label=="추정한 잡음 σ" for m in at.metric)
    at.radio[0].set_value("joint");at.radio[1].set_value("저조도");at.run()
    at.button[0].click().run()
    assert not at.exception
    at.radio[0].set_value("retinexformer");at.run()
    assert any(s.label.startswith("Retinexformer 적용 강도") for s in at.slider)
    at.radio[0].set_value("confidence");at.run()
    at.button[0].click().run()
    assert not at.exception
    dashboard=AppTest.from_file(str(ROOT/"pages/01_성능_대시보드.py"),default_timeout=30).run()
    assert not dashboard.exception
    research=AppTest.from_file(str(ROOT/"pages/02_연구형_비교.py"),default_timeout=30).run()
    assert not research.exception


def test_single_mode_presentation_demo():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "presentation_app.py"), default_timeout=30).run()
    assert not at.exception
    assert "최종 선택: 고확신 자동 복원" in [x.value for x in at.subheader]
    at.button[0].click().run()
    assert not at.exception
    if (ROOT / "data/generated/SICE/test/samples/sample_49/label.jpg").exists():
        assert any(x.label == "이 장면 PSNR" for x in at.metric)
        at.radio[0].set_value("같은 장면의 정상 사진").run()
        at.button[0].click().run()
        assert not at.exception
        assert any(x.label == "정상 입력 변화 MAE" for x in at.metric)
