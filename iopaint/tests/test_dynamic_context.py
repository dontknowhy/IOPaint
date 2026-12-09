"""动态上下文（hd_strategy=Dynamic）的决策与回贴行为。

不加载权重：假模型只记录收到的窗口尺寸并返回纯色/原图，所有断言都落在
`dynamic_context` 的几何决策与 `InpaintModel._dynamic_context_call` 的贴回范围上。
"""

import io
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pytest
import cv2
from fastapi import FastAPI
from PIL import Image

from iopaint.api import Api
from iopaint.helper import boxes_from_mask, dilate_mask
from iopaint.model.base import InpaintModel
from iopaint.model.helper.dynamic_context import (
    ContextDecision,
    complexity_score,
    decide_context,
    geometry_pad,
    mask_area_ratio,
    ring_metrics,
    seam_rerun_pad,
    seam_score,
)
from iopaint.schema import ApiConfig, DynamicContextConfig, HDStrategy, InpaintRequest
from iopaint.tests.test_api import _minimal_config, _png_image, _png_mask


class RecordingErase(InpaintModel):
    name = "recording_erase"
    pad_mod = 8

    def __init__(self, mode: str = "constant", fill: int = 200) -> None:
        self.forward_shapes: list[Tuple[int, int]] = []
        self.mode = mode
        self.fill = fill
        super().__init__("cpu")

    @staticmethod
    def is_downloaded() -> bool:
        return True

    def init_model(self, device: str, **kwargs: object) -> None:
        pass

    def forward(
        self, image: np.ndarray, mask: np.ndarray, config: InpaintRequest
    ) -> np.ndarray:
        self.forward_shapes.append(tuple(image.shape[:2]))
        if self.mode == "copy":
            return np.ascontiguousarray(image)
        return np.full_like(image, self.fill)


def dynamic_cfg(**kwargs: Any) -> DynamicContextConfig:
    return DynamicContextConfig(**kwargs)


def flat_case(
    height: int = 400,
    width: int = 400,
    box: Tuple[int, int, int, int] = (180, 180, 220, 220),
    value: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    image = np.full((height, width, 3), value, np.uint8)
    mask = np.zeros((height, width), np.uint8)
    top, left, bottom, right = box
    mask[top:bottom, left:right] = 255
    return image, mask


def textured_case(
    box: Tuple[int, int, int, int] = (180, 180, 220, 220), period: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    height = width = 400
    yy, xx = np.mgrid[0:height, 0:width]
    checker = ((yy // period + xx // period) % 2) * 255
    image = np.stack([checker, checker, checker], axis=-1).astype(np.uint8)
    mask = np.zeros((height, width), np.uint8)
    top, left, bottom, right = box
    mask[top:bottom, left:right] = 255
    return image, mask


def noise_patch(seed: int = 7, size: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), np.uint8)
    mask[80:120, 80:120] = 255
    return image, mask


def _reference_paste(
    inpaint_result: np.ndarray,
    result: np.ndarray,
    mask: np.ndarray,
    cfg: DynamicContextConfig,
) -> None:
    """改前 `_paste_mask_region` 的整区 float 混合，作为等价性基准。

    只在测试里用：它不跟限域/分块优化，故意保留“整窗两份 float32 临时量 + 整环
    fancy-index”的原始写法。result 为 uint8 或 float32 都能跑。
    """
    binary = (mask >= 127).astype(np.float32)
    feather = int(cfg.paste_feather)
    if feather > 0:
        k = 2 * feather + 1
        alpha = np.maximum(cv2.GaussianBlur(binary, (k, k), 0), binary)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        region = cv2.dilate(binary.astype(np.uint8), kernel) > 0
    else:
        alpha = binary
        region = binary > 0
    blended = (
        result.astype(np.float32) * alpha[:, :, np.newaxis]
        + inpaint_result.astype(np.float32) * (1.0 - alpha[:, :, np.newaxis])
    )
    inpaint_result[region] = blended.astype(np.uint8)[region]


# ---------------------------------------------------------------------------
# 几何决策
# ---------------------------------------------------------------------------
class TestGeometry:
    def test_area_ratio(self) -> None:
        _, mask = flat_case()
        assert mask_area_ratio(mask) == pytest.approx(40 * 40 / (400 * 400))
        assert mask_area_ratio(np.zeros((10, 10), np.uint8)) == 0.0
        assert mask_area_ratio(np.full((10, 10), 255, np.uint8)) == 1.0

    def test_geometry_pad_tiers(self) -> None:
        cfg = dynamic_cfg()
        assert geometry_pad(0.001, cfg) == cfg.base_pad
        assert geometry_pad(0.06, cfg) == int(cfg.base_pad * 1.5 + 0.5)
        assert geometry_pad(0.2, cfg) == cfg.area_high_pad

    def test_large_mask_skips_complexity(self) -> None:
        height = width = 400
        image = np.zeros((height, width, 3), np.uint8)
        mask = np.zeros((height, width), np.uint8)
        mask[100:300, 100:300] = 255  # 25% -> 几何 pad 256 < skip 384
        cfg = dynamic_cfg(area_ratio_high=0.15, area_high_pad=384)
        decision = decide_context(image, mask, (100, 100, 300, 300), cfg)
        assert decision.geometry_pad == 384
        assert decision.pad == 384
        assert decision.metrics is None
        assert "complexity_skipped" in decision.flags

    def test_force_pad_overrides_metrics(self) -> None:
        image, mask = noise_patch()
        decision = decide_context(image, mask, (80, 80, 120, 120), dynamic_cfg(force_pad=77))
        assert decision.pad == 77
        assert "forced_pad" in decision.flags
        assert decision.metrics is None

    def test_edge_clamped_window_stays_in_bounds(self) -> None:
        image, mask = flat_case(box=(0, 0, 40, 40))
        decision = decide_context(image, mask, (0, 0, 40, 40), dynamic_cfg())
        left, top, right, bottom = decision.rect
        assert (left, top) == (0, 0)
        assert right <= 400 and bottom <= 400
        assert "edge_clamped" in decision.flags

    def test_full_mask_has_empty_ring(self) -> None:
        image = np.zeros((100, 100, 3), np.uint8)
        mask = np.full((100, 100), 255, np.uint8)
        decision = decide_context(image, mask, (0, 0, 100, 100), dynamic_cfg())
        assert "ring_empty" in decision.flags
        assert decision.complexity == 0.0

    def test_ring_is_isotropic_distance_band(self) -> None:
        """ring = 到 mask 的欧氏距离落在 (0, ring_width] 内的背景像素。

        用解析距离校验：方形 mask 的 ring 是四角为圆弧的方框。按结构元做离散
        膨胀时角上的形状取决于椭圆 kernel 的离散化，换尺寸就会跳变；距离变换
        给出的是各向同性距离，所以四个角严格按欧氏距离取整。
        """
        size = 64
        radius = 4
        mask = np.zeros((size, size), np.uint8)
        mask[28:36, 28:36] = 255
        image = np.zeros((size, size, 3), np.uint8)

        metrics = ring_metrics(image, mask, dynamic_cfg(ring_width=radius))

        yy, xx = np.mgrid[0:size, 0:size]
        dy = np.maximum(np.maximum(28 - yy, yy - 35), 0)
        dx = np.maximum(np.maximum(28 - xx, xx - 35), 0)
        expected = (np.hypot(dy, dx) <= radius) & (mask < 127)
        assert metrics.ring_pixels == int(expected.sum())
        # 方形 kernel 会把四个角算成方块（多出 4 个像素），椭圆 kernel 少算
        assert metrics.ring_pixels != int(
            (((dy <= radius) & (dx <= radius)) & (mask < 127)).sum()
        )

    def test_global_area_ratio_is_honored(self) -> None:
        """多轮廓调用方只算一次全局面积比，传进来的值必须真的被用上。"""
        image, mask = flat_case()
        cfg = dynamic_cfg()
        implicit = decide_context(image, mask, (180, 180, 220, 220), cfg)
        explicit = decide_context(
            image,
            mask,
            (180, 180, 220, 220),
            cfg,
            area_ratio=mask_area_ratio(mask),
        )
        assert explicit.to_dict() == implicit.to_dict()
        # 换成高面积档：几何 padding 必须跟着变，证明参数没被忽略
        passed = decide_context(image, mask, (180, 180, 220, 220), cfg, area_ratio=0.2)
        assert passed.area_ratio == 0.2
        assert passed.geometry_pad == cfg.area_high_pad

    def test_deterministic(self) -> None:
        image, mask = noise_patch()
        cfg = dynamic_cfg()
        first = decide_context(image, mask, (80, 80, 120, 120), cfg)
        second = decide_context(image, mask.copy(), (80, 80, 120, 120), cfg)
        assert first.to_dict() == second.to_dict()


# ---------------------------------------------------------------------------
# ring 复杂度
# ---------------------------------------------------------------------------
class TestComplexity:
    def test_flat_background_is_low(self) -> None:
        image, mask = flat_case()
        decision = decide_context(image, mask, (180, 180, 220, 220), dynamic_cfg())
        assert decision.complexity < 0.05
        assert decision.pad == dynamic_cfg().base_pad

    def test_noise_is_more_complex_than_stripes(self) -> None:
        image, mask = noise_patch()
        noise = ring_metrics(image, mask, dynamic_cfg())
        striped_image, striped_mask = textured_case()
        stripes = ring_metrics(striped_image, striped_mask, dynamic_cfg())
        cfg = dynamic_cfg()
        assert complexity_score(noise, cfg) > complexity_score(stripes, cfg)
        assert complexity_score(noise, cfg) > 0.5

    def test_complexity_raises_pad_when_configured(self) -> None:
        image, mask = noise_patch()
        cfg = dynamic_cfg(alpha=0.5, high_pad=256)
        decision = decide_context(image, mask, (80, 80, 120, 120), cfg)
        assert decision.dynamic_pad > cfg.base_pad
        assert decision.pad == decision.dynamic_pad
        assert "forced_pad" not in decision.flags

    def test_default_alpha_keeps_pad_at_geometry(self) -> None:
        image, mask = noise_patch()
        cfg = dynamic_cfg()
        decision = decide_context(image, mask, (80, 80, 120, 120), cfg)
        assert decision.complexity > 0.5
        assert decision.dynamic_pad == cfg.base_pad
        assert decision.pad == decision.geometry_pad

    def test_pad_never_exceeds_max(self) -> None:
        image, mask = noise_patch()
        cfg = dynamic_cfg(max_pad=96)
        decision = decide_context(image, mask, (80, 80, 120, 120), cfg)
        assert decision.pad == 96
        assert "pad_capped" in decision.flags


# ---------------------------------------------------------------------------
# 裁块与回贴
# ---------------------------------------------------------------------------
class TestDynamicCall:
    def request(self, **cfg_kwargs: Any) -> InpaintRequest:
        return InpaintRequest(
            hd_strategy=HDStrategy.DYNAMIC,
            dynamic_context=dynamic_cfg(**cfg_kwargs),
        )

    def test_window_matches_decision(self) -> None:
        model = RecordingErase()
        image, mask = flat_case()
        decision = decide_context(
            image, mask, (180, 180, 220, 220), dynamic_cfg()
        )
        out = model(image.copy(), mask.copy(), self.request())
        left, top, right, bottom = decision.rect
        assert model.forward_shapes == [((right - left + 7) // 8 * 8, (bottom - top + 7) // 8 * 8)]
        assert out.shape == image.shape

    def test_only_mask_area_is_pasted(self) -> None:
        model = RecordingErase()
        image, mask = flat_case()
        out = model(image.copy(), mask.copy(), self.request())
        # 羽化只向 mask 外淡出：mask 内每个像素都必须是推理结果，否则边界一圈
        # 会把待删除的水印按 50% 混回来
        assert np.all(out[mask >= 127] == 200)
        # 离 mask 足够远的地方逐像素保持原图
        assert np.all(out[:140, :, :] == 0)

    def test_paste_feather_stops_at_ring(self) -> None:
        """羽化只改 mask 外 paste_feather 像素内的一圈，再远一个像素都不碰。"""
        image = np.zeros((80, 80, 3), np.uint8)
        mask = np.zeros((80, 80), np.uint8)
        mask[30:50, 30:50] = 255
        result = np.full((80, 80, 3), 200, np.uint8)

        InpaintModel._paste_mask_region(
            image, result, mask, (0, 0, 80, 80), dynamic_cfg(paste_feather=3)
        )

        assert np.all(image[30:50, 30:50] == 200)
        # 距离 mask 3 像素（羽化圈内）开始变亮，且是混合值而非整块 200
        assert 0 < int(image[35, 27, 0]) < 200
        # 距离 4 像素以外逐像素保持原图
        assert np.all(image[:, :26] == 0)
        assert np.all(image[:, 54:] == 0)
        assert np.all(image[:26] == 0)


    def test_paste_feather_zero_copies_mask_only(self) -> None:
        """`paste_feather=0` 时只整块拷贝 mask 内部，mask 一个像素都不外溢。"""
        image = np.zeros((80, 80, 3), np.uint8)
        mask = np.zeros((80, 80), np.uint8)
        mask[30:50, 30:50] = 255
        result = np.full((80, 80, 3), 200, np.uint8)

        InpaintModel._paste_mask_region(
            image, result, mask, (0, 0, 80, 80), dynamic_cfg(paste_feather=0)
        )

        assert np.all(image[30:50, 30:50] == 200)
        outside = np.ones((80, 80), bool)
        outside[30:50, 30:50] = False
        assert np.all(image[outside] == 0)

    def test_float_result_paste_keeps_original_rounding(self) -> None:
        """float32 结果（diffusion + sd_keep_unmasked_area）仍走“混合后一次量化”。

        把 float 先压成 uint8 再混合会多一次舍入：随机结果 + 非整数 alpha 上会有
        几百个像素差 1（实测 200² 斜线上 374 个）。这条路径必须与改前的整区 float
        混合逐像素一致。
        """
        rng = np.random.default_rng(3)
        image = rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)
        mask = np.zeros((200, 200), np.uint8)
        cv2.line(mask, (10, 10), (190, 190), 255, 7)
        result = (rng.random((200, 200, 3)) * 255).astype(np.float32)
        cfg = dynamic_cfg(paste_feather=3)

        expected = image.copy()
        _reference_paste(expected, result, mask, cfg)

        InpaintModel._paste_mask_region(image, result, mask, (0, 0, 200, 200), cfg)

        assert np.array_equal(image, expected)

    def test_tiled_blend_matches_single_pass(self) -> None:
        """羽化环横跨多个 `_PASTE_TILE` 块时，分块混合与整环混合逐像素相同。"""
        height = width = 384
        image = np.zeros((height, width, 3), np.uint8)
        mask = np.zeros((height, width), np.uint8)
        # 一条够长的斜线：bbox 宽度超过 3 个 tile，羽化环跨越多个块
        cv2.line(mask, (20, 20), (width - 20, height - 20), 255, 9)
        rng = np.random.default_rng(7)
        result = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        cfg = dynamic_cfg(paste_feather=3)

        expected = image.copy()
        _reference_paste(expected, result, mask, cfg)

        InpaintModel._paste_mask_region(image, result, mask, (0, 0, width, height), cfg)
        assert np.array_equal(image, expected)

    def test_two_contours_two_windows(self) -> None:
        model = RecordingErase()
        image = np.zeros((400, 400, 3), np.uint8)
        mask = np.zeros((400, 400), np.uint8)
        mask[60:90, 60:90] = 255
        mask[300:330, 300:330] = 255
        out = model(image.copy(), mask.copy(), self.request())
        assert len(model.forward_shapes) == 2
        assert out[70:80, 70:80].max() == 200
        assert out[310:320, 310:320].max() == 200

    def test_max_input_side_downscales_forward(self) -> None:
        model = RecordingErase()
        image, mask = flat_case(height=600, width=600, box=(280, 280, 320, 320))
        out = model(
            image.copy(), mask.copy(), self.request(force_pad=64, max_input_side=128)
        )
        assert max(model.forward_shapes[0]) <= 128
        assert out.shape == image.shape
        assert out[298:302, 298:302].max() == 200

    def test_seam_triggers_one_rerun(self) -> None:
        model = RecordingErase(mode="constant", fill=200)
        image, mask = gradient_case()
        out = model(image.copy(), mask.copy(), self.request(force_pad=64))
        assert len(model.forward_shapes) == 2
        assert out.shape == image.shape

    def test_smooth_result_does_not_rerun(self) -> None:
        model = RecordingErase(mode="copy")
        image, mask = gradient_case()
        model(image.copy(), mask.copy(), self.request(force_pad=64))
        assert len(model.forward_shapes) == 1

    def test_low_gradient_seam_is_not_retried(self) -> None:
        # 平坦背景上比值超过 1.5，但窄带梯度低于 seam_min_grad 时不算可见接缝
        rng = np.random.default_rng(0)
        image = (100 + rng.integers(0, 3, (400, 400, 3))).astype(np.uint8)
        mask = np.zeros((400, 400), np.uint8)
        mask[180:220, 180:220] = 255
        model = RecordingErase(mode="constant", fill=104)
        model(image.copy(), mask.copy(), self.request(force_pad=64))
        assert len(model.forward_shapes) == 1


# ---------------------------------------------------------------------------
# 接缝分数工具
# ---------------------------------------------------------------------------
class TestSeamScore:
    def test_step_is_larger_than_smooth_fill(self) -> None:
        image, mask = textured_case()
        bgr = cv2_bgr(image)
        smooth = bgr.copy()
        smooth[mask >= 127] = 128
        smooth_score, _, _ = seam_score(smooth, mask, dynamic_cfg())
        step = bgr.copy()
        step[mask >= 127] = 255
        step_score, band, _ = seam_score(step, mask, dynamic_cfg())
        assert band > 10
        assert step_score > smooth_score

    def test_empty_side_returns_zero(self) -> None:
        image = np.zeros((50, 50, 3), np.uint8)
        mask = np.full((50, 50), 255, np.uint8)
        assert seam_score(image, mask, dynamic_cfg()) == (0.0, 0.0, 0.0)

    def test_rerun_pad_is_1_5x_clamped(self) -> None:
        cfg = dynamic_cfg(min_pad=64, max_pad=512)
        assert seam_rerun_pad(128, cfg) == 192
        assert seam_rerun_pad(400, cfg) == 512

    def test_score_ignores_window_away_from_ring(self) -> None:
        """band/ring 只可能在 mask 附近，窗口其余内容不影响分数。

        这条固定了 `seam_score` 只算 bbox 子矩形的等价性：把同一块掩膜放到更大
        画布的角落、远处填上完全不同的内容，分数必须一字不差。
        """
        image, mask = textured_case()
        bgr = cv2_bgr(image)
        score = seam_score(bgr, mask, dynamic_cfg())

        big = np.zeros((1600, 1600, 3), np.uint8)
        big[:400, :400] = bgr
        big[600:, 600:] = 255  # 远处的高频内容：一旦被算进去分数就会变
        big_mask = np.zeros((1600, 1600), np.uint8)
        big_mask[:400, :400] = mask
        assert seam_score(big, big_mask, dynamic_cfg()) == pytest.approx(
            score, abs=1e-6
        )


def gradient_case(
    box: Tuple[int, int, int, int] = (180, 180, 220, 220)
) -> Tuple[np.ndarray, np.ndarray]:
    height = width = 400
    yy, xx = np.mgrid[0:height, 0:width]
    ramp = (60 + xx * 0.2).astype(np.uint8)
    image = np.stack([ramp, ramp, ramp], axis=-1)
    mask = np.zeros((height, width), np.uint8)
    top, left, bottom, right = box
    mask[top:bottom, left:right] = 255
    return image, mask


def cv2_bgr(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(rgb[:, :, ::-1])


# ---------------------------------------------------------------------------
# 服务端配置覆盖请求
# ---------------------------------------------------------------------------
class TestApiConfigOverride:
    def test_config_overrides_request_dynamic_context(self, tmp_path: Path) -> None:
        cfg = _minimal_config(tmp_path)
        cfg.dynamic_context = DynamicContextConfig(base_pad=111)
        api = Api(FastAPI(), cfg)

        req = InpaintRequest(
            hd_strategy=HDStrategy.DYNAMIC,
            dynamic_context=DynamicContextConfig(base_pad=64),
        )
        api._inpaint_blocking(
            req, image_bytes=_png_image(), mask_bytes=_png_mask()
        )

        assert req.dynamic_context.base_pad == 111


def test_decision_is_json_friendly() -> None:
    image, mask = noise_patch()
    decision: ContextDecision = decide_context(
        image, mask, (80, 80, 120, 120), dynamic_cfg()
    )
    data = decision.to_dict()
    assert set(data) >= {"bbox", "rect", "pad", "complexity", "metrics", "flags"}
    assert isinstance(data["bbox"], list)


def test_load_dynamic_context_from_json(tmp_path: Path) -> None:
    from iopaint.cli import _load_dynamic_context

    path = tmp_path / "dynamic.json"
    path.write_text('{"base_pad": 96, "enable_complexity": false}')
    cfg = _load_dynamic_context(path)
    assert cfg.base_pad == 96
    assert cfg.enable_complexity is False
    assert cfg.max_pad == DynamicContextConfig().max_pad


def test_load_dynamic_context_rejects_bad_json(tmp_path: Path) -> None:
    from iopaint.cli import _load_dynamic_context

    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(SystemExit):
        _load_dynamic_context(path)


def test_unknown_config_key_is_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        # 故意拼错：绕过类型检查是为了验证运行时确实拒绝未知字段
        DynamicContextConfig(**{"base_pad": 96, "bse_pad": 96})


def test_dilate_mask_grows_by_pixels() -> None:
    mask = np.zeros((64, 64), np.uint8)
    mask[30:34, 30:34] = 255
    assert np.array_equal(dilate_mask(mask, 0), mask)
    grown = dilate_mask(mask, 2)
    assert grown[28, 30] == 255
    assert grown[27, 30] == 0
    assert boxes_from_mask(grown)[0].tolist() == [28, 28, 36, 36]
    assert InpaintRequest().mask_dilate == 2


def test_api_dilates_mask_before_inference(tmp_path: Path) -> None:
    """mask 外 1px 的残留点：外扩后必须被重建，关掉外扩则原样保留。"""
    cfg = _minimal_config(tmp_path)
    api = Api(FastAPI(), cfg)

    image = np.full((64, 64, 3), 128, np.uint8)
    image[:, :, 2] = np.arange(64, dtype=np.uint8)[None, :]
    image[15, 15] = (255, 0, 0)  # mask 从 (16, 16) 开始，这个点在对角外侧 1px
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    image_bytes = buf.getvalue()

    def run(pixels: int) -> np.ndarray:
        out, *_ = api._inpaint_blocking(
            InpaintRequest(mask_dilate=pixels),
            image_bytes=image_bytes,
            mask_bytes=_png_mask(),
        )
        return np.array(Image.open(io.BytesIO(out)))

    before = run(0)
    after = run(2)
    assert tuple(before[15, 15]) == (255, 0, 0)
    assert tuple(after[15, 15]) != (255, 0, 0)
