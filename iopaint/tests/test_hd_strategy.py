"""hd_strategy 的 crop/resize 应该同时作用于 erase 与 diffusion 模型。

历史上 `DiffusionInpaintModel.__call__` 覆盖了基类，不读 `hd_strategy`，只认
`sd_scale`（而前端根本没下发），于是 SD 系永远整图全分辨率入网：大图在 8G 卡上
要么 OOM、要么一步一两分钟。现在 diffusion 走和 erase 相同的 crop/resize，本文件
守这条线，并锁死 `ApiConfig.hd_strategy_crop_margin` 覆盖请求值的约定。

不加载任何权重：假模型的 forward 只记录拿到的张量尺寸，返回纯色。
"""
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI

from iopaint.api import Api
from iopaint.model.base import DiffusionInpaintModel, InpaintModel
from iopaint.schema import ApiConfig, HDStrategy, InpaintRequest, ModelInfo, ModelType
from iopaint.tests.test_api import _minimal_config, _png_image, _png_mask


class _RecordingMixin:
    def _record(self, image):
        self.forward_shapes.append(tuple(image.shape[:2]))
        return np.full_like(image, 200)


class RecordingSD(_RecordingMixin, DiffusionInpaintModel):
    name = "recording_sd"
    pad_mod = 8
    min_size = 512

    def __init__(self, device=None, **kwargs):
        self.forward_shapes = []
        super().__init__(device or "cpu", **kwargs)

    @staticmethod
    def is_downloaded() -> bool:
        return True

    def init_model(self, device, **kwargs):
        pass

    def forward(self, image, mask, config):
        return self._record(image)


class RecordingErase(_RecordingMixin, InpaintModel):
    name = "recording_erase"
    pad_mod = 8

    def __init__(self, device=None, **kwargs):
        self.forward_shapes = []
        super().__init__(device or "cpu", **kwargs)

    @staticmethod
    def is_downloaded() -> bool:
        return True

    def init_model(self, device, **kwargs):
        pass

    def forward(self, image, mask, config):
        return self._record(image)


def make_sd() -> RecordingSD:
    return RecordingSD(
        model_info=ModelInfo(
            name="recording_sd", path="/fake", model_type=ModelType.DIFFUSERS_SD_INPAINT
        )
    )


def make_erase() -> RecordingErase:
    return RecordingErase()


def make_case(height=1200, width=1600, box=(300, 400, 800, 900)):
    """默认：1600x1200 图 + 500x500 的方形掩膜（bbox 可预测）。"""
    image = np.zeros((height, width, 3), np.uint8)
    mask = np.zeros((height, width), np.uint8)
    top, left, bottom, right = box
    mask[top:bottom, left:right] = 255
    return image, mask


def crop_cfg(**kwargs) -> InpaintRequest:
    return InpaintRequest(
        hd_strategy=HDStrategy.CROP,
        hd_strategy_crop_trigger_size=640,
        hd_strategy_crop_margin=128,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 分派：erase 用 _pad_forward，diffusion 用 _scaled_pad_forward
# ---------------------------------------------------------------------------
class TestForwardRegionDispatch:
    def test_erase_uses_pad_forward(self):
        model = make_erase()
        assert type(model)._forward_region is InpaintModel._forward_region

    def test_diffusion_uses_scaled_pad_forward(self):
        model = make_sd()
        assert type(model)._forward_region is DiffusionInpaintModel._forward_region


# ---------------------------------------------------------------------------
# diffusion 现在也走 hd_strategy
# ---------------------------------------------------------------------------
class TestDiffusionHdStrategy:
    def test_crop_runs_on_mask_region(self):
        # 500x500 掩膜 + 128px 边距 = 756 -> 取模 8 = 760，而不是整图 1600x1200
        model = make_sd()
        image, mask = make_case()
        out = model(image.copy(), mask.copy(), crop_cfg())

        assert model.forward_shapes == [(760, 760)]
        assert out.shape == image.shape

    def test_crop_small_mask_padded_to_min_size(self):
        # 40x40 掩膜 + 两侧 128px 边距 = 296，被 SD 的 min_size=512 顶上去
        model = make_sd()
        image, mask = make_case(box=(600, 800, 640, 840))
        out = model(image.copy(), mask.copy(), crop_cfg())

        assert model.forward_shapes == [(512, 512)]
        assert out.shape == image.shape

    def test_resize_downscales_longer_side(self):
        model = make_sd()
        image, mask = make_case(height=2000, width=3000, box=(900, 1400, 1100, 1600))
        out = model(
            image.copy(),
            mask.copy(),
            InpaintRequest(
                hd_strategy=HDStrategy.RESIZE, hd_strategy_resize_limit=1024
            ),
        )

        assert max(model.forward_shapes[0]) == 1024
        assert model.forward_shapes[0] != image.shape[:2]
        assert out.shape == image.shape

    def test_small_image_stays_full_size(self):
        # 长边不超过 trigger 时不裁剪，行为与改动前一致
        model = make_sd()
        image, mask = make_case(height=600, width=600, box=(200, 200, 400, 400))
        out = model(image.copy(), mask.copy(), crop_cfg())

        assert model.forward_shapes == [(600, 600)]
        assert out.shape == image.shape


class TestEraseStillWorks:
    def test_crop_unchanged(self):
        model = make_erase()
        image, mask = make_case()
        out = model(image.copy(), mask.copy(), crop_cfg())

        assert model.forward_shapes == [(760, 760)]
        assert out.shape == image.shape


# ---------------------------------------------------------------------------
# config.json 的 hd_strategy_crop_margin 覆盖请求值
# ---------------------------------------------------------------------------
class TestCropMarginConfig:
    def test_default_is_128(self):
        assert ApiConfig.model_fields["hd_strategy_crop_margin"].default == 128

    def test_config_overrides_request_value(self, tmp_path):
        cfg = _minimal_config(tmp_path)  # model=cv2：免权重
        cfg.hd_strategy_crop_margin = 321
        api = Api(FastAPI(), cfg)

        req = InpaintRequest(hd_strategy_crop_margin=128)
        api._inpaint_blocking(req, image_bytes=_png_image(), mask_bytes=_png_mask())

        assert req.hd_strategy_crop_margin == 321


# ---------------------------------------------------------------------------
# config.json 的 hd_strategy 是默认值，请求里的显式值优先
# ---------------------------------------------------------------------------
class TestServerDefaultStrategy:
    """WebUI 的「跟随服务端」发空串，由 `_inpaint_blocking` 落到 config.json。

    显式值必须优先，否则 `iopaint run --config`（直接构造 InpaintRequest）
    和手写请求都会被服务端配置盖掉。
    """

    def test_config_default_is_crop(self) -> None:
        assert ApiConfig.model_fields["hd_strategy"].default is HDStrategy.CROP

    def test_request_default_stays_crop(self) -> None:
        """批处理不带 hd_strategy 时仍是 Crop，与加这个配置项之前一致。"""
        assert InpaintRequest().hd_strategy == HDStrategy.CROP

    def test_blank_request_falls_back_to_config(self, tmp_path: Path) -> None:
        cfg = _minimal_config(tmp_path)
        cfg.hd_strategy = HDStrategy.DYNAMIC
        api = Api(FastAPI(), cfg)

        req = InpaintRequest(hd_strategy="")
        api._inpaint_blocking(req, image_bytes=_png_image(), mask_bytes=_png_mask())

        assert req.hd_strategy == HDStrategy.DYNAMIC

    def test_explicit_request_wins_over_config(self, tmp_path: Path) -> None:
        cfg = _minimal_config(tmp_path)
        cfg.hd_strategy = HDStrategy.DYNAMIC
        api = Api(FastAPI(), cfg)

        req = InpaintRequest(hd_strategy=HDStrategy.ORIGINAL)
        api._inpaint_blocking(req, image_bytes=_png_image(), mask_bytes=_png_mask())

        assert req.hd_strategy == HDStrategy.ORIGINAL

    def test_server_config_exposes_default(self, tmp_path: Path) -> None:
        cfg = _minimal_config(tmp_path)
        cfg.hd_strategy = HDStrategy.DYNAMIC
        api = Api(FastAPI(), cfg)

        assert api.api_server_config().hdStrategy == "Dynamic"


class TestFormBlankStrategy:
    """multipart 表单不指定策略时跟随服务端 config.json。

    表单的 `hd_strategy` 默认就是空串（`InpaintForm`），而 `_inpaint_blocking`
    把空串解析成 `config.hd_strategy`；`InpaintRequest` 自己的默认值仍是 Crop，
    所以批处理 `iopaint run --config` 那条路径不受服务端配置影响。

    FastAPI 会把表单里的空字符串当成「未提供」抬成字段默认值
    (`fastapi/dependencies/utils.py:_get_multidict_value` 的 `value == ""`)，
    字段默认值也是空串时两边一致，不需要额外重建。
    """

    @staticmethod
    def _to_request(data: dict) -> "InpaintRequest":
        from iopaint.api import _inpaint_request_from_form
        from iopaint.schema import InpaintForm

        return _inpaint_request_from_form(InpaintForm(**data))

    def test_blank_form_field_stays_blank(self) -> None:
        assert self._to_request({"hd_strategy": ""}).hd_strategy == ""

    def test_absent_form_field_also_stays_blank(self) -> None:
        """不指定策略的客户端跟随服务端，而不是硬编码 Crop。"""
        assert self._to_request({}).hd_strategy == ""

    def test_explicit_form_field_passes_through(self) -> None:
        req = self._to_request({"hd_strategy": "Dynamic"})

        assert req.hd_strategy == HDStrategy.DYNAMIC

    def test_http_blank_field_uses_server_default(self, tmp_path: Path) -> None:
        """端到端：表单发空串 → 服务端 config.json 的 Dynamic 生效。"""
        assert self._posted_strategy(tmp_path, {"hd_strategy": ""}) == (
            HDStrategy.DYNAMIC
        )

    def test_http_absent_field_also_uses_server_default(
        self, tmp_path: Path
    ) -> None:
        assert self._posted_strategy(tmp_path, {}) == HDStrategy.DYNAMIC

    def test_http_explicit_field_overrides_config(self, tmp_path: Path) -> None:
        """浏览器显式选了策略时 config.json 不该再盖它。"""
        assert self._posted_strategy(tmp_path, {"hd_strategy": "Crop"}) == (
            HDStrategy.CROP
        )

    @staticmethod
    def _posted_strategy(tmp_path: Path, data: dict) -> str:
        from fastapi.testclient import TestClient

        cfg = _minimal_config(tmp_path)
        cfg.hd_strategy = HDStrategy.DYNAMIC
        api = Api(FastAPI(), cfg)
        original = api._inpaint_blocking
        seen: dict = {}

        def spy(req: InpaintRequest, *args: Any, **kwargs: Any) -> Any:
            result = original(req, *args, **kwargs)
            seen["hd_strategy"] = req.hd_strategy
            return result

        # setattr 而不是直接赋值：mypy 的 method-assign 会把后者当成改类方法
        setattr(api, "_inpaint_blocking", spy)
        client = TestClient(api.app)
        res = client.post(
            "/api/v1/inpaint",
            data=data,
            files={
                "image": ("a.png", _png_image(), "image/png"),
                "mask": ("m.png", _png_mask(), "image/png"),
            },
        )

        assert res.status_code == 200, res.text
        return seen["hd_strategy"]
