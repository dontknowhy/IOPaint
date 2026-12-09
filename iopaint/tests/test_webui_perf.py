"""WebUI 性能路径：矢量掩膜、显示预览响应、ControlNet/BrushNet 模块缓存。

这些用例不加载权重，全部走 cv2 / 本地假模块，属于 fast suite。
"""
import base64
import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

import iopaint.model.controlnet as controlnet_module
from iopaint.api import (
    PREVIEW_MAX_PIXELS,
    Api,
    _display_preview_jpeg,
)
from iopaint.helper import rasterize_mask_strokes
from iopaint.tests.utils import multipart
from iopaint.model.brushnet import brushnet_wrapper
from iopaint.model.controlnet import ControlNet
from iopaint.schema import (
    ApiConfig,
    Device,
    InteractiveSegModel,
    MaskStroke,
    RealESRGANModel,
)


# ---------------------------------------------------------------------------
# 矢量掩膜
# ---------------------------------------------------------------------------


def test_rasterize_mask_strokes_round_caps_and_line_8() -> None:
    strokes = [MaskStroke(pts=[[10, 50], [110, 50]], size=5)]
    mask = rasterize_mask_strokes((100, 120), strokes)

    assert mask.shape == (100, 120)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}

    ys, xs = np.nonzero(mask)
    # LINE_8 不抗锯齿，圆头端点按 thickness//2 外扩到端点之外（方头会停在 10/110）
    assert xs.min() <= 8
    assert xs.max() >= 112
    assert ys.min() < 50 < ys.max()


def test_rasterize_mask_strokes_single_point_and_clipping() -> None:
    mask = rasterize_mask_strokes(
        (20, 20),
        [
            MaskStroke(pts=[[5, 5]], size=5),
            MaskStroke(pts=[[-100, 500], [500, -100]], size=3),
        ],
    )
    # 单点画成实心圆
    assert mask[5, 5] == 255
    # 越界坐标被夹到图像内（(-100,500)->(0,19)），不能抛异常
    assert mask[19, 0] == 255
    assert mask[0, 19] == 255


def test_rasterize_mask_strokes_empty() -> None:
    mask = rasterize_mask_strokes((16, 8), [])
    assert mask.shape == (16, 8)
    assert not mask.any()


def test_mask_stroke_schema_rejects_bad_geometry() -> None:
    with pytest.raises(ValidationError):
        MaskStroke(pts=[], size=4)
    with pytest.raises(ValidationError):
        MaskStroke(pts=[[1, 2]], size=0)
    with pytest.raises(ValidationError):
        MaskStroke(pts=[[1, 2, 3]], size=4)


# ---------------------------------------------------------------------------
# 显示预览响应
# ---------------------------------------------------------------------------


def _config(tmp_path: Path, **kwargs: Any) -> ApiConfig:
    return ApiConfig(
        host="127.0.0.1",
        port=8080,
        inbrowser=False,
        model="cv2",
        no_half=True,
        low_mem=False,
        cpu_offload=False,
        disable_nsfw_checker=True,
        local_files_only=True,
        cpu_textencoder=False,
        device=Device.cpu,
        input=None,
        mask_dir=None,
        output_dir=tmp_path,
        quality=95,
        empty_cache_after_inpaint=False,
        enable_interactive_seg=False,
        interactive_seg_model=InteractiveSegModel.vit_b,
        interactive_seg_device=Device.cpu,
        enable_remove_bg=False,
        remove_bg_device=Device.cpu,
        remove_bg_model="u2net",
        enable_anime_seg=False,
        enable_realesrgan=False,
        realesrgan_device=Device.cpu,
        realesrgan_model=RealESRGANModel.realesr_general_x4v3,
        enable_gfpgan=False,
        gfpgan_device=Device.cpu,
        enable_restoreformer=False,
        restoreformer_device=Device.cpu,
        **kwargs,
    )


def _client(tmp_path: Path, **kwargs: Any) -> Tuple[Api, TestClient]:
    api = Api(FastAPI(), _config(tmp_path, **kwargs))
    return api, TestClient(api.app)


def _png(width: int, height: int) -> bytes:
    arr = np.full((height, width, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg(width: int, height: int) -> bytes:
    arr = np.full((height, width, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _rgba_png(width: int, height: int, alpha: int) -> bytes:
    arr = np.full((height, width, 4), 120, dtype=np.uint8)
    arr[:, :, 3] = alpha
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _inpaint(client: TestClient, body: dict) -> Any:
    """`/inpaint` 是 multipart：body 里的 `image` 是原始字节，走文件部件。"""
    fields = dict(body)
    image = fields.pop("image", None)
    return client.post("/api/v1/inpaint", **multipart(fields, image=image))


def _decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_display_preview_is_bounded_jpeg() -> None:
    arr = np.full((4200, 4200, 3), (40, 90, 160), dtype=np.uint8)
    preview = _display_preview_jpeg(arr, None)

    assert preview is not None
    assert preview.startswith(b"\xff\xd8")
    image = _decode(preview)
    assert image.size[0] * image.size[1] <= PREVIEW_MAX_PIXELS
    assert image.size == (4096, 4096)


def test_display_preview_small_image_is_untouched() -> None:
    assert (
        _display_preview_jpeg(np.zeros((10, 10, 3), dtype=np.uint8), None)
        is None
    )


def test_display_preview_force_keeps_full_resolution() -> None:
    preview = _display_preview_jpeg(
        np.full((10, 10, 3), 90, dtype=np.uint8), None, force=True
    )
    assert preview is not None
    assert preview.startswith(b"\xff\xd8")
    assert _decode(preview).size == (10, 10)


def test_display_preview_skips_composite_for_opaque_alpha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """全不透明 alpha 的合成是恒等变换，不该做全分辨率 float32 运算。

    25MP 上那一步实测 530ms，跳过之后 123ms；把 `np.clip` 打成炸弹证明没走合成，
    再与「不带 alpha」的字节比较证明结果一致。
    """
    arr = np.full((4200, 4200, 3), 90, dtype=np.uint8)
    alpha = np.full((4200, 4200), 255, dtype=np.uint8)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("全不透明 alpha 不该走 float32 合成")

    monkeypatch.setattr(np, "clip", boom)
    preview = _display_preview_jpeg(arr, alpha)
    assert preview is not None

    monkeypatch.undo()
    assert preview == _display_preview_jpeg(arr, None)


def test_display_preview_composites_translucent_alpha() -> None:
    """全透明 alpha 必须垫白底，不能命中上一条的快路径。"""
    arr = np.zeros((4200, 4200, 3), dtype=np.uint8)
    alpha = np.zeros((4200, 4200), dtype=np.uint8)
    preview = _display_preview_jpeg(arr, alpha)
    assert preview is not None
    assert preview != _display_preview_jpeg(arr, None)


def test_display_preview_keeps_source_icc_profile() -> None:
    """预览必须带源 ICC：Adobe RGB 数值按 sRGB 解释会整体发暗。"""
    arr = np.full((4200, 4200, 3), (140, 120, 98), dtype=np.uint8)
    icc = b"fake-icc-profile-bytes"

    preview = _display_preview_jpeg(arr, None, infos={"icc_profile": icc})
    assert preview is not None
    assert _decode(preview).info.get("icc_profile") == icc
    assert b"fake-icc-profile-bytes" not in (_display_preview_jpeg(arr, None) or b"")


def test_inpaint_accepts_strokes_without_mask(tmp_path: Path) -> None:
    _, client = _client(tmp_path)
    resp = _inpaint(
        client,
        {
            "image": _png(64, 64),
            "mask_strokes": [
                {"pts": [[10, 10], [50, 50]], "size": 5},
            ],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["X-Image-Width"] == "64"
    assert resp.headers["X-Image-Height"] == "64"
    assert "X-Image-Preview" not in resp.headers
    assert resp.headers["X-Revision"]
    _decode(resp.content)


def test_inpaint_mid_size_opaque_png_returns_full_res_jpeg(tmp_path: Path) -> None:
    _, client = _client(tmp_path)
    resp = _inpaint(
        client,
        {
            # 4Mi：刚好进入全分辨率 JPEG 显示预览的区间，canonical 仍在 revision。
            "image": _png(2048, 2048),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("image/jpeg")
    assert resp.headers["X-Image-Width"] == "2048"
    assert resp.headers["X-Image-Height"] == "2048"
    assert resp.headers["X-Image-Preview"] == "1"
    assert resp.headers["X-Revision"]
    assert _decode(resp.content).size == (2048, 2048)


def test_inpaint_large_image_returns_display_preview(tmp_path: Path) -> None:
    _, client = _client(tmp_path)
    resp = _inpaint(
        client,
        {
            # 17.64MP：超过 16Mi 的预览上限。空笔迹 = 不跑推理，只测响应路径。
            "image": _png(4200, 4200),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("image/jpeg")
    assert resp.headers["X-Image-Width"] == "4200"
    assert resp.headers["X-Image-Height"] == "4200"
    assert resp.headers["X-Image-Preview"] == "1"
    image = _decode(resp.content)
    assert image.size[0] * image.size[1] <= PREVIEW_MAX_PIXELS


def test_inpaint_mid_size_jpeg_source_returns_display_preview(
    tmp_path: Path,
) -> None:
    """JPEG 源同样走全分辨率显示预览，并标记为预览。

    旧实现只在 `ext == "png"` 时走预览分支：JPEG 源虽按 quality 重编码（默认
    95）却不带 `X-Image-Preview`，前端在 410 回退时会把这份有损字节当源图重传，
    每轮静默掉一次质。
    """
    _, client = _client(tmp_path)
    resp = _inpaint(
        client,
        {
            "image": _jpeg(1024, 1024),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("image/jpeg")
    assert resp.headers["X-Image-Preview"] == "1"
    assert resp.headers["X-Revision"]
    assert _decode(resp.content).size == (1024, 1024)


def test_inpaint_small_jpeg_source_is_marked_preview(tmp_path: Path) -> None:
    """0.5Mi 以下不升成全分辨率预览，但 JPEG 源的有损字节仍要标记。"""
    _, client = _client(tmp_path)
    resp = _inpaint(
        client,
        {
            "image": _jpeg(256, 256),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("image/jpeg")
    assert resp.headers["X-Image-Preview"] == "1"


def test_inpaint_opaque_rgba_source_returns_display_preview(
    tmp_path: Path,
) -> None:
    """alpha 全 255 的源按不透明处理：不再付 RGBA PNG 的编码成本。

    12MP 实测 1051ms/16.76MB → 217ms/1.61MB，像素由 revision 保留。
    """
    _, client = _client(tmp_path)
    resp = _inpaint(
        client,
        {
            "image": _rgba_png(1024, 1024, 255),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("image/jpeg")
    assert resp.headers["X-Image-Preview"] == "1"


def test_inpaint_translucent_source_keeps_alpha_wire_format(
    tmp_path: Path,
) -> None:
    """真正透明的源保持源格式（PNG + alpha）：JPEG 会把透明区垫成白底。"""
    _, client = _client(tmp_path)
    resp = _inpaint(
        client,
        {
            "image": _rgba_png(1024, 1024, 128),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("image/png")
    # 无损字节可以当下一轮输入，不该被标成预览
    assert "X-Image-Preview" not in resp.headers
    assert _decode(resp.content).mode == "RGBA"


def test_inpaint_without_revision_never_marks_preview(tmp_path: Path) -> None:
    """缓存关闭时响应字节是客户端唯一副本，标成预览会让导出直接报错。"""
    _, client = _client(tmp_path, revision_cache_mb=0)
    resp = _inpaint(
        client,
        {
            "image": _jpeg(256, 256),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert "X-Revision" not in resp.headers
    assert "X-Image-Preview" not in resp.headers


def test_inpaint_without_mask_or_strokes_is_rejected(tmp_path: Path) -> None:
    _, client = _client(tmp_path)
    resp = _inpaint(client, {"image": _png(16, 16)})
    assert resp.status_code == 400
    assert "mask or mask_strokes" in resp.text


def test_large_image_without_cache_stays_full_resolution(tmp_path: Path) -> None:
    _, client = _client(tmp_path, revision_cache_mb=0)
    resp = _inpaint(
        client,
        {
            "image": _png(4200, 4200),
            "mask_strokes": [],
            "hd_strategy": "Original",
        },
    )
    assert resp.status_code == 200, resp.text
    assert "X-Revision" not in resp.headers
    assert resp.headers["content-type"].startswith("image/png")
    assert _decode(resp.content).size == (4200, 4200)


# ---------------------------------------------------------------------------
# ControlNet / BrushNet 模块缓存
# ---------------------------------------------------------------------------


class _FakeModule:
    def __init__(self, dtype: Any) -> None:
        self.dtype = dtype
        self.device: Any = None

    def to(self, device: Any) -> "_FakeModule":
        self.device = device
        return self


def _controlnet(
    cache: Optional[Dict[str, Any]], dtype: torch.dtype = torch.float16
) -> ControlNet:
    model = object.__new__(ControlNet)  # type: ignore[type-abstract]
    model.torch_dtype = dtype
    model.local_files_only = True
    model._controlnet_cache = cache
    return model


def test_controlnet_module_cache_reuses_latest_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    def fake_from_pretrained(
        pretrained_model_name_or_path: str, **kwargs: Any
    ) -> _FakeModule:
        loaded.append(pretrained_model_name_or_path)
        return _FakeModule(kwargs["torch_dtype"])

    monkeypatch.setattr(
        controlnet_module.ControlNetModel,
        "from_pretrained",
        fake_from_pretrained,
    )
    cache: dict = {}
    model = _controlnet(cache)

    first = model._load_controlnet("method-a")
    assert model._load_controlnet("method-a") is first
    assert loaded == ["method-a"]
    assert list(cache) == ["method-a"]

    model._load_controlnet("method-b")
    assert loaded == ["method-a", "method-b"]
    # 只留最近一个 method
    assert list(cache) == ["method-b"]

    # dtype 变了（fp32 OOM 回退 fp16）必须重载，不能把 fp32 挂到 fp16 pipeline
    model.torch_dtype = torch.float32
    model._load_controlnet("method-b")
    assert loaded == ["method-a", "method-b", "method-b"]


def test_controlnet_without_cache_does_not_retain_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    def fake_from_pretrained(
        pretrained_model_name_or_path: str, **kwargs: Any
    ) -> _FakeModule:
        loaded.append(pretrained_model_name_or_path)
        return _FakeModule(kwargs["torch_dtype"])

    monkeypatch.setattr(
        controlnet_module.ControlNetModel,
        "from_pretrained",
        fake_from_pretrained,
    )
    model = _controlnet(None)
    model._load_controlnet("method-a")
    model._load_controlnet("method-a")
    assert loaded == ["method-a", "method-a"]


def test_brushnet_module_cache_reuses_latest_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    def fake_from_pretrained(method: str, **kwargs: Any) -> _FakeModule:
        loaded.append(method)
        return _FakeModule(kwargs["torch_dtype"])

    monkeypatch.setattr(
        brushnet_wrapper.BrushNetModel,
        "from_pretrained",
        fake_from_pretrained,
    )
    cache: dict = {}
    first = brushnet_wrapper.load_brushnet_module(
        "brush-a", cache, torch.float16, True
    )
    assert (
        brushnet_wrapper.load_brushnet_module("brush-a", cache, torch.float16, True)
        is first
    )
    brushnet_wrapper.load_brushnet_module("brush-b", cache, torch.float16, True)
    assert loaded == ["brush-a", "brush-b"]
    assert list(cache) == ["brush-b"]


def test_model_manager_injects_module_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iopaint.model_manager import ModelManager

    monkeypatch.setattr(ModelManager, "scan_models", lambda self: [])
    monkeypatch.setattr(
        ModelManager, "_load", lambda self, name, device, **kwargs: (None, device)
    )
    manager = ModelManager("lama", torch.device("cpu"))

    assert manager.kwargs["controlnet_module_cache"] is manager.controlnet_module_cache
    assert manager.kwargs["brushnet_module_cache"] is manager.brushnet_module_cache


# ---------------------------------------------------------------------------
# CPU 路径：同一份输入别解两次、别为编码走 PIL 往返、revision 命中时别算源哈希
# ---------------------------------------------------------------------------


def test_inpaint_decodes_uploaded_bytes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """上传的图片字节只解码一次：冷请求 1 次，只带 revision 的请求 0 次。

    12MP PNG 解码是 272ms，重复解码会直接翻倍。
    """
    from iopaint import api as api_mod

    calls: list = []
    real = api_mod._decode_uploaded_image

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(api_mod, "_decode_uploaded_image", counting)
    _, client = _client(tmp_path)

    resp = _inpaint(
        client,
        {"image": _png(640, 480), "mask_strokes": [{"pts": [[10, 10]], "size": 8}]},
    )
    assert resp.status_code == 200
    assert len(calls) == 1, f"一次 inpaint 解码了 {len(calls)} 次上传字节"

    # 只带 revision 的后续请求根本不该碰上传字节
    calls.clear()
    revision = resp.headers["X-Revision"]
    resp = _inpaint(
        client, {"revision": revision, "mask_strokes": [{"pts": [[20, 20]], "size": 8}]}
    )
    assert resp.status_code == 200
    assert calls == [], "revision 命中还解码了上传字节"


def test_revision_hit_skips_source_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """带 revision 又重传图片时，上传字节只用于兜底查表，不该先算 sha256。

    12MP PNG 的 sha256 是 27ms。首轮 2 次（seed 哈希 + 响应字节别名），
    带 revision 的后续轮只剩别名那 1 次。
    """
    from iopaint import api as api_mod

    counts: list = []
    real = api_mod.sha256_bytes

    def counting(data: bytes) -> str:
        counts.append(1)
        return real(data)

    monkeypatch.setattr(api_mod, "sha256_bytes", counting)
    _, client = _client(tmp_path)
    image = _png(640, 480)

    first = _inpaint(
        client, {"image": image, "mask_strokes": [{"pts": [[10, 10]], "size": 8}]}
    )
    assert first.status_code == 200
    assert len(counts) == 2, f"首轮哈希次数 {len(counts)}（应为 seed + 别名 2 次）"

    counts.clear()
    second = _inpaint(
        client,
        {
            "revision": first.headers["X-Revision"],
            "image": image,
            "mask_strokes": [{"pts": [[20, 20]], "size": 8}]},
    )
    assert second.status_code == 200
    assert len(counts) == 1, f"revision 命中后仍算了 {len(counts)} 次哈希（应为别名 1 次）"


def test_png_response_skips_pil_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PNG 响应直接由 ndarray 编码，不再 `Image.fromarray` → `np.asarray` 来回拷。

    12MP 上这趟往返是 32ms；这里把 `Image.fromarray` 打成炸弹，PNG 路径仍须 200。
    """
    from PIL import Image as pil_image

    image = _png(640, 480)  # 先在前端侧造好 payload，别被下面的炸弹波及

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("PNG 响应路径不该再经过 Image.fromarray")

    monkeypatch.setattr(pil_image, "fromarray", boom)
    _, client = _client(tmp_path)

    resp = _inpaint(
        client,
        {"image": image, "mask_strokes": [{"pts": [[10, 10]], "size": 8}]},
    )
    assert resp.status_code == 200
    assert resp.headers["Content-Type"] == "image/png"

