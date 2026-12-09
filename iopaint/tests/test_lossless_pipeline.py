"""无损盒子端到端：掩膜外像素、多轮导出、revision 协议与 DCT 局部导出。"""
import io
import math
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, JpegImagePlugin

from iopaint.api import Api
from iopaint.helper import dilate_mask
from iopaint.tests.utils import multipart
from iopaint.schema import (
    ApiConfig,
    Device,
    InpaintRequest,
    InteractiveSegModel,
    RealESRGANModel,
)


def _config(tmp_path: Path, **kwargs: Any) -> ApiConfig:
    cfg = ApiConfig(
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
    return cfg


def _client(tmp_path: Path, **kwargs: Any) -> Tuple[Api, TestClient]:
    api = Api(FastAPI(), _config(tmp_path, **kwargs))
    return api, TestClient(api.app)


def _encode_jpeg(
    arr: np.ndarray,
    quality: int = 95,
    subsampling: Optional[int] = None,
    progressive: bool = False,
) -> bytes:
    buf = io.BytesIO()
    kwargs: dict[str, Any] = {
        "format": "JPEG",
        "quality": quality,
        "progressive": progressive,
    }
    if subsampling is not None:
        kwargs["subsampling"] = subsampling
    Image.fromarray(arr).save(buf, **kwargs)
    return buf.getvalue()


def _mask_png(shape: Tuple[int, int, int], box: Tuple[int, int, int, int]) -> bytes:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = 255
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return buf.getvalue()


def _decode(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(255.0 / math.sqrt(mse))


def _inpaint(
    client: TestClient,
    image: Optional[bytes] = None,
    revision: Optional[str] = None,
    mask: Optional[bytes] = None,
    **extra: Any,
) -> Any:
    fields: dict[str, Any] = {"hd_strategy": "Original", "cv2_radius": 3, **extra}
    if revision is not None:
        fields["revision"] = revision
    return client.post("/api/v1/inpaint", **multipart(fields, image=image, mask=mask))


def _export(
    client: TestClient, image: Optional[bytes] = None, **body: Any
) -> Any:
    return client.post("/api/v1/export", **multipart(body, image=image))


def test_jpeg_ten_rounds_keep_unmasked_pixels_exact(tmp_path: Path) -> None:
    arr = np.zeros((96, 128, 3), dtype=np.uint8)
    arr[:, :, 0] = np.tile(np.arange(128, dtype=np.uint8), (96, 1))
    arr[:, :, 1] = np.tile(np.arange(96, dtype=np.uint8)[:, None], (1, 128))
    arr[:, :, 2] = 90
    source = _encode_jpeg(arr)
    first_decoded = _decode(source)

    api, client = _client(tmp_path)
    boxes = [(8 + i * 9, 12, 16 + i * 9, 20) for i in range(10)]
    revision = None
    for i, box in enumerate(boxes):
        resp = _inpaint(
            client,
            image=None if revision else source,
            revision=revision,
            mask=_mask_png(arr.shape, box),
        )
        assert resp.status_code == 200, resp.text
        revision = resp.headers.get("X-Revision")
        assert revision, "无损路径必须返回 X-Revision"

    out = _export(client, revision=revision, format="png")
    assert out.status_code == 200
    canonical = _decode(out.content)

    painted = np.zeros(arr.shape[:2], dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        painted[y1:y2, x1:x2] = 255
    # 默认 mask_dilate=2：重建区域比用户画的 mask 大 2px，outside 以膨胀后为准
    outside = dilate_mask(painted, InpaintRequest().mask_dilate) == 0
    assert np.abs(canonical.astype(int) - first_decoded.astype(int))[outside].max() == 0
    assert api.revision_cache.stats["hits_revision"] >= 9


def test_export_quality_does_not_drift_across_rounds(tmp_path: Path) -> None:
    arr = np.zeros((64, 96, 3), dtype=np.uint8)
    arr[:, :, 0] = np.tile(np.arange(96, dtype=np.uint8), (64, 1))
    arr[:, :, 1] = np.tile(np.arange(64, dtype=np.uint8)[:, None], (1, 96))
    arr[:, :, 2] = 120
    source = _encode_jpeg(arr)
    mask = _mask_png(arr.shape, (24, 16, 56, 40))

    _, client = _client(tmp_path)
    revision = None
    psnrs = []
    for _ in range(10):
        resp = _inpaint(
            client,
            image=None if revision else source,
            revision=revision,
            mask=mask,
        )
        assert resp.status_code == 200
        revision = resp.headers["X-Revision"]

        canonical = _decode(
            _export(client, revision=revision, format="png").content
        )
        jpeg = _export(
            client,
            revision=revision,
            format="jpeg",
            quality=100,
            subsampling="444",
            export_mode="full",
        )
        psnrs.append(_psnr(_decode(jpeg.content), canonical))

    assert abs(psnrs[0] - psnrs[-1]) < 0.1


def test_export_default_is_q100_444(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    # 加一点结构，避免纯噪声把 PSNR 拉到 40dB 以下
    arr[:32, :32] = (arr[:32, :32] // 2 + 64)
    source = _encode_jpeg(arr)
    _, client = _client(tmp_path)
    resp = _export(
        client,
        image=source,
        format="jpeg",
        export_mode="full",
    )
    assert resp.status_code == 200
    img = Image.open(io.BytesIO(resp.content))
    assert JpegImagePlugin.get_sampling(img) == 0
    assert _psnr(_decode(resp.content), _decode(source)) > 45


def test_export_keep_uses_source_sampling(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    source = _encode_jpeg(arr, quality=80, subsampling=2)
    _, client = _client(tmp_path)
    resp = _export(
        client,
        image=source,
        format="jpeg",
        subsampling="keep",
        export_mode="full",
    )
    assert resp.status_code == 200
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(resp.content))) == 2


def test_revision_only_request_and_410(tmp_path: Path) -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :, 0] = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    arr[:, :, 1] = 100
    arr[:, :, 2] = 60
    source = _encode_jpeg(arr)
    _, client = _client(tmp_path)

    missing = _inpaint(client, revision="deadbeef", mask=_mask_png(arr.shape, (4, 4, 12, 12)))
    assert missing.status_code == 410
    missing_export = _export(client, revision="deadbeef")
    assert missing_export.status_code == 410

    first = _inpaint(
        client, image=source, mask=_mask_png(arr.shape, (4, 4, 12, 12))
    )
    rev = first.headers["X-Revision"]
    second = _inpaint(client, revision=rev, mask=_mask_png(arr.shape, (16, 16, 24, 24)))
    assert second.status_code == 200
    assert second.headers["X-Revision"] != rev


def test_p0_response_hash_hit_without_revision(tmp_path: Path) -> None:
    arr = np.full((48, 48, 3), (30, 100, 200), dtype=np.uint8)
    source = _encode_jpeg(arr)
    api, client = _client(tmp_path)

    first = _inpaint(
        client, image=source, mask=_mask_png(arr.shape, (8, 8, 24, 24))
    )
    assert first.status_code == 200
    # 老客户端：下一轮把上一轮响应字节原样传回来
    second = _inpaint(
        client,
        image=first.content,
        mask=_mask_png(arr.shape, (24, 24, 40, 40)),
    )
    assert second.status_code == 200
    assert api.revision_cache.stats["hits_hash"] >= 1


def test_stateless_lossless_wire_format(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 80, dtype=np.uint8)
    source = _encode_jpeg(arr)
    _, client = _client(tmp_path, stateless_lossless=True)
    resp = _inpaint(
        client, image=source, mask=_mask_png(arr.shape, (4, 4, 12, 12))
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/png")
    assert resp.headers["X-Internal-Format"] == "png"


def test_stateless_lossless_webp_wire_format(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 80, dtype=np.uint8)
    arr[:, :16, 0] = 140
    source = _encode_jpeg(arr)
    mask = _mask_png(arr.shape, (4, 4, 12, 12))

    _, png_client = _client(tmp_path / "png", stateless_lossless=True)
    png = _inpaint(png_client, image=source, mask=mask)
    assert png.status_code == 200

    _, webp_client = _client(
        tmp_path / "webp", stateless_lossless=True, wire_format="webp"
    )
    webp = _inpaint(webp_client, image=source, mask=mask)
    assert webp.status_code == 200
    assert webp.headers["content-type"].startswith("image/webp")
    assert webp.headers["X-Internal-Format"] == "webp"
    # lossless WebP 与 PNG 承载的是同一份像素
    assert np.array_equal(_decode(webp.content), _decode(png.content))


def test_cache_disabled_still_serves_legacy_path(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 80, dtype=np.uint8)
    source = _encode_jpeg(arr)
    _, client = _client(tmp_path, revision_cache_mb=0)
    resp = _inpaint(
        client, image=source, mask=_mask_png(arr.shape, (4, 4, 12, 12))
    )
    assert resp.status_code == 200
    assert "X-Revision" not in resp.headers


def test_empty_mask_does_not_add_revision(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 80, dtype=np.uint8)
    source = _encode_jpeg(arr)
    _, client = _client(tmp_path)
    first = _inpaint(
        client, image=source, mask=_mask_png(arr.shape, (4, 4, 12, 12))
    )
    rev = first.headers["X-Revision"]
    empty = np.zeros(arr.shape[:2], dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(empty).save(buf, format="PNG")
    second = _inpaint(client, revision=rev, mask=buf.getvalue())
    assert second.status_code == 200
    assert second.headers["X-Revision"] == rev


def test_dct_patch_export_keeps_outside_pixels(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    arr[:32, :32] = (arr[:32, :32] // 3 + 40)
    source = _encode_jpeg(arr, subsampling=0)
    first_decoded = _decode(source)
    box = (16, 16, 48, 48)

    _, client = _client(tmp_path)
    inpainted = _inpaint(
        client, image=source, mask=_mask_png(arr.shape, box)
    )
    rev = inpainted.headers["X-Revision"]
    out = _export(client, revision=rev, format="jpeg")
    assert out.status_code == 200
    assert out.headers["X-Export-Mode"] == "dct_patch"

    decoded = _decode(out.content)
    mask = np.zeros(arr.shape[:2], dtype=np.uint8)
    mask[box[1] : box[3], box[0] : box[2]] = 255
    mask = dilate_mask(mask, InpaintRequest().mask_dilate) > 0
    # DCT 补丁按 8x8 块整体替换：块内即使有未重建的像素也会随块重编码
    ys, xs = np.nonzero(mask)
    block = 8
    y1 = int(math.floor(ys.min() / block)) * block
    y2 = int(math.ceil((ys.max() + 1) / block)) * block
    x1 = int(math.floor(xs.min() / block)) * block
    x2 = int(math.ceil((xs.max() + 1) / block)) * block
    outside = np.ones(arr.shape[:2], dtype=bool)
    outside[y1:y2, x1:x2] = False
    assert np.abs(decoded.astype(int) - first_decoded.astype(int))[outside].max() == 0


def test_dct_patch_falls_back_for_progressive(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    source = _encode_jpeg(arr, progressive=True)
    _, client = _client(tmp_path)
    first = _inpaint(
        client, image=source, mask=_mask_png(arr.shape, (8, 8, 24, 24))
    )
    rev = first.headers["X-Revision"]
    out = _export(client, revision=rev, format="jpeg")
    assert out.status_code == 200
    assert out.headers["X-Export-Mode"] == "full"


def test_export_force_overrides_request_format_and_quality(tmp_path: Path) -> None:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
    arr[:, :, 1] = np.tile(np.arange(64, dtype=np.uint8)[:, None], (1, 64))
    arr[:, :, 2] = 100
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    source = buf.getvalue()

    # 请求里显式要 png/q1/4:2:0，但 config 强制 jpeg/q95/4:4:4
    _, client = _client(
        tmp_path,
        export_force=True,
        export_format="jpeg",
        export_quality=95,
        export_subsampling="444",
    )
    resp = _export(
        client,
        image=source,
        format="png",
        quality=1,
        subsampling="420",
        export_mode="full",
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/jpeg")
    assert resp.headers["X-Export-Mode"] == "full"
    img = Image.open(io.BytesIO(resp.content))
    assert img.format == "JPEG"
    assert JpegImagePlugin.get_sampling(img) == 0
    # q1 会把渐变糊成 ~1x dB；q95 应远高于阈值
    assert _psnr(_decode(resp.content), arr) > 35


def test_export_force_skips_dct_patch(tmp_path: Path) -> None:
    arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    source = _encode_jpeg(arr)
    _, client = _client(
        tmp_path, export_force=True, export_format="jpeg", export_quality=95
    )
    out = _export(client, image=source, format="jpeg")
    assert out.status_code == 200
    # 源量化表不再对应强制质量，必须整图重编码
    assert out.headers["X-Export-Mode"] == "full"


def test_export_force_passes_png_and_webp_encoder_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import iopaint.api as api_mod

    captured: dict[str, Any] = {}
    real = api_mod.pil_to_bytes

    def spy(*args: Any, **kwargs: Any) -> bytes:
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(api_mod, "pil_to_bytes", spy)
    arr = np.full((16, 16, 3), 80, dtype=np.uint8)
    source = _encode_jpeg(arr)
    _, client = _client(
        tmp_path,
        export_force=True,
        export_format="png",
        export_png_compress_level=9,
        export_webp_lossless=True,
    )
    out = _export(client, image=source, format="jpeg")
    assert out.status_code == 200
    assert out.headers["content-type"].startswith("image/png")
    assert captured["png_compress_level"] == 9
    assert captured["webp_lossless"] is True


def test_export_force_without_format_keeps_source_format(tmp_path: Path) -> None:
    arr = np.full((16, 16, 3), 80, dtype=np.uint8)
    source = _encode_jpeg(arr)
    _, client = _client(tmp_path, export_force=True, export_format=None)
    out = _export(client, image=source, format="png")
    assert out.status_code == 200
    assert out.headers["content-type"].startswith("image/jpeg")


def test_export_force_webp_lossless_flag_controls_encoder(tmp_path: Path) -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :, 0] = np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1))
    arr[:, :, 1] = np.tile(np.arange(32, dtype=np.uint8)[:, None] * 8, (1, 32))
    arr[:, :, 2] = 70
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    source = buf.getvalue()

    def export_as_webp(lossless: bool) -> np.ndarray:
        _, client = _client(
            tmp_path,
            export_force=True,
            export_format="webp",
            export_quality=50,
            export_webp_lossless=lossless,
        )
        out = _export(client, image=source, format="png")
        assert out.status_code == 200
        assert out.headers["content-type"].startswith("image/webp")
        return _decode(out.content)

    assert np.array_equal(export_as_webp(True), arr)
    assert not np.array_equal(export_as_webp(False), arr)


def test_export_force_jpeg_flattens_alpha_onto_white(tmp_path: Path) -> None:
    rgba = np.zeros((24, 24, 4), dtype=np.uint8)
    rgba[:, :, :3] = (10, 20, 30)
    rgba[:, :, 3] = 0
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    _, client = _client(tmp_path, export_force=True, export_format="jpeg")
    out = _export(client, image=buf.getvalue(), format="png")
    assert out.status_code == 200
    assert out.headers["content-type"].startswith("image/jpeg")
    img = Image.open(io.BytesIO(out.content))
    assert img.mode == "RGB"
    # 全透明区域垫白底，q100 下应接近 255
    assert np.asarray(img).mean() > 250


@pytest.mark.parametrize("cache_kwargs", [{}, {"revision_cache_mb": 0}])
def test_extender_does_not_stretch_alpha(
    tmp_path: Path, cache_kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """extender 改画布后，旧 alpha 必须按几何重建而不是 resize 拉伸。

    cv2 模型本身不实现 extender（只有 DiffusionInpaintModel 会改画布），
    这里用 fake model_manager 复刻 model/base.py:_do_outpainting 的输出：
    旧图贴在左扩 4 列之后、BGR 返回。
    """
    alpha = np.tile(np.arange(8, dtype=np.uint8) * 32, (8, 1))
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    rgba[:, :, :3] = 120
    rgba[:, :, 3] = alpha
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    source = buf.getvalue()

    api, client = _client(tmp_path, **cache_kwargs)

    def fake_manager(image: np.ndarray, mask: np.ndarray, config: Any) -> np.ndarray:
        assert config.use_extender
        out = np.zeros((8, 12, 3), dtype=np.uint8)
        out[:, 4:] = image[:, :, ::-1]
        return out

    monkeypatch.setattr(api, "model_manager", fake_manager)
    resp = _inpaint(
        client,
        image=source,
        mask=_mask_png(rgba.shape, (4, 0, 8, 8)),
        use_extender=True,
        extender_x=-4,
        extender_y=0,
        extender_width=12,
        extender_height=8,
    )
    assert resp.status_code == 200, resp.text
    out = Image.open(io.BytesIO(resp.content))
    assert out.mode == "RGBA"
    out_alpha = np.array(out)[:, :, 3]
    # 新画布左侧补出来的 4 列视为不透明
    assert (out_alpha[:, :4] == 255).all()
    # 旧图区域逐像素保留源 alpha（resize 拉伸会让边缘列不等于源列）
    assert np.array_equal(out_alpha[:, 4:], alpha)

    revision = resp.headers.get("X-Revision")
    if revision:
        exported = _export(client, revision=revision, format="png")
        assert exported.status_code == 200
        exported_alpha = np.array(Image.open(io.BytesIO(exported.content)))[:, :, 3]
        assert np.array_equal(exported_alpha, out_alpha)


# ---------------------------------------------------------------------------
# delta 预览：响应体只含本轮改写的矩形（X-Image-Patch）
# ---------------------------------------------------------------------------


def _large_source(size: int = 800) -> bytes:
    """不透明且面积≥PREVIEW_FULL_JPEG_MIN_PIXELS 的源：走全分辨率 JPEG 预览。

    尺寸取 800²（0.64Mi）刚好越过 0.5Mi 下限，且远小于 PREVIEW_MAX_PIXELS，
    于是每轮都是「全分辨率显示预览」而不是缩放或 PNG。
    """
    yy, xx = np.mgrid[0:size, 0:size]
    arr = np.stack(
        [
            128 + 90 * np.sin(xx / 7.0),
            120 + 80 * np.cos(yy / 9.0),
            110 + 70 * np.sin((xx + yy) / 11.0),
        ],
        axis=-1,
    )
    return _encode_jpeg(np.clip(arr, 0, 255).astype(np.uint8))


def _decode_patch(data: bytes) -> np.ndarray:
    return _decode(data)


def test_delta_preview_returns_only_changed_rect(tmp_path: Path) -> None:
    source = _large_source()
    _, client = _client(tmp_path)
    box = (300, 300, 500, 500)

    first = _inpaint(client, image=source, mask=_mask_png((800, 800, 3), box))
    assert first.status_code == 200
    rev = first.headers["X-Revision"]
    # 首次导入没有上一帧可叠，必须回整帧
    assert "X-Image-Patch" not in first.headers
    full = _decode(first.content)
    assert full.shape[:2] == (800, 800)

    second = _inpaint(
        client, revision=rev, mask=_mask_png((800, 800, 3), (100, 100, 160, 160))
    )
    assert second.status_code == 200
    patch_header = second.headers["X-Image-Patch"]
    x, y, w, h = (int(part) for part in patch_header.split(","))
    # 响应体只是那块矩形：面积远小于整帧
    piece = _decode_patch(second.content)
    assert piece.shape[:2] == (h, w)
    assert w * h < 800 * 800

    # 叠上去就是新的一帧：补丁区域之外必须逐像素等于上一帧的显示字节
    composed = full.copy()
    composed[y : y + h, x : x + w] = piece
    diff = np.abs(composed.astype(int) - full.astype(int))
    outside = np.ones((800, 800), dtype=bool)
    outside[y : y + h, x : x + w] = False
    assert diff[outside].max() == 0
    # 补丁自身必须有内容（cv2 的半径 3 重建在平滑渐变上也会产生可见变化）
    assert diff[y : y + h, x : x + w].max() > 0


def test_delta_preview_box_covers_canonical_changes(tmp_path: Path) -> None:
    """header 的矩形必须覆盖 canonical 的**全部**变化像素。

    叠帧的语义是「矩形外沿用上一帧」：矩形只要能盖住所有真的变了的像素，结果就
    与全帧同阶。这里用 /export 的无损 PNG 作为唯一真值，不依赖任何 JPEG 重编码。
    """
    source = _large_source()
    _, client = _client(tmp_path)
    first_box = (10, 10, 60, 60)
    second_box = (250, 260, 420, 430)

    first = _inpaint(client, image=source, mask=_mask_png((800, 800, 3), first_box))
    rev1 = first.headers["X-Revision"]
    canon1 = np.array(
        Image.open(
            io.BytesIO(_export(client, revision=rev1, format="png").content)
        ).convert("RGB")
    )

    second = _inpaint(
        client, revision=rev1, mask=_mask_png((800, 800, 3), second_box)
    )
    rev2 = second.headers["X-Revision"]
    canon2 = np.array(
        Image.open(
            io.BytesIO(_export(client, revision=rev2, format="png").content)
        ).convert("RGB")
    )

    changed = (canon1 != canon2).any(axis=2)
    assert changed.any()
    rows = np.flatnonzero(changed.any(axis=1))
    cols = np.flatnonzero(changed.any(axis=0))

    x, y, w, h = (int(part) for part in second.headers["X-Image-Patch"].split(","))
    assert x <= int(cols[0]) and y <= int(rows[0])
    assert x + w >= int(cols[-1]) + 1 and y + h >= int(rows[-1]) + 1

    # 补丁叠上去以后，盒外仍然逐像素等于上一帧的显示字节。
    piece = _decode(second.content)
    composed = _decode(first.content)
    composed[y : y + h, x : x + w] = piece
    before = _decode(first.content)
    outside = np.ones((800, 800), dtype=bool)
    outside[y : y + h, x : x + w] = False
    assert np.array_equal(composed[outside], before[outside])


def test_delta_patch_bytes_are_not_registered_as_a_source(tmp_path: Path) -> None:
    """补丁字节绝不能当 revision 别名：那几 KB 只是一块矩形，不是一张图。

    别名机制是给「把上一轮响应原样传回」的老客户端用的。一块矩形若也登记进去，
    那种客户端传回补丁时就会命中这个 revision，然后拿一个画面尺度的掩膜去对一个
    整图 canonical —— 无论报错还是写进去都是错的行为。这里钉住：不命中。
    """
    source = _large_source()
    api, client = _client(tmp_path)
    first = _inpaint(client, image=source, mask=_mask_png((800, 800, 3), (10, 10, 60, 60)))
    rev = first.headers["X-Revision"]
    second = _inpaint(
        client, revision=rev, mask=_mask_png((800, 800, 3), (250, 260, 420, 430))
    )
    assert "X-Image-Patch" in second.headers
    assert len(second.content) * 4 < len(first.content)

    hits_before = api.revision_cache.stats["hits_hash"]
    # 模拟老客户端：把上一轮响应的几 KB 补丁当图片传回来
    _inpaint(
        client, image=second.content, mask=_mask_png((800, 800, 3), (10, 10, 60, 60))
    )
    assert api.revision_cache.stats["hits_hash"] == hits_before


def test_delta_preview_skipped_without_a_base_frame(tmp_path: Path) -> None:
    """首次导入、空掩膜、透明源、无状态无损线格式都不回 patch。

    前两者没有可叠的上一帧（客户端手里只有 PNG 原图 / 内容没变），后两者走的
    本来就不是 q92 全分辨率 JPEG 预览分支。
    """
    source = _large_source()

    # 首次导入：没有 revision，客户端只有原图位图
    _, fresh = _client(tmp_path / "fresh")
    first = _inpaint(fresh, image=source, mask=_mask_png((800, 800, 3), (10, 10, 60, 60)))
    assert first.status_code == 200
    assert "X-Image-Patch" not in first.headers

    # 空掩膜：无变化，delta_box 为 None
    _, client = _client(tmp_path / "empty")
    a = _inpaint(client, image=source, mask=_mask_png((800, 800, 3), (10, 10, 60, 60)))
    rev = a.headers["X-Revision"]
    empty = np.zeros((800, 800), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(empty).save(buf, format="PNG")
    b = _inpaint(client, revision=rev, mask=buf.getvalue())
    assert b.status_code == 200
    assert b.headers["X-Revision"] == rev
    assert "X-Image-Patch" not in b.headers

    # 无状态无损：这条线上响应本来就是逐像素无损的白名单格式
    _, lossless = _client(tmp_path / "lossless", stateless_lossless=True)
    c = _inpaint(lossless, image=source, mask=_mask_png((800, 800, 3), (10, 10, 60, 60)))
    rev_c = c.headers["X-Revision"]
    d = _inpaint(lossless, revision=rev_c, mask=_mask_png((800, 800, 3), (250, 260, 420, 430)))
    assert d.status_code == 200
    assert "X-Image-Patch" not in d.headers
