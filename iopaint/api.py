import asyncio
import gzip
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    MutableMapping,
    Optional,
    Tuple,
    Type,
    Union,
)

import anyio
import cv2
import numpy as np
import socketio
import torch


def _torch_major_minor() -> tuple:
    """torch 的主/次版本号；解析失败当作新版本（旧版专用开关一律不调）。"""
    try:
        return tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    except ValueError:
        return (99, 99)


try:
    torch._C._jit_override_can_fuse_on_cpu(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
    torch._C._jit_set_texpr_fuser_enabled(False)
    # nvfuser 在 torch 2.2 已移除，这个开关只剩「空操作 + init.cpp 的 C++ 警告」；
    # 2.1 及更早它仍会真的关掉 fuser（lama/zits 的 TorchScript 依赖它），故按版本调用。
    if _torch_major_minor() < (2, 2):
        torch._C._jit_set_nvfuser_enabled(False)
    torch._C._jit_set_profiling_mode(False)
except Exception:
    pass

import uvicorn
from PIL import Image, UnidentifiedImageError
from fastapi import APIRouter, FastAPI, Form, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import HTTPException, RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from starlette.types import Scope
from loguru import logger
from pydantic import ValidationError
from socketio import AsyncServer

from iopaint.const import (
    INTERACTIVE_SEG_NAME,
    REALESRGAN_NAME,
    REMOVE_BG_NAME,
)
from iopaint.exceptions import ModelLoadError
from iopaint.file_manager import FileManager
from iopaint.helper import (
    load_img,
    decode_base64_to_image,
    pil_to_bytes,
    numpy_to_bytes,
    concat_alpha_channel,
    gen_frontend_mask,
    adjust_mask,
    is_private_host,
    jpeg_sampling_from_bytes,
    rasterize_mask_strokes,
    dilate_mask,
    EXTERNAL_MAX_IMAGE_PIXELS,
    PRIVATE_MAX_IMAGE_PIXELS,
)
from iopaint.model.utils import torch_gc
from iopaint.model_manager import ModelManager
from iopaint.revision_cache import RevisionCache, sha256_bytes
from iopaint.runtime import to_torch_device
from iopaint.plugins import build_plugins
from iopaint.plugins.base_plugin import BasePlugin
from iopaint.schema import (
    GenInfoForm,
    GenInfoResponse,
    ApiConfig,
    ServerConfigResponse,
    SwitchModelRequest,
    InpaintRequest,
    InpaintForm,
    ExportRequest,
    ExportForm,
    RunPluginRequest,
    SDSampler,
    PluginInfo,
    AdjustMaskRequest,
    RemoveBGModel,
    SwitchPluginModelRequest,
    ModelInfo,
    InteractiveSegModel,
    RealESRGANModel,
    Choices,
)

CURRENT_DIR = Path(__file__).parent.absolute().resolve()
WEB_APP_DIR = CURRENT_DIR / "web_app"

# 单个请求体上限（256MB）。12MP PNG 的 base64 约 15MB，留足余量；
# 超过则 413，避免超大 body 打爆内存（DOS-1）。
MAX_REQUEST_BODY_BYTES = 256 * 1024 * 1024

# 单个上传图片/掩膜文件部件的上限（48MB）。原来 schema 用 64M 字符卡 base64
# 字段，换成 multipart 后这条约束随 base64 一起消失，这里按解码后字节补回来：
# 64M 字符的 base64 正好约 48MB 原始字节。超过则 413，不读进内存再交给解码器。
MAX_UPLOAD_BYTES = 48 * 1024 * 1024

# /inpaint 的显示预览上限，与前端 Editor 的 IMAGE_CANVAS_MAX_PIXELS 一致：
# 编辑器最终只把这些像素画进显示画布，多出来的分辨率只会在网络上和浏览器
# 解码/缩放里浪费。超过这个值的图返回缩放后的 JPEG，逻辑尺寸放在响应头里。
PREVIEW_MAX_PIXELS = 16 * 1024 * 1024
PREVIEW_QUALITY = 92

# 不透明图在这个面积以上也返回全分辨率 JPEG 显示预览：canonical 像素仍在
# RevisionCache，/export 与后续编辑不受影响。下限取 0.5Mi 是因为源格式重编码
# 成本随面积线性上涨而 JPEG 几乎不变（同一张照片：0.5MP 18.4ms/1.07MB vs
# 2.2ms/182KB，1MP 35.4/1.95MB vs 4.0/292KB，4MP 134.6/6.26MB vs 16.1/0.77MB）：
# 4Mi 的旧下限把整个 0.5–4MP 手机照片区间留在最贵的一档里。低于 0.5Mi 的图
# PNG 只要 ≤18ms，继续保留 PNG —— 那是一份逐像素无损的响应字节，revision
# 被逐出/重启后客户端还能原样重传，不必报错。
PREVIEW_FULL_JPEG_MIN_PIXELS = 512 * 1024

# 插件模型在 ApiConfig / ServerConfigResponse 里是 enum 字段：先按同一枚举
# 校验再写回 config，否则非法值会让后续 /server-config 一直 500。
# 键用 const 里的插件名常量：这里不能为了拿 `.name` 去 import 插件类
# （remove_bg → rembg/timm，启动时用不到）。
PLUGIN_MODEL_ENUMS: Dict[str, Type[Choices]] = {
    REMOVE_BG_NAME: RemoveBGModel,
    REALESRGAN_NAME: RealESRGANModel,
    INTERACTIVE_SEG_NAME: InteractiveSegModel,
}


def _is_opaque(alpha_channel: Optional[np.ndarray]) -> bool:
    """alpha 是否存在且全 255（缺省即不透明）。

    判「全 255」用 `min()`：12MP 上 0.7ms，`(alpha == 255).all()` 要 4.5ms
    （前者只满一次，后者要先铺一张 12MB 的布尔数组）。上传解出的 alpha
    是隔行视图（strides=(16000,4)），min 仍比 all 快一个量级。
    """
    return alpha_channel is None or int(alpha_channel.min()) == 255


def _display_preview_jpeg(
    rgb: np.ndarray,
    alpha_channel: Optional[np.ndarray],
    force: bool = False,
    infos: Optional[Dict] = None,
) -> Optional[bytes]:
    """返回显示用 JPEG；`force` 时小图也编码，否则只处理超过上限的图。

    正常路径只处理 >PREVIEW_MAX_PIXELS 的图并缩放；`force=True` 由调用方
    对「不透明且面积在 PREVIEW_FULL_JPEG_MIN_PIXELS 之上」的图给出，返回
    全分辨率 JPEG。只在 revision 可用时调用：
    canonical 像素仍在服务端，/export 与后续编辑都不依赖这份有损字节；
    revision 不可用时继续回全分辨率源格式。

    `infos` 带源图的 ICC profile 时必须透传：解码不做色彩转换，字节仍是源
    色彩空间的数值，预览若丢掉 profile，浏览器按 sRGB 解释 Adobe RGB 的
    数值，画面会整体发暗（实测同一张 Adobe RGB JPEG，预览比 /export 暗
    约 8% 亮度），而 canonical 像素和导出都正常。
    """
    height, width = rgb.shape[:2]
    area = height * width
    if area <= PREVIEW_MAX_PIXELS:
        if not force:
            return None
        new_w, new_h = width, height
    else:
        scale = math.sqrt(PREVIEW_MAX_PIXELS / area)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
    arr = rgb
    if alpha_channel is not None:
        alpha = alpha_channel
        if alpha.shape[:2] != (height, width):
            alpha = cv2.resize(alpha, dsize=(width, height))
        if _is_opaque(alpha):
            # 全不透明：合成结果按定义就等于原图（a=1 时 rgb*1+255*0，再 clip
            # 与 astype 都是恒等），省掉 12MP 上 200ms 的 float32 全图运算。
            arr = rgb
        else:
            # JPEG 不支持 alpha，透明区域垫白底（与 /export 的 JPEG 分支一致）
            a = alpha.astype(np.float32)[:, :, np.newaxis] / 255.0
            arr = np.clip(
                rgb.astype(np.float32) * a + 255.0 * (1.0 - a), 0, 255
            ).astype(np.uint8)
    if (new_w, new_h) != (width, height):
        arr = cv2.resize(arr, dsize=(new_w, new_h), interpolation=cv2.INTER_AREA)
    return pil_to_bytes(
        arr, ext="jpeg", quality=PREVIEW_QUALITY, infos=infos or {}
    )


def _max_pixels_for_request(request: Optional[Request]) -> Optional[int]:
    """按来源限定单张图片的像素数。

    内网来源（回环/私有网段，见 helper.is_private_host）返回 None（不限制），
    外网来源沿用 1 亿像素上限。直连部署下 request.client.host 即真实来源 IP；
    取不到（None/无法解析）一律按外网处理。带 Forwarded / X-Forwarded-For /
    X-Real-IP 的请求说明前面有反向代理，对端地址不是真实来源，一律按外网
    处理；Docker -p 发布端口仍然看起来是内网地址，这是运维侧接受的选择。
    """
    host = request.client.host if request is not None and request.client else None
    if request is not None and any(
        request.headers.get(name)
        for name in ("forwarded", "x-forwarded-for", "x-real-ip")
    ):
        return EXTERNAL_MAX_IMAGE_PIXELS
    if is_private_host(host):
        return PRIVATE_MAX_IMAGE_PIXELS
    return EXTERNAL_MAX_IMAGE_PIXELS


def _inpaint_request_from_form(
    form: InpaintForm, present: Optional[set[str]] = None
) -> InpaintRequest:
    """multipart 表单 → `InpaintRequest`：笔迹是 JSON 文本部件，这里解码再校验。

    `present` 是表单里真实出现的文本字段名。FastAPI 把表单里缺失的 bool 当成
    未勾选的复选框填 `False`（`fastapi/dependencies/utils.py:_extract_form_body`
    的 `infer_false_if_missing`），会盖掉默认 True 的字段。前端不发
    `sd_keep_unmasked_area`，于是它被压成 False，`_pad_forward` 里那段合成整段
    失效，掩膜外全变成模型重建值。缺失的 bool 一律丢弃，交还给 schema 默认值。
    """
    data = form.model_dump(
        exclude={"image", "mask", "mask_strokes", "media_tab", "media_name"}
    )
    if present is not None:
        for key, value in list(data.items()):
            if isinstance(value, bool) and key not in present:
                del data[key]
    if form.mask_strokes:
        try:
            data["mask_strokes"] = json.loads(form.mask_strokes)
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=422, detail=f"mask_strokes is not valid JSON: {e}"
            ) from e
    try:
        return InpaintRequest(**data)
    except ValidationError as e:
        # 表单模型的字段约束在 FastAPI 里已经校验过一轮；这里只剩跨字段规则
        #（笔迹总点数），仍按 422 回，保持与 JSON 时代一致的错误形状。
        raise RequestValidationError(e.errors()) from e


def _decode_uploaded_image(
    raw: bytes, max_pixels: Optional[int], gray: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict, str]:
    """上传的图片字节 → numpy。非图片字节按 400 回，不是 500。"""
    try:
        return decode_base64_to_image(
            gray=gray, max_pixels=max_pixels, image_bytes=raw
        )
    except UnidentifiedImageError as e:
        raise HTTPException(status_code=400, detail="invalid image data") from e


async def _read_upload(
    file: Optional[UploadFile], name: str
) -> Optional[bytes]:
    """multipart 文件部件 → 字节。超过 `MAX_UPLOAD_BYTES` 直接 413。"""
    if file is None:
        return None
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{name} exceeds limit of {MAX_UPLOAD_BYTES} bytes",
        )
    return data


def _media_type_for_ext(ext: str) -> str:
    ext = ext.lower().lstrip(".")
    return {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "gif": "image/gif",
        "bmp": "image/bmp",
        "tif": "image/tiff",
        "tiff": "image/tiff",
    }.get(ext, f"image/{ext}")


def _subsampling_value(mode: str, source_sampling: Optional[int]) -> Optional[int]:
    if mode == "444":
        return 0
    if mode == "420":
        return 2
    if mode == "keep":
        return source_sampling
    return None


WEB_APP_NOT_BUILT_MSG = (
    "IOPaint web UI 还没构建（iopaint/web_app 是 gitignore 的构建产物）。\n"
    "请先构建前端：\n"
    "  cd web_app && npm install && npm run build\n"
    "  rm -rf iopaint/web_app && cp -r web_app/dist iopaint/web_app\n"
    "后端 API (/api/v1/*) 不受影响，可直接调用。"
)


class WebAppStaticFiles(StaticFiles):
    """挂在前端产物目录上的静态服务。

    `iopaint/web_app` 是 gitignore 的构建产物，源码 clone 里可能根本不存在。`check_dir=False`
    让 `iopaint start` 和测试不再依赖 `npm run build`。但 Starlette 每次请求都会跑
    check_config()，目录缺失时直接抛 RuntimeError（表现成 500 栈），所以覆盖成：目录不在
    就回一句可操作的 503，目录在了（哪怕是服务启动之后才 build 的）就正常发静态文件。

    另外补两件 Starlette 静态服务默认不做的事（首屏就靠这两个）：

    * gzip：首屏最大的资产是 565KB 的 `index-*.js`，gzip 后 187KB，不压等于让用户
      多下 3 倍字节。压缩结果按 (路径, mtime, size) 缓存，rebuild 后 mtime 变了自然
      失效；只有第一次请求付压缩成本（level 6 实测 18ms/565KB）。
    * Cache-Control：vite 的产物文件名带 content hash（`assets/index-CpQVOLFZ.js`），
      同一 URL 的内容永远不变 → `immutable` 一年，二次打开直接吃本地缓存；
      `index.html` 没有 hash，必须 `no-cache` 每次回源校验，否则 rebuild 之后
      浏览器还拿旧页面去引已经不存在的旧 chunk（白屏）。
    """

    ASSET_CACHE_CONTROL = "public, max-age=31536000, immutable"
    ENTRY_CACHE_CONTROL = "no-cache"

    GZIP_MIN_BYTES = 1024
    GZIP_COMPRESS_LEVEL = 6
    GZIP_SUFFIXES = (".js", ".mjs", ".css", ".html", ".json", ".svg", ".map", ".txt")
    # 一个进程只会发十来份产物，缓存超限直接清空，不值得写 LRU。
    GZIP_CACHE_LIMIT = 64

    def __init__(self, *args, **kwargs):
        kwargs["check_dir"] = False
        super().__init__(*args, **kwargs)
        self._gzip_cache: Dict[Tuple[str, int, int], bytes] = {}

    async def check_config(self):
        return None

    async def __call__(self, scope, receive, send):
        if not self.directory.is_dir():
            response = PlainTextResponse(WEB_APP_NOT_BUILT_MSG, status_code=503)
            await response(scope, receive, send)
            return
        await super().__call__(scope, receive, send)

    def _gzipped(
        self, path: Path, stat_result: os.stat_result, scope: Scope
    ) -> Optional[bytes]:
        """返回 gzip 后的响应体；不该压/压不了时返回 None。"""
        if scope.get("method") != "GET":  # HEAD 不发 body
            return None
        if path.suffix.lower() not in self.GZIP_SUFFIXES:
            return None
        if stat_result.st_size < self.GZIP_MIN_BYTES:
            return None
        headers = Headers(scope=scope)
        if "gzip" not in headers.get("accept-encoding", "").lower():
            return None
        key = (str(path), stat_result.st_mtime_ns, stat_result.st_size)
        cached = self._gzip_cache.get(key)
        if cached is not None:
            return cached
        try:
            compressed = gzip.compress(
                path.read_bytes(), compresslevel=self.GZIP_COMPRESS_LEVEL
            )
        except OSError:
            return None
        if len(self._gzip_cache) >= self.GZIP_CACHE_LIMIT:
            self._gzip_cache.clear()
        self._gzip_cache[key] = compressed
        return compressed

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        # 按请求路径判，不按响应类型：304（NotModifiedResponse）同样要拿到 immutable，
        # 否则同一份 assets 的命中缓存响应会退化成 no-cache。
        is_asset = path.startswith("assets/")
        cache_control = self.ASSET_CACHE_CONTROL if is_asset else self.ENTRY_CACHE_CONTROL
        response.headers["Cache-Control"] = cache_control
        if not is_asset or not isinstance(response, FileResponse):
            return response
        if response.status_code != 200 or response.stat_result is None:
            return response
        # Range 请求（206/分段）让 Starlette 原样处理：把整份文件换成压缩后的
        # 单块响应会把 Range 语义改掉，而 JS/CSS 本来也不会走 Range。
        if Headers(scope=scope).get("range"):
            return response
        body = await anyio.to_thread.run_sync(
            self._gzipped, Path(response.path), response.stat_result, scope
        )
        if body is None:
            # 同一 URL 对支持/不支持 gzip 的客户端会给出不同字节，告诉缓存层分开存
            response.headers["Vary"] = "Accept-Encoding"
            return response
        # 不带 ETag/Last-Modified：Starlette 的 304 判定发生在压缩之前、比的是未压缩
        # 文件的 etag，带上压缩后的 etag 会让条件请求永远不命中。而 gzip 的对象都是
        # assets/ 下 content-hash 命名 + immutable 一年的产物，本来不会重新校验；
        # 唯一没有 hash 的 index.html 只有 453 字节，低于阈值，永远走未压缩 + 304。
        return Response(
            content=body,
            status_code=200,
            media_type=response.media_type,
            headers={
                "Cache-Control": cache_control,
                "Content-Encoding": "gzip",
                "Vary": "Accept-Encoding",
            },
        )


def api_middleware(app: FastAPI):
    rich_available = False
    try:
        if os.environ.get("WEBUI_RICH_EXCEPTIONS", None) is not None:
            import anyio  # importing just so it can be placed on silent list
            import starlette  # importing just so it can be placed on silent list
            from rich.console import Console

            console = Console()
            rich_available = True
    except Exception:
        pass

    def handle_exception(request: Request, e: Exception):
        err = {
            "error": type(e).__name__,
            "detail": vars(e).get("detail", ""),
            "body": vars(e).get("body", ""),
            "errors": str(e),
        }
        if isinstance(e, ModelLoadError):
            # REL-1: 模型下载/加载失败原先 raise SystemExit 直接杀进程。
            # 现在转成 500，并把可读原因放到 detail 给前端展示。
            err["detail"] = f"模型加载失败：{e}"
        if not isinstance(
            e, HTTPException
        ):  # do not print backtrace on known httpexceptions
            message = f"API error: {request.method}: {request.url} {err}"
            if rich_available:
                print(message)
                console.print_exception(
                    show_locals=True,
                    max_frames=2,
                    extra_lines=1,
                    suppress=[anyio, starlette],
                    word_wrap=False,
                    width=min([console.width, 200]),
                )
            else:
                traceback.print_exc()
        status_code = vars(e).get("status_code", 500)
        # RFC 9110: 204 No Content / 304 Not Modified (and any response to a
        # HEAD request) must not carry a message body. h11 forces Content-Length
        # to 0 for them, so sending a body here lets the app crash with:
        #   h11._util.LocalProtocolError: Too much data for declared Content-Length
        if status_code in (204, 304) or request.method == "HEAD":
            return Response(status_code=status_code)
        return JSONResponse(status_code=status_code, content=jsonable_encoder(err))

    @app.middleware("http")
    async def exception_handling(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as e:
            return handle_exception(request, e)

    @app.middleware("http")
    async def body_size_limit(request: Request, call_next):
        # DOS-1: 请求体上限。image/mask 是 base64 字符串，schema 侧已按字段限长，
        # 这里再兜一层（防其它大 body 端点）。Content-Length 是快路径；
        # chunked / 无该头的请求按 ASGI receive 通道实际收到的字节累计，
        # 超限立刻停止读取并回 413，避免无界 body 流进 JSON/base64 解析。
        def too_large() -> JSONResponse:
            return JSONResponse(
                status_code=413,
                content={
                    "error": "RequestEntityTooLarge",
                    "detail": f"Request body too large (limit {MAX_REQUEST_BODY_BYTES} bytes)",
                    "body": "",
                    "errors": "",
                },
            )

        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit():
            if int(content_length) > MAX_REQUEST_BODY_BYTES:
                return too_large()

        receive = request._receive
        received = 0
        over_limit = False

        async def counting_receive() -> MutableMapping[str, Any]:
            nonlocal received, over_limit
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_REQUEST_BODY_BYTES:
                    over_limit = True
                    # 超限块不再交给下游：回一个结束消息让 body 解析立刻收尾，
                    # 响应由本中间件替换成 413。直接 raise 会被内层
                    # BaseHTTPMiddleware 的 task group 包成 ExceptionGroup 记成 500。
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        request._receive = counting_receive
        response = await call_next(request)
        return too_large() if over_limit else response

    @app.exception_handler(Exception)
    async def fastapi_exception_handler(request: Request, e: Exception):
        return handle_exception(request, e)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, e: HTTPException):
        return handle_exception(request, e)

    cors_options = {
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "allow_origins": ["*"],
        # 全站无 cookie/鉴权，credentials 没有用途；且 "origins=* + credentials=true"
        # 是规范禁止的组合（浏览器会直接拒绝响应）。见 SEC-3。
        "allow_credentials": False,
        "expose_headers": [
            "X-Seed",
            "X-Revision",
            "X-Internal-Format",
            "X-Image-Width",
            "X-Image-Height",
            "X-Image-Preview",
            "X-Image-Patch",
            "X-Total-Count",
        ],
    }
    app.add_middleware(CORSMiddleware, **cors_options)


global_sio: AsyncServer = None
# The event loop the ASGI app (and therefore the socketio server) runs on.
# Captured at startup; used to emit socketio events thread-safely from worker threads.
main_loop: Optional[asyncio.AbstractEventLoop] = None


def capture_main_loop():
    global main_loop
    main_loop = asyncio.get_running_loop()


def _log_emit_error(future):
    exc = future.exception()
    if exc is not None:
        logger.warning(f"Failed to emit socketio event: {exc}")


def emit_from_thread(sio, event: str, data=None):
    """Emit a socketio event from a non-async (worker) thread.

    socketio.AsyncServer.emit must run on the ASGI main event loop, so we
    schedule the coroutine there instead of creating a new event loop.
    """
    if main_loop is None:
        return
    try:
        future = asyncio.run_coroutine_threadsafe(sio.emit(event, data), main_loop)
    except Exception as e:
        logger.warning(f"Failed to emit {event}: {e}")
        return
    future.add_done_callback(_log_emit_error)


def diffuser_callback(pipe, step: int, timestep: int, callback_kwargs: Dict = None):
    if callback_kwargs is None:
        callback_kwargs = {}
    # self: DiffusionPipeline, step: int, timestep: int, callback_kwargs: Dict
    emit_from_thread(global_sio, "diffusion_progress", {"step": step})
    return {}


class Api:
    def __init__(self, app: FastAPI, config: ApiConfig):
        self.app = app
        self.config = config
        self.router = APIRouter()
        api_middleware(self.app)
        self.app.add_event_handler("startup", capture_main_loop)

        self.file_manager = self._build_file_manager()
        self.plugins = self._build_plugins()
        self.model_manager = self._build_model_manager()
        self.revision_cache = RevisionCache(
            max_bytes=self.config.revision_cache_mb * 1024 * 1024,
            delta_compress=self.config.delta_compress,
        )

        # fmt: off
        self.add_api_route("/api/v1/gen-info", self.api_geninfo, methods=["POST"], response_model=GenInfoResponse)
        self.add_api_route("/api/v1/server-config", self.api_server_config, methods=["GET"],
                           response_model=ServerConfigResponse)
        self.add_api_route("/api/v1/model", self.api_current_model, methods=["GET"], response_model=ModelInfo)
        self.add_api_route("/api/v1/model", self.api_switch_model, methods=["POST"], response_model=ModelInfo)
        self.add_api_route("/api/v1/inputimage", self.api_input_image, methods=["GET"])
        self.add_api_route("/api/v1/inpaint", self.api_inpaint, methods=["POST"])
        self.add_api_route("/api/v1/export", self.api_export, methods=["POST"])
        self.add_api_route("/api/v1/switch_plugin_model", self.api_switch_plugin_model, methods=["POST"])
        self.add_api_route("/api/v1/run_plugin_gen_mask", self.api_run_plugin_gen_mask, methods=["POST"])
        self.add_api_route("/api/v1/run_plugin_gen_image", self.api_run_plugin_gen_image, methods=["POST"])
        self.add_api_route("/api/v1/samplers", self.api_samplers, methods=["GET"])
        self.add_api_route("/api/v1/adjust_mask", self.api_adjust_mask, methods=["POST"])
        self.add_api_route("/api/v1/save_image", self.api_save_image, methods=["POST"])
        # fmt: on

        global global_sio
        self.sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
        # socketio_path 必须带 "/ws" 前缀：Starlette 的 Mount 会把完整路径
        # （/ws/socket.io/...）原样传给子应用，否则 engineio 匹配不到 "/socket.io"，
        # 请求会落到 FastAPI 上返回 404，前端就只能反复轮询。
        self.combined_asgi_app = socketio.ASGIApp(
            self.sio, self.app, socketio_path="/ws/socket.io"
        )
        # Mount socketio before the static file server: the "/" static mount would
        # otherwise shadow the "/ws" socket.io endpoint.
        self.app.mount("/ws", self.combined_asgi_app)
        # 前端产物可能不存在（见 WebAppStaticFiles），但不能因此挡住后端启动。
        self.app.mount("/", WebAppStaticFiles(directory=WEB_APP_DIR, html=True), name="assets")
        global_sio = self.sio

    def add_api_route(self, path: str, endpoint, **kwargs):
        return self.app.add_api_route(path, endpoint, **kwargs)

    def api_save_image(self, file: UploadFile):
        # 校验必须放在构造路径之前：output_dir 未配置时 `None / str` 会抛
        # TypeError → 500（D-14）
        if not self.config.output_dir or not self.config.output_dir.exists():
            raise HTTPException(
                status_code=400,
                detail="Output directory not configured or doesn't exist",
            )

        # Sanitize filename to prevent path traversal
        safe_filename = Path(file.filename or "").name  # Get just the filename component
        # Path("..").name 仍是 ".."，直接拼会指到上一级目录
        if not safe_filename or safe_filename in (".", ".."):
            raise HTTPException(status_code=400, detail="Invalid filename")

        # Construct the full path within output_dir
        output_path = self.config.output_dir / safe_filename

        # Read and write the file
        origin_image_bytes = file.file.read()
        with open(output_path, "wb") as fw:
            fw.write(origin_image_bytes)

    def api_current_model(self) -> ModelInfo:
        return self.model_manager.current_model

    def api_switch_model(self, req: SwitchModelRequest) -> ModelInfo:
        if req.name == self.model_manager.name:
            return self.model_manager.current_model
        self.model_manager.switch(req.name)
        return self.model_manager.current_model

    def api_switch_plugin_model(self, req: SwitchPluginModelRequest):
        if req.plugin_name in self.plugins:
            model_enum = PLUGIN_MODEL_ENUMS.get(req.plugin_name)
            if model_enum is not None and req.model_name not in model_enum.values():
                raise HTTPException(
                    422,
                    detail=(
                        f"invalid model '{req.model_name}' for plugin "
                        f"'{req.plugin_name}'"
                    ),
                )
            plugin = self.plugins[req.plugin_name]
            # CON-1: 换模型同样要独占插件（否则与正在进行的推理互踩）
            with plugin.lock:
                plugin.switch_model(req.model_name)
            if req.plugin_name == REMOVE_BG_NAME:
                self.config.remove_bg_model = req.model_name
            if req.plugin_name == REALESRGAN_NAME:
                self.config.realesrgan_model = req.model_name
            if req.plugin_name == INTERACTIVE_SEG_NAME:
                self.config.interactive_seg_model = req.model_name
            torch_gc()

    def api_server_config(self) -> ServerConfigResponse:
        plugins = []
        for it in self.plugins.values():
            plugins.append(
                PluginInfo(
                    name=it.name,
                    support_gen_image=it.support_gen_image,
                    support_gen_mask=it.support_gen_mask,
                )
            )

        return ServerConfigResponse(
            plugins=plugins,
            modelInfos=self.model_manager.get_available_models(),
            removeBGModel=self.config.remove_bg_model,
            removeBGModels=RemoveBGModel.values(),
            realesrganModel=self.config.realesrgan_model,
            realesrganModels=RealESRGANModel.values(),
            interactiveSegModel=self.config.interactive_seg_model,
            interactiveSegModels=InteractiveSegModel.values(),
            enableFileManager=self.file_manager is not None,
            enableAutoSaving=self.config.output_dir is not None,
            enableControlnet=self.model_manager.enable_controlnet,
            controlnetMethod=self.model_manager.controlnet_method,
            disableModelSwitch=False,
            isDesktop=False,
            samplers=self.api_samplers(),
            hdStrategy=self.config.hd_strategy.value,
            deviceNotice=self.model_manager.device_notice,
        )

    def api_input_image(self) -> FileResponse:
        if self.config.input is None:
            raise HTTPException(status_code=204, detail="No input image configured")

        if self.config.input.is_file():
            return FileResponse(self.config.input)
        raise HTTPException(status_code=404, detail="Input image not found")

    def api_geninfo(
        self, form: Annotated[GenInfoForm, Form()], request: Request
    ) -> GenInfoResponse:
        if form.file is not None:
            raw = form.file.file.read()
        elif form.media_tab is not None and form.media_name is not None:
            raw = self._read_media_file(form.media_tab, form.media_name)
        else:
            raise HTTPException(
                status_code=400, detail="file or media reference is required"
            )
        _, _, info = load_img(
            raw,
            return_info=True,
            max_pixels=_max_pixels_for_request(request),
        )
        parts = info.get("parameters", "").split("Negative prompt: ")
        prompt = parts[0].strip()
        negative_prompt = ""
        if len(parts) > 1:
            negative_prompt = parts[1].split("\n")[0].strip()
        return GenInfoResponse(prompt=prompt, negative_prompt=negative_prompt)

    def _read_media_file(self, tab: Literal["input", "output"], name: str) -> bytes:
        """FileManager 目录内的文件 → 原始字节；路径校验复用 `_get_file`。

        这是一条本机读盘路径，不经过 HTTP 上传，所以不需要 multipart 解析；
        仍按 `MAX_UPLOAD_BYTES` 限制单文件，避免外部客户端借 media 引用让
        服务端一次读入超大文件。
        """
        if self.file_manager is None:
            raise HTTPException(status_code=422, detail="file manager is not enabled")
        path = self.file_manager._get_file(tab, name)
        try:
            size = path.stat().st_size
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"media file exceeds limit of {MAX_UPLOAD_BYTES} bytes",
                )
            return path.read_bytes()
        except OSError as e:
            raise HTTPException(
                status_code=422, detail=f"cannot read media file: {name}"
            ) from e

    async def api_inpaint(
        self, form: Annotated[InpaintForm, Form()], request: Request
    ) -> Response:
        # 图片/掩膜是 multipart 文件部件：拿到的就是原始字节，省掉 33% 的
        # base64 膨胀和一次十几 MB 的 JSON 解析。
        image_bytes = await _read_upload(form.image, "image")
        mask_bytes = await _read_upload(form.mask, "mask")
        # Starlette 缓存了 request.form()，FastAPI 已经解析过一次，这里不重复读包体。
        req = _inpaint_request_from_form(form, set((await request.form()).keys()))
        if mask_bytes is None and req.mask_strokes is None:
            raise HTTPException(
                status_code=400, detail="mask or mask_strokes is required"
            )
        if image_bytes is None and not req.revision:
            if form.media_tab is not None and form.media_name is not None:
                image_bytes = self._read_media_file(form.media_tab, form.media_name)
            else:
                raise HTTPException(
                    status_code=400, detail="image or revision is required"
                )

        # PERF-1: base64 解码、后处理、PNG/JPEG 编码都是 CPU 密集操作。
        # 原实现里它们跑在事件循环上，一张 12MP 图的 PNG 编码就要 ~7s，
        # 期间整个服务（含 /api/v1/samplers 等轻请求）都会被卡住。
        # 连同模型推理一起整体放进线程池。
        loop = asyncio.get_running_loop()
        (
            res_img_bytes,
            ext,
            revision,
            internal_format,
            image_width,
            image_height,
            is_preview,
            patch_box,
        ) = await loop.run_in_executor(
            None,
            self._inpaint_blocking,
            req,
            _max_pixels_for_request(request),
            image_bytes,
            mask_bytes,
        )

        await self.sio.emit("diffusion_finish")

        headers = {
            "X-Seed": str(req.sd_seed),
            "X-Image-Width": str(image_width),
            "X-Image-Height": str(image_height),
        }
        if revision:
            headers["X-Revision"] = revision
        if internal_format:
            headers["X-Internal-Format"] = internal_format
        if is_preview:
            # 响应字节是有损显示预览（可能全分辨率、也可能已缩放），canonical
            # 像素只存在于 revision；客户端据此拒绝把这份字节当源图重传
            #（否则会永久降分辨率）。
            headers["X-Image-Preview"] = "1"
        if patch_box is not None:
            # 响应体只是画布上一块矩形（x,y,w,h，canonical 像素坐标）：客户端
            # 把它叠到上一帧上即可，逻辑尺寸仍以 X-Image-Width/Height 为准。
            headers["X-Image-Patch"] = ",".join(str(v) for v in patch_box)
        return Response(
            content=res_img_bytes,
            media_type=f"image/{ext}",
            headers=headers,
        )

    @staticmethod
    def _validate_rect(
        shape, enabled: bool, x: int, y: int, w: int, h: int, name: str
    ):
        """裁剪/扩展框必须与图像相交（DOS-1 的 handler 侧兜底）。"""
        if not enabled:
            return
        img_h, img_w = shape[:2]
        left = max(x, 0)
        top = max(y, 0)
        right = min(x + w, img_w)
        bottom = min(y + h, img_h)
        if right <= left or bottom <= top:
            raise HTTPException(
                400,
                detail=(
                    f"{name} rect ({x}, {y}, {w}x{h}) does not intersect "
                    f"image size ({img_w}x{img_h})"
                ),
            )

    @staticmethod
    def _region_hint(
        mask: np.ndarray, req: InpaintRequest, shape: Tuple[int, ...]
    ) -> Optional[Tuple[int, int, int, int]]:
        """模型可能改写的矩形，给 revision 的逐像素比较兜个范围。

        掩膜包围盒 + `hd_strategy_crop_margin`（CROP 策略会把盒外一圈一起送进
        网络，LaMa 这类擦除模型把整块 crop 结果贴回去）；用了 cropper 再把
        裁剪框并进来。**这只是性能提示**：猜小了 `_diff_hinted` 的盒外校验会
        发现不一致并退回全帧比较，不会漏掉变化。
        """
        rows = np.flatnonzero(mask.any(axis=1))
        if rows.size == 0:
            return None
        cols = np.flatnonzero(mask.any(axis=0))
        margin = int(req.hd_strategy_crop_margin)
        x1, y1 = int(cols[0]) - margin, int(rows[0]) - margin
        x2, y2 = int(cols[-1]) + 1 + margin, int(rows[-1]) + 1 + margin
        if req.use_croper:
            x1 = min(x1, req.croper_x)
            y1 = min(y1, req.croper_y)
            x2 = max(x2, req.croper_x + req.croper_width)
            y2 = max(y2, req.croper_y + req.croper_height)
        height, width = shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    def _inpaint_blocking(
        self,
        req: InpaintRequest,
        max_pixels: Optional[int] = EXTERNAL_MAX_IMAGE_PIXELS,
        image_bytes: Optional[bytes] = None,
        mask_bytes: Optional[bytes] = None,
    ) -> tuple:
        """同步版 inpaint：decode → inference → encode。跑在线程池里。

        `image_bytes` / `mask_bytes` 是请求上传的原始字节（multipart 文件部件）；
        revision 命中时**忽略上传的图片字节**，直接在当前 canonical 像素上
        继续推理；未命中才回退到旧路径，并在日志里写明三类原因。
        """
        # hd_strategy 留空 = 跟随服务端 config.json（WebUI 的「跟随服务端」选项）；
        # 显式值优先，批处理 `iopaint run --config` 因此不受影响。
        if not req.hd_strategy:
            req.hd_strategy = self.config.hd_strategy
        # 裁剪边距以服务端 config.json 为准（前端下发的是常量，不暴露给用户）
        req.hd_strategy_crop_margin = self.config.hd_strategy_crop_margin
        req.hd_strategy_crop_merge = self.config.hd_strategy_crop_merge
        req.hd_strategy_crop_merge_max_pixels = (
            self.config.hd_strategy_crop_merge_max_pixels
        )
        # 动态上下文参数同样以服务端配置为准（HTTP 表单不支持嵌套模型）
        req.dynamic_context = self.config.dynamic_context
        # Moebius 去噪步数以服务端配置为准；WebUI 不暴露这个旋钮
        req.moebius_steps = self.config.moebius_steps
        mask: Optional[np.ndarray] = None
        if mask_bytes is not None:
            mask, _, _, _ = _decode_uploaded_image(
                mask_bytes, max_pixels, gray=True
            )
            mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]

        raw_bytes = image_bytes
        source_hash: Optional[str] = None
        requested_revision = req.revision
        lease = None
        if req.revision:
            lease = self.revision_cache.begin_by_revision(req.revision)
            if lease is None:
                logger.info(
                    "revision cache miss: revision expired (evicted/restart); "
                    f"revision={req.revision[:16]}…"
                )
                if raw_bytes is None:
                    raise HTTPException(
                        status_code=410,
                        detail="revision expired; resend the image bytes",
                    )
        if lease is None and raw_bytes is not None:
            # 哈希推迟到真要查表时：12MP PNG 的 sha256 是 27ms，revision
            # 命中时上传的字节根本用不上。
            source_hash = sha256_bytes(raw_bytes)
            lease = self.revision_cache.begin_by_hash(source_hash)
            if lease is None:
                logger.info(
                    "revision cache miss: first import (upload hash not cached)"
                )
                self.revision_cache.stats["miss_first_import"] += 1

        if lease is not None:
            image = lease.image
            alpha_channel = lease.alpha
            infos = lease.infos
            ext = lease.ext
            source_sampling = lease.source_sampling
            logger.debug(
                f"revision cache hit: {image.shape[1]}x{image.shape[0]} "
                f"generation={lease.branch_generation()}"
            )
        else:
            assert raw_bytes is not None
            image, alpha_channel, infos, ext = _decode_uploaded_image(
                raw_bytes, max_pixels
            )
            source_sampling = (
                jpeg_sampling_from_bytes(raw_bytes) if raw_bytes else None
            )
            # 只有 JPEG 源才需要保留原始字节做 DCT 系数域导出
            keep_source = (
                raw_bytes
                if raw_bytes is not None and ext.lower() in ("jpg", "jpeg")
                else None
            )
            created = self.revision_cache.create(
                image,
                alpha_channel,
                ext,
                infos,
                source_sampling,
                keep_source,
                seed_hash=source_hash,
            )
            if created is not None:
                lease = self.revision_cache.begin_entry(created)

        logger.debug(f"image ext: {ext}")

        if mask is not None and image.shape[:2] != mask.shape[:2]:
            if lease is not None:
                lease.release()
            raise HTTPException(
                400,
                detail=f"Image size({image.shape[:2]}) and mask size({mask.shape[:2]}) not match.",
            )

        # DOS-1: schema 只给了坐标 ±16384 的量级边界，这里再对照真实图像尺寸
        # 校验矩形确实与图像相交——完全不相交的裁剪/扩展框会让下面
        # 得到空切片（shape=0），进而 forward 报难以理解的错误。
        # 校验必须在 try 内：提前 raise 也要走 finally 释放 revision lease。
        try:
            if mask is None:
                # 笔迹按原图尺寸栅格化，天然与 image 同尺寸。同样放在 try 内：
                # 栅格化抛出的异常也必须走 finally 释放 lease。
                assert req.mask_strokes is not None
                mask = rasterize_mask_strokes(image.shape, req.mask_strokes)
            # 笔迹/上传的 mask 常漏掉水印抗锯齿边，外扩几像素再推理
            mask = dilate_mask(mask, req.mask_dilate)
            self._validate_rect(
                image.shape,
                enabled=req.use_croper,
                x=req.croper_x,
                y=req.croper_y,
                w=req.croper_width,
                h=req.croper_height,
                name="cropper",
            )
            self._validate_rect(
                image.shape,
                enabled=req.use_extender,
                x=req.extender_x,
                y=req.extender_y,
                w=req.extender_width,
                h=req.extender_height,
                name="extender",
            )
            if req.use_extender and max_pixels is not None:
                # extender 会在原图外补画布（model/base.py:_do_outpainting），
                # 面积不受图片解码上限约束；按同一个 max_pixels 兜底，
                # 内网（max_pixels=None）仍按设计不限制。
                padding_l = max(0, -req.extender_x)
                padding_t = max(0, -req.extender_y)
                padding_r = max(
                    0, req.extender_x + req.extender_width - image.shape[1]
                )
                padding_b = max(
                    0, req.extender_y + req.extender_height - image.shape[0]
                )
                canvas_w = image.shape[1] + padding_l + padding_r
                canvas_h = image.shape[0] + padding_t + padding_b
                if canvas_w * canvas_h > max_pixels:
                    raise HTTPException(
                        413,
                        detail=(
                            f"extender canvas ({canvas_w}x{canvas_h}) exceeds "
                            f"limit of {max_pixels} pixels"
                        ),
                    )
            if cv2.countNonZero(mask) == 0:
                # 空掩膜 = 无操作。不跑推理，也不新增 revision。
                logger.info("empty mask: skip inference")
                result_rgb = image
            else:
                start = time.time()
                rgb_np_img = self.model_manager(image, mask, req)
                logger.info(f"process time: {(time.time() - start) * 1000:.2f}ms")
                if self.config.empty_cache_after_inpaint:
                    torch_gc()
                result_rgb = cv2.cvtColor(rgb_np_img, cv2.COLOR_BGR2RGB)

            revision = None
            delta_box = None
            if alpha_channel is not None and result_rgb.shape[:2] != image.shape[:2]:
                if req.use_extender:
                    # extender 把旧图贴在 (padding_l, padding_t)（见
                    # model/base.py:_do_outpainting）；旧 alpha 与新画布尺寸不同，
                    # 不能 resize。按几何重建，新补出的区域视为不透明。
                    old_h, old_w = alpha_channel.shape[:2]
                    padding_l = max(0, -req.extender_x)
                    padding_t = max(0, -req.extender_y)
                    new_alpha = np.full(
                        (result_rgb.shape[0], result_rgb.shape[1]),
                        255,
                        dtype=alpha_channel.dtype,
                    )
                    new_alpha[
                        padding_t : padding_t + old_h,
                        padding_l : padding_l + old_w,
                    ] = alpha_channel
                    alpha_channel = new_alpha
                else:
                    # 只有 extender 会改画布；其他路径出现尺寸变化就别猜 alpha，
                    # 宁可导出成不透明，也不要把旧 alpha resize 到新尺寸。
                    alpha_channel = None
            if lease is not None:
                revision = lease.commit(
                    result_rgb,
                    alpha=alpha_channel,
                    region=self._region_hint(mask, req, image.shape),
                )
                # commit 真正改写的矩形（本轮相对输入 canonical 的增量）；
                # outpainting 换画布时为 None。不额外算任何东西：这个 bbox 本来
                # 就是 `_commit_with_box` 里 `_bbox_of_diff` 的产物。
                delta_box = lease.delta_box
                # commit 后条目里的 alpha 才是 canonical，刷新本地副本
                alpha_channel = lease.alpha
                lease.release()
                lease = None
        finally:
            if lease is not None:
                lease.release()

        image_height, image_width = result_rgb.shape[:2]
        # 显示预览只在 canonical revision 可用时启用：此时 /export 和后续编辑都从
        # 服务端像素出发，响应字节只负责「看得见」。
        #
        # 超过 PREVIEW_MAX_PIXELS 的图无论源格式/透明度都缩成 JPEG（编辑器本来
        # 只画到这个尺寸）；`force` 另把「不透明且面积 ≥ PREVIEW_FULL_JPEG_MIN_PIXELS」
        # 的图中图升成全分辨率 JPEG，因为源格式的重编码成本随面积线性上涨而 JPEG
        # 几乎不变（12MP 实测每轮 JPEG 源 4.48MB→1.73MB、不透明 RGBA 源
        # 16.76MB→1.61MB）。这里不再限定 `ext == "png"`：源是 PNG 还是 JPEG/BMP/
        # TIFF 只影响丢掉 revision 时的回退格式，不该决定这一轮付多少编码成本。
        #
        # 真正透明的源不做 `force`：JPEG 没有 alpha，透明区域垫成白底后在深色
        # 主题下就是个白块。它们只在超过上限时返回缩小的合成 JPEG，与旧行为一致。
        preview = None
        patch_box: Optional[Tuple[int, int, int, int]] = None
        if revision and not self.config.stateless_lossless:
            area = image_width * image_height
            opaque = _is_opaque(alpha_channel)
            force_full_jpeg = (
                PREVIEW_FULL_JPEG_MIN_PIXELS <= area <= PREVIEW_MAX_PIXELS
                and opaque
            )
            # delta 预览：只编本轮真正改写的矩形，客户端把它叠到上一帧上。
            # 条件全部是必要的：
            # - `requested_revision` 非空：客户端手里确实有上一帧可以叠；首次
            #   导入（无 revision）时它只有原图位图，回整帧才不需要新协议分支；
            # - `force_full_jpeg` 已含「不透明 + 显示位图与逻辑像素 1:1」，
            #   叠一层就不需要 alpha 合成，也不需要坐标缩放；
            # - `delta_box` 非 None 等于「画布没变且确有像素变化」，outpainting
            #   换画布时 bbox 相对旧帧没有意义。
            # 编码仍是 q92 JPEG（与全帧同一编码器与参数），因此叠加后的误差
            # 与全帧重编码同阶：每个区域只会被 JPEG 编一次。
            if force_full_jpeg and delta_box is not None and requested_revision:
                x1, y1, x2, y2 = delta_box
                patch_box = (x1, y1, x2 - x1, y2 - y1)
                # 补丁只透传 ICC：色域必须与上一帧一致，否则叠上去会出现色差。
                # EXIF/DPI/注释对一块矩形没有意义，而一张带缩略图的 EXIF 就有
                # 几十 KB —— 对 4KB 的补丁来说是十倍的浪费。
                preview = _display_preview_jpeg(
                    result_rgb[y1:y2, x1:x2],
                    None,
                    force=True,
                    infos={"icc_profile": infos["icc_profile"]}
                    if infos.get("icc_profile")
                    else None,
                )
            else:
                preview = _display_preview_jpeg(
                    result_rgb,
                    alpha_channel,
                    force=force_full_jpeg,
                    infos=infos,
                )

        if preview is not None:
            wire_ext = "jpeg"
            internal_format = None
            res_img_bytes = preview
        else:
            rgb_res = concat_alpha_channel(result_rgb, alpha_channel)
            wire_ext = (
                self.config.wire_format if self.config.stateless_lossless else ext
            )
            internal_format = wire_ext if self.config.stateless_lossless else None
            res_img_bytes = pil_to_bytes(
                rgb_res,
                ext=wire_ext,
                quality=self.config.quality,
                infos=infos,
            )
        # 有损响应一律标预览：JPEG 源在小图上走 `else` 分支按 quality 重编码，
        # 字节同样不是 canonical 像素。不标的话前端会在 410 回退时把它当源图
        # 重传（web_app/src/lib/states.ts:757-772），每轮静默掉一次质。
        #
        # 仅在 revision 存在时标：没有 revision（缓存关闭）时这份字节就是客户端
        # 手里的唯一副本，前端拿它重传是正确行为，标成预览会反而让导出报错。
        is_preview = revision is not None and (
            preview is not None or wire_ext.lower() in ("jpg", "jpeg")
        )
        if revision and patch_box is None:
            # 把响应字节的 sha256 也登记为该 revision 的别名，老客户端
            # 下一轮原样上传上一轮响应时也能命中（无需前端改动）。
            # delta 补丁绝不登记：那几 KB 只是画布的一小块，被当成整图上传
            # 会把这个 revision 的 canonical 直接毁掉。
            self.revision_cache.alias(sha256_bytes(res_img_bytes), revision)
        return (
            res_img_bytes,
            wire_ext,
            revision,
            internal_format,
            image_width,
            image_height,
            is_preview,
            patch_box,
        )

    async def api_export(
        self, form: Annotated[ExportForm, Form()], request: Request
    ) -> Response:
        """唯一编码出口：canonical/上传像素 → 源格式的交付字节。"""
        image_bytes = await _read_upload(form.image, "image")
        req = ExportRequest(**form.model_dump(exclude={"image"}))
        if not req.revision and image_bytes is None:
            raise HTTPException(
                status_code=400, detail="revision or image is required"
            )

        image = alpha_channel = None
        infos: Dict = {}
        source_ext: Optional[str] = None
        source_sampling: Optional[int] = None
        source_bytes: Optional[bytes] = None
        changed_blocks: Optional[np.ndarray] = None

        if req.revision:
            snap = self.revision_cache.snapshot(req.revision)
            if snap is not None:
                (
                    image,
                    alpha_channel,
                    source_ext,
                    infos,
                    source_sampling,
                    source_bytes,
                    changed_blocks,
                ) = snap
            else:
                logger.info(
                    "export revision miss: revision expired (evicted/restart); "
                    f"revision={req.revision[:16]}…"
                )
                if image_bytes is None:
                    raise HTTPException(
                        status_code=410,
                        detail="revision expired; resend the image bytes",
                    )

        if image is None:
            assert image_bytes is not None
            raw = image_bytes
            image, alpha_channel, infos, decoded_ext = _decode_uploaded_image(
                raw, _max_pixels_for_request(request)
            )
            source_ext = decoded_ext
            source_sampling = jpeg_sampling_from_bytes(raw)
            source_bytes = raw

        assert source_ext is not None
        # config.json 的 export_force=True 时忽略请求里的编码参数，
        # 统一走 export_* 配置；未指定 export_format 时保留源图格式。
        forced = self.config.export_force
        if forced:
            fmt = (self.config.export_format or source_ext).lower().lstrip(".")
        else:
            fmt = (req.format or source_ext).lower().lstrip(".")
        if fmt == "jpg":
            fmt = "jpeg"
        is_jpeg = fmt in ("jpeg", "jpg")
        if forced:
            quality = self.config.export_quality
            sampling_mode = self.config.export_subsampling
        else:
            quality = (
                req.quality
                if req.quality is not None
                else self.config.export_quality
            )
            sampling_mode = req.subsampling or self.config.export_subsampling
        # export_mode 只在未强制路径参与 DCT 局部导出的门槛判断；
        # 强制路径总是整图重编码。
        export_mode = req.export_mode or self.config.export_mode

        # baseline JPEG 源 + 源格式 + 未强制改参数时，掩膜外块直接复用
        # 源 DCT 系数（逐块零损）。任何不满足都回退整图 full 编码。
        # export_force 下源量化表与强制质量/子采样不匹配，必须整图重编码。
        if (
            not forced
            and is_jpeg
            and export_mode == "dct_patch"
            and req.quality is None
            and req.subsampling is None
            and source_bytes is not None
            and changed_blocks is not None
            and format(source_ext).lower() in ("jpeg", "jpg")
        ):
            try:
                from iopaint.jpeg_dct import patch_jpeg

                patched = patch_jpeg(source_bytes, image, changed_blocks)
            except Exception as e:  # pragma: no cover - 兜底日志
                logger.warning(f"jpeg dct patch failed, fallback to full encode: {e}")
                patched = None
            if patched is not None:
                return Response(
                    content=patched,
                    media_type="image/jpeg",
                    headers={"X-Export-Mode": "dct_patch"},
                )

        subsampling = _subsampling_value(sampling_mode, source_sampling)
        encoder_input: Union[Image.Image, np.ndarray] = concat_alpha_channel(
            image, alpha_channel
        )
        if (
            is_jpeg
            and isinstance(encoder_input, np.ndarray)
            and encoder_input.ndim == 3
            and encoder_input.shape[2] == 4
        ):
            # JPEG 不支持 alpha：透明区域垫白底再转 RGB，避免
            # "cannot write mode RGBA as JPEG" 的 500。
            pil_rgba = Image.fromarray(encoder_input)
            background = Image.new("RGB", pil_rgba.size, (255, 255, 255))
            background.paste(pil_rgba, mask=pil_rgba.getchannel("A"))
            encoder_input = background
        data = pil_to_bytes(
            encoder_input,
            ext=fmt,
            quality=quality,
            infos=infos,
            subsampling=subsampling,
            png_compress_level=self.config.export_png_compress_level,
            # 只有强制覆盖导出的 WebP 才按 export_webp_lossless 决定
            # 有损/无损；普通请求保持 helper 默认的 lossless 行为。
            webp_lossless=self.config.export_webp_lossless if forced else True,
        )
        return Response(
            content=data,
            media_type=_media_type_for_ext(fmt),
            headers={"X-Export-Mode": "full"},
        )

    async def api_run_plugin_gen_image(
        self, req: RunPluginRequest, request: Request
    ) -> Response:
        ext = "png"
        if req.name not in self.plugins:
            raise HTTPException(status_code=422, detail="Plugin not found")
        if not self.plugins[req.name].support_gen_image:
            raise HTTPException(
                status_code=422, detail="Plugin does not support output image"
            )
        # PERF-1: decode + encode 与插件推理一起放进线程池
        loop = asyncio.get_running_loop()
        content = await loop.run_in_executor(
            None, self._plugin_gen_image_blocking, req, _max_pixels_for_request(request)
        )
        return Response(content=content, media_type=f"image/{ext}")

    def _plugin_gen_image_blocking(
        self,
        req: RunPluginRequest,
        max_pixels: Optional[int] = EXTERNAL_MAX_IMAGE_PIXELS,
    ) -> bytes:
        rgb_np_img, alpha_channel, infos, _ = decode_base64_to_image(
            req.image, max_pixels=max_pixels
        )
        plugin = self.plugins[req.name]
        # CON-1: 插件内部状态（模型句柄等）不接受并发重入；锁只包推理，
        # 解码/编码留在锁外
        with plugin.lock:
            bgr_or_rgba_np_img = plugin.gen_image(rgb_np_img, req)
        if self.config.empty_cache_after_inpaint:
            torch_gc()

        if bgr_or_rgba_np_img.shape[2] == 4:
            rgba_np_img = bgr_or_rgba_np_img
        else:
            rgba_np_img = cv2.cvtColor(bgr_or_rgba_np_img, cv2.COLOR_BGR2RGB)
            rgba_np_img = concat_alpha_channel(rgba_np_img, alpha_channel)

        return pil_to_bytes(
            Image.fromarray(rgba_np_img),
            ext="png",
            quality=self.config.quality,
            infos=infos,
        )

    async def api_run_plugin_gen_mask(
        self, req: RunPluginRequest, request: Request
    ) -> Response:
        if req.name not in self.plugins:
            raise HTTPException(status_code=422, detail="Plugin not found")
        if not self.plugins[req.name].support_gen_mask:
            raise HTTPException(
                status_code=422, detail="Plugin does not support output image"
            )
        loop = asyncio.get_running_loop()
        content = await loop.run_in_executor(
            None, self._plugin_gen_mask_blocking, req, _max_pixels_for_request(request)
        )
        return Response(content=content, media_type="image/png")

    def _plugin_gen_mask_blocking(
        self,
        req: RunPluginRequest,
        max_pixels: Optional[int] = EXTERNAL_MAX_IMAGE_PIXELS,
    ) -> bytes:
        rgb_np_img, _, _, _ = decode_base64_to_image(req.image, max_pixels=max_pixels)
        plugin = self.plugins[req.name]
        with plugin.lock:
            bgr_or_gray_mask = plugin.gen_mask(rgb_np_img, req)
        if self.config.empty_cache_after_inpaint:
            torch_gc()
        res_mask = gen_frontend_mask(bgr_or_gray_mask)
        return numpy_to_bytes(res_mask, "png")

    def api_samplers(self) -> List[str]:
        return [member.value for member in SDSampler.__members__.values()]

    def api_adjust_mask(self, req: AdjustMaskRequest, request: Request) -> Response:
        mask, _, _, _ = decode_base64_to_image(
            req.mask, gray=True, max_pixels=_max_pixels_for_request(request)
        )
        mask = adjust_mask(mask, req.kernel_size, req.operate)
        return Response(content=numpy_to_bytes(mask, "png"), media_type="image/png")

    def launch(self):
        self.app.include_router(self.router)
        # keep-alive 用 uvicorn 默认值；固定成超大值会让空闲连接永不回收，放大 fd/内存占用
        uvicorn.run(
            self.combined_asgi_app,
            host=self.config.host,
            port=self.config.port,
        )

    def _build_file_manager(self) -> Optional[FileManager]:
        if self.config.input and self.config.input.is_dir():
            logger.info(
                f"Input is directory, initialize file manager {self.config.input}"
            )

            return FileManager(
                app=self.app,
                input_dir=self.config.input,
                mask_dir=self.config.mask_dir,
                output_dir=self.config.output_dir,
            )
        return None

    def _build_plugins(self) -> Dict[str, BasePlugin]:
        return build_plugins(
            self.config.enable_interactive_seg,
            self.config.interactive_seg_model,
            self.config.interactive_seg_device,
            self.config.enable_remove_bg,
            self.config.remove_bg_device,
            self.config.remove_bg_model,
            self.config.enable_anime_seg,
            self.config.enable_realesrgan,
            self.config.realesrgan_device,
            self.config.realesrgan_model,
            self.config.enable_gfpgan,
            self.config.gfpgan_device,
            self.config.enable_restoreformer,
            self.config.restoreformer_device,
            self.config.no_half,
        )

    def _build_model_manager(self):
        return ModelManager(
            name=self.config.model,
            device=to_torch_device(self.config.device, self.config.gpu_id),
            no_half=self.config.no_half,
            force_fp16=self.config.force_fp16,
            low_mem=self.config.low_mem,
            torch_compile=self.config.torch_compile,
            disable_nsfw=self.config.disable_nsfw_checker,
            sd_cpu_textencoder=self.config.cpu_textencoder,
            local_files_only=self.config.local_files_only,
            cpu_offload=self.config.cpu_offload,
            callback=diffuser_callback,
        )
