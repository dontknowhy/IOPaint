"""模型下载：镜像源重写 + 多线程分块下载 + 本机 CA 证书。

镜像：`https://github.com` → `https://ghfast.top/https://github.com`（次选
`https://gh-proxy.org/https://github.com`），`https://huggingface.co` → `https://hf-mirror.com`。GitHub 侧按
优先级逐个试，全失败自动回退直连；`IOPAINT_MIRROR=off` 整体关闭。HuggingFace 侧换源只能靠 `HF_ENDPOINT`
（huggingface_hub 在 import 时把 endpoint 固化成常量，事后改不动），所以由
`setup_download_env()` 在首次 import hub 之前写进环境——`iopaint/__init__.py` 调它。
用户自己设的 `HF_ENDPOINT` / `REQUESTS_CA_BUNDLE` 永远优先。

多线程：服务器支持 `Range` 且文件不小于 `MIN_MULTI_THREAD_SIZE` 时，按 `CHUNK_SIZE`
切块并发拉取，否则单流下载；并发数由 `IOPAINT_DOWNLOAD_THREADS`（默认 8，上限 16）
控制。镜像站普遍按连接限速，实测并发数几乎线性叠加，所以默认值不取 4。单块中途断流
在块内续传重试（`CHUNK_RETRIES` 次），不从文件头重来。数据先写 `<dst>.part`，成功后
才原子替换目标文件，失败只删 `.part`，不会留下半个"已下载"的模型。

证书：本机代理（caddy）把根 CA 装进的是系统证书库，而 Python 默认 cafile 通常是
certifi 的副本，不含它，于是下载直接 `SSL: CERTIFICATE_VERIFY_FAILED`。这里给自家
HTTPS 请求的 SSL 上下文追加系统 bundle（`load_verify_locations` 是叠加语义），并给
requests（huggingface_hub 用它）设 `REQUESTS_CA_BUNDLE`。
"""

from __future__ import annotations

import hashlib
import http.client
import os
import ssl
import threading
import time
import urllib.request
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import BinaryIO, Callable, Dict, List, Optional, Union

from loguru import logger

# key 是原始地址前缀，value 是镜像前缀列表：按顺序试，全失败再回直连。
# ghfast.top 实测比 gh-proxy.org 快（同一时间窗、同样 8 连接×4MB 拉 96MB：
# 2045 / 964 KiB/s vs 663 / 704 KiB/s），所以放第一位；gh-proxy.org 留着做第二候选，
# 单个公开代理随时可能下线。
DEFAULT_MIRRORS: Dict[str, List[str]] = {
    "https://github.com": [
        "https://ghfast.top/https://github.com",
        "https://gh-proxy.org/https://github.com",
    ],
    "https://huggingface.co": ["https://hf-mirror.com"],
}
HF_ENDPOINT_MIRROR = DEFAULT_MIRRORS["https://huggingface.co"][0]

MIRROR_ENV = "IOPAINT_MIRROR"
THREADS_ENV = "IOPAINT_DOWNLOAD_THREADS"
DEFAULT_DOWNLOAD_THREADS = 8
MAX_DOWNLOAD_THREADS = 16
# 分块小一点：镜像抖动时重试只重拉一块，尾巴也更容易填满
CHUNK_SIZE = 4 * 1024 * 1024
# 单块重试次数：镜像站经常在任意字节处断流，整份重下不可接受
CHUNK_RETRIES = 5
# 小文件开线程只多花握手时间
MIN_MULTI_THREAD_SIZE = 32 * 1024 * 1024
READ_BLOCK = 256 * 1024
# 探针只讨 1 个字节：206 的 Content-Range 就够算出总长，且大文件不会在探测阶段被完整下一遍
PROBE_RANGE = "bytes=0-0"
TIMEOUT = 30.0
USER_AGENT = "iopaint-downloader/1.0"
_DISABLED_VALUES = {"0", "off", "false", "no"}

# 系统证书库位置（Debian/Ubuntu/Arch 与 Fedora/RHEL 两种布局）。
# 只认 Linux 的这两个路径：macOS 的 /etc/ssl/cert.pem 是个很旧的全集，
# 拿它替换 certifi 反而会丢新根 CA。
SYSTEM_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
)


def mirrors_enabled() -> bool:
    return os.environ.get(MIRROR_ENV, "").strip().lower() not in _DISABLED_VALUES


def system_ca_bundle() -> Optional[str]:
    """系统证书库路径；找不到返回 None（Windows/macOS 走各自的默认信任）。"""
    for path in SYSTEM_CA_BUNDLES:
        if os.path.isfile(path):
            return path
    return None


def build_ssl_context() -> ssl.SSLContext:
    """默认校验（certifi）+ 系统 bundle 叠加。

    叠加而不是替换：`load_verify_locations` 追加到已有信任，所以本机代理的根 CA
    加进来以后，certifi 里系统库没有的那些根 CA 仍然生效。用户显式设了
    `SSL_CERT_FILE` / `SSL_CERT_DIR` 就完全交给 Python 自己的逻辑，不再插手。
    """
    context = ssl.create_default_context()
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return context
    bundle = system_ca_bundle()
    if bundle is None:
        return context
    try:
        context.load_verify_locations(cafile=bundle)
    except (OSError, ssl.SSLError) as e:
        logger.warning(f"Failed to load CA bundle {bundle}: {e}")
    return context


_SSL_CONTEXT: Optional[ssl.SSLContext] = None
_SSL_LOCK = threading.Lock()


def _ssl_context() -> ssl.SSLContext:
    global _SSL_CONTEXT
    with _SSL_LOCK:
        if _SSL_CONTEXT is None:
            _SSL_CONTEXT = build_ssl_context()
        return _SSL_CONTEXT


def setup_download_env() -> None:
    """在 import huggingface_hub / requests 之前调用一次：设镜像与 CA。"""
    if mirrors_enabled() and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = HF_ENDPOINT_MIRROR
    if os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE"):
        return
    bundle = system_ca_bundle()
    if bundle is not None:
        os.environ["REQUESTS_CA_BUNDLE"] = bundle


def drop_mirror_endpoint() -> bool:
    """把本模块设的镜像 endpoint 撤掉（直连 huggingface.co）。

    只撤自己设的默认值，返回是否真的改了环境；用户自己写死 `HF_ENDPOINT` 时
    这里不动，免得替用户做决定。必须在首次 import huggingface_hub 之前用，
    因为 hub 在 import 时就把 endpoint 固化成 `constants.ENDPOINT` 了。
    """
    if os.environ.get("HF_ENDPOINT") != HF_ENDPOINT_MIRROR:
        return False
    os.environ.pop("HF_ENDPOINT", None)
    return True


def default_threads() -> int:
    """每个文件的下载线程数，来自 `IOPAINT_DOWNLOAD_THREADS`（按上限夹逼）。"""
    try:
        value = int(os.environ.get(THREADS_ENV, ""))
    except ValueError:
        return DEFAULT_DOWNLOAD_THREADS
    return max(1, min(MAX_DOWNLOAD_THREADS, value))


def resolve_mirror(
    url: str, mirrors: Optional[Dict[str, Union[str, List[str]]]] = None
) -> str:
    """把原始 URL 换成首选镜像 URL；没有命中映射（或关了镜像）时原样返回。

    只回第一个候选；要全部候选用 `_mirror_urls`。
    """
    candidates = _mirror_urls(url, mirrors)
    return candidates[0] if candidates else url


def _mirror_urls(
    url: str, mirrors: Optional[Dict[str, Union[str, List[str]]]] = None
) -> List[str]:
    """命中映射时返回全部镜像 URL（按优先级），否则空列表。

    value 允许单个字符串（手写一个自定义镜像时的简便写法），这里统一成列表。
    """
    if not mirrors_enabled():
        return []
    table = DEFAULT_MIRRORS if mirrors is None else mirrors
    for prefix, mirror_value in table.items():
        host = prefix.split("://", 1)[-1]
        for scheme in ("https://", "http://"):
            base = scheme + host
            if url.startswith(base + "/"):
                rest = url[len(base) :]
                mirror_list = (
                    [mirror_value] if isinstance(mirror_value, str) else mirror_value
                )
                return [mirror + rest for mirror in mirror_list]
    return []


def _candidate_urls(url: str) -> List[str]:
    """按顺序试用的源：全部镜像，然后原址。"""
    return _mirror_urls(url) + [url]


class _Progress:
    """按 10% 打点的下载进度（多线程共享一个计数）。"""

    def __init__(self, total: int) -> None:
        self.total = total
        self.done = 0
        self._lock = threading.Lock()
        self._next = 10

    def add(self, count: int) -> None:
        if self.total <= 0:
            return
        with self._lock:
            self.done += count
            percent = self.done * 100 // self.total
            if percent >= self._next:
                logger.info(f"Download progress: {min(100, percent)}%")
                self._next = percent // 10 * 10 + 10


def _open(
    url: str, headers: Optional[Dict[str, str]] = None
) -> http.client.HTTPResponse:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, **(headers or {})}
    )
    return urllib.request.urlopen(request, timeout=TIMEOUT, context=_ssl_context())


def _total_from_content_range(value: str) -> int:
    """`bytes 0-0/12345` → 12345；解析不了返 0（转走单流下载）。"""
    total = value.rsplit("/", 1)[-1]
    return int(total) if total.isdigit() else 0


def _read_into(
    response: http.client.HTTPResponse,
    fh: BinaryIO,
    remaining: int,
    on_progress: Callable[[int], None],
) -> None:
    while remaining > 0:
        block = response.read(min(READ_BLOCK, remaining))
        if not block:
            raise IOError("unexpected end of stream")
        fh.write(block)
        remaining -= len(block)
        on_progress(len(block))


def _copy_stream(response: http.client.HTTPResponse, dst: str, length: int) -> None:
    progress = _Progress(length)
    with open(dst, "wb") as fh:
        if length > 0:
            _read_into(response, fh, length, progress.add)
        else:
            for block in iter(lambda: response.read(READ_BLOCK), b""):
                fh.write(block)
                progress.add(len(block))


def _fetch_range_once(
    url: str, dst: str, start: int, end: int, on_progress: Callable[[int], None]
) -> None:
    """拉 `[start, end)`，从 `start` 开始覆盖写。

    调用方负责传已经跳过的偏移（重试时续传），这里不管。
    """
    with _open(url, {"Range": f"bytes={start}-{end - 1}"}) as response:
        if response.status != 206:
            raise IOError(f"server ignored Range header (HTTP {response.status})")
        with open(dst, "r+b") as fh:
            fh.seek(start)
            _read_into(response, fh, end - start, on_progress)


def _fetch_range(
    url: str, dst: str, start: int, end: int, progress: _Progress
) -> None:
    """拉一块，断流就在块内续传重试。

    镜像站经常在任意字节处停住（不是 HTTP 错误，是 socket 读超时），整份重下代价
    太大，重拉一整块也浪费——慢镜像上一块 4MB 要几十秒。所以每次都从 `start +
    已写字节` 重新请求，只补后面那段。
    """
    written = 0

    def on_progress(count: int) -> None:
        nonlocal written
        written += count
        progress.add(count)

    for attempt in range(CHUNK_RETRIES):
        if start + written >= end:
            return
        try:
            _fetch_range_once(url, dst, start + written, end, on_progress)
            return
        except Exception:
            if attempt == CHUNK_RETRIES - 1:
                raise
            logger.info(
                f"Chunk {start}-{end} interrupted at +{written}, resuming "
                f"({attempt + 1}/{CHUNK_RETRIES})"
            )
            time.sleep(min(2**attempt, 8))


def _download_ranges(url: str, dst: str, total: int, threads: int) -> None:
    with open(dst, "wb") as fh:
        fh.truncate(total)
    progress = _Progress(total)
    ranges = [
        (start, min(start + CHUNK_SIZE, total)) for start in range(0, total, CHUNK_SIZE)
    ]
    pool = ThreadPoolExecutor(max_workers=min(threads, len(ranges)))
    try:
        futures = [
            pool.submit(_fetch_range, url, dst, start, end, progress)
            for start, end in ranges
        ]
        # 任一块失败就立刻重抛，不等其余块把整份文件读完（慢镜像上差别很大）
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for future in done:
            future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _download_one(url: str, dst: str, threads: int) -> None:
    """先探一次是否支持分块，再决定并发拉还是单流拉。

    探测用 `Range: bytes=0-0`（只要 1 个字节）：支持时回 206 + `Content-Range:
    bytes 0-0/12345`，总长就拿到了，大文件也不会在这一步被完整拉一遍。不支持时
    服务器回 200 + 整份文件，那就地写完。用 GET 而不是 HEAD：部分镜像/CDN 的
     HEAD 不给 Content-Length，或干脆不实现。
    """
    with _open(url, {"Range": PROBE_RANGE}) as response:
        if response.status != 206:
            _copy_stream(response, dst, int(response.headers.get("Content-Length") or 0))
            return
        total = _total_from_content_range(response.headers.get("Content-Range", ""))
    if total >= MIN_MULTI_THREAD_SIZE and threads > 1:
        _download_ranges(url, dst, total, threads)
        return
    with _open(url) as response:
        _copy_stream(response, dst, int(response.headers.get("Content-Length") or 0))


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _verify_sha256(path: str, expected: str) -> None:
    """校验完整文件的 sha256 前缀（torch.hub 的 `hash_prefix` 语义）。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if not actual.startswith(expected):
        _remove(path)
        raise IOError(f'invalid hash value (expected "{expected}", got "{actual}")')


def download_file(
    url: str,
    dst: Union[str, os.PathLike[str]],
    sha256_prefix: Optional[str] = None,
    threads: Optional[int] = None,
) -> str:
    """下载 url 到 dst：先镜像、失败回退直连；返回 dst 字符串。

    给了 `sha256_prefix` 就校验完整文件的 sha256 前缀，不匹配删文件并抛 IOError。
    所有候选都失败时抛最后一个异常，并保证不留下 `.part` 残片。`threads=None`
    取 `default_threads()`（`IOPAINT_DOWNLOAD_THREADS`，默认 4）。
    """
    target = os.fspath(dst)
    part = target + ".part"
    workers = (
        default_threads()
        if threads is None
        else max(1, min(MAX_DOWNLOAD_THREADS, threads))
    )
    last_error: Optional[BaseException] = None
    for candidate in _candidate_urls(url):
        try:
            _download_one(candidate, part, workers)
        except Exception as e:  # 网络 / HTTP 状态 / 写盘都可能失败，换下一个候选
            last_error = e
            logger.warning(f"Download failed from {candidate}: {e}")
            _remove(part)
            continue
        os.replace(part, target)
        if sha256_prefix:
            _verify_sha256(target, sha256_prefix)
        return target
    if last_error is None:
        raise IOError(f"no download source for {url}")
    raise last_error
