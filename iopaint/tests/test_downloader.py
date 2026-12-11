"""downloader.py：镜像重写、Range 分块多线程、单流回退、CA 证书与 failover。

用本机 `ThreadingHTTPServer` 提供真实 HTTP 响应，所以分块、`Content-Range`
解析、`.part` 落盘这几条路径都是端到端跑过的，不只测桩。
"""

import hashlib
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Tuple

import pytest

from iopaint import downloader

RequestLog = List[Tuple[str, str, str]]


class _Payload:
    """测试服务器共享状态：文件内容 + 是否支持 Range + 请求日志。"""

    def __init__(self, body: bytes, support_range: bool = True) -> None:
        self.body = body
        self.support_range = support_range
        self.requests: RequestLog = []
        self.status_for: Dict[str, int] = {}
        # 块起始偏移 → 接下来每次请求只吐多少字节就断（空了就正常吐完）
        self.abort_plan: Dict[int, List[int]] = {}
        self.abort_block_size = 1024
        self.lock = threading.Lock()


def _make_handler(
    payload: _Payload,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:  # 静音
            pass

        def do_GET(self) -> None:
            with payload.lock:
                payload.requests.append(
                    (
                        self.path,
                        self.headers.get("Range", ""),
                        self.headers.get("User-Agent", ""),
                    )
                )
            override = payload.status_for.get(self.path)
            if override is not None:
                self.send_response(override)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = payload.body
            range_header = self.headers.get("Range")
            if payload.support_range and range_header:
                start_s, _, end_s = range_header.split("=", 1)[1].partition("-")
                start = int(start_s)
                end = int(end_s) if end_s else len(body) - 1
                end = min(end, len(body) - 1)
                chunk = body[start : end + 1]
                with payload.lock:
                    limit = None
                    for base, plan in payload.abort_plan.items():
                        if base <= start < base + payload.abort_block_size and plan:
                            limit = plan.pop(0)
                            break
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                if limit is None:
                    self.wfile.write(chunk)
                    return
                # 少写几个字节再断链：客户端应当读到 EOF 而不是完整数据
                self.wfile.write(chunk[:limit])
                self.wfile.flush()
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


ServerFactory = Callable[..., Tuple[str, _Payload]]


@pytest.fixture
def server() -> Iterator[ServerFactory]:
    """起一个本地 HTTP 服务器；返回 (base_url, payload) 的工厂。"""
    servers: List[ThreadingHTTPServer] = []

    def _start(body: bytes, support_range: bool = True) -> Tuple[str, _Payload]:
        payload = _Payload(body, support_range)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(payload))
        httpd.daemon_threads = True
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        servers.append(httpd)
        addr = httpd.server_address
        # server_address 的类型标注是 tuple[Any, ...]；IPv4 下是 (str, int)，
        # 但 typeshed 允许 bytes，这里显式归一成 str。
        host = addr[0].decode() if isinstance(addr[0], bytes) else addr[0]
        return f"http://{host}:{addr[1]}", payload

    yield _start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture(autouse=True)
def _fast_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """把阈值调小，让几 KB 的测试载荷也走多线程分支。"""
    monkeypatch.setattr(downloader, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(downloader, "MIN_MULTI_THREAD_SIZE", 1024)
    monkeypatch.setattr(downloader, "READ_BLOCK", 256)
    # 重试退避在测试里没用，sleep 掉不然每个断流用例要多等几秒
    monkeypatch.setattr(downloader.time, "sleep", lambda _seconds: None)


@pytest.fixture(autouse=True)
def _clean_mirror_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("IOPAINT_MIRROR", "HF_ENDPOINT", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(key, raising=False)


class TestResolveMirror:
    def test_github_goes_through_ghfast(self) -> None:
        url = "https://github.com/Sanster/models/releases/download/lama/big-lama.pt"
        assert (
            downloader.resolve_mirror(url)
            == "https://ghfast.top/https://github.com"
            "/Sanster/models/releases/download/lama/big-lama.pt"
        )

    def test_github_mirrors_keep_fallback_order(self) -> None:
        """ghfast 优先，gh-proxy 留作第二候选，直连最后。"""
        url = "https://github.com/a/b.pt"
        assert downloader._candidate_urls(url) == [
            "https://ghfast.top/https://github.com/a/b.pt",
            "https://gh-proxy.org/https://github.com/a/b.pt",
            url,
        ]

    def test_huggingface_goes_through_hf_mirror(self) -> None:
        assert (
            downloader.resolve_mirror(
                "https://huggingface.co/org/model/resolve/main/a.bin"
            )
            == "https://hf-mirror.com/org/model/resolve/main/a.bin"
        )

    def test_http_scheme_is_rewritten_too(self) -> None:
        assert downloader.resolve_mirror("http://github.com/x/y.pt") == (
            "https://ghfast.top/https://github.com/x/y.pt"
        )

    def test_unknown_host_untouched(self) -> None:
        url = "https://example.com/model.pt"
        assert downloader.resolve_mirror(url) == url

    def test_host_without_path_is_untouched(self) -> None:
        # 只有 "https://github.com/" 这种带路径的才换，裸域名保持原样
        assert downloader.resolve_mirror("https://github.com") == "https://github.com"

    def test_env_off_disables_rewrite(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("IOPAINT_MIRROR", "off")
        url = "https://huggingface.co/a/b"
        assert downloader.resolve_mirror(url) == url
        assert downloader.mirrors_enabled() is False

    def test_custom_table_overrides_defaults(self) -> None:
        url = "https://github.com/a/b.pt"
        assert (
            downloader.resolve_mirror(url, {"https://github.com": "https://my.proxy"})
            == "https://my.proxy/a/b.pt"
        )


class TestContentRange:
    def test_parses_total(self) -> None:
        assert downloader._total_from_content_range("bytes 0-0/205669692") == 205669692

    def test_unknown_total_is_zero(self) -> None:
        assert downloader._total_from_content_range("bytes 0-0/*") == 0
        assert downloader._total_from_content_range("") == 0


class TestMultiThreadDownload:
    def test_ranges_split_into_chunks(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        body = bytes(range(256)) * 16  # 4096 字节 → 4 个 1024 分块
        base, payload = server(body)
        dst = tmp_path / "model.pt"

        downloader.download_file(base + "/model.pt", dst, threads=4)

        assert dst.read_bytes() == body
        # 探测一次 + 按 CHUNK_SIZE 并发分块，确实是多线程而不是单流
        range_requests = [r for r in payload.requests if r[1] != downloader.PROBE_RANGE]
        assert len(range_requests) >= 2
        assert not (tmp_path / "model.pt.part").exists()

    def test_part_file_gone_after_success(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        base, _ = server(b"x" * 4096)
        dst = tmp_path / "w.bin"
        downloader.download_file(base + "/w.bin", dst)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["w.bin"]

    def test_single_thread_forces_stream(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        body = b"y" * 4096
        base, payload = server(body)
        dst = tmp_path / "s.bin"

        downloader.download_file(base + "/s.bin", dst, threads=1)

        assert dst.read_bytes() == body
        # 只探一次（1 字节）+ 一次完整单流，没有按块并发
        assert [r[1] for r in payload.requests] == [downloader.PROBE_RANGE, ""]

    def test_server_without_range_support_streams(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        body = b"z" * 3000
        base, payload = server(body, support_range=False)
        dst = tmp_path / "n.bin"

        downloader.download_file(base + "/n.bin", dst, threads=4)

        assert dst.read_bytes() == body
        # 探测请求被当成完整响应就地写完，不该再发第二次
        assert len(payload.requests) == 1

    def test_partial_body_is_an_error(
        self, server: ServerFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Range 响应少给字节 → 抛错且不留 .part。"""

        def truncated(*args: object, **kwargs: object) -> None:
            raise IOError("unexpected end of stream")

        monkeypatch.setattr(downloader, "_fetch_range", truncated)
        base, _ = server(b"q" * 4096)
        dst = tmp_path / "t.bin"
        with pytest.raises(IOError):
            downloader.download_file(base + "/t.bin", dst, threads=4)
        assert not dst.exists()
        assert not (tmp_path / "t.bin.part").exists()

    def test_probe_requests_only_one_byte(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        """探针必须是 `bytes=0-0`：大文件不能因为探测而被完整下一遍。"""
        base, payload = server(b"a" * 4096)
        downloader.download_file(base + "/p.bin", tmp_path / "p.bin", threads=4)
        assert payload.requests[0][1] == "bytes=0-0"


class TestChunkResume:
    """镜像站会在任意字节处断流：必须块内续传，而不是整份或整块重下。"""

    def test_interrupted_chunk_resumes_from_offset(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        body = bytes(range(256)) * 16  # 4096 字节 → 4 块
        base, payload = server(body)
        # 第 1024 字节开头的块只给 300 字节就断
        payload.abort_plan[1024] = [300]
        dst = tmp_path / "resume.bin"

        downloader.download_file(base + "/resume.bin", dst, threads=4)

        assert dst.read_bytes() == body
        # 重试必须从块内中间偏移续，而不是再从 1024 重拉
        resumed = []
        for header in (r[1] for r in payload.requests):
            if not header.startswith("bytes="):
                continue
            start = int(header[len("bytes=") :].split("-", 1)[0])
            if 1024 < start < 2048:
                resumed.append(start)
        assert resumed, [r[1] for r in payload.requests]

    def test_repeated_interruption_still_completes(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        """同一块连断两次也能补完。"""
        body = b"m" * 4096
        base, payload = server(body)
        payload.abort_plan[1024] = [128, 128]
        dst = tmp_path / "twice.bin"

        downloader.download_file(base + "/twice.bin", dst, threads=4)

        assert dst.read_bytes() == body

    def test_gives_up_after_retries_without_leaving_part(
        self, server: ServerFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body = b"n" * 4096
        base, payload = server(body)
        payload.abort_plan[1024] = [16] * 10
        monkeypatch.setattr(downloader, "CHUNK_RETRIES", 2)
        dst = tmp_path / "giveup.bin"

        with pytest.raises(IOError):
            downloader.download_file(base + "/giveup.bin", dst, threads=4)

        assert not dst.exists()
        assert not (tmp_path / "giveup.bin.part").exists()


class TestFailoverAndHashes:
    def test_mirror_failure_falls_back_to_direct(
        self, server: ServerFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """镜像 404 → 落到第二个候选（直连）并成功。"""
        body = b"payload"
        base, payload = server(body)
        original = base + "/f.bin"
        payload.status_for["/mirrored.bin"] = 404
        monkeypatch.setattr(
            downloader, "_candidate_urls", lambda url: [base + "/mirrored.bin", url]
        )
        dst = tmp_path / "f.bin"

        downloader.download_file(original, dst)

        assert dst.read_bytes() == body
        # 镜像只试一次探测就放弃；直连则探测 + 单流（此处文件小于阈值）
        assert [r[0] for r in payload.requests] == [
            "/mirrored.bin",
            "/f.bin",
            "/f.bin",
        ]

    def test_all_sources_fail_leaves_nothing(
        self, server: ServerFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base, payload = server(b"abc")
        payload.status_for["/a.bin"] = 404
        payload.status_for["/b.bin"] = 404
        monkeypatch.setattr(
            downloader,
            "_candidate_urls",
            lambda url: [base + "/a.bin", base + "/b.bin"],
        )
        with pytest.raises(Exception):
            downloader.download_file(base + "/c.bin", tmp_path / "c.bin")
        assert list(tmp_path.iterdir()) == []

    def test_sha256_prefix_mismatch_deletes_file(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        base, _ = server(b"weights")
        dst = tmp_path / "h.bin"
        with pytest.raises(IOError, match="invalid hash value"):
            downloader.download_file(base + "/h.bin", dst, sha256_prefix="deadbeef")
        assert not dst.exists()

    def test_sha256_prefix_match_keeps_file(
        self, server: ServerFactory, tmp_path: Path
    ) -> None:
        body = b"weights"
        base, _ = server(body)
        dst = tmp_path / "ok.bin"
        digest = hashlib.sha256(body).hexdigest()
        downloader.download_file(base + "/ok.bin", dst, sha256_prefix=digest[:16])
        assert dst.read_bytes() == body


class TestDownloadEnv:
    def test_sets_mirror_endpoint_and_ca(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        bundle = tmp_path / "ca.crt"
        bundle.write_text("dummy")
        monkeypatch.setattr(downloader, "system_ca_bundle", lambda: str(bundle))

        downloader.setup_download_env()

        assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"
        assert os.environ["REQUESTS_CA_BUNDLE"] == str(bundle)

    def test_user_endpoint_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HF_ENDPOINT", "https://my.hub")
        downloader.setup_download_env()
        assert os.environ["HF_ENDPOINT"] == "https://my.hub"

    def test_user_ca_bundle_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/custom/ca.pem")
        downloader.setup_download_env()
        assert os.environ["REQUESTS_CA_BUNDLE"] == "/custom/ca.pem"

    def test_mirror_off_skips_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("IOPAINT_MIRROR", "off")
        downloader.setup_download_env()
        assert "HF_ENDPOINT" not in os.environ

    def test_drop_mirror_endpoint_only_removes_own_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_ENDPOINT", downloader.HF_ENDPOINT_MIRROR)
        assert downloader.drop_mirror_endpoint() is True
        assert "HF_ENDPOINT" not in os.environ

        monkeypatch.setenv("HF_ENDPOINT", "https://my.hub")
        assert downloader.drop_mirror_endpoint() is False
        assert os.environ["HF_ENDPOINT"] == "https://my.hub"

    def test_ssl_context_includes_system_bundle(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        bundle = tmp_path / "ca.crt"
        bundle.write_text("dummy")
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("SSL_CERT_DIR", raising=False)
        monkeypatch.setattr(downloader, "system_ca_bundle", lambda: str(bundle))

        import ssl

        seen: Dict[str, object] = {}
        real = ssl.SSLContext.load_verify_locations

        def spy(
            self: ssl.SSLContext,
            cafile: object = None,
            capath: object = None,
            cadata: object = None,
        ) -> None:
            seen["cafile"] = cafile
            real(self, cafile, capath, cadata)  # type: ignore[arg-type]

        monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", spy)
        # dummy 不是合法 PEM：只关心「尝试加载了系统 bundle」，报错被吞成 warning
        downloader.build_ssl_context()

        assert seen.get("cafile") == str(bundle)
