"""WebUI integration tests using Playwright.

Requires:  ``pip install playwright && playwright install chromium``
Run with:  ``pytest iopaint/tests/test_webui.py -v``

These drive the real built frontend in a real browser, so they need both playwright
*and* the build output in ``iopaint/web_app``. Without the build output the whole module
skips (see ``WEB_APP_DIR``) — the ``webui`` CI job builds it first.
"""
import base64
import io
import json
import time
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import pytest

pw = pytest.importorskip("playwright", reason="playwright not installed")
from playwright.sync_api import (  # noqa: E402
    Browser,
    BrowserContext,
    Locator,
    Page,
    expect,
    sync_playwright,
)

from iopaint.api import WEB_APP_DIR


def _parse_multipart(body: bytes, content_type: str) -> dict:
    """multipart 请求体 → dict：文本字段是 str，文件部件是原始字节。"""
    msg = BytesParser(policy=policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
    )
    out: dict = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        raw = part.get_payload(decode=True)
        payload = raw if isinstance(raw, bytes) else b""
        out[name] = payload if part.get_filename() is not None else payload.decode()
    return out


def _inpaint_payload(request: Any) -> dict:
    """Playwright 捕获到的 /inpaint 请求 → 字段 dict（图片/掩膜是原始字节）。"""
    return _parse_multipart(
        request.post_data_buffer or b"", request.headers["content-type"]
    )


def _strokes_from(payload: dict) -> list:
    raw = payload.get("mask_strokes")
    return json.loads(raw) if raw else []

pytestmark = pytest.mark.skipif(
    not WEB_APP_DIR.is_dir(),
    reason=f"前端没构建（{WEB_APP_DIR} 不存在），先 npm run build 并拷进 iopaint/web_app",
)


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def browser_instance():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        yield browser
        browser.close()


# webui 的断言全部用英文文案，而界面默认按浏览器语言自动选择（中文开发机上
# navigator.language=zh-CN 会渲染成中文）。显式固定 locale=en-US，让结果与
# 开发机/CI 的系统语言无关。
def _new_context(browser_instance: Browser, **kwargs: Any) -> BrowserContext:
    return browser_instance.new_context(locale="en-US", **kwargs)


@pytest.fixture(scope="module")
def page(browser_instance, iopaint_server):
    """One shared page for the whole module – fast, no per-test context creation."""
    ctx = _new_context(browser_instance, viewport={"width": 1280, "height": 720})
    pg = ctx.new_page()
    pg.goto(iopaint_server, wait_until="load", timeout=30000)
    pg.wait_for_timeout(2000)
    yield pg
    ctx.close()


def _upload_image(page_obj, tmp_path):
    """Upload a test PNG and wait for the canvas to appear."""
    test_img = tmp_path / "test.png"
    from PIL import Image
    Image.new("RGB", (256, 256), color=(100, 200, 50)).save(str(test_img))
    page_obj.locator('input[type="file"]').first.set_input_files(str(test_img))
    page_obj.locator("canvas").first.wait_for(state="visible", timeout=10000)


def _fresh_page(browser_instance, iopaint_server):
    """独立 context 的干净页面：settings 存在 localStorage 里，
    新 context 才能保证「默认设置」的断言不被共享 page 的历史污染。"""
    ctx = _new_context(browser_instance, viewport={"width": 1280, "height": 720})
    pg = ctx.new_page()
    pg.goto(iopaint_server, wait_until="load", timeout=30000)
    pg.wait_for_timeout(2000)
    return ctx, pg


def _upload_pattern_image(page_obj: Any, tmp_path: Path) -> None:
    """上传 800² 棋盘格 PNG：不透明且面积（0.61Mi）越过 PREVIEW_FULL_JPEG_MIN_PIXELS，
    于是每轮都走全分辨率显示预览，delta 分支的前提才成立。棋盘格保证 cv2 补出来的
    像素与周围不同（纯色图上可能没有像素变化，就没有 patch）。"""
    import numpy as np

    yy, xx = np.mgrid[0:800, 0:800]
    arr = np.stack(
        [
            40 + 180 * ((xx // 10) % 2),
            50 + 170 * ((yy // 12) % 2),
            90 + 0 * xx,
        ],
        axis=-1,
    )
    img = tmp_path / "pattern.png"
    from PIL import Image
    Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).save(str(img))
    page_obj.locator('input[type="file"]').first.set_input_files(str(img))
    page_obj.locator("canvas").first.wait_for(state="visible", timeout=10000)


def _draw_stroke(page_obj: Any, dx: int = 40, dy: int = 0) -> None:
    """在画布中心横着划一笔并松手（auto 模式下松手即触发 /inpaint）。

    `dy` 把整笔往下错开：同一位置重画会让 cv2 算出几乎相同的像素，
    canonical 无变化 → 服务端不回 patch。"""
    bb = page_obj.locator("canvas").first.bounding_box()
    cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2 + dy
    page_obj.mouse.move(cx - dx, cy)
    page_obj.mouse.down()
    page_obj.mouse.move(cx + dx, cy, steps=10)
    page_obj.mouse.up()


def _save_button(page_obj):
    """Save Image 按钮：IconButton 没有可访问名字，靠 lucide-download 图标定位，
    全仓库只有 Editor 的保存按钮用这个图标。renders.length 决定它的 disabled。"""
    return page_obj.locator("button:has(svg.lucide-download)")


def _brush_slider(page_obj: Any) -> Locator:
    """底部笔刷滑块。cv2 面板的 radius 滑块 max=100，笔刷这根是 max=200。"""
    return page_obj.locator('[role="slider"][aria-valuemax="200"]')


def _history_button(page_obj: Any, icon: str) -> Locator:
    """工具栏的 Undo/Redo：disabled 直接来自 undoDisabled()/redoDisabled()。"""
    return page_obj.locator(f"button:has(svg.lucide-{icon})")


def _toast_text(page_obj: Any, text: str) -> Locator:
    """toast 的可见正文。Radix 的 ToastAnnounce 会把「Notification <正文>」再塞进一个
    aria-live 的 VisuallyHidden 区域、挂满 1s 才卸载，所以 document 级的 get_by_text
    在 toast 刚弹出的那一秒会同时命中它（strict mode 直接抛错，不是重试）。
    收窄到 toast viewport（role=region，aria-label="Notifications (F8)"）后只剩可见文字。"""
    return page_obj.locator(
        '[role="region"][aria-label^="Notifications"]'
    ).get_by_text(text)


def _wait_interactive(page_obj):
    """Radix Select/Dialog 关闭动画期间会给 body 挂 pointer-events:none，
    此时画布上的鼠标事件全部落空（实测约 300ms）。等它复位再画。"""
    page_obj.wait_for_function(
        "() => document.body.style.pointerEvents !== 'none'", timeout=5000
    )


def _wait_image_loaded(page_obj: Any) -> None:
    """等原图真正解码并画到第一块 canvas 上（isOriginalLoaded 之后才允许落笔）。"""
    page_obj.wait_for_function(
        """() => {
            const canvas = document.querySelectorAll('canvas')[0];
            if (!canvas || !canvas.width || !canvas.height) return false;
            const ctx = canvas.getContext('2d');
            const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
            for (let i = 3; i < data.length; i += 4) {
                if (data[i] !== 0) return true;
            }
            return false;
        }""",
        timeout=10000,
    )


def _canvas_pixel_count(page_obj: Any, index: int = 1) -> int:
    """数一块 canvas 上 alpha 非 0 的像素（index 1 是掩膜画布）。"""
    return page_obj.evaluate(
        """(index) => {
            const canvas = document.querySelectorAll('canvas')[index];
            if (!canvas) return -1;
            const ctx = canvas.getContext('2d');
            const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
            let count = 0;
            for (let i = 3; i < data.length; i += 4) {
                if (data[i] !== 0) count += 1;
            }
            return count;
        }""",
        index,
    )


def _wait_mask_cleared(page_obj: Any, timeout: int = 3000) -> None:
    """等掩膜画布清空（成功入图后 curLineGroup 被清掉，只显示它）。"""
    page_obj.wait_for_function(
        """() => {
            const canvas = document.querySelectorAll('canvas')[1];
            if (!canvas) return false;
            const ctx = canvas.getContext('2d');
            const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
            for (let i = 3; i < data.length; i += 4) {
                if (data[i] !== 0) return false;
            }
            return true;
        }""",
        timeout=timeout,
    )


def _dispatch_touch(
    page_obj: Any, event_type: str, points: Any, changed: Any
) -> None:
    """在掩膜画布上派发原生 TouchEvent（points/changed 为 [id, clientX, clientY]）。

    用 CDP 的 Input.dispatchTouchEvent 没法让 touchend 的坐标离开最后一次
    touchmove（协议要求 touchEnd 的 touchPoints 为空），所以这里直接构造
    TouchEvent —— 编辑器监听的是 canvas 上的原生事件，走的是同一条代码路径。
    """
    page_obj.evaluate(
        """([eventType, points, changed]) => {
            const canvas = document.querySelectorAll('canvas')[1];
            const makeTouch = ([id, clientX, clientY]) => new Touch({
                identifier: id,
                target: canvas,
                clientX,
                clientY,
                pageX: clientX,
                pageY: clientY,
                screenX: clientX,
                screenY: clientY,
            });
            const touches = points.map(makeTouch);
            const changedTouches = changed.map(makeTouch);
            canvas.dispatchEvent(new TouchEvent(eventType, {
                touches,
                targetTouches: touches,
                changedTouches,
                bubbles: true,
                cancelable: true,
            }));
        }""",
        [event_type, points, changed],
    )


# ── Tests ─────────────────────────────────────────────────────────────

class TestPageLoad:
    def test_title(self, page):
        title = page.title()
        assert title != "", f"Page title is empty"

    def test_no_console_errors(self, page):
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.reload(wait_until="load")
        page.wait_for_timeout(2000)
        critical = [e for e in errors if "ResizeObserver" not in e]
        assert len(critical) == 0, f"Console errors: {critical}"

    def test_initial_state_no_canvas(self, page):
        prompt = page.get_by_text("Click here or drag an image file")
        expect(prompt).to_be_visible()

    def test_canvas_appears_after_upload(self, page, tmp_path):
        _upload_image(page, tmp_path)
        expect(page.locator("canvas").first).to_be_visible()


class TestFileUpload:
    def test_upload_replaces_image(self, page, tmp_path):
        _upload_image(page, tmp_path)
        from PIL import Image
        img2 = tmp_path / "test2.png"
        Image.new("RGB", (128, 128), color=(200, 50, 100)).save(str(img2))
        page.locator('input[type="file"]').first.set_input_files(str(img2))
        page.wait_for_timeout(1000)
        expect(page.locator("canvas").first).to_be_visible()


class TestBrushTools:
    def test_brush_cursor(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        _wait_image_loaded(page)
        mask_canvas = page.locator("canvas").nth(1)
        # 先移开再回来，确保 onMouseOver 真的触发（同坐标重复 move 不会再发 mouseover）
        page.mouse.move(5, 5)
        bb = mask_canvas.bounding_box()
        page.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
        # showBrush 之后 getCursor() 返回 "none"：隐藏系统箭头，改由自定义笔刷圈指示
        expect(mask_canvas).to_have_css("cursor", "none", timeout=3000)

    def test_draw_stroke(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        _wait_image_loaded(page)
        bb = page.locator("canvas").first.bounding_box()
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
        page.mouse.move(cx - 50, cy)
        page.mouse.down()
        page.mouse.move(cx + 50, cy, steps=10)
        _next_frames(page)
        # 按住鼠标时掩膜画布上必须已经有笔画（松手后会被 /inpaint 成功清掉）
        assert _canvas_pixel_count(page) > 0, "拖动过程中掩膜上没有任何笔画"
        with page.expect_request("**/inpaint", timeout=8000):
            page.mouse.up()

    def test_right_click_no_crash(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        _wait_image_loaded(page)
        bb = page.locator("canvas").first.bounding_box()
        assert bb is not None
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
        page.mouse.click(cx, cy, button="right")
        _next_frames(page)
        assert _canvas_pixel_count(page) == 0, "右键在掩膜上画出了笔画"

        # 右键之后编辑器必须还能画（没有 latch 在右键分支里）
        page.mouse.move(cx - 40, cy)
        page.mouse.down()
        page.mouse.move(cx + 40, cy, steps=10)
        _next_frames(page)
        assert _canvas_pixel_count(page) > 0, "右键之后左键拖动不再落笔"
        with page.expect_request("**/inpaint", timeout=8000):
            page.mouse.up()

    def test_bracket_size_change(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        slider = _brush_slider(page)
        expect(slider).to_be_visible(timeout=3000)
        before = int(slider.get_attribute("aria-valuenow") or 0)
        page.keyboard.press("]")
        expect(slider).not_to_have_attribute("aria-valuenow", str(before), timeout=3000)
        after = int(slider.get_attribute("aria-valuenow") or 0)
        assert after > before, f"']' 没有增大笔刷: {before} -> {after}"
        page.keyboard.press("[")
        expect(slider).not_to_have_attribute("aria-valuenow", str(after), timeout=3000)
        assert int(slider.get_attribute("aria-valuenow") or 0) < after, "'[' 没有减小笔刷"


class TestKeyboardShortcuts:
    def test_ctrl_z_undo(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        _wait_image_loaded(page)
        undo = _history_button(page, "undo")
        redo = _history_button(page, "redo")
        expect(undo).to_be_disabled(timeout=3000)

        # 先有一笔真实 render，Undo 才会从 disabled 变成 enabled
        with page.expect_response("**/inpaint", timeout=20000) as resp_info:
            _draw_stroke(page)
        assert resp_info.value.status == 200
        expect(undo).to_be_enabled(timeout=10000)
        expect(redo).to_be_disabled(timeout=3000)

        page.keyboard.press("Control+z")
        # 撤掉唯一的 render 后：无图可撤、有图可重做
        expect(undo).to_be_disabled(timeout=3000)
        expect(redo).to_be_enabled(timeout=3000)

    def test_redo_hotkey_after_undo(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        _wait_image_loaded(page)
        undo = _history_button(page, "undo")
        redo = _history_button(page, "redo")

        with page.expect_response("**/inpaint", timeout=20000) as resp_info:
            _draw_stroke(page)
        assert resp_info.value.status == 200

        # 等响应体落地（renders 入栈）再 undo：只等 response 头时 undo 还是 disabled
        expect(undo).to_be_enabled(timeout=10000)
        expect(redo).to_be_disabled(timeout=3000)

        page.keyboard.press("Control+z")
        expect(undo).to_be_disabled(timeout=3000)
        expect(redo).to_be_enabled(timeout=3000)

        # 实际绑定的是 shift+ctrl+z（Editor.tsx:useHotKey），不是 Ctrl+Y
        page.keyboard.press("Control+Shift+z")
        expect(undo).to_be_enabled(timeout=3000)
        expect(redo).to_be_disabled(timeout=3000)

    def test_space_hand_toggle(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        _wait_image_loaded(page)
        mask_canvas = page.locator("canvas").nth(1)
        page.mouse.move(5, 5)
        bb = mask_canvas.bounding_box()
        page.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
        expect(mask_canvas).to_have_css("cursor", "none", timeout=3000)

        page.keyboard.down("Space")
        # 按住空格 → isPanning=true → getCursor() 返回 "grab"
        expect(mask_canvas).to_have_css("cursor", "grab", timeout=3000)

        page.keyboard.up("Space")
        expect(mask_canvas).to_have_css("cursor", "none", timeout=3000)


class TestModelUI:
    def test_model_name_visible(self, page, tmp_path):
        expect(page.get_by_text("cv2").first).to_be_visible()

    def test_cv2_flag_selector(self, page, tmp_path):
        expect(page.get_by_text("CV2 Flag").first).to_be_visible()


class TestInpaintFlow:
    def test_draw_and_see_stroke(self, page: Page, tmp_path: Path) -> None:
        _upload_image(page, tmp_path)
        _wait_image_loaded(page)
        bb = page.locator("canvas").first.bounding_box()
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
        page.mouse.move(cx - 40, cy - 40)
        page.mouse.down()
        page.mouse.move(cx + 40, cy + 40, steps=10)
        _next_frames(page)
        assert _canvas_pixel_count(page) > 0, "拖动过程中掩膜上没有任何笔画"
        # 松手必须真的提交给后端（auto 模式）：死掉的 mouseup 处理器会在这里超时
        with page.expect_response("**/inpaint", timeout=20000) as resp_info:
            page.mouse.up()
        assert resp_info.value.status == 200, f"/inpaint 返回 {resp_info.value.status}"


class TestResponsive:
    def test_mobile(self, browser_instance, iopaint_server):
        ctx = _new_context(browser_instance, viewport={"width": 375, "height": 667})
        pg = ctx.new_page()
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)
        expect(pg.get_by_text("Tap here to load your picture")).to_be_visible()
        ctx.close()

    def test_tablet(self, browser_instance, iopaint_server):
        ctx = _new_context(browser_instance, viewport={"width": 768, "height": 1024})
        pg = ctx.new_page()
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)
        prompt = pg.get_by_text("Click here or drag an image file")
        prompt2 = pg.get_by_text("Tap here to load your picture")
        assert prompt.count() > 0 or prompt2.count() > 0
        ctx.close()


# ── 之前没被覆盖的几处契约 ─────────────────────────────────────────────

class TestSetFileTiming:
    """setFile 的时序契约：抽 prompt 不能挡在「打开图片」前面。

    gen-info 要把整张图上传一次（实测 230~290ms），它必须在后台跑。
    这里把 gen-info 整个挂死（永远不返回），画布仍然必须出现 ——
    串行版本会一直等它，直接超时。
    """

    def test_gen_info_delay_does_not_block_opening_image(
        self, browser_instance, iopaint_server, tmp_path
    ):
        from PIL import Image

        ctx = _new_context(browser_instance, viewport={"width": 1280, "height": 720})
        pg = ctx.new_page()
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)

        hits = []

        def hang_gen_info(route):
            # 故意既不 continue 也不 fulfill，让 gen-info 永远挂着。
            # 注意不能在 handler 里 time.sleep：sync API 会连带阻塞事件循环，
            # wait_for_timeout 也一起停摆，测出来的是 sleep 的时长而不是页面的。
            hits.append(1)

        pg.route("**/gen-info", hang_gen_info)

        test_img = tmp_path / "timing.png"
        Image.new("RGB", (256, 256), (10, 120, 200)).save(str(test_img))

        t0 = time.time()
        pg.locator('input[type="file"]').first.set_input_files(str(test_img))
        # gen-info 永远不返回时画布仍然要出现；串行版本会一直等在这里直到超时
        pg.locator("canvas").first.wait_for(state="visible", timeout=6000)
        canvas_after = time.time() - t0

        assert hits, "gen-info 根本没被调用，这条测试是空转的"
        assert canvas_after < 3.0, f"画布等了 {canvas_after:.2f}s 才出来"

        pg.unroute("**/gen-info")
        ctx.close()


class TestMaskContract:
    """掩膜从 canvas 一路到后端的契约：矢量笔迹 / 原图坐标 / 不再传整图 PNG。

    交互编辑的请求里只有 `mask_strokes`，服务端负责按原图尺寸栅格化；
    `mask` 仅作为 extraMasks（交互分割、调整掩膜）和旧客户端的 fallback。
    """

    def test_mask_sent_to_backend_is_strokes_in_image_coords(
        self, page: Page, tmp_path: Path
    ) -> None:
        _upload_image(page, tmp_path)
        captured = {}

        def capture(route):
            captured["request"] = route.request
            route.abort()

        page.route("**/inpaint", capture)

        bb = page.locator("canvas").first.bounding_box()
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
        page.mouse.move(cx - 30, cy - 30)
        page.mouse.down()
        page.mouse.move(cx + 30, cy + 30, steps=10)
        page.mouse.up()

        deadline = time.time() + 8
        while time.time() < deadline and "request" not in captured:
            page.wait_for_timeout(200)
        page.unroute("**/inpaint")

        assert "request" in captured, "画完一笔却没有发出 /inpaint 请求"

        payload = _inpaint_payload(captured["request"])
        strokes = _strokes_from(payload)
        assert strokes, "请求里没有 mask_strokes"
        assert "mask" not in payload, "交互笔迹不该再附带整图 PNG"

        pts = [pt for stroke in strokes for pt in stroke["pts"]]
        assert len(pts) >= 2, "笔迹至少要有起点和终点"
        assert all(stroke["size"] > 0 for stroke in strokes)
        # 坐标必须是原图像素坐标（测试图 256x256），不是显示位图或 CSS 像素
        assert all(0 <= x <= 256 and 0 <= y <= 256 for x, y in pts), pts[:5]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        assert max(xs) - min(xs) > 10 and max(ys) - min(ys) > 10


class TestExtraMaskContract:
    """调整掩膜（extraMasks）路径：掩膜以 PNG `mask` 发出，不再带 `mask_strokes`。

    cv2 后端不渲染侧栏的扩散面板，所以只把 /api/v1/model 的响应伪装成扩散
    inpaint 模型，让调整掩膜按钮挂出来；/inpaint 仍然打到真实的 cv2 服务，
    由它走服务端 `mask` fallback —— 这一步同时证明该 fallback 可用。
    """

    def test_expand_mask_sends_mask_png_and_no_strokes(
        self, browser_instance: Browser, iopaint_server: str, tmp_path: Path
    ) -> None:
        ctx = _new_context(browser_instance, viewport={"width": 1280, "height": 720})
        pg = ctx.new_page()

        def fake_diffusion_model(route: Any) -> None:
            data = route.fetch().json()
            data["name"] = "runwayml/stable-diffusion-inpainting"
            data["model_type"] = "diffusers_sd_inpaint"
            data["need_prompt"] = True
            route.fulfill(json=data)

        pg.route("**/api/v1/model", fake_diffusion_model)
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        # 非 inpaint 模型默认手动模式：画完一笔不会自动打 /inpaint
        _draw_stroke(pg)

        with pg.expect_response("**/adjust_mask", timeout=15000) as adjust_info:
            pg.get_by_role("button", name="Expand").click()
        assert adjust_info.value.status == 200, (
            f"/adjust_mask 返回 {adjust_info.value.status}"
        )

        with pg.expect_request("**/inpaint", timeout=15000) as req_info:
            with pg.expect_response("**/inpaint", timeout=15000) as resp_info:
                pg.get_by_role("button", name="Paint").click()

        payload = _inpaint_payload(req_info.value)
        assert payload, "/inpaint 请求体为空"
        assert payload.get("mask"), "extraMasks 路径没有把掩膜当 PNG 传上去"
        assert "mask_strokes" not in payload, "extraMasks 路径不该再传矢量笔迹"
        assert resp_info.value.status == 200, f"/inpaint 返回 {resp_info.value.status}"

        ctx.close()


class TestDeviceNoticeToast:
    """显存回退提示：server-config.deviceNotice → WebUI toast，且同一条只弹一次。"""

    NOTICE = "cuda:0 out of VRAM, switched to cuda:1"

    def test_notice_toast_shown_exactly_once(self, browser_instance, iopaint_server):
        def inject(route):
            data = route.fetch().json()
            data["deviceNotice"] = self.NOTICE
            route.fulfill(json=data)

        ctx = _new_context(browser_instance, viewport={"width": 1280, "height": 720})
        pg = ctx.new_page()
        pg.route("**/server-config", inject)
        pg.goto(iopaint_server, wait_until="load", timeout=30000)

        expect(_toast_text(pg, self.NOTICE)).to_be_visible(timeout=8000)

        # 页面加载会拉两次 server-config（App 的 getServerConfig + Settings 的
        # react-query），第二趟必须被 setServerConfig 里的 shownDeviceNotice 挡掉
        pg.wait_for_timeout(1500)
        count = _toast_text(pg, self.NOTICE).count()
        assert count == 1, f"同一条 deviceNotice 弹了 {count} 次"

        ctx.close()


# ── 第二轮扩充：对话框热键、笔刷热键、cv2 整链路、错误 toast、开关契约 ──

class TestDialogHotkeys:
    """h / s 两个对话框热键在真实浏览器里的开关契约。"""

    def test_h_toggles_hotkeys_dialog(self, page):
        page.keyboard.press("h")
        expect(page.get_by_text("Toggle Hotkeys Dialog")).to_be_visible(timeout=3000)
        # 第二次按 h 必须关掉：useToggle + useHotKey 的 enabled 状态不能把自己卡死
        page.keyboard.press("h")
        expect(page.get_by_text("Toggle Hotkeys Dialog")).to_be_hidden(timeout=3000)

    def test_s_opens_settings_dialog_and_escape_closes(self, page):
        page.keyboard.press("s")
        heading = page.get_by_role("heading", name="Settings")
        expect(heading).to_be_visible(timeout=3000)
        # General 页里的开关文案在场，说明 tab 内容真的渲染了（不是空壳对话框）
        page.get_by_role("button", name="General").click()
        expect(page.get_by_text("Enable manual inpainting")).to_be_visible(timeout=3000)
        page.keyboard.press("Escape")
        expect(heading).to_be_hidden(timeout=3000)

    def test_ok_button_persists_switches(
        self, browser_instance: Any, iopaint_server: Any
    ) -> None:
        """Ok 按钮和 Esc/s 热键必须落在同一条提交通路上。

        General 页只有受控开关，拨完点 Ok 就该把值写进持久化的 settings。
        这条路径原来没有任何测试：只有 Esc 和 s 热键被覆盖过，所以 Ok 上
        是否还会多走一道 form 提交（`<form onSubmit>` + 默认 submit 的按钮）
        一直没被约束住。
        """
        ctx, pg = _fresh_page(browser_instance, iopaint_server)

        def manual_inpainting_saved() -> bool:
            raw = pg.evaluate("() => localStorage.getItem('ZUSTAND_STATE')")
            if not raw:
                return False
            return json.loads(raw)["state"]["settings"]["enableManualInpainting"]

        assert manual_inpainting_saved() is False, "新 context 该是默认设置"

        pg.keyboard.press("s")
        expect(pg.get_by_role("heading", name="Settings")).to_be_visible(timeout=3000)
        pg.get_by_role("button", name="General").click()
        switch = pg.get_by_role("switch").first
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "true", timeout=3000)

        pg.get_by_role("button", name="Ok").click()
        expect(pg.get_by_role("heading", name="Settings")).to_be_hidden(timeout=3000)

        assert manual_inpainting_saved() is True, "点 Ok 没有把开关值写进 settings"

        ctx.close()


class TestBrushSizeHotkeys:
    """[ / ] 必须真的改到底部笔刷滑块的值（role=slider, max=200 是笔刷那根；
    cv2 面板的 radius 滑块是 max=100，用 aria-valuemax 区分）。"""

    def test_bracket_keys_adjust_brush_slider(self, page, tmp_path):
        # 底部笔刷滑块随 Editor 一起挂载，没有图片时不渲染，先上传
        _upload_image(page, tmp_path)
        slider = page.locator('[role="slider"][aria-valuemax="200"]')
        expect(slider).to_be_visible(timeout=3000)

        before = int(slider.get_attribute("aria-valuenow"))
        page.keyboard.press("]")
        # not_to_have_attribute 会轮询到超时：等 React 把新值刷进 aria-valuenow
        expect(slider).not_to_have_attribute("aria-valuenow", str(before), timeout=3000)
        after_inc = int(slider.get_attribute("aria-valuenow"))
        assert after_inc > before, f"']' 没有增大笔刷: {before} -> {after_inc}"

        page.keyboard.press("[")
        expect(slider).not_to_have_attribute("aria-valuenow", str(after_inc), timeout=3000)
        after_dec = int(slider.get_attribute("aria-valuenow"))
        assert after_dec < after_inc, f"'[' 没有减小笔刷: {after_inc} -> {after_dec}"

    def test_arrow_keys_adjust_brush_slider(
        self, page: Page, tmp_path: Path
    ) -> None:
        _upload_image(page, tmp_path)
        slider = page.locator('[role="slider"][aria-valuemax="200"]')
        expect(slider).to_be_visible(timeout=3000)

        def slider_value() -> int:
            raw = slider.get_attribute("aria-valuenow")
            assert raw is not None, "slider 没有 aria-valuenow"
            return int(raw)

        def press_and_read(key: str) -> tuple[int, int]:
            before = slider_value()
            page.keyboard.press(key)
            expect(slider).not_to_have_attribute(
                "aria-valuenow", str(before), timeout=3000
            )
            return before, slider_value()

        for key in ("ArrowRight", "ArrowDown"):
            before, after = press_and_read(key)
            assert after > before, f"{key} 没有增大笔刷: {before} -> {after}"
        for key in ("ArrowLeft", "ArrowUp"):
            before, after = press_and_read(key)
            assert after < before, f"{key} 没有减小笔刷: {before} -> {after}"

    def test_keyboard_resize_shows_brush_preview(
        self,
        browser_instance: Browser,
        iopaint_server: str,
        tmp_path: Path,
    ) -> None:
        """导入图片后指针还停在文件对话框上，画笔游标 opacity=0 不可见；
        键盘改尺寸没有可见反馈的话就像没生效，要等落笔才看到粗细变了。
        所以键盘路径也要在窗口中心闪一个参考圆（和拖底部滑块同一套提示）。"""
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        try:
            _upload_image(pg, tmp_path)
            circles = pg.locator('div[class*="border-[#ffcc00]"]')
            # 只有跟随指针的游标（此时隐藏），没有参考圆
            expect(circles).to_have_count(1, timeout=3000)
            pg.keyboard.press("]")
            # 多出窗口中心的参考圆：不用把指针移回画布就能看到新尺寸
            expect(circles).to_have_count(2, timeout=3000)
        finally:
            ctx.close()


class TestGlobalHotkeyLatches:
    """输入框 onFocus 把 disableShortCuts 置 true，只有 blur 才复位。
    两条路径都曾让这个标志停在 true，之后所有全局快捷键静默失效。"""

    def test_canvas_click_after_number_input_keeps_hotkeys(
        self, page: Page, tmp_path: Path
    ) -> None:
        _upload_image(page, tmp_path)
        slider = page.locator('[role="slider"][aria-valuemax="200"]')
        expect(slider).to_be_visible(timeout=3000)

        radius = page.locator("#cv2-radius")
        radius.click()
        expect(radius).to_be_focused()
        _wait_interactive(page)

        # 画布上的 mousedown 被 TransformWrapper 的平移处理 preventDefault 掉，
        # 浏览器不会自动让输入框失焦，焦点会留在 NumberInput 上。
        _draw_stroke(page)
        expect(radius).not_to_be_focused()

        before = int(slider.get_attribute("aria-valuenow") or 0)
        page.keyboard.press("]")
        expect(slider).not_to_have_attribute(
            "aria-valuenow", str(before), timeout=3000
        )

    def test_file_manager_escape_restores_hotkeys(
        self, browser_instance: Browser, iopaint_file_manager_server: str, tmp_path: Path
    ) -> None:
        ctx = _new_context(browser_instance, viewport={"width": 1280, "height": 720})
        pg = ctx.new_page()

        # 这台服务带 --input 目录，FileManager 由后端真实注册：server-config 的
        # enableFileManager 是后端算出来的，媒体列表也真的打到 /api/v1/medias
        # （Header 一挂载就拉列表，所以期望挂在 goto 上而不是点击上）。
        with pg.expect_response("**/api/v1/medias*", timeout=15000) as medias:
            pg.goto(iopaint_file_manager_server, wait_until="load", timeout=30000)
        assert medias.value.status == 200, f"medias 返回 {medias.value.status}"
        assert medias.value.json() == []
        pg.wait_for_timeout(2000)
        _upload_image(pg, tmp_path)

        slider = pg.locator('[role="slider"][aria-valuemax="200"]')
        expect(slider).to_be_visible(timeout=3000)

        pg.locator("button:has(svg.lucide-folder-closed)").click()
        search = pg.get_by_placeholder("Search by file name")
        expect(search).to_be_visible(timeout=5000)
        search.click()
        expect(search).to_be_focused()

        # 输入框随对话框关闭一起卸载，不会再收到 blur
        pg.keyboard.press("Escape")
        expect(search).to_be_hidden(timeout=3000)
        _wait_interactive(pg)

        before = int(slider.get_attribute("aria-valuenow") or 0)
        pg.keyboard.press("]")
        expect(slider).not_to_have_attribute(
            "aria-valuenow", str(before), timeout=3000
        )

        ctx.close()


class TestInpaintRoundTrip:
    """cv2 真后端整链路：画一笔 → /inpaint 200 → 渲染进 renders →
    Save 解禁；Ctrl+Z 撤掉渲染（renders 弹栈）、Ctrl+Shift+Z 恢复。"""

    def test_stroke_to_render_and_undo_redo(
        self, browser_instance, iopaint_server, tmp_path
    ):
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_image(pg, tmp_path)

        save_btn = _save_button(pg)
        expect(save_btn).to_be_disabled(timeout=3000)

        with pg.expect_response("**/inpaint", timeout=20000) as resp_info:
            _draw_stroke(pg)
        resp = resp_info.value
        assert resp.status == 200, f"/inpaint 返回 {resp.status}"
        assert len(resp.body()) > 0, "/inpaint 返回了空 body"

        expect(save_btn).to_be_enabled(timeout=10000)
        # 成功路径不应出现拦截器给错误加的截图提示
        assert pg.get_by_text("Please take a screenshot", exact=False).count() == 0

        pg.keyboard.press("Control+z")
        expect(save_btn).to_be_disabled(timeout=3000)
        pg.keyboard.press("Control+Shift+z")
        expect(save_btn).to_be_enabled(timeout=3000)

        ctx.close()


class TestLosslessRevision:
    """第二轮开始只传 revision + strokes；undo 后回到原始文件字节。

    无损依赖两层契约：
    1. 有 revision 的 render 不再把上一轮（有损的）显示字节当输入；
    2. undo 撤掉 render 后，原始上传文件仍是唯一输入源，而不是最后一帧的 JPEG。
    """

    def test_second_round_omits_image_and_sends_revision(
        self,
        browser_instance: Browser,
        iopaint_server: str,
        tmp_path: Path,
    ) -> None:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_image(pg, tmp_path)

        with pg.expect_response("**/inpaint", timeout=20000) as resp_info:
            _draw_stroke(pg)
        first = resp_info.value
        assert first.status == 200, f"第一轮 /inpaint 返回 {first.status}"
        revision = first.headers.get("x-revision")
        assert revision, "第一轮响应缺少 X-Revision"

        expect(_save_button(pg)).to_be_enabled(timeout=10000)
        _wait_interactive(pg)

        with pg.expect_request("**/inpaint", timeout=20000) as req_info:
            with pg.expect_response("**/inpaint", timeout=20000) as second_info:
                _draw_stroke(pg, dx=30)

        payload = _inpaint_payload(req_info.value)
        assert "image" not in payload, "第二轮仍在上传整张图片"
        assert payload.get("revision") == revision, payload.get("revision")

        second = second_info.value
        assert second.status == 200, f"第二轮 /inpaint 返回 {second.status}"
        # cv2 在纯色图上可能没有像素变化，此时 revision 保持不变（不新增空 revision）
        assert second.headers.get("x-revision"), "第二轮响应缺少 X-Revision"

        ctx.close()

    def test_undo_then_edit_uses_original_file(
        self,
        browser_instance: Browser,
        iopaint_server: str,
        tmp_path: Path,
    ) -> None:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_image(pg, tmp_path)

        with pg.expect_response("**/inpaint", timeout=20000) as resp_info:
            _draw_stroke(pg)
        assert resp_info.value.status == 200
        expect(_save_button(pg)).to_be_enabled(timeout=10000)

        pg.keyboard.press("Control+z")
        expect(_save_button(pg)).to_be_disabled(timeout=3000)
        _wait_interactive(pg)

        raw = (tmp_path / "test.png").read_bytes()

        captured: dict = {}

        def capture(route: Any) -> None:
            captured["request"] = route.request
            route.continue_()

        pg.route("**/inpaint", capture)
        with pg.expect_response("**/inpaint", timeout=20000) as second_info:
            _draw_stroke(pg, dx=30)
        pg.unroute("**/inpaint")

        payload = _inpaint_payload(captured["request"])
        assert "revision" not in payload, "undo 后仍复用了已撤销的 revision"
        # Chromium 不会把 file input 的 File 内容交给 Playwright 的 postData，
        # 所以这里看"文件部件存在 + 无 revision + 200"：服务端没有 revision 时
        # 必须解码上传字节，能 200 就证明源图字节确实重新上传了。
        assert payload.get("image") is not None, "undo 后没有重新上传源图字节"
        assert second_info.value.status == 200

        ctx.close()


class TestDeltaPreview:
    """第二轮起的响应体只含改动矩形（`X-Image-Patch`），前端把它叠到上一帧上。

    这里守的是浏览器里那段合成：`compositeImagePatch` 按 canonical 坐标把补丁
    画进新画布。画错位置（轴搞反 / 缩放口径不一致 / 把补丁当整帧解）时，补丁
    矩形**之外**的像素会跟着变——所以断言「矩形外逐像素不变、矩形内确有变化」，
    而不是只断言 200 和字节数。
    """

    # 全画布 ± 矩形内两处统计；矩形内只扫 h*w 个像素，矩形外扫其余部分。
    _DIFF_JS = """
        ([x, y, w, h, insideOnly]) => {
            const canvas = document.querySelectorAll('canvas')[0]
            if (!canvas) return { error: 'no canvas' }
            const { __baseW: bw, __baseH: bh, __baseline: base } = window
            if (canvas.width !== bw || canvas.height !== bh) {
                return { error: `size ${canvas.width}x${canvas.height}` }
            }
            const now = canvas.getContext('2d').getImageData(0, 0, bw, bh).data
            let inside = 0
            let outside = 0
            for (let py = 0; py < bh; py++) {
                for (let px = 0; px < bw; px++) {
                    const i = (py * bw + px) * 4
                    if (
                        now[i] === base[i] &&
                        now[i + 1] === base[i + 1] &&
                        now[i + 2] === base[i + 2] &&
                        now[i + 3] === base[i + 3]
                    ) {
                        continue
                    }
                    if (px >= x && px < x + w && py >= y && py < y + h) {
                        inside += 1
                    } else if (!insideOnly) {
                        outside += 1
                    }
                }
            }
            return { inside, outside, width: bw, height: bh }
        }
    """

    # 矩形内是否有像素变化（wait_for_function 要布尔：上面那个返回对象，永远真）
    _INSIDE_CHANGED_JS = """
        ([x, y, w, h]) => {
            const canvas = document.querySelectorAll('canvas')[0]
            if (!canvas) return false
            const { __baseW: bw, __baseH: bh, __baseline: base } = window
            if (canvas.width !== bw || canvas.height !== bh) return false
            const now = canvas.getContext('2d').getImageData(0, 0, bw, bh).data
            for (let py = y; py < y + h; py++) {
                for (let px = x; px < x + w; px++) {
                    const i = (py * bw + px) * 4
                    if (
                        now[i] !== base[i] ||
                        now[i + 1] !== base[i + 1] ||
                        now[i + 2] !== base[i + 2] ||
                        now[i + 3] !== base[i + 3]
                    ) {
                        return true
                    }
                }
            }
            return false
        }
    """

    def test_patch_is_composited_at_its_rect(
        self, browser_instance: Browser, iopaint_server: str, tmp_path: Path
    ) -> None:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_pattern_image(pg, tmp_path)
        _wait_image_loaded(pg)

        with pg.expect_response("**/inpaint", timeout=20000) as first_info:
            _draw_stroke(pg)
        first = first_info.value
        assert first.status == 200, f"第一轮 /inpaint 返回 {first.status}"
        assert "x-image-patch" not in first.headers, "首轮没有上一帧可叠，不该回补丁"
        assert first.headers.get("x-revision"), "第一轮响应缺少 X-Revision"
        expect(_save_button(pg)).to_be_enabled(timeout=10000)
        _wait_interactive(pg)

        pg.evaluate(
            """() => {
                const canvas = document.querySelectorAll('canvas')[0]
                window.__baseW = canvas.width
                window.__baseH = canvas.height
                window.__baseline = canvas
                    .getContext('2d')
                    .getImageData(0, 0, canvas.width, canvas.height)
                    .data.slice()
            }"""
        )

        with pg.expect_request("**/inpaint", timeout=20000) as req_info:
            with pg.expect_response("**/inpaint", timeout=20000) as second_info:
                _draw_stroke(pg, dx=30, dy=20)

        second = second_info.value
        assert second.status == 200, f"第二轮 /inpaint 返回 {second.status}"
        raw = second.headers.get("x-image-patch")
        assert raw, "第二轮没有回 delta 补丁（棋盘格上按说一定有像素变化）"
        x, y, w, h = (int(part) for part in raw.split(","))
        # 补丁是响应体，整帧不会再回来
        assert len(second.body()) * 4 < len(first.body()), (
            f"第二轮响应体 {len(second.body())}B 相对首轮 {len(first.body())}B 不够小，"
            "看起来回的是整帧而不是补丁"
        )

        # 补丁字节不能被当成源图重传：合成后的 render 仍带 revision
        payload = _inpaint_payload(req_info.value)
        assert "image" not in payload, "第二轮仍在上传整张图片"
        assert payload.get("revision") == first.headers.get("x-revision")

        _wait_mask_cleared(pg)
        # 等合成真正落到画布上：只扫矩形内部，矩形小所以很便宜
        pg.wait_for_function(
            self._INSIDE_CHANGED_JS, arg=[x, y, w, h], timeout=10000
        )
        stats = pg.evaluate(self._DIFF_JS, [x, y, w, h, False])
        assert "error" not in stats, stats
        assert stats["inside"] > 0, f"补丁矩形 {raw} 内没有任何像素变化"
        assert stats["outside"] == 0, (
            f"补丁矩形 {raw} 之外有 {stats['outside']} 个像素变了："
            "补丁被画到了正确矩形以外（坐标或缩放口径不一致）"
        )

        # 第三轮：合成过的帧也必须只带 revision，不能把补丁/合成字节当源图上传
        _wait_interactive(pg)
        with pg.expect_request("**/inpaint", timeout=20000) as third_req:
            with pg.expect_response("**/inpaint", timeout=20000):
                _draw_stroke(pg, dx=40, dy=-25)
        third_payload = _inpaint_payload(third_req.value)
        assert "image" not in third_payload, "合成过的一帧之后又回退成上传字节了"
        assert third_payload.get("revision") == second.headers.get("x-revision")

        ctx.close()


class TestInpaintErrorToast:
    """后端 500 → axios 拦截器把 detail 拍平成一行 + 追加截图提示 → destructive
    toast；且失败不会产生 render（Save 保持 disabled）。"""

    DETAIL = "boom from webui test"

    def test_error_detail_reaches_toast(self, browser_instance, iopaint_server, tmp_path):
        ctx, pg = _fresh_page(browser_instance, iopaint_server)

        def fail(route):
            route.fulfill(
                status=500,
                content_type="application/json",
                body=json.dumps({"detail": self.DETAIL}),
            )

        pg.route("**/inpaint", fail)
        _upload_image(pg, tmp_path)
        _draw_stroke(pg)

        expect(_toast_text(pg, self.DETAIL)).to_be_visible(timeout=8000)
        expect(
            _toast_text(
                pg,
                "Please take a screenshot of the detailed error message in your terminal",
            )
        ).to_be_visible(timeout=3000)
        expect(_save_button(pg)).to_be_disabled(timeout=3000)

        ctx.close()


class TestCv2FlagRequest:
    """设置面板里换 CV2 Flag → 后续 /inpaint 请求体里的 cv2_flag 必须跟着变
    （设置 → axios payload 的贯通契约）。"""

    def test_selecting_telea_changes_payload(
        self, browser_instance, iopaint_server, tmp_path
    ):
        ctx, pg = _fresh_page(browser_instance, iopaint_server)

        trigger = pg.locator("button").filter(has_text="INPAINT_NS")
        expect(trigger).to_be_visible(timeout=3000)
        trigger.click()
        pg.get_by_role("option", name="INPAINT_TELEA").click()
        expect(
            pg.locator("button").filter(has_text="INPAINT_TELEA")
        ).to_be_visible(timeout=3000)
        _wait_interactive(pg)

        captured = {}

        def capture(route):
            captured["request"] = route.request
            route.abort()

        pg.route("**/inpaint", capture)
        _upload_image(pg, tmp_path)
        _draw_stroke(pg)

        deadline = time.time() + 8
        while time.time() < deadline and "request" not in captured:
            pg.wait_for_timeout(200)
        pg.unroute("**/inpaint")

        assert "request" in captured, "画完一笔却没有发出 /inpaint 请求"
        payload = _inpaint_payload(captured["request"])
        assert payload["cv2_flag"] == "INPAINT_TELEA", payload["cv2_flag"]

        ctx.close()


class TestHdStrategyRequest:
    """设置面板里的 HD 策略 → `/inpaint` 请求体里的 `hd_strategy`。

    空串表示「跟随服务端」：`config.json` 的 `hd_strategy` 由后端
    `_inpaint_blocking` 落到请求上，前端不写死 Crop。这条链路的两半（前端发空串、
    后端填默认值）分别在 states.test.ts 与 test_hd_strategy.py 里守，这里守
    「下拉框选了之后真的进了请求体」。
    """

    def _capture_payload(
        self,
        browser_instance: Any,
        iopaint_server: Any,
        tmp_path: Path,
        strategy: str | None,
    ) -> dict:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        if strategy is not None:
            pg.keyboard.press("s")
            expect(pg.get_by_role("heading", name="Settings")).to_be_visible(
                timeout=3000
            )
            pg.get_by_role("button", name="General").click()
            trigger = pg.locator("button").filter(has_text="Follow server")
            expect(trigger).to_be_visible(timeout=3000)
            trigger.click()
            pg.get_by_role("option", name=strategy, exact=True).click()
            expect(pg.locator("button").filter(has_text=strategy)).to_be_visible(
                timeout=3000
            )
            # Radix Select 关闭动画期间 body 带 pointer-events:none，紧接着关
            # 对话框会有概率把它一直留在 none（语言下拉同样能复现，属既有行为）。
            # 等一帧稳定后再关。
            pg.wait_for_timeout(1000)
            # 用 s 热键关闭而不是 Escape：与 TestManualInpainting 走同一条
            # 已知可用的关窗路径
            pg.keyboard.press("s")
            expect(pg.get_by_role("heading", name="Settings")).to_be_hidden(
                timeout=3000
            )
            _wait_interactive(pg)

        captured: dict = {}

        def capture(route: Any) -> None:
            captured["request"] = route.request
            route.abort()

        pg.route("**/inpaint", capture)
        _upload_image(pg, tmp_path)
        _draw_stroke(pg)

        deadline = time.time() + 8
        while time.time() < deadline and "request" not in captured:
            pg.wait_for_timeout(200)
        pg.unroute("**/inpaint")

        assert "request" in captured, "画完一笔却没有发出 /inpaint 请求"
        payload = _inpaint_payload(captured["request"])
        ctx.close()
        return payload

    def test_default_sends_empty_string_to_follow_server(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        payload = self._capture_payload(
            browser_instance, iopaint_server, tmp_path, None
        )

        assert payload["hd_strategy"] == "", payload["hd_strategy"]

    def test_selecting_dynamic_changes_payload(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        payload = self._capture_payload(
            browser_instance, iopaint_server, tmp_path, "Dynamic"
        )

        assert payload["hd_strategy"] == "Dynamic", payload["hd_strategy"]


class TestManualInpainting:
    """General 页的 Enable manual inpainting 开关：打开后画笔不再自动打
    /inpaint，Shift+R 才触发（编辑器里的手动模式热键契约）。"""

    def test_manual_mode_defers_run_until_shift_r(
        self, browser_instance, iopaint_server, tmp_path
    ):
        ctx, pg = _fresh_page(browser_instance, iopaint_server)

        # s 开对话框 → General → 拨开关 → 再按 s（Settings 的热键 handler 里
        # toggleOpen 后用闭包里的 open==true 显式调 onSubmit，落库不依赖 DOM 提交）
        pg.keyboard.press("s")
        expect(pg.get_by_role("heading", name="Settings")).to_be_visible(timeout=3000)
        pg.get_by_role("button", name="General").click()
        manual_switch = pg.get_by_role("switch").first
        manual_switch.click()
        expect(manual_switch).to_have_attribute("aria-checked", "true", timeout=3000)
        pg.keyboard.press("s")
        expect(pg.get_by_role("heading", name="Settings")).to_be_hidden(timeout=3000)
        # 模态 Dialog 关闭动画同样会短暂锁住 body 的 pointer-events
        _wait_interactive(pg)

        _upload_image(pg, tmp_path)

        captured = []

        def capture(route):
            captured.append(route.request.post_data_buffer)
            route.abort()

        pg.route("**/inpaint", capture)

        _draw_stroke(pg)
        pg.wait_for_timeout(1500)
        assert not captured, "手动模式下画完一笔不该自动打 /inpaint"

        pg.keyboard.press("Shift+R")
        deadline = time.time() + 8
        while time.time() < deadline and not captured:
            pg.wait_for_timeout(200)
        pg.unroute("**/inpaint")
        assert captured, "Shift+R 没有触发 /inpaint"

        ctx.close()


# ── 第四轮：触屏捏合误绘制 / 画布外松手 ghost 笔画 / touchend 丢点 ──────

def _next_frames(page_obj: Any, count: int = 2) -> None:
    """等 N 个 rAF：笔迹合帧在 rAF 里落地，比固定 sleep 稳定。"""
    page_obj.evaluate(
        """(count) => new Promise((resolve) => {
            const step = (left) => {
                if (left <= 0) { resolve(); return; }
                requestAnimationFrame(() => step(left - 1));
            };
            step(count);
        })""",
        count,
    )


class TestTouchGesture:
    """双指捏合不能被当成锚定绘制（扩散模型上一次误 inpaint 很贵）。"""

    def test_fast_pinch_does_not_draw_or_inpaint(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        requests = []

        def capture(route: Any) -> None:
            requests.append(route.request.post_data_buffer)
            route.abort()

        pg.route("**/inpaint", capture)

        bb = pg.locator("canvas").first.bounding_box()
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2

        start = [[1, cx - 40, cy], [2, cx + 40, cy]]
        _dispatch_touch(pg, "touchstart", start, start)
        # 捏合第一帧常常只有一根手指先动，另一根还没跟上
        move1 = [[1, cx - 10, cy], [2, cx + 40, cy]]
        _dispatch_touch(pg, "touchmove", move1, move1)
        # 第二帧两指一起动 → 明确是缩放手势
        move2 = [[1, cx + 20, cy], [2, cx + 70, cy]]
        _dispatch_touch(pg, "touchmove", move2, move2)
        _dispatch_touch(pg, "touchend", [], move2)

        _next_frames(pg)
        assert requests == [], "双指捏合误触发了 /inpaint"
        assert _canvas_pixel_count(pg) == 0, "双指捏合在掩膜上留下了笔画"

        pg.unroute("**/inpaint")
        ctx.close()

    def test_anchor_finger_drift_cancels_the_stroke(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        requests = []

        def capture(route: Any) -> None:
            requests.append(route.request.post_data_buffer)
            route.abort()

        pg.route("**/inpaint", capture)

        bb = pg.locator("canvas").first.bounding_box()
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2

        start = [[1, cx - 40, cy], [2, cx + 40, cy]]
        _dispatch_touch(pg, "touchstart", start, start)
        move1 = [[1, cx - 40, cy], [2, cx + 70, cy]]
        _dispatch_touch(pg, "touchmove", move1, move1)
        # 锚定绘制需要连续保持 >=120ms（时间戳参数化，真实时钟走一格）
        pg.wait_for_timeout(150)
        move2 = [[1, cx - 40, cy], [2, cx + 75, cy]]
        _dispatch_touch(pg, "touchmove", move2, move2)
        # 进入 draw 后把“按住”的那根手指也拉开 40px：这是捏合，取消笔画
        move3 = [[1, cx, cy], [2, cx + 78, cy]]
        _dispatch_touch(pg, "touchmove", move3, move3)
        # 抬起正在绘制的那根手指
        _dispatch_touch(pg, "touchend", [], [move3[1]])

        _next_frames(pg)
        assert requests == [], "捏合漂移后仍然提交了笔画并触发 /inpaint"
        assert _canvas_pixel_count(pg) == 0, "取消后的临时笔迹还留在掩膜上"

        pg.unroute("**/inpaint")
        ctx.close()


class TestStrayMouseUp:
    """在 header/侧栏上松开鼠标也要结束笔画，不能留下一段 ghost 笔画。"""

    def test_mouseup_outside_canvas_ends_the_stroke(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        bb = pg.locator("canvas").first.bounding_box()
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2

        pg.mouse.move(cx - 40, cy)
        pg.mouse.down()
        pg.mouse.move(cx, cy, steps=10)

        header = pg.locator("header").bounding_box()
        pg.mouse.move(header["x"] + 300, header["y"] + header["height"] / 2)

        # 修复前 header 上的 mouseup 结束不了笔画：整个请求都不会发生
        with pg.expect_response("**/inpaint", timeout=8000):
            pg.mouse.up()
        expect(_save_button(pg)).to_be_enabled(timeout=10000)

        # 成功入图后掩膜只显示 curLineGroup（已被清空），画布回到空白
        _wait_mask_cleared(pg)

        # 回到画布只移动不按键：修复前 strokeRef 还活着，会继续画 ghost 笔迹
        pg.mouse.move(cx + 60, cy + 40, steps=10)
        _next_frames(pg)
        assert _canvas_pixel_count(pg) == 0, "画布外松手后仍画出了 ghost 笔迹"

        ctx.close()


class TestTouchEndLastPoint:
    """touchend 的坐标可能比最后一次 touchmove 更靠前，commit 前要补上。"""

    def test_touchend_commits_the_release_point(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx, pg = _fresh_page(browser_instance, iopaint_server)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        bb = pg.locator("canvas").first.bounding_box()
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
        start = [1, cx - 60, cy]
        moved = [1, cx, cy]
        released = [1, cx + 60, cy]

        captured: dict = {}

        def capture(route: Any) -> None:
            captured["request"] = route.request
            route.continue_()

        pg.route("**/inpaint", capture)
        with pg.expect_response("**/inpaint", timeout=15000):
            _dispatch_touch(pg, "touchstart", [start], [start])
            _dispatch_touch(pg, "touchmove", [moved], [moved])
            _dispatch_touch(pg, "touchend", [], [released])
        pg.unroute("**/inpaint")

        payload = _inpaint_payload(captured["request"])
        strokes = _strokes_from(payload)
        pts = [pt for stroke in strokes for pt in stroke["pts"]]
        assert pts, "请求里没有 mask_strokes"

        # touchend 的 clientX 换算成原图坐标（测试图 256x256）
        expected_x = (released[1] - bb["x"]) / bb["width"] * 256
        last_x = pts[-1][0]
        assert abs(last_x - expected_x) < 5, (
            f"笔画终点停在最后一次 touchmove（x={pts[-1]}），"
            f"没有补上抬手点 x={expected_x:.1f}"
        )

        ctx.close()


class TestTouchToolbar:
    """触屏点按工具栏按钮必须生效。

    编辑区容器的原生 touchstart/touchmove 用 preventDefault 压掉浏览器补发的
    兼容 mouse 事件，工具栏是它的子节点：按钮的 click 因此不再触发，而滑块走
    pointerdown，所以只有滑块还能用。
    """

    def test_tap_undo_button_after_a_stroke(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx = _new_context(
            browser_instance,
            viewport={"width": 1280, "height": 720},
            has_touch=True,
        )
        pg = ctx.new_page()
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        undo = _history_button(pg, "undo")
        redo = _history_button(pg, "redo")
        expect(undo).to_be_disabled(timeout=3000)

        # 先有一笔真实 render，Undo 才会从 disabled 变成 enabled
        with pg.expect_response("**/inpaint", timeout=20000):
            _draw_stroke(pg)
        expect(undo).to_be_enabled(timeout=10000)
        expect(redo).to_be_disabled(timeout=3000)

        bb = undo.bounding_box()
        assert bb is not None
        pg.touchscreen.tap(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)

        # 修复前容器吞掉了 touchstart 的 click，undo 一直停 enabled
        expect(redo).to_be_enabled(timeout=3000)
        expect(undo).to_be_disabled(timeout=3000)
        ctx.close()


class TestTouchDrawStartDelay:
    """单指起笔前先等一个很短的时间：捏合的第二根手指在这期间落下，画布上不留笔迹。"""

    def test_first_finger_does_not_paint_before_the_second_finger_lands(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx = _new_context(
            browser_instance,
            viewport={"width": 1280, "height": 720},
            has_touch=True,
        )
        pg = ctx.new_page()
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        requests = []

        def capture(route: Any) -> None:
            requests.append(route.request.post_data_buffer)
            route.abort()

        pg.route("**/inpaint", capture)

        bb = pg.locator("canvas").first.bounding_box()
        assert bb is not None
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2

        first = [1, cx, cy]
        _dispatch_touch(pg, "touchstart", [first], [first])
        # 真实捏合的第一根手指总要先动一点才会被浏览器识别
        drift = [1, cx + 6, cy + 6]
        _dispatch_touch(pg, "touchmove", [drift], [drift])
        _next_frames(pg, 1)
        assert _canvas_pixel_count(pg) == 0, "起笔延迟内画布上先出现了一段笔迹"

        # 第二根手指落下 → 这次触摸是捏合，一笔都不该留下
        both = [[1, cx, cy], [2, cx + 80, cy]]
        _dispatch_touch(pg, "touchstart", both, [both[1]])
        pinch = [[1, cx, cy], [2, cx + 120, cy]]
        _dispatch_touch(pg, "touchmove", pinch, pinch)
        _dispatch_touch(pg, "touchend", [], pinch)

        _next_frames(pg)
        assert requests == [], "捏合过程中触发了 /inpaint"
        assert _canvas_pixel_count(pg) == 0, "捏合在掩膜上留下了笔迹"

        pg.unroute("**/inpaint")
        ctx.close()


class TestTouchToolbarLongPress:
    """按住工具栏按钮不能弹出移动端的长按菜单。

    眼睛按钮靠按住预览原图，长按在 Chrome/Android 上会弹上下文菜单（保存图片/
    复制），iOS 上会弹 callout。工具栏用 contextmenu + -webkit-touch-callout +
    select-none 一起压掉，按住预览本身要照常工作。
    """

    def test_long_press_menu_is_suppressed_on_the_toolbar(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx = _new_context(
            browser_instance,
            viewport={"width": 1280, "height": 720},
            has_touch=True,
        )
        pg = ctx.new_page()
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        # dispatchEvent 在第一个 preventDefault 处停下并返回 false
        prevented = pg.evaluate(
            """() => {
                const button = document.querySelector("button:has(svg.lucide-eye)");
                if (!button) return null;
                return !button.dispatchEvent(
                    new MouseEvent("contextmenu", { bubbles: true, cancelable: true })
                );
            }"""
        )
        assert prevented is True, "工具栏没有拦下 contextmenu，移动端长按会弹菜单"
        ctx.close()

    def test_pressing_the_eye_button_shows_the_original_until_release(
        self, browser_instance: Any, iopaint_server: Any, tmp_path: Path
    ) -> None:
        ctx = _new_context(
            browser_instance,
            viewport={"width": 1280, "height": 720},
            has_touch=True,
        )
        pg = ctx.new_page()
        pg.goto(iopaint_server, wait_until="load", timeout=30000)
        pg.wait_for_timeout(2000)
        _upload_image(pg, tmp_path)
        _wait_image_loaded(pg)

        # 没有 render 时眼睛按钮是 disabled，先画一笔
        with pg.expect_response("**/inpaint", timeout=20000):
            _draw_stroke(pg)
        expect(_history_button(pg, "undo")).to_be_enabled(timeout=10000)

        eye = pg.locator("button:has(svg.lucide-eye)")
        bb = eye.bounding_box()
        assert bb is not None
        cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2

        original = pg.locator('canvas[aria-label="original"]')
        client = ctx.new_cdp_session(pg)
        client.send(
            "Input.dispatchTouchEvent",
            {"type": "touchStart", "touchPoints": [{"x": cx, "y": cy}]},
        )
        expect(original).to_have_count(1, timeout=3000)

        client.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        expect(original).to_have_count(0, timeout=3000)
        client.detach()
        ctx.close()
