# Playwright webui test details

`iopaint/tests/test_webui.py` drives the **real built frontend** in a real browser: the module `importorskip`s
playwright and a module-level `pytestmark` skips it when `iopaint/web_app` is missing (the build output), so a
fresh clone without Node still passes. The `webui` CI job builds the frontend first, so the cases actually run
there. See "The backend serves the built frontend" in AGENTS.md for how the dist gets copied there.

## Picking elements

- A Radix Select popup or a modal Dialog leaves `pointer-events: none` on `<body>` for the duration of its close
  animation (measured ~300ms). Every mouse event then falls through to `<html>` (`elementFromPoint` at the canvas
  centre returns `HTML`), the stroke is silently lost and no `/inpaint` request ever fires — the symptom looks like
  the app is broken but a plain page draws fine. `iopaint/tests/test_webui.py:_wait_interactive()` waits for
  `document.body.style.pointerEvents !== 'none'` before interacting; call it after any Select/Dialog interaction
  that precedes drawing.
- The Editor's bottom brush slider only mounts once an image is loaded, so a test asserting on it must upload a
  picture first, and the brush slider is told apart from the cv2 radius slider by `aria-valuemax` (200 vs 100).
- The Save button is an `IconButton` without an accessible name: locate it by its lucide icon
  (`button:has(svg.lucide-download)` — the only place in the app that uses it).
- A toast's text appears twice for about a second: Radix's `ToastAnnounce` copies it into a VisuallyHidden
  `aria-live` region. A document-level `get_by_text` then matches both copies and strict mode throws instead of
  retrying, so `_toast_text()` narrows to the toast viewport
  (`[role="region"][aria-label^="Notifications"]`).

## Contexts and fixtures

- Every browser context pins `locale="en-US"` (`_new_context`). The UI follows `navigator.language`, and all
  assertions are written against English copy — without the pin, a Chinese developer machine renders Chinese UI and
  the English selectors fail.
- The module-scoped `page` fixture is shared by the whole module (fast, no per-test context). Settings live in
  `localStorage`, so a case that asserts on *default* settings needs a clean context: use `_fresh_page()`.
- The server comes from the session-scoped `iopaint_server` fixture (`iopaint/tests/conftest.py`): it spawns
  `python -m iopaint start --model cv2 --device cpu` on a free port (`bind(("", 0))`, never 8080). The slow set never
  binds a port at all.
- `_upload_image()` waits for the first canvas to become visible, `_wait_image_loaded()` waits until the decoded
  original is actually painted — only then may a test draw.
- Requests are inspected as they go out: `/inpaint` is multipart, and `_inpaint_payload()` parses the captured body
  into fields (`mask_strokes` is a JSON string field, `image`/`mask` are raw file parts).

## Delta preview assertions

`TestDeltaPreview` is the only case that checks the patch compositing inside a real canvas. Three things it needs:

- `_upload_pattern_image()` uploads an 800² checkerboard. Size matters twice: it clears
  `PREVIEW_FULL_JPEG_MIN_PIXELS` (0.5Mi) so every round takes the full-resolution preview branch, and `cv2` on a flat
  colour may leave the pixels unchanged (no `X-Image-Patch` at all) — the checkerboard guarantees a diff.
- `_draw_stroke(dy=...)` offsets the stroke. Drawing the same stroke twice inpaints to nearly the same pixels, so the
  canonical image does not change and the server correctly returns no patch.
- The assertion is a pixel diff of canvas 0 against a snapshot taken before the round:
  `window.__baseline`/`__baseW`/`__baseH` hold the previous frame, `_INSIDE_CHANGED_JS` waits until the patch has
  landed (it must return a boolean — `wait_for_function` is satisfied by any non-falsy value, including an object),
  and the full-canvas pass requires `inside > 0 && outside === 0`. That pair is what catches a patch drawn at the
  wrong offset or scaled by a different factor; a 200 + byte-length assertion does not (verified by swapping the two
  `drawImage` coordinates: the case fails).
- The module also asserts `image` is absent from the request body on the round after compositing, so a patch (or a
  composited frame) can never be re-uploaded as the source image.
