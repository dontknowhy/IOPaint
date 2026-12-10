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
- `[role="dialog"]` alone is ambiguous: the SidePanel's Radix Sheet is always mounted with `role="dialog"` and no
  accessible name. Scope by content — `_fm_dialog()` (has the search box) and `_settings_dialog()` (has the
  `Settings` heading).
- The header upload control is a `<label>`, not a `<button>`: `ImageUploadButton` renders
  `<label><IconButton asChild><div class="...icon-button-icon-wrapper">`, so use `label:has(svg.lucide-image)`.
- `get_by_text("Remove Background")` also matches the description "Remove background model" — pass `exact=True`.
- `svg.opacity-50` is not unique: the sort `<Select>` chevron carries it too. The two layout buttons' Radix icons are
  `svg[viewBox="0 0 15 15"][class="opacity-50"]` (heroicons use `0 0 24 24`, which disambiguates).
- Zoom/pan state is only readable from `.react-transform-component`'s inline `transform` —
  `translate(Xpx, Ypx) scale(S)`. The reset-zoom button is disabled exactly when
  `scale === minScale && !panned`, so it doubles as a "did the wheel do anything" assertion.
- Clipboard cases need `permissions=["clipboard-read", "clipboard-write"]` on the context; save-download cases
  need `accept_downloads=True`. Both go through `_page_with_config(context_kwargs=...)`.

## Contexts and fixtures

- Every browser context pins `locale="en-US"` (`_new_context`). The UI follows `navigator.language`, and all
  assertions are written against English copy — without the pin, a Chinese developer machine renders Chinese UI and
  the English selectors fail.
- The module-scoped `page` fixture is shared by the whole module (fast, no per-test context). Settings live in
  `localStorage`, so a case that asserts on *default* settings needs a clean context: use `_fresh_page()`.
- The server comes from the session-scoped `iopaint_server` fixture (`iopaint/tests/conftest.py`): it spawns
  `python -m iopaint start --model cv2 --device cpu` on a free port (`bind(("", 0))`, never 8080). The slow set never
  binds a port at all. Its stdout/stderr go to a log file, never a pipe: an undrained `subprocess.PIPE` fills at
  ~64 KiB, the server then blocks on write, and every later `Page.goto` times out at 30s — the suite only got long
  enough to hit this at 84 cases.
- `_upload_image()` waits for the first canvas to become visible, `_wait_image_loaded()` waits until the decoded
  original is actually painted — only then may a test draw.
- Requests are inspected as they go out: `/inpaint` is multipart, and `_inpaint_payload()` parses the captured body
  into fields (`mask_strokes` is a JSON string field, `image`/`mask` are raw file parts). `_parse_filename()` reads the
  filename of the first file part — `/save_image` carries the on-disk name there, not in a text field.
- Route mocks must be registered **before** `pg.goto`. `FileManager` is mounted in the Header and fires its first
  `/medias` request on mount (its list effect does not depend on `open`), so a `pg.route` added after load misses it
  and the dialog sticks at `Images (0)` forever. `_page_with_medias()` exists for this ordering.
- A mocked `/medias` must honour `limit`: returning the whole list makes `fileList.items.length >= total`, and
  `FileManager.loadMore` bails, so pagination never fires and the second-page case cannot pass.
- Fuse search is fuzzy — `img000`/`img001`/`img002` all match a query of `img001`. Search cases need
  distinctly-named fixtures (`cat.png`, `dog.png`, `bird.png`).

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
