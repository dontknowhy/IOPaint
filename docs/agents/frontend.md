# Frontend notes

- One zustand store in `web_app/src/lib/states.ts` (`persist` + `immer` + `createWithEqualityFn`); the `Settings` type
  lives there too, magic numbers in `web_app/src/lib/const.ts`. `model` is deliberately not persisted: the persisted key is
  `ZUSTAND_STATE` (`version: 2`), `partialize` writes only `fileManagerState` + `settings` minus `model`, and `merge`
  routes through `normalizePersistedState`/`pickKnownKeys` so keys an older build left in `localStorage` are dropped
  instead of being spread into state.
- `web_app/src/lib/api.ts` is a single axios instance whose response interceptor converts errors into the user-facing
  message (`getErrorMessage`). `API_ENDPOINT` is `VITE_BACKEND + "/api/v1"` in dev and `/api/v1` in production builds.
- Settings that mirror a server-side default send an **empty string** rather than a duplicated constant:
  `settings.hdStrategy` is `""` for "follow server" (`HD_STRATEGY_FOLLOW_SERVER` in `lib/const.ts` is the Radix
  `SelectItem` sentinel, because Radix rejects an empty `value`; the change handler maps it back to `""`), and
  `Api._inpaint_blocking` resolves the blank to `config.hd_strategy`. `/api/v1/server-config` echoes that default as
  `hdStrategy` so the option label can show the live value. Adding such a field still needs the key in `defaultValues`
  (`pickKnownKeys` filters on it) and in both locale catalogs.
- Locales: `web_app/src/lib/i18n.ts` registers every `../locales/*.json` through
  `import.meta.glob(..., { eager: true })`, so a new language needs no registry edit (`SUPPORTED_LOCALES` is the
  sorted key list, `DEFAULT_LOCALE` is `en`); detection order is `localStorage["IOPAINT_LOCALE"]` → `navigator`, every
  `zh*` tag folds into `zh-CN` (`convertDetectedLanguage`), and `languageChanged` sets
  `document.documentElement.lang`. Details and the CLI/Gradio halves: docs/agents/i18n.md.
- socket.io: the server mounts `/ws` **before** the `/` static mount and requires `socketio_path="/ws/socket.io"`
  (`api.py:Api.__init__`); the client hardcodes the same path in `components/DiffusionProgress.tsx`. The `/ws` mount must stay
  ahead of `/`, or the static mount shadows it and progress events 404.
- `components/Editor.tsx` (~2260 lines) paints the mask into a separate offscreen canvas: committed strokes live in
  `lineGroups` while the in-progress stroke is in `strokeRef`, and the canvas is only redrawn as "committed + current
  stroke". The mask is scaled by `maskScale`, re-expanded to full image size in `generateMask` (`lib/utils.ts`) and
  encoded with `canvasToBlob` (not `toDataURL`). `generateMask` asks for a `willReadFrequently` context on purpose: a
  GPU-backed canvas loses its bitmap when Chromium's GPU process crashes, which reaches the backend as an empty mask.
  Backend `gen_frontend_mask` mirrors the `ffcc00bb` brush color.
- Shared hooks: `useDragResize`, `useImage`, `useInputImage`, `useHotkey`, `useResolution` (viewport breakpoints, not
  model resolution). `useHotkey` disables every shortcut while `appState.disableShortCuts` is true, and `ui/input.tsx`
  only clears it on `blur` — so any path that unmounts or hides a focused input (the FileManager search box) or moves
  focus without a blur (the canvas mousedown, which TransformWrapper `preventDefault`s) must reset the flag itself.
- `components/Shortcuts.tsx` renders each key through a local `KeyCap` (not a lucide icon) and shows the hold hint as
  `t("shortcuts.hold")` — the copy comes from the catalog (`"Hold"` / `"按住"`), not from a literal in the component.
- Shared primitives live in `components/ui/` (shadcn-style: `select`, `slider`, `dialog`, `toaster`, `use-toast`,
  `tooltip`, ...); Editor/FileManager/Settings compose them instead of hand-rolling controls. Vitest covers the
  framework-agnostic logic only (`src/lib/*.test.ts`: i18n, states, utils, touchGesture); component behaviour is
  covered by `iopaint/tests/test_webui.py`, which drives the built UI (docs/agents/playwright.md).
- The visual language is Miuix (Xiaomi HyperOS), imported as a token layer rather than a component library:
  `src/miuix/tokens.css` holds the authoritative `--mx-*` palette copied 1:1 from upstream `Colors.kt`
  (`lightColorScheme`/`darkColorScheme`), and `globals.css` remaps those same values into the HSL channel triplets
  Tailwind reads (`--background`, `--primary`, ...) under `:root` / `[data-theme='dark']`. **Both files carry the same
  colors; changing a color means changing both.** `--mx-field` (upstream `secondaryContainer`) is the fill under
  borderless controls (input/textarea/select/upload zone) — `--secondary` is the switch track and is too bright for
  that in dark. Theme is `next-themes`' `data-theme` attribute on `<html>`, so plain CSS can branch on it too;
  `tailwind.config.js` exposes `shadow-mx-1..3`, `ease-mx`/`ease-mx-spring` and `duration-mx1..3` for the motion side.
  Miuix forbids gradients on flat surfaces and wants only Switch/Slider to spring. The page background is the one
  deliberate exception: `App.tsx`'s `<main>` carries `.mx-dot-grid` (globals.css), a 20px 1px-dot `radial-gradient`
  whose color is `--mx-dot`, because a flat fill leaves the canvas and floating panels without a scale reference.
  `--background` is deliberately not the upstream `background`: in dark it is upstream's `surface` (`#000000`), while
  the upstream `background` (`#242424`) becomes `--card`. A photo editor wants maximum contrast behind the image, and
  the raised surfaces (header, toolbar, side panel, chips) need a layer to sit on. So: page = black, floating = card,
  popover/menus = `--mx-s4`. Anything using `bg-background` on a floating block would sink into the page — use
  `bg-card` for those.
  Element sizes and DOM structure stay as they are: `test_webui.py` selects by role, `aria-*` and lucide class names.
- The display canvas is capped by `IMAGE_CANVAS_MAX_PIXELS` (16Mi), so `ctx.setTransform` maps image coordinates onto a
  smaller bitmap that CSS stretches back to the original size. Take the transform from `fitCanvasBitmap` (`lib/utils.ts`),
  never from a single uniform scale: when the bitmap size rounds up but the drawn rect stays `width*scale`, the last row
  ends up ~55% covered and Firefox/WebKit paint it semi-transparent (alpha 142/128), which reads as a 1–2px transparent
  gradient strip along the image edge once CSS scales it back up.
- Delta preview compositing: when `/inpaint` answers with `X-Image-Patch: x,y,w,h` (`lib/api.ts:headerPatch`), the body
  is only that rectangle, and `states.ts:runInpainting` calls `compositeImagePatch` (`lib/utils.ts`) instead of
  `createDisplayImage`: draw the base frame, then the patch at its canonical coordinates. The result is still a
  full-size `DisplayImage` per round, so undo/redo, `capRenderHistory` and `releaseDisplayImage` need no change. It
  throws rather than drawing a misaligned frame when the base bitmap is not 1:1 with the logical size or the rect is out
  of bounds — the server only sends a patch under those preconditions, so a mismatch means client state drifted.
