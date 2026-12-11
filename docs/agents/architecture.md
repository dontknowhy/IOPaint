# Architecture details

Long form of **Architecture** in AGENTS.md: the request path, model internals, plugins, revisions and the display
preview. Trigger: touching `iopaint/api.py`, `iopaint/model/`, `iopaint/revision_cache.py`, `iopaint/plugins/`, or the
`/inpaint`/`/export` request shapes.

## Request path and data contract

- Entry: `iopaint/__init__.py:entry_point` → `iopaint/cli.py:typer_app` (typer). `cli.py:start` validates paths, dumps
  the env, builds a pydantic `ApiConfig` (`iopaint/schema.py`) and constructs `iopaint/api.py:Api`.
- `Api` owns the routes (`/api/v1/*`, all registered in `api.py:__init__`), exception middleware, the FileManager, the
  plugins, and the static + socket.io mounts. New endpoints go through `self.add_api_route` in `__init__`.
- Model contract: each model implements `forward(image, mask, config: InpaintRequest)` and returns a **BGR** numpy
  array. Input image is RGB, mask is single-channel 0/255 with the same HxW as the image (API returns 400 on mismatch).
  Respect each class's `pad_mod` and `is_erase_model` flags.
- Image size limits are per-source, not global: `iopaint/__init__.py` disables Pillow's `MAX_IMAGE_PIXELS`, and every
  decode takes `max_pixels` from `_max_pixels_for_request` (`api.py`) — 100MP for external clients, unlimited for
  loopback/RFC1918 (a request carrying `Forwarded`/`X-Forwarded-For`/`X-Real-IP` counts as external, since a same-host
  reverse proxy otherwise makes every client look private). New decode paths must pass it; don't re-enable the global
  Pillow check. The extender canvas (source image ∪ extender rect, the union `iopaint/model/base.py:_do_outpainting`
  builds) is capped by the same `max_pixels` and answers 413 before inference, because the canvas can be far larger than
  the decoded image. Both decode paths run high-bit-depth grayscale (`I;16`, `I;16B`, `I;16L`, `I`) through
  `helper._to_8bit_gray` first: Pillow's `convert()` clips those modes to 255 instead of scaling, which turns a 16-bit
  gradient — or a 16-bit mask — solid white.
- Request bodies are capped by `api_middleware`'s `body_size_limit` (`api.py`): declared `Content-Length` is the fast
  path, then the bytes actually received through the wrapped ASGI `receive` are counted, so chunked / header-less bodies
  also get the 413 (`error: RequestEntityTooLarge`) instead of reaching the multipart/JSON parsers.

## Static mount

`Api` mounts the built frontend (`WEB_APP_DIR` = `iopaint/web_app`, a gitignored build output) at `/`. The mount is
unconditional: `WebAppStaticFiles` answers `/` with 503 + build instructions when that dir is missing, so the backend
**still starts** and every `/api/v1/*` route works normally.

`WebAppStaticFiles` also owns the two headers the first paint depends on, both of which Starlette's `StaticFiles` leaves
out:

- **gzip** for `assets/*` (js/mjs/css/html/json/svg/map/txt above 1 KiB): the entry chunk is ~565 KB raw / ~187 KB
  gzipped, so an uncompressed mount triples the bytes the browser must fetch. The compressed bytes are cached in-process
  keyed by `(path, mtime_ns, size)` — a rebuild busts the entry by itself and compression is paid once per file
  (`level=6`, ~18 ms for the 565 KB chunk). The compressed response is a plain `Response` without `ETag`/`Last-Modified`:
  Starlette's 304 check runs *before* compression against the uncompressed entity tag, so echoing that tag on gzip bytes
  would make every conditional request miss. Only non-hashed files are small enough to skip compression, so nothing
  needs the validator.
- **`Cache-Control`**: `assets/*` (vite content-hash names, so the URL's bytes never change) gets
  `public, max-age=31536000, immutable`; everything else, `index.html` included, gets `no-cache`. The entry HTML must be
  revalidated or a rebuild leaves the browser loading chunks that no longer exist. The header is chosen by *request
  path* (not by response type) so 304 `NotModifiedResponse`s keep `immutable` too, and `Vary: Accept-Encoding` is set on
  both encodings.

`Range` requests skip the gzip path (the whole file would stop being a byte range) — js/css never use ranges anyway.

## Models and inference

- Model registry: `iopaint/model/__init__.py` holds `_MODEL_MODULES` (name → submodule, class, `is_erase_model`) and
  `models`, a dict subclass that imports the module only on first `models[name]`. Importing the package therefore does
  not import `diffusers`/`timm`, which is what keeps `iopaint start --model lama` near torch's own import cost; keep new
  model modules out of the package `__init__` and add them to that table instead (its third column is what
  `download.scan_inpaint_models` reads, so scanning never touches the diffusion modules). `ModelManager`
  (`iopaint/model_manager.py`) takes `ControlNet`/`SD`/`SDXL`/`BrushNet*`/`PowerPaintV2` through its own lazy `_ctor`
  for the same reason, scans the model dir, downloads lazily, and **serializes all inference behind a
  `threading.Lock`** (added to fix races
  on shared scheduler state). Request paths therefore hand the whole blocking step — inference plus decode/encode — to
  `await loop.run_in_executor(None, self._inpaint_blocking, ...)` (`api.py`); keep that pattern for new blocking work so
  the event loop stays responsive.
- Weight downloads all funnel through `iopaint/downloader.py`: `resolve_mirror` rewrites `github.com` →
  `ghfast.top/https://github.com` (then `gh-proxy.org` as a second candidate) and `huggingface.co` → `hf-mirror.com`, a
  `Range` probe (`bytes=0-0`) decides between a chunked `ThreadPoolExecutor` pull and a single stream, and everything
  lands in `<dst>.part` before `os.replace`. Each candidate host is tried in priority order with the direct URL last;
  `IOPAINT_MIRROR=off` disables rewriting and `IOPAINT_DOWNLOAD_THREADS` (default 8, cap 16) sets the fan-out. A chunk
  that stalls mid-transfer is resumed from its own offset (`_fetch_range`, `CHUNK_RETRIES` attempts) rather than
  restarting the file, because mirrors idle out on any chunk — measured on `big-lama.pt` (205 MB, same time window,
  8 connections × 4 MB pulling 96 MB): `ghfast.top` 2045 / 964 KiB/s against `gh-proxy.org` 663 / 704 KiB/s, and
  `aria2c -x16` against `gh-proxy.org` reached only 1.63 MB/s, so the ceiling is the mirror throttling each connection,
  not our driver. `iopaint/__init__.py` calls `setup_download_env()`
  before anything can `import huggingface_hub`, because the hub freezes `HF_ENDPOINT` into `constants.ENDPOINT` at
  import time — a later env change is silently ignored, so the mirror endpoint must be set there or not at all.
  The same call points `REQUESTS_CA_BUNDLE` at the system bundle and `build_ssl_context()` stacks it onto certifi
  (`load_verify_locations` is additive): a local MITM proxy's root CA lives in the system store, so the default
  context fails `CERTIFICATE_VERIFY_FAILED` on github.com while the stacked one succeeds.
- Erase models upload/quantize through `iopaint/model/helper/tensors.py` (uint8 on the bus, float and the `*255`/`clamp`
  on the device, results bit-identical to `norm_img` + `np.clip`), and CUDA's `tensor / scalar` is an approximate
  division — divide by a 0-dim tensor instead, or a few pixel values drift by 1.
- migan/fcf's tile-`__call__` lives in `InpaintModel._fixed_size_call` (`fixed_size`).
- CROP strategy's per-contour crops come from `InpaintModel._crop_rects`: `hd_strategy_crop_merge` merges only
  *overlapping* crops (union no larger than the sum of the parts) into one forward pass, because merging strokes that are
  merely close computes extra pixels — measured 11% slower on 12MP; merged area is capped by
  `hd_strategy_crop_merge_max_pixels` (LaMa peaks around 1GB per megapixel).
- `HDStrategy.DYNAMIC` (`InpaintModel._dynamic_context_call` + `helper/dynamic_context.py`) keeps per-contour crops and
  derives each margin from the mask area ratio; the ring metrics (entropy, structure-tensor coherence, gradient,
  self-match distance) are logged and only move the pad when `alpha`/`high_pad` are configured, because a 156-box
  ground-truth calibration found no measurable gain from 192/256 over 128. It re-runs once at 1.5× padding when the
  paste seam scores above `seam_ratio` and the band gradient clears `seam_min_grad`; only mask ± `paste_feather` is
  copied back. `--dynamic-context path.json` overrides `DynamicContextConfig`; the A/B recipe is
  docs/agents/dynamic-context.md.
- `Moebius` (`hustvl/Moebius`) is an erase-type latent-diffusion model with no text encoder: its condition is the
  image + mask, fed as a 9-channel latent (noisy latent, mask, masked-image latent) through a vendored 0.23B student
  UNet (`iopaint/model/moebius/`, weights `pretrained/diffusion_pytorch_model.bin` + the `PixelHacker` VAE; `timm` and
  `einops` are direct deps only for that vendored code). Steps/CFG/strength are fixed at the upstream 20/2.5/0.99
  instead of `config.sd_steps`, since the model was trained at 512² for 20 steps. Its λ self-attention recovers `h`/`w`
  with `int(x.shape[1] ** 0.5)`, so `forward` itself scales the long side to 512 and replicates the short side up to a
  square — a non-square input reaching the UNet is an `EinopsError`. The 19-step loop runs under `_cudnn_disabled()`,
  which is a guard against a small `TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT`, not a present necessity: the loop takes
  6.79 s with cuDNN on and 6.83 s with it off at the default cap of 256, but at cap 1 every convolution config misses
  and re-picks an algorithm (0.33 → 3.1 s per step at 64² latent, ~60 s for the loop; cap 8/16 still cost 21/20 s). This
  UNet gains nothing from cuDNN at 64², so switching it off is free either way. The flag is restored after the loop and
  the VAE keeps cuDNN, so peak VRAM stays ~2 GB instead of the ~4 GB that disabling cuDNN globally costs.
- `LaMa`/`AnimeLaMa` replace the traced module with `helper/lama_graph.py:build_lama_replay`, which calls the same 36
  generator children in the same order as a plain `nn.Module` — the only way to change a traced step: the final 7x7 conv
  runs as `conv2d(padding=3)` cropped back (16.6 → 10.2 ms at 512², interior pixels bit-identical) and the three
  upsampling BatchNorms stay folded into the transposed-conv weights. It returns None unless a random 64² input
  reproduces the traced output within 1e-3, so an unknown weight file keeps the plain module.
- `--torch-compile` opts into a lazy `torch.compile` of the diffusion UNet only (`iopaint/model/torch_compile.py`):
  CUDA sm≥7.0, plain SD/SDXL, never with `--cpu-offload`. A compile failure or any LCM LoRA use permanently returns
  that model to eager, so the flag can't turn a request into a 500; the default path stays eager.

## Plugins

- Plugins are built by `iopaint/plugins/__init__.py:build_plugins` from `--enable-*` flags. Their deps
  (`onnxruntime<=1.19.2`, `rembg[cpu]`) are **not** in `requirements.txt` — use `iopaint install-plugins-packages`.
  The six plugin classes are resolved through a module-level `__getattr__` (PEP 562) instead of top-level imports:
  each one drags `timm`/`rembg`/`realesrgan`, and a `lama`/`cv2` server builds none of them — `iopaint.plugins` import
  used to cost ~2s. `build_plugins` reads them via `_plugin_class`, which prefers a name already bound in the module
  namespace so tests can monkeypatch `iopaint.plugins.<Attr>`; plugin names used by `api.py` live in `iopaint/const.py`
  (`REMOVE_BG_NAME`, `REALESRGAN_NAME`, `INTERACTIVE_SEG_NAME`) for the same reason.
- `GFPGANPlugin`/`RestoreFormerPlugin` share one `RealESRGANUpscaler` and use its `RealESRGANer` as `bg_upsampler`,
  which keeps per-call state on `self.img`/`self.output`; both therefore run `enhance` under `upscaler.lock`, and the
  lock order is always `plugin.lock` → `upscaler.lock` (the RealESRGAN plugin only takes its own, so no cycle).

## Revisions

- A successful inpaint stores its canonical pixels in `RevisionCache` (`iopaint/revision_cache.py`, LRU,
  `--revision-cache-mb`, optional zstd-compressed undo patches) and returns the hash as `X-Revision`; later `/inpaint`
  and `/export` calls may send `revision` instead of image bytes. Keep `X-Revision` in the CORS `expose_headers` or the
  browser cannot read it.
- Every early `raise` after a lease is taken must stay inside `_inpaint_blocking`'s `try/finally` — except the
  mask-size-mismatch branch, which releases explicitly; a leaked lease leaves `entry.lock` held and `pins` incremented,
  so later requests for that revision block forever. `_begin`'s rewind path releases the same lock and pin before
  re-raising a patch-materialization failure, and `begin_entry` returns None when the entry was evicted between `create`
  and the call (the request then takes the single-round no-revision path).
- The cache's lock order is always `entry.lock` then the global `_lock`: `_commit` does its LRU accounting and
  `_trim_locked` inside its own `entry.lock`, because the latter pops `exclude.steps` while `snapshot` iterates steps
  under that same lock.
- An extender that changes the canvas rebuilds alpha from the old `(padding_l, padding_t)` geometry (new area opaque,
  never resized) and passes it through `commit(alpha=...)`, so later `/export` keeps the source alpha.
- Canonical pixels are owned by the cache: `create` and the shape-change branch of `commit` copy (they used to hand
  back `np.ascontiguousarray`, which aliases an already-contiguous caller array), so a caller that later writes into its
  own frame cannot mutate an established revision. Alpha is copied for the same reason. `create`/`commit` reject a frame
  that is not `uint8 HxWx3` with a `ValueError` naming the shape and dtype — otherwise `cv2.compare` reports an
  unrelated "Sizes of input arguments do not match".
- Aliases (`_aliases`, response-byte sha256 → **revision token**, not `(entry, generation)`) inherit validity from the
  revision table: rewinding, keyframe trimming and eviction all drop the revision, so the alias misses by construction.
  Binding a generation instead let a client that re-uploaded an old response hit a different generation's pixels after
  branching back to the same generation number.
- `changed_blocks` is derived, not accumulated: `_Entry.base_blocks` holds the blocks the current keyframe already
  carries (grown whenever a dropped/trimmed undo step can no longer be reverted), each `_Step` records the blocks it
  touched, and `_recompute_changed_blocks` rebuilds the live bitmap as `base | steps` on rewind. A monotone `|=` left
  reverted blocks marked, so DCT export re-quantized them and drifted pixels outside the mask by up to 143/255.
  `snapshot` rebuilds the same per-revision bitmap, so one revision exports identical bytes before and after later edits.
- `_revisions` (global token table) and `_aliases` are pruned together with `entry.revisions`; a stale token otherwise
  grows without bound under repeated branching and keeps an evicted entry alive through a dead key.

## Multipart forms and mask upload

- `/inpaint` and `/export` are **multipart**: `image`/`mask` are file parts (`InpaintForm`/`ExportForm` in
  `iopaint/schema.py`), `mask_strokes` travels as a JSON form field and is parsed into `InpaintRequest`, and
  plugin/`/adjust_mask` endpoints keep their base64 JSON bodies.
- FastAPI reads a bool that the form never carried as an **unchecked checkbox** and fills `False`
  (`_extract_form_body`'s `infer_false_if_missing`), which overrides a schema default of `True`; the frontend never
  sends `sd_keep_unmasked_area`, so `_inpaint_request_from_form` takes the form's real key set and drops every `bool`
  missing from it, letting the schema default win (`zits_wireframe` and `sd_keep_unmasked_area` are the only two).
  Without that, the `_pad_forward` composite never runs and a model that decodes the whole canvas (Moebius) replaces the
  pixels outside the mask across the whole crop window.
- File parts are capped at `MAX_UPLOAD_BYTES` (48MB, the bytes a 64M-char base64 field used to decode to) with a 413;
  non-image bytes answer 400.
- The same extractor treats an **empty string** form value as absent (`_get_multidict_value` returns `None` for
  `value == ""`), so a field whose blank value is meaningful cannot rely on a non-blank default. `InpaintForm.hd_strategy`
  therefore defaults to `""` (matching what FastAPI already produces for a blank part), while `InpaintParams.hd_strategy`
  keeps `Crop` for `InpaintRequest` built directly by batch mode. `_inpaint_blocking` resolves a blank to
  `config.hd_strategy`, so a browser request that sends nothing or an empty string follows `config.json`.
- Interactive masks travel as `mask_strokes` (image-coordinate polylines, rasterized by
  `helper.rasterize_mask_strokes` with `LINE_8` + round caps); `InpaintRequest.mask_dilate` (default 2) expands the mask
  in `_inpaint_blocking`/`batch_inpaint` before any strategy, covering the anti-aliased rim of watermarks that would
  otherwise survive as dots, and `_paste_mask_region` feathers outward only so the boundary does not blend the watermark
  back in; `mask` stays as the fallback for extraMasks.
- Request CPU work is single-pass: uploaded bytes are decoded once (`_decode_uploaded_image`), PNG/JPEG responses encode
  straight from the ndarray (`pil_to_bytes` accepts uint8 RGB/RGBA), and `RevisionCache._commit` compares only the
  mask-bbox region it is handed (`region=`) while byte-checking the rest, so the hint can be wrong without corrupting a
  revision. `png_bytes_from_numpy` picks `zlib.Z_RLE` for RGB at the default level (≤1) and the default strategy for
  RGBA and for levels 6/9 (Z_RLE ignores the level, so letting it into the small-file tier would only make files
  bigger). Guards live in `iopaint/tests/test_webui_perf.py` (`test_inpaint_decodes_uploaded_bytes_once`,
  `test_png_response_skips_pil_roundtrip`, `test_revision_hit_skips_source_hash`,
  `test_display_preview_skips_composite_for_opaque_alpha`), `iopaint/tests/test_encoding_and_bounds.py`
  (`test_compress_strategy_follows_shape`) and `iopaint/tests/test_revision_cache_diff.py`; numbers in
  `benchmarks/test_inpaint_cpu_path.py`. Local benchmarks all go through `benchmarks/harness.py` (warmup + N rounds,
  median/p90/cv, machine fingerprint, JSON baselines); regression gating is a same-machine `--bench-compare` ratio
  (default 1.5×), never a hard-coded millisecond constant, and `benchmarks/` stays outside CI.

## Display preview

When a canonical revision exists, `/inpaint` answers with a JPEG display preview and `X-Image-Preview: 1` plus the
logical size in `X-Image-Width`/`X-Image-Height` (all CORS-exposed). Two triggers: the result exceeds 16Mi pixels
(it is then scaled to fit `PREVIEW_MAX_PIXELS`), or it is opaque with an area ≥ `PREVIEW_FULL_JPEG_MIN_PIXELS`
(0.5Mi, then full resolution — source-format re-encoding costs scale with area while JPEG does not, and 4Mi as the
old threshold left the whole 0.5–4MP phone-photo range in the most expensive tier). The source format does not decide
this: `ext == "png"` used to gate it, which left JPEG/BMP/TIFF sources re-encoding lossily with no preview header.
Truly translucent sources only get the resized path, never the full-resolution one — JPEG has no alpha, so a forced
full-resolution JPEG would paint the transparent area white. Any lossy response with a revision is marked
`X-Image-Preview: 1`, including small JPEG sources that go through `pil_to_bytes(quality=quality)`; without a revision
(revision cache off) nothing is marked, because those bytes are the client's only copy.
`/export`, later edits and plugin/interactive-seg inputs still read canonical pixels, never the preview bytes. A render
whose bytes are a preview is marked `DisplayImage.preview`, and every fallback that would re-upload render bytes (the
410 retry, export, plugin input) refuses it with `states.editSessionExpired` instead of creating a downgraded revision.
`_display_preview_jpeg(rgb, alpha_channel, force, infos)` must be handed the decoded image's `infos` (it passes `infos`
through to `pil_to_bytes`): decoding does not convert colour space, so dropping the ICC profile makes a browser read
Adobe RGB numbers as sRGB and the preview goes visibly dark (~8% luminance) while `/export` stays correct.
`test_display_preview_keeps_source_icc_profile` guards it.

Delta preview: when the request carries a `revision` and the round actually changed pixels **in place** (same canvas),
the response is only the changed rectangle, announced by `X-Image-Patch: x,y,w,h` in canonical pixels. The bbox is
`Lease.delta_box`, the same `_bbox_of_diff` result `_commit_with_box` already computed for the undo step — no extra
work. The client composites it onto the frame it just sent and still stores a full-size bitmap per round, so undo/redo,
`capRenderHistory` and `releaseDisplayImage` are untouched. Four conditions gate it: a `revision` in the request (the
client must own a base frame), opaque, `PREVIEW_FULL_JPEG_MIN_PIXELS ≤ area ≤ PREVIEW_MAX_PIXELS` (so display bitmap is
1:1 and no alpha compositing or rescaling is needed), and `delta_box is not None` (outpainting changes the canvas, so its
bbox is meaningless against the old frame). Patch bytes go through the same q92 encoder as a full frame, and each region
is encoded once, so compositing error matches full-frame re-encoding (~1.0 mean / 21 max on an 800² gradient, measured
against the `/export` PNG) instead of accumulating. The patch carries only the ICC profile — EXIF/DPI on a 4KB rectangle
is pure waste. Patch bytes are **never** registered as a revision alias: they are a few KB of one rectangle, and treating
them as a whole image would destroy the canonical entry.
